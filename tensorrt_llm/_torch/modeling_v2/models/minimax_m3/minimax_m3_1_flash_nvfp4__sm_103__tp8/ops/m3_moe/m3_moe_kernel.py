# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 TP8 implementation."""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass._mlir.dialects import llvm as _llvm
from cutlass._mlir.extras import types as _T
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

_CFG = globals().get("M3_CONFIG") or {}


def _cfg(key: str, default):
    return type(default)(_CFG.get(key, default))


def _f32_from_bits(bits: int) -> float:
    """The float32 with these bits, as a Python float (exact)."""
    import struct

    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


H = 6144
I_TP = _cfg("i_tp", 768)
TWO_I = 2 * I_TP
# 192 (a narrower routed width per rank): 2 I_TP stays a multiple of the 128-row FC1 tile; FC2 has one k-tile.
assert I_TP % 64 == 0 and TWO_I % 128 == 0 and 128 <= I_TP <= 768, I_TP
E_LOCAL = 128
TOP_K = 4
ROUTE_SCALE = 2.0
SUM_EPS = 1e-20
M_MAX = _cfg("m_max", 1)
NCTA = _cfg("num_ctas", 152)
FUSED_ROUTER = bool(_cfg("fused_router", 0))
NROUTE = E_LOCAL if FUSED_ROUTER else 0
NGEMV = (NROUTE + NCTA - 1) // NCTA
TIMING = bool(_cfg("timing", 0))
HANG_DBG = bool(_cfg("hang_dbg", 0))
XVDUMP = bool(_cfg("xvdump", 0))
YDUMP = bool(_cfg("ydump", 0))
# reader_fast: a split FC1 unit's second CTA (the reader) loads its partner's partial for all of its rows before
# waiting for its own accumulator, so the two L2 round trips overlap its last MMAs instead of running serially in its
# epilogue. The value and the summation order are unchanged (the reader still polls until the word is not
# PARTIAL_EMPTY, then adds partner + own), so outputs are bitwise equal.
READER_FAST = bool(_cfg("reader_fast", 0))
# wide_phase: FC1 in phases of 8 experts (plan entries p < ceil(G / 8)), run at every second pipeline step; FC2, the
# FC1 -> FC2 exchange and the combine stay per 4-expert group, one group per step, LAG steps behind. 2: units split
# where the 8-expert plan's ranges fall (split units may sum in another fp32 order than the 4-expert plan's). 1: the
# 4-expert plan's split stages kept (entry NG_CAP // 2 + p holds phase p's, 4 bits per unit from the CTA's first
# unit); a whole unit that plan splits at stage js is accumulated in its CTA as [0, js) and [js, S1) and summed head
# + tail in registers, as the split protocol sums its two CTAs' partials, so outputs are bitwise equal (the split
# word's top byte holds the range's accumulation count).
WIDE_PHASE = _cfg("wide_phase", 0)
GW = 2 if WIDE_PHASE else 1
KEEP_SPLITS = WIDE_PHASE == 1
assert WIDE_PHASE in (0, 1, 2), WIDE_PHASE
LAG = _cfg("lag", 2)
G_CAP = TOP_K * M_MAX
NG_CAP = M_MAX
XW = _cfg("xw", 5 if M_MAX > 4 else 4 if M_MAX > 2 else 1)
THREADS = 256 + 32 * (XW - 1)
GEMV_THREADS = 256
SHARED = bool(_cfg("shared", 0))
LATE_TRIGGER = bool(_cfg("late_trigger", 1))
AR_PRE = bool(_cfg("ar_pre", 1))
TAIL_TRIGGER = bool(_cfg("tail_trigger", 0))
assert True, "early_ar and tail_trigger are alternative release points"
EARLY_EPOCH = TAIL_TRIGGER
XSTAGE = bool(_cfg("xstage", 1)) and bool(_cfg("fused_router", 0))
B1WIDE = bool(_cfg("b1wide", 0))
# B1IMG (b1wide only): the NVFP4 activation (B1 + its scales) is copied from the image the attention boundary
# all-reduce wrote (operand xsf32) instead of quantized here. Bit-identical: the boundary quantizes as _b1_quant
# does. b1img 1: x is not staged either (the router GEMV reads it from global); 2: x is still staged for the GEMV
# (its bulk copy stays ahead of the MoE L2 warm's prefetches), only the B1 build stops waiting for it.
B1IMG = _cfg("b1img", 0) in (1, 2)
XSTAGE_X = XSTAGE and not (B1IMG and _cfg("b1img", 0) == 1)
B1_XWAIT = XSTAGE and not B1IMG
B1W_BAR = 10
NSH = 24 if SHARED else 0
SH_I = _cfg("sh_i", 768)
SH_ROWS = SH_I // 24
SH_SPLIT = 128 // (2 * SH_ROWS)
SH_NB = 8 * SH_SPLIT
SH_KB = H // 32
SH_DKB = SH_I // 32
SH_DKT = SH_I // 128
SH_GT = SH_KB // 4 // SH_SPLIT
SH_STAGES = SH_GT + 2 * SH_DKT
SHX_BAR = 6
SH_PRETILE = bool(_cfg("sh_pretile", 1 if M_MAX <= 2 or SH_SPLIT != 2 else 0))
if SHARED:
    assert SH_I in (384, 768), SH_I
    assert SH_PRETILE or SH_SPLIT == 2, (
        "the un-pretiled shared stream is the 32-row (TP4) layout only"
    )
SH_STAGE_BYTES = 16384 + 512
MMA_M = 128
KT_BYTES = 128
INC_K = 2
NUM_KB = 4
N1 = 16 if M_MAX <= 4 else 32
QS = N1 // 4
R1 = 32
C1 = 4
U1 = TWO_I // R1
K1_TILES = H // 256
S1 = K1_TILES // C1
NUM_BYTES_A = MMA_M * KT_BYTES
NUM_BYTES_BOX1 = R1 * KT_BYTES
SF1_KA = H // 64
SF1_RB = TWO_I // 128
NUM_BYTES_SFA_RAW = 16 * 512
NUM_WORDS_SFA_RAW = NUM_BYTES_SFA_RAW // 4
NUM_BYTES_SFA = NUM_KB * 512
NUM_WORDS_SFA = NUM_BYTES_SFA // 4
NUM_BYTES_B1 = N1 * KT_BYTES
NUM_SFB1_ATOMS = S1 * NUM_KB
R2 = 32
KT2 = (I_TP + 255) // 256
KB2_LAST = (I_TP - 256 * (KT2 - 1)) // 64


def _nkb2(t2: int) -> int:
    """K-64 MMA instructions (= scale atoms) of FC2 k-tile t2."""
    return NUM_KB if t2 < KT2 - 1 else KB2_LAST


SF2_KA = I_TP // 64
SF2_RB = H // 128
N2 = max(8, (4 * M_MAX + 7) // 8 * 8)
NUM_BYTES_B2 = N2 * KT_BYTES
NB2_CAP = _cfg("nb2_cap", 2)
UNITS_ROW = TWO_I // R1
HB_REPL = _cfg("hb_repl", 1)
assert 1 <= HB_REPL <= 32, HB_REPL
HB_STRIDE = (G_CAP * M_MAX * UNITS_ROW * 4 + 255) // 256 * 256 + 32
PARTIAL_EMPTY = -1
EPI_THREADS = 128
EPI_BAR = 1
ROUTE_BAR = 2
GEMV_BAR = 3
B2_BAR = 5
TD_STRIDE = 64
TOPK_BAR = 4
B1_AFTER_TOPK = bool(_cfg("b1_after_topk", 0))
TOPK2_BAR = 7
EARLY0 = bool(_cfg("early0", 1))
EARLY0_N = _cfg("early0_n", 99)
# esr (expert split; 8 tokens): the rank belongs to one of two replica groups that split each call's distinct routed
# experts, taken in the kernel's slot order (first appearance in the (row, k) ids, identical on every rank): group 1
# owns the first ceil(D / 2), group 2 the rest. Each group plans, streams and combines only the experts it owns (its
# own G and plan entry), so the call returns the group's partial sum (+ the shared expert when built with it), and the
# two groups' partials summed by the boundary all-reduce give the MoE output: the same terms in another summation
# order. Below esr_min_d distinct experts the call is not split: both groups stream all D and only group 1 adds them.
# Group 2's slots are known only once the distinct list is built, after the early FC1 issue, so it runs early0 0.
ESR = _cfg("esr", 0)
ESR_MIN_D = _cfg("esr_min_d", 8)
assert ESR in (0, 1, 2), ESR
assert not ESR or (M_MAX == 8 and ESR_MIN_D >= 2 * TOP_K), (
    "esr: 8 tokens, halves of >= 4 experts",
    ESR_MIN_D,
)
assert not (ESR == 2 and EARLY0), "esr 2: no early FC1 issue (its slots are not row 0's)"
# e0_trim: the early FC1 issue walks each segment only over the stages it issues (none once a segment is not token 0's,
# at most min(STAGES, EARLY0_N) in all) instead of over every stage of the CTA's phase-0 range. The same copies in the
# same order: outputs unchanged.
E0_TRIM = bool(_cfg("e0_trim", 0))
RW_EXTRA = max(0, min(M_MAX - 4, THREADS // 32 - 8)) if bool(_cfg("rw_extra", 1)) else 0
NRW0 = min(4, M_MAX) if bool(_cfg("rw_trim", 1)) else 4
NRW = NRW0 + RW_EXTRA
LG_REPL = _cfg("lg_repl", 32 if M_MAX > 4 else 128)
GEMV_SMEM = bool(_cfg("gemv_smem", 1))
# gemv_pair (fused router, 8 tokens, one expert per routed CTA): the routed CTA pair (2 m, 2 m + 1) computes the logits
# of experts 2 m and 2 m + 1 for rows 0..3 (even CTA) and 4..7 (odd CTA) instead of one expert for all 8 rows, so each
# CTA reads half the x bytes after its grid wait and holds both experts' router weights (loaded before it). Every logit
# keeps its thread FMA chains, warp butterfly and in-order CTA sum: the published logits are the same bits.
GEMV_PAIR = bool(_cfg("gemv_pair", 0))
GP_ROWS = M_MAX // 2
assert not GEMV_PAIR or (
    FUSED_ROUTER and M_MAX == 8 and NROUTE == NCTA and NCTA % 2 == 0 and not XSTAGE_X
), (
    "gemv_pair: fused router, 8 tokens, one expert per routed CTA, x read from global",
    M_MAX,
    NCTA,
)
LG_STRIDE = M_MAX * E_LOCAL + 32
POLL_NS = _cfg("poll_ns", 150)
# topk_fast: each lane first sorts its four (key, expert) candidates by key, ties to the smaller expert (a 5-comparator
# network), then every top-k round reduces the lanes' heads only (the same two max reductions) and the winning lane
# pops its head, instead of re-scanning all four candidates against a taken mask. The same total order (key, then the
# smaller expert), so the same experts in the same order and the same winning key bits: the same routing weights.
TOPK_FAST = bool(_cfg("topk_fast", 0))
# lg_late (gemv_pair): the routing warps that run no router GEMV (warps 8..) start polling the logit exchange only once
# their own CTA has published its logits (named barrier LGW_BAR, arrived by the GEMV threads after the publish), so the
# exchange lines see no reads while the router GEMVs still run. The same words accepted: the same logits.
LG_LATE = bool(_cfg("lg_late", 0))
LGW_BAR = 11
assert not LG_LATE or (GEMV_PAIR and RW_EXTRA > 0), (
    "lg_late: gemv_pair with routing warps beyond the GEMV warps"
)
B2_POLL_NS = _cfg("b2_poll_ns", 200)
B2IMG = bool(_cfg("b2img", 0)) and bool(_cfg("sfa_cp", 0))
IMG_B2 = KT2 * NUM_BYTES_B2
IMG_SF = KT2 * NUM_KB * 512
IMG_BYTES = IMG_B2 + IMG_SF
CNT_PER_CALL = 4 * (TWO_I // R1)
B2IMG_NS = _cfg("b2img_ns", 16)
B2_DLY = _cfg("b2_dly", 0)
# epi_straight (8 tokens): each FC1 epilogue warp finishes its two rows (warp and warp + 4) in one straight-line block.
# The piece-uniform split / finish flags are taken once; both rows' four-partial sums, their SwiGLU + quant, byte packs
# and record stores are issued together, and a split unit's reader polls for its partner's partials only after both
# rows' sums. Each row runs the same operations in the same order as the per-row loop: outputs unchanged.
EPI_STRAIGHT = bool(_cfg("epi_straight", 0))
# last_fc1_early (wide_phase, LAG 2): a call with a third FC1 phase (G > 16) runs its last FC1 phase P right after phase
# P - 1's, ahead of the FC2 groups the pipeline otherwise places between them (see _sched), so the last groups' FC1 ->
# FC2 exchange records are published earlier and their hop overlaps more FC2 work. Every FC1 unit, FC2 block and the
# combine run the same operations in the same order, only later or earlier: outputs unchanged. The FC1-done barriers
# get one slot per group (8) so an early arrival never aliases a group the exchange warps have not consumed.
LAST_FC1_EARLY = bool(_cfg("last_fc1_early", 0))
# lag above 4 - GW (the hand-off lag, op.HANDOFF_LAG): the epilogue arrives group h at the step of its
# FC1 phase, after its FC2 drain of the groups up to that step - 1 - LAG, and the builders wait on group g before they
# build g, so a 4-barrier ring orders group g + 4's arrival after the wait on g only while LAG <= 4 - GW. Above that the
# ring has one barrier per group (8 >= NG_CAP), each completing at most once per call, as with last_fc1_early. Lags
# above 4 are refused. The phase lag changes when FC2 work runs, never what it computes.
NFD = 8 if LAST_FC1_EARLY or LAG > 4 - GW else 4
FD_SH = 3 if NFD == 8 else 2
if LAG < 0 or LAG > 4 or (LAG > NFD - GW and NG_CAP > NFD):
    raise ValueError(
        f"m3_moe: LAG {LAG} with {NG_CAP} groups is not supported (0..4; fc1_done {NFD}-barrier ring)"
    )
# vpoll (the tagged-record hand-off): the FC2 B builders poll and assemble only the records
# of the (slot, token) rows the routing uses (s_kpos >= 0; each builder warp lists the group's used rows in its s_vrow
# slice). The other B rows keep stale bytes: they only feed FC2 accumulator columns the FC2 epilogue never reads (MMA
# columns are independent). Every record is still written.
VPOLL = bool(_cfg("vpoll", 0))
assert not (VPOLL and B2IMG), "vpoll: the tagged-record hand-off only"
assert not EPI_STRAIGHT or (M_MAX == 8 and not B2IMG), "epi_straight: 8 tokens, no B2 image"
# L2 warm of the previous call's routed experts (per layer): the top L2WARM_N experts of the layer's previous routed set
# (by pick count, ties by id), recorded in the layer's `l2w` word buffer, are prefetched into L2 by the routed CTAs
# right after the grid dependency wait, while the router head computes this call's routing. A hint only: the routed
# stream reads the same bytes either way. L2W_PARTS: bit 0 FC1 weights, 1 FC1 scales, 2 FC2 weights, 3 FC2 scales.
L2WARM_N = min(_cfg("l2warm", 0), G_CAP)
L2WARM = L2WARM_N > 0
L2W_PARTS = _cfg("l2warm_parts", 15)
L2W_P = NCTA // L2WARM_N if L2WARM else 1
L2W_BYTES = (TWO_I * (H // 2), TWO_I * (H // 16), H * (I_TP // 2), H * (I_TP // 16))
assert (not L2WARM) or 1 <= L2W_PARTS <= 15, L2W_PARTS
assert all(b % (16 * 128) == 0 for b in L2W_BYTES), L2W_BYTES
W_WARP = 4
X_WARP = 5
S_WARP = 6
MMA_WARP = 7
E0_WARP = MMA_WARP
E0_BAR = 8
E1_BAR = 9
E0_OFFLOAD = EARLY0 and NRW0 <= 3 and bool(_cfg("e0_off", 1))
EVICT_FIRST = 1364590687093260288
_LOG2E = 1.4426950408889634
LD_POW2 = 1 if M_MAX == 1 else 2 if M_MAX == 2 else 4 if M_MAX <= 4 else 8
_FIXED_SMEM = (
    S1 * NUM_BYTES_B1
    + 2 * KT2 * NUM_BYTES_B2
    + 2 * KT2 * NUM_KB * 512
    + NB2_CAP * M_MAX * TOP_K * R2 * 4
    + 2 * M_MAX * C1 * R1 * 4
    + (M_MAX * (H // 16) if FUSED_ROUTER else 0)
    + 6 * 1024
)
SFA_CP = bool(_cfg("sfa_cp", 0))
assert not WIDE_PHASE or (SFA_CP and not B2IMG and M_MAX % 2 == 0), (
    "wide_phase: per-stage scale copies, no B2 image, an even token count"
)
assert not LAST_FC1_EARLY or (GW == 2 and LAG == 2 and TOP_K * M_MAX <= 4 * NFD), (
    "last_fc1_early: wide_phase, LAG 2, at most NFD groups"
)
_RAW_STAGE = 0 if SFA_CP else NUM_BYTES_SFA_RAW
_STAGE_SMEM = NUM_BYTES_A + _RAW_STAGE + NUM_BYTES_SFA
_STAGES_FIT = (227 * 1024 - _FIXED_SMEM - (128 if SHARED else 0)) // _STAGE_SMEM
ACC1_COL = 0
ACC2_COL = 2 * N1
SFB1_COL = ACC2_COL + 2 * N2
SFB2_COL = SFB1_COL + NUM_SFB1_ATOMS * 4
SFA1_COL = SFB2_COL + 2 * KT2 * NUM_KB * 4
STAGES = min(_cfg("stages", 12 if SFA_CP else 8), _STAGES_FIT, (512 - SFA1_COL) // 16)
TMEM_COLS = 512
assert 1 <= M_MAX <= 8, M_MAX
assert STAGES >= 3, (STAGES, _STAGES_FIT, SFA1_COL)
if B1WIDE:
    assert (
        XSTAGE
        and FUSED_ROUTER
        and (W_WARP == 4)
        and (NRW0 == 4)
        and (RW_EXTRA == THREADS // 32 - 8)
    ), (
        "b1wide: every warp of the CTA must be warps 0..3 or a routing warp",
        NRW0,
        RW_EXTRA,
        THREADS,
    )
    assert M_MAX * (H // 16) % THREADS == 0, (M_MAX, THREADS)
assert (not B1IMG) or B1WIDE, "b1img: the B1 image path is built for b1wide only"
assert M_MAX * H * 2 <= STAGES * (NUM_BYTES_A + _RAW_STAGE + NUM_BYTES_SFA), (
    "x staging must fit the ring"
)
_OFF_SFAR = STAGES * NUM_BYTES_A
_OFF_SFA = _OFF_SFAR + STAGES * _RAW_STAGE
_OFF_B1 = _OFF_SFA + STAGES * NUM_BYTES_SFA
_OFF_B2 = _OFF_B1 + S1 * NUM_BYTES_B1
_OFF_SFB2 = _OFF_B2 + 2 * KT2 * NUM_BYTES_B2
BIG = _OFF_SFB2 + 2 * KT2 * NUM_KB * 512
_SB_RAW = None
_SH_XCH_BYTES = (SH_SPLIT - 1) * 2 * SH_ROWS * 8 * 4
_SH_FIX = (
    SH_GT * SH_NB * 128
    + SH_DKT * 8 * 128
    + M_MAX * SH_KB
    + M_MAX * SH_DKB
    + _SH_XCH_BYTES
    + 2 * SH_ROWS * 8 * 4
    + 1024
)
SH_NST = min(8, (BIG - _SH_FIX) // (NUM_BYTES_A + 4 * 512 + 512)) if SHARED else 1
_SB_RAW = SH_NST * NUM_BYTES_A
_SB_SPL = _SB_RAW + SH_NST * 2048
_SB_BX = (_SB_SPL + SH_NST * 512 + 1023) // 1024 * 1024
_SB_BH = _SB_BX + SH_GT * SH_NB * 128
_SB_XC = _SB_BH + SH_DKT * 8 * 128
_SB_HC = _SB_XC + M_MAX * SH_KB
_SB_XCH = (_SB_HC + M_MAX * SH_DKB + 15) // 16 * 16
_SB_GU = _SB_XCH + _SH_XCH_BYTES
_SB_END = _SB_GU + 2 * SH_ROWS * 8 * 4
SH_ACC_GU = 0
SH_ACC_DN = SH_NB
SH_SFA = SH_ACC_DN + 16
SH_SFB_GU = SH_SFA + 4 * 8
SH_SFB_DN = SH_SFB_GU + 4 * SH_GT
SH_TMEM = 256
if SHARED:
    assert FUSED_ROUTER, "shared expert: fused router only"
    assert SH_STAGES - SH_NST <= 64, SH_STAGES
    assert SH_NST >= 3 and _SB_END <= BIG and (SH_SFB_DN + 24 <= SH_TMEM), (SH_NST, _SB_END, BIG)
# cluster2: the grid launches as clusters of 2 CTAs (2k, 2k + 1); no CTA's work changes.
CLUSTER2 = bool(_cfg("cluster2", 0))
# ar2_fuse (with cluster2, 8 tokens): the MoE boundary all-reduce of the engine's own push (m3_mc_allreduce_norm,
# prepushed 2: set A of the exchange, each slice polled on its call parity), the residual add, the next layer's input
# RMSNorm and its MXFP8 copy run on the first 2 M_MAX shared-expert CTAs once their shared expert is done (_ar2_role):
# cluster pair t is token row t, CTA rank k of the pair holds slices 4 k.. 4 k + 3, each slice on three warps with the
# all-reduce kernel's lanes, so the per-thread sums, the xor-shuffle tree and the per-slice warp sums are the kernel's.
# The eight slice sums go round the pair by st.async and are added in slice order, as the kernel's cluster exchange adds
# them: every output is bit-identical. Each slice's parity is read once and rotated after the whole CTA's poll (the
# ordered all-reduce's rule). A call runs it only when its descriptor asks (arp word 6 bit 0; bit 1: the MXFP8 copy
# too). ar2_gate: a thread first polls its own rank's slot alone (it fills when this rank's engine has pushed) and only
# then every rank's, so the shared CTAs' idle wait is a 1-rank poll. ar2_eps_bits: the RMSNorm epsilon as float32 bits.
AR2_FUSE = bool(_cfg("ar2_fuse", 0))
AR2_GATE = bool(_cfg("ar2_gate", 1))
# ar2_pend: each poll round loads only the ranks whose slot was still empty (the all-reduce kernel's pending mask), so
# rounds shorten as ranks arrive; 0 reloads every rank each round. ar2_gate_ns: back-off between the own-rank gate's
# empty reads (0: none).
AR2_PEND = bool(_cfg("ar2_pend", 1))
AR2_GATE_NS = _cfg("ar2_gate_ns", 0)
AR2_EPS = _f32_from_bits(_cfg("ar2_eps_bits", 0x358637BD))
AR2_WORLD = 8
AR2_EMPTY = -2147483648
CLUSTER_N = 2 if CLUSTER2 else 1
if CLUSTER2:
    assert NCTA % 2 == 0 and NSH % 2 == 0, (
        "cluster2: even routed and shared CTA counts",
        NCTA,
        NSH,
    )
if AR2_FUSE:
    assert CLUSTER2 and SHARED and M_MAX == 8 and NSH >= 2 * M_MAX, (
        "ar2_fuse: cluster2, shared, 8 tokens",
        NSH,
    )
    assert THREADS == 4 * 96 and H // 8 == 8 * 96, (
        "ar2_fuse: 4 slices of 96 threads per CTA",
        THREADS,
    )


def _asm(ret, args, ptx, cons, side=False, loc=None, ip=None):
    return _llvm.inline_asm(
        ret,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        ptx,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_volatile_s32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_b32_if(addr, value, pred, *, loc=None, ip=None):
    """st.global.b32 when pred != 0."""
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(value).ir_value(loc=loc, ip=ip),
            cutlass.Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p st.global.b32 [$0], $1;\n\t}",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bf16x2_word(lo, hi, *, loc=None, ip=None):
    """bf16(lo) | bf16(hi) << 16 (RN), with -0.0 halves turned into +0.0 (0x80000000 marks an empty exchange word)."""
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            (
                "{\n\t.reg .b32 w, l, h;\n\t.reg .pred pl, ph;\n\tcvt.rn.bf16x2.f32 w, "
                "$1, $2;\n\tand.b32 l, w, 0xFFFF;\n\tsetp.eq.u32 pl, l, 0x8000;\n\t@pl "
                "and.b32 w, w, 0xFFFF0000;\n\tshr.u32 h, w, 16;\n\tsetp.eq.u32 ph, h,"
                " 0x8000;\n\t@ph and.b32 w, w, 0x0000FFFF;\n\tmov.b32 $0, w;\n\t}"
            ),
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _ar_push(arp, v, low, t, cl):
    """Push bf16 channel pair (cl, cl + 1) of token t (v = channel cl's bf16 value on this lane, its neighbour's on
    lane ^ 8) into this rank's set-A slot of the exchange; the slot half is the all-reduce CTA (t, cl // 768)'s call
    parity. Only lanes with `low` store; every lane of the warp must call it (shuffle)."""
    hi = cute.arch.shuffle_sync_bfly(v, 8)
    pred = cutlass.select_(low, cutlass.Int32(1), cutlass.Int32(0))
    cs = cutlass.select_(low, cl, cutlass.Int32(0))
    world = arp.load(idx=4)
    parity = cutlass.Int64(
        _ld_volatile_s32(
            arp.load(idx=2)
            + cutlass.Int64(4) * cutlass.Int64(t * cutlass.Int32(8) + cs // cutlass.Int32(H // 8))
        )
        & cutlass.Int32(1)
    )
    off = (
        parity * arp.load(idx=5) * world * cutlass.Int64(H // 2)
        + (cutlass.Int64(t) * world + arp.load(idx=3)) * cutlass.Int64(H // 2)
        + cutlass.Int64(cs // cutlass.Int32(2))
    )
    _st_global_b32_if(arp.load(idx=1) + off * cutlass.Int64(4), _bf16x2_word(v, hi), pred)


def _ar_parity(arp, t, cl):
    """The call parity _ar_push reads for token t's channel cl (fixed between this kernel's grid dependency and the
    next all-reduce, which this kernel releases at teardown): loaded ahead of the finalize (AR_PRE)."""
    return _ld_volatile_s32(
        arp.load(idx=2)
        + cutlass.Int64(4) * cutlass.Int64(t * cutlass.Int32(8) + cl // cutlass.Int32(H // 8))
    )


def _ar_push_pre(ard, parity32, v, low, t, cl):
    """_ar_push with the parity (_ar_parity) and the descriptor fields ard = (mc, rank, world, maxt) preloaded."""
    hi = cute.arch.shuffle_sync_bfly(v, 8)
    pred = cutlass.select_(low, cutlass.Int32(1), cutlass.Int32(0))
    cs = cutlass.select_(low, cl, cutlass.Int32(0))
    mc, rk, world, maxt = ard
    parity = cutlass.Int64(parity32 & cutlass.Int32(1))
    off = (
        parity * maxt * world * cutlass.Int64(H // 2)
        + (cutlass.Int64(t) * world + rk) * cutlass.Int64(H // 2)
        + cutlass.Int64(cs // cutlass.Int32(2))
    )
    _st_global_b32_if(mc + off * cutlass.Int64(4), _bf16x2_word(v, hi), pred)


@dsl_user_op
def _bar_arrive(bar_id: int, threads: int, *, loc=None, ip=None):
    """bar.arrive: signal a named barrier without waiting (its memory ordering is bar.sync's)."""
    _llvm.inline_asm(
        None,
        [],
        f"bar.arrive {bar_id}, {threads};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_u32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(addr), cutlass.Int32(val)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ld_relaxed_u32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Int64(addr)],
            "ld.relaxed.gpu.global.u32 $0, [$1];",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_relaxed_u64(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(addr), cutlass.Int64(val)],
        "st.relaxed.gpu.global.u64 [$0], $1;",
        "l,l",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ld_relaxed_u64(addr, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(
            _T.i64(),
            [cutlass.Int64(addr)],
            "ld.relaxed.gpu.global.u64 $0, [$1];",
            "=l,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _nanosleep(ns: int, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [],
        f"nanosleep.u32 {ns};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gtime(*, loc=None, ip=None):
    return cutlass.Int64(
        _llvm.inline_asm(
            _T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _smid(*, loc=None, ip=None):
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [],
            "mov.u32 $0, %smid;",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _stamp(tdbg: cutlass.Array, bx, i: cutlass.Constexpr):
    if cutlass.const_expr(TIMING):
        tdbg.store(_gtime(), idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(i))


@dsl_user_op
def _rcp(a, *, loc=None, ip=None):
    """rcp.approx.ftz.f32 (the reciprocal TRT-LLM's FP4 quantization uses)."""
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", False, loc, ip)
    )


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _fma_rn(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _add_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _sub_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _mul_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _e4m3_bits(x, *, loc=None, ip=None):
    """e4m3 (round to nearest even, saturating) of x as an int 0..255."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(x)],
            "{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, $1;\ncvt.u32.u16 $0, t;\n}",
            "=r,f",
            False,
            loc,
            ip,
        )
    ) & cutlass.Int32(255)


@dsl_user_op
def _e4m3_to_f32(b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Int32(b)],
            (
                "{\n.reg .b16 t, l, u;\n.reg .b32 h;\ncvt.u16.u32 t, $1;\ncvt.rn.f16x"
                "2.e4m3x2 h, t;\nmov.b32 {l, u}, h;\ncvt.f32.f16 $0, l;\n}"
            ),
            "=f,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _e2m1x2(hi, lo, *, loc=None, ip=None):
    """One byte of two E2M1 values (lo in the low nibble), round to nearest even, saturating."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(hi), cutlass.Float32(lo)],
            "{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, $1, $2;\ncvt.u32.u8 $0, t;\n}",
            "=r,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _ex2(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(x)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", False, loc, ip)
    )


@dsl_user_op
def _bf16_round(x, *, loc=None, ip=None):
    """x rounded to bf16 (nearest even), as f32."""
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(x)],
            "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\nmov.b32 $0, {0, t};\n}",
            "=f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _redux_max_u32(v, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Int32(v)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf16_bits(x, *, loc=None, ip=None):
    """bf16 (nearest even) bits of x in the low 16 bits."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(x)],
            "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\ncvt.u32.u16 $0, t;\n}",
            "=r,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _ue8m0_rp(x, *, loc=None, ip=None):
    """UE8M0 code of x rounded toward +inf, saturating (__nv_cvt_float_to_e8m0(x, SATFINITE, RoundPosInf))."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(x)],
            "{\n.reg .b16 t;\ncvt.rp.satfinite.ue8m0x2.f32 t, $1, $1;\ncvt.u32.u16 $0, t;\n}",
            "=r,f",
            False,
            loc,
            ip,
        )
    ) & cutlass.Int32(255)


@dsl_user_op
def _e4m3x2(hi, lo, *, loc=None, ip=None):
    """Two e4m3 (nearest even, saturating) in 16 bits, lo in the low byte."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(hi), cutlass.Float32(lo)],
            "{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, $1, $2;\ncvt.u32.u16 $0, t;\n}",
            "=r,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _min_xorsign_abs(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "min.xorsign.abs.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _div_full(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "div.full.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _ex2_full(x, *, loc=None, ip=None):
    """ex2.approx.f32 (no flush to zero), Triton's tl.exp."""
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(x)], "ex2.approx.f32 $0, $1;", "=f,f", False, loc, ip)
    )


@dsl_user_op
def _l2_prefetch(addr, nbytes, *, loc=None, ip=None):
    """cp.async.bulk.prefetch.L2 of nbytes (a multiple of 16) at global address addr (16-byte aligned)."""
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _mx_osc(amax):
    """mxfp8 quantization of a block with absolute max amax: (UE8M0 code, the element multiplier)."""
    code = _ue8m0_rp(_mul_rn(amax, _rcp(cutlass.Float32(448.0))))
    cf = cutlass.Int32(
        cutlass.select_(
            code == cutlass.Int32(255),
            cutlass.Int32(2147483647),
            cutlass.select_(
                code == cutlass.Int32(0), cutlass.Int32(4194304), code << cutlass.Int32(23)
            ),
        )
    ).bitcast(cutlass.Float32)
    # A zero block, or a nonzero one whose code is 0 (its reciprocal flushes to inf), takes multiplier 0.
    live = cutlass.select_(code == cutlass.Int32(0), cutlass.Float32(0.0), amax)
    return (code, cutlass.select_(live != cutlass.Float32(0.0), _rcp(cf), cutlass.Float32(0.0)))


def _mx_words(v, osc):
    """e4m3 words of len(v) (a multiple of 4) values times osc, in element order."""
    words = []
    for t in range(len(v) // 4):
        lo = _e4m3x2(_mul_rn(v[4 * t + 1], osc), _mul_rn(v[4 * t], osc))
        hi = _e4m3x2(_mul_rn(v[4 * t + 3], osc), _mul_rn(v[4 * t + 2], osc))
        words.append(lo | hi << cutlass.Int32(16))
    return words


def _twiddle(score):
    """Float bits mapped so that unsigned order is float order (cub TwiddleIn)."""
    bits = (
        score.bitcast(cutlass.Int32)
        if hasattr(score, "bitcast")
        else cutlass.Float32(score).bitcast(cutlass.Int32)
    )
    return cutlass.select_(bits < cutlass.Int32(0), ~bits, bits | cutlass.Int32(-2147483648))


@cute.jit
def _wait(bar: cutlass.Array, parity):
    while not cute.arch.mbarrier_try_wait(bar.data_ptr(), parity):
        pass
    cute.arch.sync_warp()


def _tptr(base_row, col, dtype=cutlass.Int32):
    return cutlass.inttoptr(base_row << 16 | col, 6, dtype)


@dsl_user_op
def _match_any(value, *, loc=None, ip=None):
    """The mask of the warp's lanes holding the same 32-bit value."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Int32(value)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            False,
            loc,
            ip,
        )
    )


@cute.jit
def _waitd(bar: cutlass.Array, parity, tdbg: cutlass.Array, site: cutlass.Constexpr):
    """_wait, or (HANG_DBG) give up after ~2^22 polls and record the site in tdbg[bx, 24 + warp]."""
    if cutlass.const_expr(HANG_DBG):
        n = cutlass.Int32(0)
        while (not cute.arch.mbarrier_try_wait(bar.data_ptr(), parity)) & (
            n < cutlass.Int32(1 << 22)
        ):
            n = n + cutlass.Int32(1)
        if n >= cutlass.Int32(1 << 22):
            bx, _, _ = cute.arch.block_idx()
            w = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tdbg.store(
                cutlass.Int64(site), idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(24) + w
            )
    else:
        while not cute.arch.mbarrier_try_wait(bar.data_ptr(), parity):
            pass
    cute.arch.sync_warp()


@cute.jit
def _adv(stage, phase):
    """The next ring position's (stage, phase)."""
    stage = stage + cutlass.Int32(1)
    wrap = stage == cutlass.Int32(STAGES)
    return (
        cutlass.select_(wrap, cutlass.Int32(0), stage),
        cutlass.select_(wrap, phase ^ cutlass.Int32(1), phase),
    )


@cute.jit
def _seg(i0, i1, k):
    """Segment k of the FC1 item range [i0, i1) (items = unit-major stages): (unit, first stage, end stage). Order:
    the last unit (its head, the part a split unit's next CTA does not cover), then the first unit, then the rest."""
    uf = i0 // cutlass.Int32(S1)
    ul = (i1 - cutlass.Int32(1)) // cutlass.Int32(S1)
    unit = uf + k - cutlass.Int32(1)
    unit = cutlass.select_(k == cutlass.Int32(0), ul, unit)
    unit = cutlass.select_(ul == uf, uf, unit)
    j0 = i0 - unit * cutlass.Int32(S1)
    j0 = cutlass.select_(j0 < cutlass.Int32(0), cutlass.Int32(0), j0)
    j1 = i1 - unit * cutlass.Int32(S1)
    j1 = cutlass.select_(j1 > cutlass.Int32(S1), cutlass.Int32(S1), j1)
    return (unit, j0, j1)


@cute.jit
def _nsegs(i0, i1):
    n = (i1 - cutlass.Int32(1)) // cutlass.Int32(S1) - i0 // cutlass.Int32(S1) + cutlass.Int32(1)
    return cutlass.select_(i1 > i0, n, cutlass.Int32(0))


def _e0_end(j0, j1, n0, e0go):
    """End stage of the early FC1 issue's walk over segment stages [j0, j1) with n0 stages issued so far: j1, or
    (e0_trim) the last stage it issues + 1, j0 when it issues none. A stage it skips issues no copy and advances only
    the segment's own cursors (kx, sf_line), which die with the segment."""
    if not E0_TRIM:
        return j1
    room = cutlass.Int32(min(STAGES, EARLY0_N)) - n0
    je = cutlass.select_(j1 - j0 > room, j0 + room, j1)
    return cutlass.select_(e0go != cutlass.Int32(0), je, j0)


def _fc1_step(p, ng):
    """Whether pipeline step p runs an FC1 phase: every step, or (wide_phase) every GW-th."""
    if GW == 1:
        return p < ng
    return (p < ng) & (p % cutlass.Int32(GW) == cutlass.Int32(0))


def _fc1_entry(p):
    """The plan entry (FC1 phase) that pipeline step p runs."""
    return p if GW == 1 else p // cutlass.Int32(GW)


def _lfe_on(ng):
    """(last_fc1_early) 1 when the call has a third FC1 phase (ng >= 5 groups), else 0: the extra pipeline position."""
    if not LAST_FC1_EARLY:
        return cutlass.Int32(0)
    return cutlass.select_(ng >= cutlass.Int32(5), cutlass.Int32(1), cutlass.Int32(0))


def _sched(q, ng):
    """(FC1 step, FC2 step) that pipeline position q runs (FC1 runs iff _fc1_step(FC1 step), FC2 group FC2 step - LAG
    iff FC2 step >= LAG): (q, q), or (last_fc1_early, ng >= 5) the last FC1 phase P = (ng - 1) // 2 moved from step 2P
    to position 2P - 1, right after phase P - 1's FC1 (step 2P - 2, whose FC2 moves with it to 2P - 1); every later
    position q runs step q - 1's FC2 only. The FC1 / FC2 sequences each keep their order."""
    if not LAST_FC1_EARLY:
        return q, q
    on = ng >= cutlass.Int32(5)
    pl = (ng - cutlass.Int32(1)) >> cutlass.Int32(1) << cutlass.Int32(1)
    qa = pl - cutlass.Int32(2)
    pf = cutlass.select_(
        on & (q > qa + cutlass.Int32(1)),
        ng,
        cutlass.select_(on & (q == qa + cutlass.Int32(1)), pl, q),
    )
    pb = cutlass.select_(
        on & (q == qa), cutlass.Int32(-1), cutlass.select_(on & (q > qa), q - cutlass.Int32(1), q)
    )
    return pf, pb


def _split_word(s_plan, pe):
    """(wide_phase 1) the split stages of phase pe's units in this CTA's range (4 bits per unit), else 0."""
    return s_plan.load(idx=NG_CAP // 2 + pe) if KEEP_SPLITS else cutlass.Int32(0)


@cute.jit
def _vrec(qi, xi, s_vrow: cutlass.Array):
    """Record (within the group) that builder lane slot qi polls: qi itself, or (VPOLL) record qi % UNITS_ROW of
    the group's (qi / UNITS_ROW)-th used B row (builder warp xi's list)."""
    r = qi
    if cutlass.const_expr(VPOLL):
        vi = qi // cutlass.Int32(UNITS_ROW)
        vr = s_vrow.load(idx=xi * cutlass.Int32(32) + (vi & cutlass.Int32(31)))
        r = vr * cutlass.Int32(UNITS_ROW) + qi - vi * cutlass.Int32(UNITS_ROW)
    return r


@cute.jit
def _vseg_next(i0, i1, jsw, sk, sh):
    """(wide_phase 1) the FC1 accumulation at cursor (segment sk of [i0, i1), half sh) and the next cursor: a whole
    unit with a split stage js in jsw (4 bits per unit from i0 // S1) is two accumulations, [0, js) then [js, S1).
    Returns (unit, first stage, end stage, next sk, next sh)."""
    ug, j0, j1 = _seg(i0, i1, sk)
    js = jsw >> (ug - i0 // cutlass.Int32(S1)) * cutlass.Int32(4) & cutlass.Int32(15)
    v = (j0 == cutlass.Int32(0)) & (j1 == cutlass.Int32(S1)) & (js != cutlass.Int32(0))
    pj0 = cutlass.select_(v & (sh == cutlass.Int32(1)), js, j0)
    pj1 = cutlass.select_(v & (sh == cutlass.Int32(0)), js, j1)
    stay = v & (sh == cutlass.Int32(0))
    return (
        ug,
        pj0,
        pj1,
        cutlass.select_(stay, sk, sk + cutlass.Int32(1)),
        cutlass.select_(stay, cutlass.Int32(1), cutlass.Int32(0)),
    )


def _npieces(i0, i1, jsw):
    """FC1 accumulations of the range [i0, i1): its segments, or (wide_phase 1) the count the plan stores in the split
    word's top byte (split whole units counted twice)."""
    if not KEEP_SPLITS:
        return _nsegs(i0, i1)
    return jsw >> cutlass.Int32(24) & cutlass.Int32(255)


def _piece(i0, i1, jsw, k, sk, sh):
    """(unit, first stage, end stage) of FC1 accumulation k of the range [i0, i1), and the wide_phase 1 cursor."""
    if not KEEP_SPLITS:
        return (*_seg(i0, i1, k), sk, sh)
    return _vseg_next(i0, i1, jsw, sk, sh)


@cute.jit
def _sfb1_to_tmem(warp, lane, base_row, base_col, src: cutlass.Array, b1_ready: cutlass.Array):
    """B1 scales to TMEM: instruction (j, kb)'s column holds, at lane n = QS q + t, token t's 4 scales of k-tile
    4 j + q, K 64 kb .. (src: int32 words [M, 96] of the token scales); each warp writes its sub-partition."""
    q = lane // cutlass.Int32(QS)
    tl = lane - q * cutlass.Int32(QS)
    sf_ok = (lane < cutlass.Int32(N1)) & (tl < cutlass.Int32(M_MAX))
    sfv = []
    for a in cutlass.range_constexpr(NUM_SFB1_ATOMS):
        j = a // NUM_KB
        kb = a % NUM_KB
        wsf = src.load(
            idx=cutlass.select_(
                sf_ok,
                tl * cutlass.Int32(H // 64)
                + (cutlass.Int32(4 * j) + q) * cutlass.Int32(4)
                + cutlass.Int32(kb),
                cutlass.Int32(0),
            )
        )
        sfv.append(cutlass.select_(sf_ok, cutlass.Int32(wsf), cutlass.Int32(0)))
    for a in cutlass.range_constexpr(NUM_SFB1_ATOMS):
        prims.tcgen05_st(
            "32x32b",
            _tptr(base_row + warp * cutlass.Int32(32), base_col + SFB1_COL + a * 4),
            sfv[a],
        )
    prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
    prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    prims.mbarrier_arrive(b1_ready)


@cute.jit
def _b1_addr(t, kb16):
    """Word index in the resident B tiles of the 8 FP4 bytes of token t's 16-value block kb16."""
    kt = kb16 >> cutlass.Int32(4)
    j = kt >> cutlass.Int32(2)
    n = (kt & cutlass.Int32(3)) * cutlass.Int32(QS) + t
    cc = kb16 >> cutlass.Int32(1) & cutlass.Int32(7)
    return (
        j * cutlass.Int32(NUM_BYTES_B1)
        + n * cutlass.Int32(KT_BYTES)
        + (cc ^ n & cutlass.Int32(7)) * cutlass.Int32(16)
        + (kb16 & cutlass.Int32(1)) * cutlass.Int32(8)
    ) // cutlass.Int32(4)


@cute.jit
def _build_b1(
    tidx,
    warp,
    lane,
    base_row,
    base_col,
    x32: cutlass.Array,
    xsf32: cutlass.Array,
    sB1: cutlass.Array,
    b1_ready: cutlass.Array,
):
    """B (the M tokens' whole K) into the resident tiles from the NVFP4 activation, its scales to TMEM."""
    sB1_32 = cutlass.Array(
        sB1.data_ptr(0), shape=(S1 * NUM_BYTES_B1 // 4,), dtype=cutlass.Int32, alignment=16
    )
    for r in cutlass.range_constexpr((M_MAX * (H // 16) + EPI_THREADS - 1) // EPI_THREADS):
        b = tidx + cutlass.Int32(r * EPI_THREADS)
        if b < cutlass.Int32(M_MAX * (H // 16)):
            t = b // cutlass.Int32(H // 16)
            kb = b - t * cutlass.Int32(H // 16)
            v2 = x32.load(idx=b * cutlass.Int32(2), vector_size=2, alignment=8)
            sB1_32.store(
                (cutlass.Int32(v2[0]), cutlass.Int32(v2[1])), idx=_b1_addr(t, kb), alignment=8
            )
    _sfb1_to_tmem(warp, lane, base_row, base_col, xsf32, b1_ready)


@cute.jit
def _b1_quant(
    qtid,
    NTHR: int,
    xb32: cutlass.Array,
    sfsc: cutlass.Array,
    sB1: cutlass.Array,
    s_xsf: cutlass.Array,
):
    """(B1WIDE) the quantize loop of _build_b1_fused over NTHR threads (thread qtid): blocks qtid, qtid + NTHR, .."""
    sB1_32 = cutlass.Array(
        sB1.data_ptr(0), shape=(S1 * NUM_BYTES_B1 // 4,), dtype=cutlass.Int32, alignment=16
    )
    s_xsf8 = cutlass.Array(
        s_xsf.data_ptr(0), shape=(M_MAX * (H // 16),), dtype=cutlass.Int8, alignment=16
    )
    sc = cutlass.Float32(sfsc.load(idx=0))
    rsc = _rcp(sc)
    rsix = _rcp(cutlass.Float32(6.0))
    NBLK = M_MAX * (H // 16) // NTHR
    QB = 3 if NBLK % 3 == 0 else 2 if NBLK % 2 == 0 else 1
    for rg in cutlass.range(NBLK // QB, unroll=1):
        wall = []
        for rr in cutlass.range_constexpr(QB):
            bq = qtid + (rg * cutlass.Int32(QB) + cutlass.Int32(rr)) * cutlass.Int32(NTHR)
            for h in cutlass.range_constexpr(2):
                wall.append(
                    xb32.load(
                        idx=bq * cutlass.Int32(8) + cutlass.Int32(4 * h),
                        vector_size=4,
                        alignment=16,
                    )
                )
        for rr in cutlass.range_constexpr(QB):
            b = qtid + (rg * cutlass.Int32(QB) + cutlass.Int32(rr)) * cutlass.Int32(NTHR)
            t = b // cutlass.Int32(H // 16)
            kb = b - t * cutlass.Int32(H // 16)
            w = []
            for h in cutlass.range_constexpr(2):
                v4 = wall[rr * 2 + h]
                for z in cutlass.range_constexpr(4):
                    w.append(cutlass.Int32(v4[z]))
            xs = []
            for z in cutlass.range_constexpr(8):
                xs.append((w[z] << cutlass.Int32(16)).bitcast(cutlass.Float32))
                xs.append((w[z] & cutlass.Int32(-65536)).bitcast(cutlass.Float32))
            vmax = cute.math.abs(xs[0])
            for z in cutlass.range_constexpr(1, 16):
                vmax = cute.arch.fmax(vmax, cute.math.abs(xs[z]))
            sfb = _e4m3_bits(_mul_rn(sc, _mul_rn(vmax, rsix)))
            osc = cutlass.select_(
                vmax != cutlass.Float32(0.0),
                _rcp(_mul_rn(_e4m3_to_f32(sfb), rsc)),
                cutlass.Float32(0.0),
            )
            by = [
                _e2m1x2(_mul_rn(xs[2 * z + 1], osc), _mul_rn(xs[2 * z], osc)) & cutlass.Int32(255)
                for z in range(8)
            ]
            lo = (
                by[0]
                | by[1] << cutlass.Int32(8)
                | by[2] << cutlass.Int32(16)
                | by[3] << cutlass.Int32(24)
            )
            hi = (
                by[4]
                | by[5] << cutlass.Int32(8)
                | by[6] << cutlass.Int32(16)
                | by[7] << cutlass.Int32(24)
            )
            sB1_32.store((lo, hi), idx=_b1_addr(t, kb), alignment=8)
            s_xsf8.store(cutlass.Int8(sfb), idx=b)


@cute.jit
def _b1_take(qtid, NTHR: int, xb32, sfsc, sB1, s_xsf, img):
    """(B1WIDE) B1 and its scales: copied from `img` (B1IMG: the image the attention boundary all-reduce wrote, int32
    words of the resident B tiles, then of s_xsf), else quantized from the bf16 rows (_b1_quant)."""
    if cutlass.const_expr(B1IMG):
        sB1_32 = cutlass.Array(
            sB1.data_ptr(0), shape=(S1 * NUM_BYTES_B1 // 4,), dtype=cutlass.Int32, alignment=16
        )
        NBV = S1 * NUM_BYTES_B1 // 16
        NXV = M_MAX * (H // 64) // 4
        NR = (NBV + NXV + NTHR - 1) // NTHR
        vals = []
        for r in cutlass.range_constexpr(NR):
            v = qtid + cutlass.Int32(r * NTHR)
            vc = cutlass.select_(v < cutlass.Int32(NBV + NXV), v, cutlass.Int32(0))
            vals.append(img.load(idx=vc * cutlass.Int32(4), vector_size=4, alignment=16))
        for r in cutlass.range_constexpr(NR):
            v = qtid + cutlass.Int32(r * NTHR)
            w4 = vals[r]
            wt = (
                cutlass.Int32(w4[0]),
                cutlass.Int32(w4[1]),
                cutlass.Int32(w4[2]),
                cutlass.Int32(w4[3]),
            )
            if v < cutlass.Int32(NBV):
                sB1_32.store(wt, idx=v * cutlass.Int32(4), alignment=16)
            if (v >= cutlass.Int32(NBV)) & (v < cutlass.Int32(NBV + NXV)):
                s_xsf.store(wt, idx=(v - cutlass.Int32(NBV)) * cutlass.Int32(4), alignment=16)
    else:
        _b1_quant(qtid, NTHR, xb32, sfsc, sB1, s_xsf)


def _build_b1_fused(
    tidx,
    warp,
    lane,
    base_row,
    base_col,
    xb32: cutlass.Array,
    sfsc: cutlass.Array,
    sB1: cutlass.Array,
    s_xsf: cutlass.Array,
    b1_ready: cutlass.Array,
):
    """_build_b1 from the bf16 hidden states, quantized exactly as fp4_quantize(x, sf_scale, 16)."""
    _b1_quant(tidx, EPI_THREADS, xb32, sfsc, sB1, s_xsf)
    cute.arch.sync_warp()
    cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
    _sfb1_to_tmem(warp, lane, base_row, base_col, s_xsf, b1_ready)


@cute.jit
def _swiglu_quant(xv, gate_raw, is_up, a, c, alpha, beta, lim):
    """TRTLLM-Gen's FC1 epilogue (the swiGlu Bmm E2m1 output), operation for operation: lane value xv is the up row,
    gate_raw its gate row (fp32 sums). Returns (q, the scale's e4m3 bits) of the 16-row NVFP4 block (lanes r, r ^ 16
    and r ^ 8 cover it; amax over the warp's up lanes of a half). a = fc31_alpha, c = fc31_scale_c."""
    neg_max = cutlass.Float32(-3.4028234663852886e38)
    gc = cutlass.select_(gate_raw > lim, lim, gate_raw)
    gc = cutlass.select_(gate_raw < neg_max, neg_max, gc)
    uc = cutlass.select_(xv > lim, lim, xv)
    uc = cutlass.select_(xv < -lim, -lim, uc)
    c1 = _mul_rn(a, _mul_rn(alpha, cutlass.Float32(1.4426950216293335)))
    sgm = _rcp(_add_rn(_ex2(-_mul_rn(gc, c1)), cutlass.Float32(1.0)))
    gs = _mul_rn(gc, sgm)
    h = _mul_rn(_fma_rn(uc, a, _mul_rn(a, beta)), gs)
    h = cutlass.select_(is_up, h, cutlass.Float32(0.0))
    amax = cute.arch.fmax(_mul_rn(cute.math.abs(h), c), cutlass.Float32(0.0))
    for off in (16, 8, 4, 2, 1):
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, off))
    sfb = _e4m3_bits(_mul_rn(amax, cutlass.Float32(0.1666666716337204)))
    sff = _e4m3_to_f32(sfb)
    osc = cutlass.select_(sff != cutlass.Float32(0.0), _rcp(sff), cutlass.Float32(0.0))
    return (_mul_rn(_mul_rn(h, osc), c), sfb)


@cute.jit
def _plan_range(s_plan: cutlass.Array, p):
    w = s_plan.load(idx=p)
    return (w & cutlass.Int32(65535), w >> cutlass.Int32(16))


@cute.jit
def _sh_issue(
    lane,
    sid,
    g,
    s_big: cutlass.Array,
    sh_full: cutlass.Array,
    tma_gu,
    tma_dn,
    gusf: cutlass.Array,
    dnsf: cutlass.Array,
):
    """Stage g of the shared CTA's stream into ring slot g % SH_NST (warp 0). g < SH_GT: gate_up k-tile g of both
    slices: quadrant Q = 2 q + u (q slice, u 0 gate / 1 up) = rows 32 sid .. (+ 768 for up) at k-tile SH_GT q + g, its
    raw scale atom at raw slot Q. Else down tile j = (g - SH_GT) / 6 (rows 256 sid + 128 j ..), k-tile
    (g - SH_GT) % 6."""
    st = g % cutlass.Int32(SH_NST)
    bar = sh_full.subview(st)
    if cutlass.const_expr(SH_PRETILE):
        if lane == 0:
            src = (sid * cutlass.Int32(SH_STAGES) + g) * cutlass.Int32(SH_STAGE_BYTES)
            prims.mbarrier_arrive_expect_tx(bar, SH_STAGE_BYTES)
            prims.cp_async_bulk_shared_cluster_global(
                s_big.subview(st * cutlass.Int32(NUM_BYTES_A)), gusf.subview(src), bar, 16384
            )
            prims.cp_async_bulk_shared_cluster_global(
                s_big.subview(cutlass.Int32(_SB_SPL) + st * cutlass.Int32(512)),
                gusf.subview(src + cutlass.Int32(16384)),
                bar,
                512,
            )
        cute.arch.sync_warp()
    elif g < cutlass.Int32(SH_GT):
        if lane == 0:
            prims.mbarrier_arrive_expect_tx(bar, NUM_BYTES_A + 4 * 512)
        cute.arch.sync_warp()
        if lane < 4:
            q = lane >> cutlass.Int32(1)
            u = lane & cutlass.Int32(1)
            row0 = sid * cutlass.Int32(32) + u * cutlass.Int32(SH_I)
            kt = q * cutlass.Int32(SH_GT) + g
            prims.cp_async_bulk_tensor_shared_cta_global(
                s_big.subview(st * cutlass.Int32(NUM_BYTES_A) + lane * cutlass.Int32(4096)),
                tma_gu,
                (kt * cutlass.Int32(128), row0),
                bar,
                l2_cache_hint=EVICT_FIRST,
            )
            prims.cp_async_bulk_shared_cluster_global(
                s_big.subview(
                    cutlass.Int32(_SB_RAW) + st * cutlass.Int32(2048) + lane * cutlass.Int32(512)
                ),
                gusf.subview(
                    ((row0 >> cutlass.Int32(7)) * cutlass.Int32(SH_KB // 4) + kt)
                    * cutlass.Int32(512)
                ),
                bar,
                512,
            )
    else:
        gd = g - cutlass.Int32(SH_GT)
        jt = gd // cutlass.Int32(SH_DKT)
        kt = gd - jt * cutlass.Int32(SH_DKT)
        row0 = sid * cutlass.Int32(256) + jt * cutlass.Int32(128)
        if lane == 0:
            prims.mbarrier_arrive_expect_tx(bar, NUM_BYTES_A + 512)
            prims.cp_async_bulk_tensor_shared_cta_global(
                s_big.subview(st * cutlass.Int32(NUM_BYTES_A)),
                tma_dn,
                (kt * cutlass.Int32(128), row0),
                bar,
                l2_cache_hint=EVICT_FIRST,
            )
            prims.cp_async_bulk_shared_cluster_global(
                s_big.subview(cutlass.Int32(_SB_RAW) + st * cutlass.Int32(2048)),
                dnsf.subview(
                    ((row0 >> cutlass.Int32(7)) * cutlass.Int32(SH_DKB // 4) + kt)
                    * cutlass.Int32(512)
                ),
                bar,
                512,
            )
        cute.arch.sync_warp()


@dsl_user_op
def _red_release_add(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(addr), cutlass.Int32(val)],
        "red.release.gpu.global.add.u32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ld_acquire_u32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Int64(addr)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.global;", "", True, loc, ip)


@cute.jit
def _sfa_to_tmem(sSFA: cutlass.Array, stage, base_row, base_col):
    """(SFA_CP, elected MMA thread) the stage's 4 scale atoms smem -> TMEM (what the splicer warp does otherwise)."""
    s2t_shape, s2t_mc = prims.S2TCopyMode.S2T_32x128b_WARPX4
    sd0 = prims.Tcgen05SmemDesc.build(
        sSFA.subview(stage * cutlass.Int32(NUM_WORDS_SFA)),
        leading_byte_offset=16,
        stride_byte_offset=128,
        base_offset=0,
        layout=0,
    )
    for kb in cutlass.range_constexpr(NUM_KB):
        prims.tcgen05_cp(
            s2t_shape,
            _tptr(base_row, base_col + SFA1_COL + stage * cutlass.Int32(16) + kb * 4),
            sd0 + (kb * 512 >> 4),
            multicast=s2t_mc,
        )


@cute.jit
def _sf1_cp(
    lane, stage, sf_line, c, sSFA: cutlass.Array, s1w: cutlass.Array, ab_full: cutlass.Array
):
    """(SFA_CP) FC1 stage scale atoms: word [r][q] of atom kb <- raw atom 4 q + kb (raw line sf_line = 4 x atom)
    word [r][c % 4] (what the splicer copies out of the raw box), 4-byte cp.async by the warp's 32 lanes; their
    arrivals (noinc) complete the stage's full barrier together with the A boxes' bytes."""
    src0 = (
        (sf_line >> cutlass.Int32(2)) * cutlass.Int32(128)
        + lane * cutlass.Int32(4)
        + (c & cutlass.Int32(3))
    )
    dst0 = stage * cutlass.Int32(NUM_WORDS_SFA) + lane * cutlass.Int32(4)
    for q in cutlass.range_constexpr(C1):
        for kb in cutlass.range_constexpr(NUM_KB):
            prims.cp_async_shared_global(
                sSFA.subview(dst0 + cutlass.Int32(kb * 128 + q)),
                s1w.subview(src0 + cutlass.Int32((4 * q + kb) * 128)),
                4,
                "ca",
            )
    prims.cp_async_mbarrier_arrive(ab_full.subview(stage), noinc=True)
    cute.arch.sync_warp()


@cute.jit
def _sf2_cp(
    lane,
    stage,
    g,
    blk,
    t2: cutlass.Constexpr,
    n_here,
    s_el: cutlass.Array,
    sSFA: cutlass.Array,
    s2w: cutlass.Array,
    ab_full: cutlass.Array,
):
    """(SFA_CP) FC2 k-tile t2 scale atoms: word [r][jj] of atom kb <- raw atom (rows / 128, K block 4 t2 + kb) of slot
    jj's expert, word [r][blk % 4]."""
    dst0 = stage * cutlass.Int32(NUM_WORDS_SFA) + lane * cutlass.Int32(4)
    for jj in cutlass.range_constexpr(4):
        if cutlass.Int32(jj) < n_here:
            e = s_el.load(idx=g * cutlass.Int32(4) + cutlass.Int32(jj))
            src0 = (
                (
                    (e * cutlass.Int32(SF2_RB) + (blk >> cutlass.Int32(2))) * cutlass.Int32(SF2_KA)
                    + cutlass.Int32(4 * t2)
                )
                * cutlass.Int32(128)
                + lane * cutlass.Int32(4)
                + (blk & cutlass.Int32(3))
            )
            for kb in cutlass.range_constexpr(_nkb2(t2)):
                prims.cp_async_shared_global(
                    sSFA.subview(dst0 + cutlass.Int32(kb * 128 + jj)),
                    s2w.subview(src0 + cutlass.Int32(kb * 128)),
                    4,
                    "ca",
                )
    prims.cp_async_mbarrier_arrive(ab_full.subview(stage), noinc=True)
    cute.arch.sync_warp()


@cute.jit
def _shared_cta(
    tidx,
    warp,
    lane,
    sid,
    s_big: cutlass.Array,
    sh_bar: cutlass.Array,
    epochs: cutlass.Array,
    tdbg: cutlass.Array,
    bx,
    xb32: cutlass.Array,
    tma_gu,
    tma_dn,
    gusf: cutlass.Array,
    dnsf: cutlass.Array,
    hx: cutlass.Array,
    dnx: cutlass.Array,
    arp: cutlass.Array,
    tmem_ptr_i32: cutlass.Array,
    gu8: cutlass.Array,
    dn8: cutlass.Array,
):
    """Shared CTA sid (see SHARED): tcgen05 MXF8 (E4M3 x E4M3, UE8M0 per 32 K), m3_mx_gemv's tile order. gate_up: one
    128-row MMA tile = 2 K slices x (32 gate + 32 up rows), B rows 8 q + t = token t's slice-q k-tile; down: 2 tiles
    of 128 rows, full K. Warps: 0 weights (TMA), 1 TMEM + scale splice + MMA, 4-7 epilogue; 2.. activation quant."""
    big32 = cutlass.Array(s_big.data_ptr(0), shape=(BIG // 4,), dtype=cutlass.Int32, alignment=16)
    bigf = cutlass.Array(s_big.data_ptr(0), shape=(BIG // 4,), dtype=cutlass.Float32, alignment=16)
    big8 = cutlass.Array(s_big.data_ptr(0), shape=(BIG,), dtype=cutlass.Int8, alignment=16)
    sh_full = sh_bar
    sh_empty = cutlass.Array(sh_bar.data_ptr(8), shape=(8,), dtype=cutlass.Int64, alignment=8)
    b_gu_rdy = sh_bar.subview(16)
    b_dn_rdy = sh_bar.subview(17)
    acc_gu = sh_bar.subview(18)
    acc_dn = sh_bar.subview(19)
    if warp == 0:
        prims.prefetch_tensormap(tma_gu)
        prims.prefetch_tensormap(tma_dn)
        if lane < SH_NST:
            prims.mbarrier_init(sh_full.subview(lane), 1)
            prims.mbarrier_init(sh_empty.subview(lane), 33)
        if lane == 0:
            prims.mbarrier_init(b_gu_rdy, 1)
            prims.mbarrier_init(b_dn_rdy, 1)
            prims.mbarrier_init(acc_gu, 1)
            prims.mbarrier_init(acc_dn, 1)
    if warp == 1:
        prims.tcgen05_alloc(tmem_ptr_i32, SH_TMEM)
        prims.tcgen05_relinquish_alloc_permit()
    prims.fence_mbarrier_init()
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    cute.arch.sync_warp()
    prims.barrier_cta_sync(0)
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
    tmem_raw = tmem_ptr_i32.load()
    base_col = tmem_raw & 65535
    base_row = tmem_raw >> 16
    if warp == 0:
        for g in cutlass.range_constexpr(SH_NST):
            _sh_issue(lane, sid, cutlass.Int32(g), s_big, sh_full, tma_gu, tma_dn, gusf, dnsf)
        if cutlass.const_expr(SH_PRETILE):
            for r in cutlass.range_constexpr(2):
                pg = cutlass.Int32(SH_NST) + lane * cutlass.Int32(2) + cutlass.Int32(r)
                if pg < cutlass.Int32(SH_STAGES):
                    _l2_prefetch(
                        gusf.subview(
                            (sid * cutlass.Int32(SH_STAGES) + pg) * cutlass.Int32(SH_STAGE_BYTES)
                        )
                        .data_ptr()
                        .toint(),
                        SH_STAGE_BYTES,
                    )
        else:
            for r in cutlass.range_constexpr(2):
                prw = sid * cutlass.Int32(32) + cutlass.Int32(r * SH_I) + lane
                _l2_prefetch(gu8.subview(prw * cutlass.Int32(H)).data_ptr().toint(), H)
            if lane == 0:
                _l2_prefetch(
                    dn8.subview(sid * cutlass.Int32(256 * SH_I)).data_ptr().toint(), 256 * SH_I
                )
    cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(not LATE_TRIGGER):
        if arp.load(idx=0) == cutlass.Int64(0):
            cute.arch.griddepcontrol_launch_dependents()
    if tidx == 0:
        _stamp(tdbg, bx, 1)
    ep = epochs.load(idx=bx)
    if cutlass.const_expr(EARLY_EPOCH):
        prims.barrier_cta_sync(0)
        if tidx == 0:
            epochs.store(ep + cutlass.Int32(1), idx=bx)
    tag16 = ep & cutlass.Int32(32767) | cutlass.Int32(32768)
    NQ = THREADS - 64
    if warp == 0:
        for g in cutlass.range(SH_NST, SH_STAGES, unroll=1):
            _wait(
                sh_empty.subview(g % cutlass.Int32(SH_NST)),
                g // cutlass.Int32(SH_NST) - cutlass.Int32(1) & cutlass.Int32(1),
            )
            _sh_issue(lane, sid, g, s_big, sh_full, tma_gu, tma_dn, gusf, dnsf)
    elif warp == 1:
        idesc_gu = prims.Tcgen05MxInstrDesc.build(
            a_dtype=cutlass.Float8E4M3FN,
            b_dtype=cutlass.Float8E4M3FN,
            scale_format=1,
            n_dim=SH_NB,
            m_dim=128,
        )
        idesc_dn = prims.Tcgen05MxInstrDesc.build(
            a_dtype=cutlass.Float8E4M3FN,
            b_dtype=cutlass.Float8E4M3FN,
            scale_format=1,
            n_dim=8,
            m_dim=128,
        )
        s2t_shape, s2t_mc = prims.S2TCopyMode.S2T_32x128b_WARPX4
        desc_a0 = prims.Tcgen05SmemDesc.build(
            s_big.subview(0),
            leading_byte_offset=16,
            stride_byte_offset=1024,
            base_offset=0,
            layout=2,
        )
        desc_bx = prims.Tcgen05SmemDesc.build(
            s_big.subview(_SB_BX),
            leading_byte_offset=16,
            stride_byte_offset=1024,
            base_offset=0,
            layout=2,
        )
        desc_bh = prims.Tcgen05SmemDesc.build(
            s_big.subview(_SB_BH),
            leading_byte_offset=16,
            stride_byte_offset=1024,
            base_offset=0,
            layout=2,
        )
        tcol = base_row << 16 | base_col
        sq = sid & cutlass.Int32(3)
        _wait(b_gu_rdy, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        for g in cutlass.range(SH_STAGES, unroll=1):
            st = g % cutlass.Int32(SH_NST)
            if g == cutlass.Int32(SH_GT):
                _wait(b_dn_rdy, 0)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            _wait(sh_full.subview(st), g // cutlass.Int32(SH_NST) & cutlass.Int32(1))
            raw = cutlass.Int32(_SB_RAW // 4) + st * cutlass.Int32(512)
            if (g < cutlass.Int32(SH_GT)) & cutlass.Boolean(not SH_PRETILE):
                w4 = [
                    big32.load(idx=raw + cutlass.Int32(128 * qq) + lane * cutlass.Int32(4) + sq)
                    for qq in range(4)
                ]
                big32.store(
                    (
                        cutlass.Int32(w4[0]),
                        cutlass.Int32(w4[1]),
                        cutlass.Int32(w4[2]),
                        cutlass.Int32(w4[3]),
                    ),
                    idx=cutlass.Int32(_SB_SPL // 4)
                    + st * cutlass.Int32(128)
                    + lane * cutlass.Int32(4),
                    alignment=16,
                )
                prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
            cute.arch.sync_warp()
            prims.mbarrier_arrive(sh_empty.subview(st))
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            if prims.elect_sync():
                if g < cutlass.Int32(SH_GT):
                    dsf = prims.Tcgen05SmemDesc.build(
                        s_big.subview(cutlass.Int32(_SB_SPL) + st * cutlass.Int32(512)),
                        leading_byte_offset=16,
                        stride_byte_offset=128,
                        base_offset=0,
                        layout=0,
                    )
                    prims.tcgen05_cp(
                        s2t_shape,
                        _tptr(base_row, base_col + SH_SFA + st * cutlass.Int32(4)),
                        dsf,
                        multicast=s2t_mc,
                    )
                    da = desc_a0 + cutlass.Int64(st * cutlass.Int32(NUM_BYTES_A >> 4))
                    db = desc_bx + cutlass.Int64(g * cutlass.Int32(SH_NB * 128 >> 4))
                    for kb in cutlass.range_constexpr(4):
                        prims.tcgen05_mma_block_scale(
                            prims.MMABlockScaleKind.MXF8F6F4,
                            prims.CTAGroup.CTA_1,
                            cutlass.inttoptr(tcol + SH_ACC_GU, 6, cutlass.Float32),
                            da + 2 * kb,
                            db + 2 * kb,
                            idesc_gu.set_sf_ids(a_sf_id=kb, b_sf_id=kb),
                            (g > cutlass.Int32(0)) | cutlass.Boolean(kb > 0),
                            cutlass.inttoptr(
                                tcol + SH_SFA + st * cutlass.Int32(4), 6, cutlass.Int32
                            ),
                            cutlass.inttoptr(
                                tcol + SH_SFB_GU + g * cutlass.Int32(4), 6, cutlass.Int32
                            ),
                        )
                    prims.tcgen05_commit(sh_empty.subview(st))
                    if g == cutlass.Int32(SH_GT - 1):
                        prims.tcgen05_commit(acc_gu)
                else:
                    gd = g - cutlass.Int32(SH_GT)
                    jt = gd // cutlass.Int32(SH_DKT)
                    kt = gd - jt * cutlass.Int32(SH_DKT)
                    dsf = prims.Tcgen05SmemDesc.build(
                        s_big.subview(
                            cutlass.Int32(_SB_SPL if SH_PRETILE else _SB_RAW)
                            + st * cutlass.Int32(512 if SH_PRETILE else 2048)
                        ),
                        leading_byte_offset=16,
                        stride_byte_offset=128,
                        base_offset=0,
                        layout=0,
                    )
                    prims.tcgen05_cp(
                        s2t_shape,
                        _tptr(base_row, base_col + SH_SFA + st * cutlass.Int32(4)),
                        dsf,
                        multicast=s2t_mc,
                    )
                    da = desc_a0 + cutlass.Int64(st * cutlass.Int32(NUM_BYTES_A >> 4))
                    db = desc_bh + cutlass.Int64(kt * cutlass.Int32(1024 >> 4))
                    for kb in cutlass.range_constexpr(4):
                        prims.tcgen05_mma_block_scale(
                            prims.MMABlockScaleKind.MXF8F6F4,
                            prims.CTAGroup.CTA_1,
                            cutlass.inttoptr(
                                tcol + SH_ACC_DN + jt * cutlass.Int32(8), 6, cutlass.Float32
                            ),
                            da + 2 * kb,
                            db + 2 * kb,
                            idesc_dn.set_sf_ids(a_sf_id=kb, b_sf_id=kb),
                            (kt > cutlass.Int32(0)) | cutlass.Boolean(kb > 0),
                            cutlass.inttoptr(
                                tcol + SH_SFA + st * cutlass.Int32(4), 6, cutlass.Int32
                            ),
                            cutlass.inttoptr(
                                tcol + SH_SFB_DN + kt * cutlass.Int32(4), 6, cutlass.Int32
                            ),
                        )
                    prims.tcgen05_commit(sh_empty.subview(st))
                    if g == cutlass.Int32(SH_STAGES - 1):
                        prims.tcgen05_commit(acc_dn)
            cute.arch.sync_warp()
    if warp >= 2:
        qt = tidx - cutlass.Int32(64)
        for r in cutlass.range_constexpr((M_MAX * SH_KB + NQ - 1) // NQ):
            q_ = qt + cutlass.Int32(r * NQ)
            if q_ < cutlass.Int32(M_MAX * SH_KB):
                t = q_ // cutlass.Int32(SH_KB)
                b = q_ - t * cutlass.Int32(SH_KB)
                wv = [
                    xb32.load(
                        idx=t * cutlass.Int32(H // 2)
                        + b * cutlass.Int32(16)
                        + cutlass.Int32(4 * z),
                        vector_size=4,
                        alignment=16,
                    )
                    for z in range(4)
                ]
                v = []
                for z in cutlass.range_constexpr(4):
                    for zz in cutlass.range_constexpr(4):
                        w = cutlass.Int32(wv[z][zz])
                        v.append((w << cutlass.Int32(16)).bitcast(cutlass.Float32))
                        v.append((w & cutlass.Int32(-65536)).bitcast(cutlass.Float32))
                amax = cutlass.Float32(0.0)
                for z in cutlass.range_constexpr(32):
                    amax = cute.arch.fmax(amax, cute.math.abs(v[z]))
                code, osc = _mx_osc(amax)
                words = _mx_words(v, osc)
                kt = b >> cutlass.Int32(2)
                sl = kt // cutlass.Int32(SH_GT)
                it = kt - sl * cutlass.Int32(SH_GT)
                n = sl * cutlass.Int32(8) + t
                c0 = (b & cutlass.Int32(3)) * cutlass.Int32(2)
                rw = cutlass.Int32(_SB_BX) + it * cutlass.Int32(SH_NB * 128) + n * cutlass.Int32(
                    128
                ) >> cutlass.Int32(2)
                big32.store(
                    (words[0], words[1], words[2], words[3]),
                    idx=rw + ((c0 ^ n & cutlass.Int32(7)) << cutlass.Int32(2)),
                    alignment=16,
                )
                big32.store(
                    (words[4], words[5], words[6], words[7]),
                    idx=rw + ((c0 + cutlass.Int32(1) ^ n & cutlass.Int32(7)) << cutlass.Int32(2)),
                    alignment=16,
                )
                big8.store(cutlass.Int8(code), idx=cutlass.Int32(_SB_XC) + q_)
        prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
        cute.arch.sync_warp()
        cute.arch.barrier(barrier_id=SHX_BAR, number_of_threads=NQ)
    if warp >= 4:
        if warp < 8:
            qd = warp - cutlass.Int32(4)
            n = lane
            t = n & cutlass.Int32(7)
            ok = (n < cutlass.Int32(SH_NB)) & (t < cutlass.Int32(M_MAX))
            for i in cutlass.range_constexpr(SH_GT):
                kt = (n >> cutlass.Int32(3)) * cutlass.Int32(SH_GT) + cutlass.Int32(i)
                wsf = big32.load(
                    idx=cutlass.Int32(_SB_XC)
                    + cutlass.select_(ok, t, cutlass.Int32(0)) * cutlass.Int32(SH_KB)
                    + kt * cutlass.Int32(4)
                    >> cutlass.Int32(2)
                )
                prims.tcgen05_st(
                    "32x32b",
                    _tptr(base_row + qd * cutlass.Int32(32), base_col + SH_SFB_GU + i * 4),
                    cutlass.select_(ok, cutlass.Int32(wsf), cutlass.Int32(0)),
                )
            prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
            et = tidx - cutlass.Int32(128)
            if et == 0:
                prims.mbarrier_arrive(b_gu_rdy)
                _stamp(tdbg, bx, 54)
            _wait(acc_gu, 0)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            if cutlass.const_expr(SH_SPLIT == 2):
                av = prims.tcgen05_ld(
                    "32x32b",
                    _tptr(base_row + qd * cutlass.Int32(32), base_col + SH_ACC_GU, cutlass.Float32),
                    num=16,
                )
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                if qd >= cutlass.Int32(2):
                    for tt in cutlass.range_constexpr(8):
                        bigf.store(
                            cutlass.Float32(av[8 + tt]),
                            idx=cutlass.Int32(_SB_XCH // 4)
                            + ((qd - cutlass.Int32(2)) * cutlass.Int32(32) + lane)
                            * cutlass.Int32(8)
                            + cutlass.Int32(tt),
                        )
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
                if qd < cutlass.Int32(2):
                    for tt in cutlass.range_constexpr(8):
                        tot = _add_rn(cutlass.Float32(0.0), cutlass.Float32(av[tt]))
                        tot = _add_rn(
                            tot,
                            bigf.load(
                                idx=cutlass.Int32(_SB_XCH // 4)
                                + (qd * cutlass.Int32(32) + lane) * cutlass.Int32(8)
                                + cutlass.Int32(tt)
                            ),
                        )
                        bigf.store(
                            _bf16_round(tot),
                            idx=cutlass.Int32(_SB_GU // 4)
                            + (qd * cutlass.Int32(32) + lane) * cutlass.Int32(8)
                            + cutlass.Int32(tt),
                        )
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
            else:
                av = prims.tcgen05_ld(
                    "32x32b",
                    _tptr(
                        base_row + qd * cutlass.Int32(32),
                        base_col + SH_ACC_GU + qd * cutlass.Int32(8),
                        cutlass.Float32,
                    ),
                    num=8,
                )
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                if qd >= cutlass.Int32(1):
                    for tt in cutlass.range_constexpr(8):
                        bigf.store(
                            cutlass.Float32(av[tt]),
                            idx=cutlass.Int32(_SB_XCH // 4)
                            + ((qd - cutlass.Int32(1)) * cutlass.Int32(32) + lane)
                            * cutlass.Int32(8)
                            + cutlass.Int32(tt),
                        )
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
                if qd == cutlass.Int32(0):
                    for tt in cutlass.range_constexpr(8):
                        tot = _add_rn(cutlass.Float32(0.0), cutlass.Float32(av[tt]))
                        for s_ in cutlass.range_constexpr(1, SH_SPLIT):
                            tot = _add_rn(
                                tot,
                                bigf.load(
                                    idx=cutlass.Int32(_SB_XCH // 4)
                                    + (cutlass.Int32((s_ - 1) * 32) + lane) * cutlass.Int32(8)
                                    + cutlass.Int32(tt)
                                ),
                            )
                        bigf.store(
                            _bf16_round(tot),
                            idx=cutlass.Int32(_SB_GU // 4)
                            + lane * cutlass.Int32(8)
                            + cutlass.Int32(tt),
                        )
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
            for r in cutlass.range_constexpr((SH_ROWS * M_MAX + 127) // 128):
                pq = et + cutlass.Int32(r * 128)
                if pq < cutlass.Int32(SH_ROWS * M_MAX):
                    p = pq // cutlass.Int32(M_MAX)
                    tt = pq - p * cutlass.Int32(M_MAX)
                    ga = bigf.load(idx=cutlass.Int32(_SB_GU // 4) + p * cutlass.Int32(8) + tt)
                    up = bigf.load(
                        idx=cutlass.Int32(_SB_GU // 4)
                        + (cutlass.Int32(SH_ROWS) + p) * cutlass.Int32(8)
                        + tt
                    )
                    q_a = cute.arch.fmin(cutlass.Float32(ga), cutlass.Float32(7.0))
                    q_bu = _min_xorsign_abs(cutlass.Float32(up), cutlass.Float32(7.0))
                    q_ub = _add_rn(q_bu, cutlass.Float32(1.0))
                    q_e2 = _ex2_full(
                        _mul_rn(
                            _mul_rn(q_a, cutlass.Float32(-1.7020000219345093)),
                            cutlass.Float32(1.4426950216293335),
                        )
                    )
                    q_sg = _div_full(cutlass.Float32(1.0), _add_rn(q_e2, cutlass.Float32(1.0)))
                    q_h = _mul_rn(q_ub, _mul_rn(q_sg, q_a))
                    _st_relaxed_u32(
                        hx.subview(tt * cutlass.Int32(SH_I) + sid * cutlass.Int32(SH_ROWS) + p)
                        .data_ptr()
                        .toint(),
                        tag16 << cutlass.Int32(16) | _bf16_bits(q_h),
                    )
            if et == 0:
                _stamp(tdbg, bx, 50)
            for rr in cutlass.range_constexpr((M_MAX * SH_DKB + 127) // 128):
                q_ = et + cutlass.Int32(rr * 128)
                if q_ < cutlass.Int32(M_MAX * SH_DKB):
                    t = q_ // cutlass.Int32(SH_DKB)
                    kb = q_ - t * cutlass.Int32(SH_DKB)
                    base = t * cutlass.Int32(SH_I) + kb * cutlass.Int32(32)
                    hv = [cutlass.Int32(0) for _ in range(32)]
                    pend = cutlass.Int32(1)
                    while pend != cutlass.Int32(0):
                        for q4 in cutlass.range_constexpr(8):
                            v4 = prims.load_ext(
                                hx.subview(base + cutlass.Int32(4 * q4)),
                                dtype=cutlass.Int32,
                                count=4,
                                order="relaxed",
                                scope="gpu",
                            )
                            for z in cutlass.range_constexpr(4):
                                hv[4 * q4 + z] = cutlass.Int32(v4[z])
                        okw = cutlass.Boolean(True)
                        for z in cutlass.range_constexpr(32):
                            okw = okw & (hv[z] >> cutlass.Int32(16) & cutlass.Int32(65535) == tag16)
                        pend = cutlass.select_(okw, cutlass.Int32(0), cutlass.Int32(1))
                    vals = [
                        (hv[z] << cutlass.Int32(16)).bitcast(cutlass.Float32) for z in range(32)
                    ]
                    amax = cutlass.Float32(0.0)
                    for z in cutlass.range_constexpr(32):
                        amax = cute.arch.fmax(amax, cute.math.abs(vals[z]))
                    code, osc = _mx_osc(amax)
                    words = _mx_words(vals, osc)
                    kt = kb >> cutlass.Int32(2)
                    c0 = (kb & cutlass.Int32(3)) * cutlass.Int32(2)
                    rw = cutlass.Int32(_SB_BH) + kt * cutlass.Int32(1024) + t * cutlass.Int32(
                        128
                    ) >> cutlass.Int32(2)
                    big32.store(
                        (words[0], words[1], words[2], words[3]),
                        idx=rw + ((c0 ^ t) << cutlass.Int32(2)),
                        alignment=16,
                    )
                    big32.store(
                        (words[4], words[5], words[6], words[7]),
                        idx=rw + ((c0 + cutlass.Int32(1) ^ t) << cutlass.Int32(2)),
                        alignment=16,
                    )
                    big8.store(cutlass.Int8(code), idx=cutlass.Int32(_SB_HC) + q_)
            prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
            okh = lane < cutlass.Int32(M_MAX)
            for kt in cutlass.range_constexpr(SH_DKT):
                wsf = big32.load(
                    idx=cutlass.Int32(_SB_HC)
                    + cutlass.select_(okh, lane, cutlass.Int32(0)) * cutlass.Int32(SH_DKB)
                    + cutlass.Int32(4 * kt)
                    >> cutlass.Int32(2)
                )
                prims.tcgen05_st(
                    "32x32b",
                    _tptr(base_row + qd * cutlass.Int32(32), base_col + SH_SFB_DN + kt * 4),
                    cutlass.select_(okh, cutlass.Int32(wsf), cutlass.Int32(0)),
                )
            prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
            if et == 0:
                prims.mbarrier_arrive(b_dn_rdy)
                _stamp(tdbg, bx, 51)
            _wait(acc_dn, 0)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for jt in cutlass.range_constexpr(2):
                dv = prims.tcgen05_ld(
                    "32x32b",
                    _tptr(
                        base_row + qd * cutlass.Int32(32),
                        base_col + SH_ACC_DN + jt * 8,
                        cutlass.Float32,
                    ),
                    num=8,
                )
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                rowo = (
                    sid * cutlass.Int32(256)
                    + cutlass.Int32(128 * jt)
                    + qd * cutlass.Int32(32)
                    + lane
                )
                for tt in cutlass.range_constexpr(M_MAX):
                    _st_relaxed_u32(
                        dnx.subview(cutlass.Int32(tt * H) + rowo).data_ptr().toint(),
                        tag16 << cutlass.Int32(16) | _bf16_bits(cutlass.Float32(dv[tt])),
                    )
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            if et == 0:
                _stamp(tdbg, bx, 52)
    cute.arch.sync_warp()
    prims.barrier_cta_sync(0)
    if warp == 1:
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        prims.tcgen05_dealloc(cutlass.inttoptr(tmem_raw, 6, cutlass.Float32), SH_TMEM)
    if cutlass.const_expr(not EARLY_EPOCH):
        if tidx == 0:
            epochs.store(ep + cutlass.Int32(1), idx=bx)


@dsl_user_op
def _ld_volatile_v4(addr, *, loc=None, ip=None):
    """ld.volatile.global.v4.s32 (the all-reduce kernel's slot poll): four int32 words."""
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.volatile.global.v4.s32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ld_volatile_v4_if(addr, old, pred, *, loc=None, ip=None):
    """_ld_volatile_v4 when pred != 0, else `old` (four int32 words) unchanged."""
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32()] * 4),
        [cutlass.Int32(o).ir_value(loc=loc, ip=ip) for o in old]
        + [
            cutlass.Int32(pred).ir_value(loc=loc, ip=ip),
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $8, 0;\n\t@p ld.volatile.global.v4.s32 {$0, $1, $2, $3}, [$9];\n\t}",
        "=r,=r,=r,=r,0,1,2,3,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ld_nc_v4(addr, *, loc=None, ip=None):
    """ld.global.nc.v4.b32: four int32 words written by an earlier grid."""
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _st_v4_if(addr, w0, w1, w2, w3, pred, *, loc=None, ip=None):
    """st.global.v4.b32 {w0, w1, w2, w3} when pred != 0."""
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\t@p st.global.v4.b32 [$0], {$1, $2, $3, $4};\n\t}",
        "l,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v2_if(addr, w0, w1, pred, *, loc=None, ip=None):
    """st.global.v2.b32 {w0, w1} when pred != 0."""
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p st.global.v2.b32 [$0], {$1, $2};\n\t}",
        "l,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u8_if(addr, v, pred, *, loc=None, ip=None):
    """st.global.u8 (the low byte of v) when pred != 0."""
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v).ir_value(loc=loc, ip=ip),
            cutlass.Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p st.global.u8 [$0], $1;\n\t}",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _rsqrt_approx(a, *, loc=None, ip=None):
    """rsqrt.approx.f32 (CUDA's rsqrtf without fast math)."""
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a)], "rsqrt.approx.f32 $0, $1;", "=f,f", False, loc, ip)
    )


@dsl_user_op
def _fmax_abs(a, b, *, loc=None, ip=None):
    """fmaxf(a, fabsf(b))."""
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "{\n.reg .f32 t;\nabs.f32 t, $2;\nmax.f32 $0, $1, t;\n}",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _fmax(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _mapa_u32(smem_ptr, peer, *, loc=None, ip=None):
    """The shared::cluster address of this CTA's shared-memory location in cluster CTA `peer`."""
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                cutlass.Int32(peer).ir_value(loc=loc, ip=ip),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_async_v4(dst, w0, w1, w2, w3, mbar, *, loc=None, ip=None):
    """st.async of four int32 words to a shared::cluster address, completing `mbar` there by 16 bytes."""
    _llvm.inline_asm(
        None,
        [
            cutlass.Int32(dst).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar).ir_value(loc=loc, ip=ip),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _test_wait_cluster(mbar, parity, *, loc=None, ip=None):
    """mbarrier.test_wait.parity.acquire.cluster on a barrier of this CTA completed by st.async."""
    done = cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [mbar.toint(loc=loc, ip=ip).ir_value(), cutlass.Int32(parity).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\tmbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n\t"
            "selp.u32 $0, 1, 0, p;\n\t}",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )
    return done != cutlass.Int32(0)


def _bf16_lo(w):
    """bf16_lo of mcAllreduceNorm.cu: the low bf16 half of a word as f32."""
    return (w << cutlass.Int32(16)).bitcast(cutlass.Float32)


def _bf16_hi(w):
    """bf16_hi of mcAllreduceNorm.cu: the high bf16 half of a word as f32."""
    return (w & cutlass.Int32(-65536)).bitcast(cutlass.Float32)


@cute.jit
def _ar2_role(
    tidx,
    warp,
    lane,
    t,
    arp: cutlass.Array,
    f_uc: cutlass.Array,
    f_res: cutlass.Array,
    f_nw: cutlass.Array,
    f_on: cutlass.Array,
    f_ores: cutlass.Array,
    f_q: cutlass.Array,
    f_sf: cutlass.Array,
    s_arb: cutlass.Array,
    s_arws: cutlass.Array,
    s_arcs: cutlass.Array,
    tdbg: cutlass.Array,
    bx,
):
    """The MoE boundary all-reduce of token row t (see AR2_FUSE) on this shared-expert CTA, rank k of its pair: slice
    c = 4 k + warp / 3, thread i = tidx - 96 (warp / 3) holds columns [768 c + 8 i, 768 c + 8 i + 8), as thread i of
    m3_mc_allreduce_norm's CTA (t, c) (cluster 8 x 128 threads, of which 96 hold columns; the other 32 add zeros)."""
    # This CTA no longer holds the release of this grid's dependents (the all-reduce kernel releases its own at entry;
    # the routed CTAs still release at the tail trigger).
    cute.arch.griddepcontrol_launch_dependents()
    if tidx == cutlass.Int32(0):
        _stamp(tdbg, bx, 40)
    crank = cutlass.Int32(cute.arch.block_idx_in_cluster())
    if tidx == cutlass.Int32(0):
        # completed by both CTAs' four slice sums (st.async, 2 x 16 bytes)
        prims.mbarrier_init(s_arb.subview(0), 1)
        prims.mbarrier_arrive_expect_tx(s_arb.subview(0), 32)
    prims.fence_mbarrier_init()
    prims.barrier_cluster_arrive_relaxed()
    j = warp // cutlass.Int32(3)
    ti = tidx - j * cutlass.Int32(96)
    c = crank * cutlass.Int32(4) + j
    u = t * cutlass.Int32(8) + c
    c0 = c * cutlass.Int32(H // 8) + ti * cutlass.Int32(8)
    rank = cutlass.Int32(arp.load(idx=3))
    world = cutlass.Int32(arp.load(idx=4))
    maxt = arp.load(idx=5)
    q_on = (arp.load(idx=6) & cutlass.Int64(2)) != cutlass.Int64(0)
    fl = arp.load(idx=2) + cutlass.Int64(4) * cutlass.Int64(u)
    par = _ld_volatile_s32(fl) & cutlass.Int32(1)
    half_words = maxt * cutlass.Int64(world) * cutlass.Int64(H // 2)
    row = cutlass.Int64(t * cutlass.Int32(H) + c0)
    p0 = f_uc.subview(cutlass.Int32(0)).data_ptr().toint() + cutlass.Int64(4) * (
        cutlass.Int64(par) * half_words
        + cutlass.Int64(t * world) * cutlass.Int64(H // 2)
        + cutlass.Int64(c0 // cutlass.Int32(2))
    )
    # residual row (written grids earlier) and norm weight, before the poll (the kernel's option 1)
    rr = _ld_nc_v4(f_res.subview(cutlass.Int32(0)).data_ptr().toint() + cutlass.Int64(2) * row)
    wr = _ld_nc_v4(
        f_nw.subview(cutlass.Int32(0)).data_ptr().toint() + cutlass.Int64(2) * cutlass.Int64(c0)
    )
    if cutlass.const_expr(AR2_GATE):
        ga = p0 + cutlass.Int64(4 * (H // 2)) * cutlass.Int64(rank)
        gd = cutlass.Int32(0)
        while gd == cutlass.Int32(0):
            gw = _ld_volatile_v4(ga)
            gfull = (
                (gw[0] != cutlass.Int32(AR2_EMPTY))
                & (gw[1] != cutlass.Int32(AR2_EMPTY))
                & (gw[2] != cutlass.Int32(AR2_EMPTY))
                & (gw[3] != cutlass.Int32(AR2_EMPTY))
            )
            gd = cutlass.select_(gfull, cutlass.Int32(1), cutlass.Int32(0))
            if cutlass.const_expr(AR2_GATE_NS > 0):
                if gd == cutlass.Int32(0):
                    _nanosleep(AR2_GATE_NS)
    if tidx == cutlass.Int32(0):
        _stamp(tdbg, bx, 41)
    got = [[cutlass.Int32(0) for _ in range(4)] for _ in range(AR2_WORLD)]
    if cutlass.const_expr(AR2_PEND):
        # the kernel's poll: every round loads the slots still pending, then clears the ranks found full
        pend = cutlass.select_(
            world >= cutlass.Int32(AR2_WORLD),
            cutlass.Int32((1 << AR2_WORLD) - 1),
            (cutlass.Int32(1) << world) - cutlass.Int32(1),
        )
        while pend != cutlass.Int32(0):
            for r in cutlass.range_constexpr(AR2_WORLD):
                w4 = _ld_volatile_v4_if(
                    p0 + cutlass.Int64(4 * (H // 2) * r),
                    got[r],
                    (pend >> cutlass.Int32(r)) & cutlass.Int32(1),
                )
                for z in cutlass.range_constexpr(4):
                    got[r][z] = w4[z]
            npend = pend
            for r in cutlass.range_constexpr(AR2_WORLD):
                full = (
                    (got[r][0] != cutlass.Int32(AR2_EMPTY))
                    & (got[r][1] != cutlass.Int32(AR2_EMPTY))
                    & (got[r][2] != cutlass.Int32(AR2_EMPTY))
                    & (got[r][3] != cutlass.Int32(AR2_EMPTY))
                )
                npend = cutlass.select_(full, npend & cutlass.Int32(~(1 << r)), npend)
            pend = npend
    else:
        done = cutlass.Int32(0)
        while done == cutlass.Int32(0):
            ok = cutlass.Boolean(True)
            for r in cutlass.range_constexpr(AR2_WORLD):
                rc = cutlass.select_(cutlass.Int32(r) < world, cutlass.Int32(r), cutlass.Int32(0))
                w4 = _ld_volatile_v4(p0 + cutlass.Int64(4 * (H // 2)) * cutlass.Int64(rc))
                full = cutlass.Boolean(True)
                for z in cutlass.range_constexpr(4):
                    got[r][z] = w4[z]
                    full = full & (w4[z] != cutlass.Int32(AR2_EMPTY))
                ok = ok & (full | (cutlass.Int32(r) >= world))
            done = cutlass.select_(ok, cutlass.Int32(1), cutlass.Int32(0))
    if tidx == cutlass.Int32(0):
        _stamp(tdbg, bx, 42)
    # re-arm every rank's slot; ranks summed in rank order
    s = [cutlass.Float32(0.0) for _ in range(8)]
    for r in cutlass.range_constexpr(AR2_WORLD):
        on = cutlass.Int32(r) < world
        _st_v4_if(
            p0 + cutlass.Int64(4 * (H // 2) * r),
            cutlass.Int32(AR2_EMPTY),
            cutlass.Int32(AR2_EMPTY),
            cutlass.Int32(AR2_EMPTY),
            cutlass.Int32(AR2_EMPTY),
            cutlass.select_(on, cutlass.Int32(1), cutlass.Int32(0)),
        )
        for q in cutlass.range_constexpr(4):
            s[2 * q] = cutlass.select_(on, _add_rn(s[2 * q], _bf16_lo(got[r][q])), s[2 * q])
            s[2 * q + 1] = cutlass.select_(
                on, _add_rn(s[2 * q + 1], _bf16_hi(got[r][q])), s[2 * q + 1]
            )
    upd = []
    uf = []
    sq = cutlass.Float32(0.0)
    for q in cutlass.range_constexpr(4):
        lo = _bf16_bits(_add_rn(s[2 * q], _bf16_lo(rr[q])))
        hi = _bf16_bits(_add_rn(s[2 * q + 1], _bf16_hi(rr[q])))
        word = lo | hi << cutlass.Int32(16)
        upd.append(word)
        ux = _bf16_lo(word)
        uy = _bf16_hi(word)
        uf.append(ux)
        uf.append(uy)
        sq = _add_rn(sq, _fma_rn(ux, ux, _mul_rn(uy, uy)))
    _st_v4_if(
        f_ores.subview(cutlass.Int32(0)).data_ptr().toint() + cutlass.Int64(2) * row,
        upd[0],
        upd[1],
        upd[2],
        upd[3],
        cutlass.Int32(1),
    )
    for off in cutlass.range_constexpr(5):
        sq = _add_rn(sq, cute.arch.shuffle_sync_bfly(sq, 16 >> off))
    if lane == cutlass.Int32(0):
        s_arws.store(sq, idx=warp)
    cute.arch.sync_warp()
    prims.barrier_cta_sync(0)
    # every thread of this CTA has polled: every local producer of its four slots has read this call's parity
    if ti == cutlass.Int32(0):
        _st_global_b32_if(fl, par ^ cutlass.Int32(1), cutlass.Int32(1))
    prims.barrier_cluster_wait()
    if tidx == cutlass.Int32(0):
        # slice c's sum: its three warps in order (the kernel's fourth warp holds no columns and adds +0)
        cs = []
        for jj in cutlass.range_constexpr(4):
            cs.append(
                _add_rn(
                    _add_rn(s_arws.load(idx=3 * jj), s_arws.load(idx=3 * jj + 1)),
                    s_arws.load(idx=3 * jj + 2),
                ).bitcast(cutlass.Int32)
            )
        for k in cutlass.range_constexpr(2):
            _st_async_v4(
                _mapa_u32(s_arcs.subview(crank * cutlass.Int32(4)).data_ptr(), cutlass.Int32(k)),
                cs[0],
                cs[1],
                cs[2],
                cs[3],
                _mapa_u32(s_arb.data_ptr(), cutlass.Int32(k)),
            )
    while not _test_wait_cluster(s_arb.data_ptr(), 0):
        pass
    if tidx == cutlass.Int32(0):
        _stamp(tdbg, bx, 43)
    total = cutlass.Float32(0.0)
    for cc in cutlass.range_constexpr(8):
        total = _add_rn(total, s_arcs.load(idx=cc))
    inv = _rsqrt_approx(
        _add_rn(_div_rn(total, cutlass.Float32(float(H))), cutlass.Float32(AR2_EPS))
    )
    nv = []
    nwords = []
    for q in cutlass.range_constexpr(4):
        lo = _bf16_bits(_mul_rn(_mul_rn(uf[2 * q], inv), _bf16_lo(wr[q])))
        hi = _bf16_bits(_mul_rn(_mul_rn(uf[2 * q + 1], inv), _bf16_hi(wr[q])))
        word = lo | hi << cutlass.Int32(16)
        nwords.append(word)
        nv.append(_bf16_lo(word))
        nv.append(_bf16_hi(word))
    _st_v4_if(
        f_on.subview(cutlass.Int32(0)).data_ptr().toint() + cutlass.Int64(2) * row,
        nwords[0],
        nwords[1],
        nwords[2],
        nwords[3],
        cutlass.Int32(1),
    )
    # MXFP8 copy (trtllm::mxfp8_quantize(normed, True)): four threads per 32-column scale block
    amax = cutlass.Float32(0.0)
    for e in cutlass.range_constexpr(8):
        amax = _fmax_abs(amax, nv[e])
    amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1))
    amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, 2))
    code, osc = _mx_osc(amax)
    qw = _mx_words(nv, osc)
    qp = cutlass.select_(q_on, cutlass.Int32(1), cutlass.Int32(0))
    _st_v2_if(f_q.subview(cutlass.Int32(0)).data_ptr().toint() + row, qw[0], qw[1], qp)
    kb = c0 // cutlass.Int32(32)
    sfi = (
        (t // cutlass.Int32(128)) * cutlass.Int32((H // 32 + 3) // 4 * 512)
        + (kb // cutlass.Int32(4)) * cutlass.Int32(512)
        + (t % cutlass.Int32(32)) * cutlass.Int32(16)
        + ((t % cutlass.Int32(128)) // cutlass.Int32(32)) * cutlass.Int32(4)
        + kb % cutlass.Int32(4)
    )
    _st_u8_if(
        f_sf.subview(cutlass.Int32(0)).data_ptr().toint() + cutlass.Int64(sfi),
        code,
        cutlass.select_((tidx & cutlass.Int32(3)) == cutlass.Int32(0), qp, cutlass.Int32(0)),
    )
    if tidx == cutlass.Int32(0):
        _stamp(tdbg, bx, 44)


@cute.kernel
def m3_moe_kernel(
    tma_a1_desc: cutlass.GridConstant[cuda.TensorMap],
    tma_a2_desc: cutlass.GridConstant[cuda.TensorMap],
    tma_s1_desc: cutlass.GridConstant[cuda.TensorMap],
    tma_s2_desc: cutlass.GridConstant[cuda.TensorMap],
    tma_gu_desc: cutlass.GridConstant[cuda.TensorMap],
    tma_dn_desc: cutlass.GridConstant[cuda.TensorMap],
    logits: cutlass.Array,
    bias: cutlass.Array,
    x32: cutlass.Array,
    xsf32: cutlass.Array,
    escal: cutlass.Array,
    plan: cutlass.Array,
    partials: cutlass.Array,
    hbuf32: cutlass.Array,
    epochs: cutlass.Array,
    out: cutlass.Array,
    route_dbg: cutlass.Array,
    tdbg: cutlass.Array,
    xb32: cutlass.Array,
    rw: cutlass.Array,
    sfsc: cutlass.Array,
    lgbuf: cutlass.Array,
    guw: cutlass.Array,
    gusf: cutlass.Array,
    dnw: cutlass.Array,
    dnsf: cutlass.Array,
    hx: cutlass.Array,
    dnx: cutlass.Array,
    arp: cutlass.Array,
    s1w: cutlass.Array,
    s2w: cutlass.Array,
    img32: cutlass.Array,
    b2cnt: cutlass.Array,
    w1f: cutlass.Array,
    w2f: cutlass.Array,
    l2w: cutlass.Array,
    f_uc: cutlass.Array,
    f_res: cutlass.Array,
    f_nw: cutlass.Array,
    f_on: cutlass.Array,
    f_ores: cutlass.Array,
    f_q: cutlass.Array,
    f_sf: cutlass.Array,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tidx % 32
    if tidx == 0:
        _stamp(tdbg, bx, 0)
        if cutlass.const_expr(TIMING):
            if tidx == 0:
                tdbg.store(
                    cutlass.Int64(_smid()), idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(63)
                )
    s_big = cutlass.Array(cutlass.Int8, BIG, space=cutlass.AddressSpace.smem, alignment=1024)
    sA = cutlass.Array(
        s_big.data_ptr(0), shape=(NUM_BYTES_A * STAGES,), dtype=cutlass.Int8, alignment=1024
    )
    sSFAraw = cutlass.Array(
        s_big.data_ptr(_OFF_SFAR),
        shape=(max(1, _RAW_STAGE // 4) * STAGES,),
        dtype=cutlass.Int32,
        alignment=1024,
    )
    sSFA = cutlass.Array(
        s_big.data_ptr(_OFF_SFA),
        shape=(NUM_WORDS_SFA * STAGES,),
        dtype=cutlass.Int32,
        alignment=1024,
    )
    sB1 = cutlass.Array(
        s_big.data_ptr(_OFF_B1), shape=(NUM_BYTES_B1 * S1,), dtype=cutlass.Int8, alignment=1024
    )
    sB2 = cutlass.Array(
        s_big.data_ptr(_OFF_B2), shape=(2 * KT2 * NUM_BYTES_B2,), dtype=cutlass.Int8, alignment=1024
    )
    sSFB2 = cutlass.Array(
        s_big.data_ptr(_OFF_SFB2),
        shape=(2 * KT2 * NUM_KB * 128,),
        dtype=cutlass.Int32,
        alignment=1024,
    )
    ys = cutlass.Array(
        cutlass.Float32, NB2_CAP * M_MAX * TOP_K * R2, space=cutlass.AddressSpace.smem, alignment=16
    )
    s_part = cutlass.Array(
        cutlass.Float32, 2 * M_MAX * C1 * R1, space=cutlass.AddressSpace.smem, alignment=16
    )
    s_bias = cutlass.Array(cutlass.Float32, E_LOCAL, space=cutlass.AddressSpace.smem, alignment=16)
    s_red = cutlass.Array(cutlass.Float32, 9 * M_MAX, space=cutlass.AddressSpace.smem, alignment=16)
    s_xsf = cutlass.Array(
        cutlass.Int32,
        M_MAX * (H // 64) if FUSED_ROUTER else 4,
        space=cutlass.AddressSpace.smem,
        alignment=16,
    )
    ab_full = cutlass.Array(cutlass.Int64, STAGES, space=cutlass.AddressSpace.smem, alignment=8)
    ab_empty = cutlass.Array(cutlass.Int64, STAGES, space=cutlass.AddressSpace.smem, alignment=8)
    sfa_ready = cutlass.Array(cutlass.Int64, STAGES, space=cutlass.AddressSpace.smem, alignment=8)
    acc_full = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    acc_empty = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    acc2_full = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    acc2_empty = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b2_ready = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b2_free = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    fc1_done = cutlass.Array(cutlass.Int64, NFD, space=cutlass.AddressSpace.smem, alignment=8)
    b1_ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    x_bar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    img_bar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
    s_el = cutlass.Array(
        cutlass.Int32, G_CAP + (2 if ESR else 1), space=cutlass.AddressSpace.smem, alignment=16
    )
    s_kpos = cutlass.Array(
        cutlass.Int32, G_CAP * M_MAX, space=cutlass.AddressSpace.smem, alignment=16
    )
    # (VPOLL) per FC2 B builder warp: the current group's used B rows j M + t, in row order (without VPOLL nothing is
    # allocated; _vrec never reads it)
    s_vrow = (
        cutlass.Array(cutlass.Int32, 32 * XW, space=cutlass.AddressSpace.smem, alignment=16)
        if VPOLL
        else s_kpos
    )
    s_w = cutlass.Array(
        cutlass.Float32, M_MAX * TOP_K, space=cutlass.AddressSpace.smem, alignment=16
    )
    s_ids = cutlass.Array(
        cutlass.Int32, M_MAX * TOP_K, space=cutlass.AddressSpace.smem, alignment=16
    )
    s_plan = cutlass.Array(cutlass.Int32, NG_CAP + 1, space=cutlass.AddressSpace.smem, alignment=16)
    s_misc = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    s_plan_all = cutlass.Array(
        cutlass.Int32, (G_CAP + 1) * (NG_CAP + 1), space=cutlass.AddressSpace.smem, alignment=16
    )
    s_esc = cutlass.Array(cutlass.Float32, 8 * G_CAP, space=cutlass.AddressSpace.smem, alignment=32)
    s_arb = (
        cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        if AR2_FUSE
        else None
    )
    # the role's 12 warp sums (4-byte alignment: element loads are not merged into vectors) and its 8 slice sums
    s_arws = (
        cutlass.Array(cutlass.Float32, 12, space=cutlass.AddressSpace.smem, alignment=4)
        if AR2_FUSE
        else None
    )
    s_arcs = (
        cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.smem, alignment=16)
        if AR2_FUSE
        else None
    )
    is_routed = cutlass.Boolean(True)
    if cutlass.const_expr(SHARED):
        sh_full = cutlass.Array(cutlass.Int64, 32, space=cutlass.AddressSpace.smem, alignment=8)
        is_routed = bx < cutlass.Int32(NCTA)
        if bx >= cutlass.Int32(NCTA):
            _shared_cta(
                tidx,
                warp,
                lane,
                bx - cutlass.Int32(NCTA),
                s_big,
                sh_full,
                epochs,
                tdbg,
                bx,
                xb32,
                tma_gu_desc.get_ptr(),
                tma_dn_desc.get_ptr(),
                gusf,
                dnsf,
                hx,
                dnx,
                arp,
                tmem_ptr_i32,
                guw,
                dnw,
            )
    if is_routed:
        if warp == 0:
            if tidx < STAGES:
                prims.mbarrier_init(ab_full.subview(tidx), 33 if SFA_CP else 1)
                prims.mbarrier_init(ab_empty.subview(tidx), 1)
                prims.mbarrier_init(sfa_ready.subview(tidx), 1)
            if tidx < 2:
                prims.mbarrier_init(acc_full.subview(tidx), 1)
                prims.mbarrier_init(acc_empty.subview(tidx), EPI_THREADS)
                prims.mbarrier_init(acc2_full.subview(tidx), 1)
                prims.mbarrier_init(acc2_empty.subview(tidx), EPI_THREADS)
                prims.mbarrier_init(b2_ready.subview(tidx), 1)
                prims.mbarrier_init(b2_free.subview(tidx), EPI_THREADS)
                if cutlass.const_expr(B2IMG):
                    prims.mbarrier_init(img_bar.subview(tidx), 1)
            if tidx < NFD:
                prims.mbarrier_init(fc1_done.subview(tidx), EPI_THREADS)
            if tidx == 0:
                prims.mbarrier_init(b1_ready.subview(0), EPI_THREADS)
                if cutlass.const_expr(XSTAGE):
                    prims.mbarrier_init(x_bar.subview(0), 1)
                    prims.mbarrier_init(x_bar.subview(1), EPI_THREADS)
        if warp == MMA_WARP:
            prims.tcgen05_alloc(tmem_ptr_i32, TMEM_COLS)
            prims.tcgen05_relinquish_alloc_permit()
        if warp == W_WARP:
            prims.prefetch_tensormap(tma_a1_desc.get_ptr())
            prims.prefetch_tensormap(tma_a2_desc.get_ptr())
            prims.prefetch_tensormap(tma_s1_desc.get_ptr())
            prims.prefetch_tensormap(tma_s2_desc.get_ptr())
            for i in cutlass.range_constexpr(E_LOCAL // 32):
                s_bias.store(cutlass.Float32(bias.load(idx=lane + i * 32)), idx=lane + i * 32)
            for i in cutlass.range_constexpr(((G_CAP + 1) * (NG_CAP + 1) + 31) // 32):
                q = lane + cutlass.Int32(32 * i)
                if q < cutlass.Int32((G_CAP + 1) * (NG_CAP + 1)):
                    gq = q // cutlass.Int32(NG_CAP + 1)
                    s_plan_all.store(
                        plan.load(
                            idx=(gq * cutlass.Int32(NCTA) + bx) * cutlass.Int32(NG_CAP + 1)
                            + q
                            - gq * cutlass.Int32(NG_CAP + 1)
                        ),
                        idx=q,
                    )
            if cutlass.const_expr(L2WARM):
                # This CTA's warm target: the expert of rank bx % L2WARM_N in the previous routed set (-1: none).
                pv = l2w.load(idx=lane)
                pok = (pv >= cutlass.Int32(0)) & (pv < cutlass.Int32(E_LOCAL))
                pe = cutlass.select_(pok, pv, cutlass.Int32(-1) - lane)
                psame = _match_any(pe)
                plead = cute.arch.popc((psame & cutlass.Int32(0) - psame) - cutlass.Int32(1))
                pkey = cutlass.select_(
                    pok & (lane == plead),
                    cute.arch.popc(psame) << cutlass.Int32(8) | cutlass.Int32(255) - pe,
                    cutlass.Int32(0),
                )
                pwant = bx % cutlass.Int32(L2WARM_N)
                ptk = cutlass.Int32(0)
                for k in cutlass.range_constexpr(L2WARM_N):
                    pm = _redux_max_u32(pkey)
                    ptk = cutlass.select_(pwant == cutlass.Int32(k), pm, ptk)
                    pkey = cutlass.select_(pkey == pm, cutlass.Int32(0), pkey)
                if lane == 0:
                    s_misc.store(
                        cutlass.select_(
                            (ptk == cutlass.Int32(0)) | (bx >= cutlass.Int32(L2WARM_N * L2W_P)),
                            cutlass.Int32(-1),
                            cutlass.Int32(255) - (ptk & cutlass.Int32(255)),
                        ),
                        idx=1,
                    )
        rwv = []
        if cutlass.const_expr(FUSED_ROUTER):
            tg = cutlass.select_(tidx < cutlass.Int32(GEMV_THREADS), tidx, cutlass.Int32(0))
            for rg in cutlass.range_constexpr(2 if GEMV_PAIR else NGEMV):
                if cutlass.const_expr(GEMV_PAIR):
                    eg = (bx & cutlass.Int32(-2)) + cutlass.Int32(rg)
                else:
                    eg = bx + cutlass.Int32(rg * NCTA)
                rbx = cutlass.select_(eg < cutlass.Int32(NROUTE), eg, cutlass.Int32(0))
                rwv.append(
                    [
                        rw.load(
                            idx=rbx * cutlass.Int32(H)
                            + tg * cutlass.Int32(4)
                            + cutlass.Int32(1024 * j),
                            vector_size=4,
                            alignment=16,
                        )
                        for j in range(H // 1024)
                    ]
                )
        if cutlass.const_expr(TIMING):
            if tidx == 0:
                s_el.store(cutlass.Int32(-7), idx=G_CAP)
        prims.fence_mbarrier_init()
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.sync_warp()
        prims.barrier_cta_sync(0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        tmem_raw = tmem_ptr_i32.load()
        base_col = tmem_raw & 65535
        base_row = tmem_raw >> 16
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(XSTAGE_X):
            if warp == 0:
                if lane == 0:
                    prims.mbarrier_arrive_expect_tx(x_bar.subview(0), M_MAX * H * 2)
                cute.arch.sync_warp()
                if lane < M_MAX:
                    prims.cp_async_bulk_shared_cluster_global(
                        s_big.subview(lane * cutlass.Int32(H * 2)),
                        xb32.subview(lane * cutlass.Int32(H // 2)),
                        x_bar.subview(0),
                        H * 2,
                    )
        if cutlass.const_expr(L2WARM):
            # After the grid wait (the previous kernel has completed) and behind the x staging copy: lane r prefetches
            # piece bx / L2WARM_N of region r of the target expert.
            if warp == 0:
                we = s_misc.load(idx=1)
                if (we >= cutlass.Int32(0)) & (lane < cutlass.Int32(4)):
                    wp = bx // cutlass.Int32(L2WARM_N)
                    for r in cutlass.range_constexpr(4):
                        if cutlass.const_expr(L2W_PARTS >> r & 1):
                            if lane == cutlass.Int32(r):
                                wsz = L2W_BYTES[r]
                                wlo = cutlass.Int32(wsz) * wp // cutlass.Int32(
                                    L2W_P
                                ) & cutlass.Int32(-16)
                                whi = cutlass.select_(
                                    wp == cutlass.Int32(L2W_P - 1),
                                    cutlass.Int32(wsz),
                                    cutlass.Int32(wsz)
                                    * (wp + cutlass.Int32(1))
                                    // cutlass.Int32(L2W_P)
                                    & cutlass.Int32(-16),
                                )
                                woff = we * cutlass.Int32(wsz) + wlo
                                if cutlass.const_expr(r == 0):
                                    waddr = w1f.subview(woff).data_ptr().toint()
                                elif cutlass.const_expr(r == 1):
                                    waddr = s1w.subview(woff >> cutlass.Int32(2)).data_ptr().toint()
                                elif cutlass.const_expr(r == 2):
                                    waddr = w2f.subview(woff).data_ptr().toint()
                                else:
                                    waddr = s2w.subview(woff >> cutlass.Int32(2)).data_ptr().toint()
                                _l2_prefetch(waddr, whi - wlo)
        ar_on = arp.load(idx=0) != cutlass.Int64(0)
        ar_off = arp.load(idx=0) == cutlass.Int64(0)
        if cutlass.const_expr(not LATE_TRIGGER):
            if ar_off:
                cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            _stamp(tdbg, bx, 1)
        ep = epochs.load(idx=bx)
        tagv = (ep & cutlass.Int32(127) | cutlass.Int32(128)) << cutlass.Int32(24)
        tag16 = ep & cutlass.Int32(32767) | cutlass.Int32(32768)
        ltag = cutlass.Int64(ep + cutlass.Int32(1)) << cutlass.Int64(32)
        if cutlass.const_expr(FUSED_ROUTER):
            if cutlass.const_expr(GEMV_PAIR):
                # (gemv_pair) Router logits of experts e0 = bx & ~1 and e0 + 1 for rows r0..r0 + 3, r0 = 4 (bx & 1),
                # published to the tagged exchange as the one-expert GEMV publishes its expert's (same words, same
                # tags). Per logit the same operations in the same order as the one-expert GEMV: thread tid's fma.rn
                # chain from 0.0 over columns 1024 j + 4 tid + i (j outer, i inner), the xor butterfly 16, 8, 4, 2, 1,
                # then warps 0..7 added in order from 0.0.
                e0 = bx & cutlass.Int32(-2)
                r0 = (bx & cutlass.Int32(1)) * cutlass.Int32(GP_ROWS)
                if tidx < cutlass.Int32(GEMV_THREADS):
                    accs = [[cutlass.Float32(0.0) for _ in range(GP_ROWS)] for _ in range(2)]
                    for jp in cutlass.range_constexpr(H // 1024):
                        for tl in cutlass.range_constexpr(GP_ROWS):
                            xw = xb32.load(
                                idx=(r0 + cutlass.Int32(tl)) * cutlass.Int32(H // 2)
                                + cutlass.Int32(512 * jp)
                                + tidx * cutlass.Int32(2),
                                vector_size=2,
                                alignment=8,
                            )
                            x0 = cutlass.Int32(xw[0])
                            x1 = cutlass.Int32(xw[1])
                            for q in cutlass.range_constexpr(2):
                                a = accs[q][tl]
                                a = _fma_rn(
                                    (x0 << cutlass.Int32(16)).bitcast(cutlass.Float32),
                                    cutlass.Float32(rwv[q][jp][0]),
                                    a,
                                )
                                a = _fma_rn(
                                    (x0 & cutlass.Int32(-65536)).bitcast(cutlass.Float32),
                                    cutlass.Float32(rwv[q][jp][1]),
                                    a,
                                )
                                a = _fma_rn(
                                    (x1 << cutlass.Int32(16)).bitcast(cutlass.Float32),
                                    cutlass.Float32(rwv[q][jp][2]),
                                    a,
                                )
                                a = _fma_rn(
                                    (x1 & cutlass.Int32(-65536)).bitcast(cutlass.Float32),
                                    cutlass.Float32(rwv[q][jp][3]),
                                    a,
                                )
                                accs[q][tl] = a
                    for q in cutlass.range_constexpr(2):
                        for tl in cutlass.range_constexpr(GP_ROWS):
                            v = accs[q][tl]
                            for off in (16, 8, 4, 2, 1):
                                v = _add_rn(v, cute.arch.shuffle_sync_bfly(v, off))
                            if lane == 0:
                                s_red.store(
                                    v,
                                    idx=warp * cutlass.Int32(M_MAX)
                                    + cutlass.Int32(q * GP_ROWS + tl),
                                )
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=GEMV_BAR, number_of_threads=GEMV_THREADS)
                    if tidx < M_MAX:
                        sacc = cutlass.Float32(0.0)
                        for w in cutlass.range_constexpr(8):
                            sacc = _add_rn(sacc, s_red.load(idx=cutlass.Int32(w * M_MAX) + tidx))
                        s_red.store(sacc, idx=tidx + cutlass.Int32(8 * M_MAX))
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=GEMV_BAR, number_of_threads=GEMV_THREADS)
                    if tidx < LG_REPL:
                        for sl in cutlass.range_constexpr(M_MAX):
                            lw = ltag | cutlass.Int64(
                                cutlass.Float32(s_red.load(idx=8 * M_MAX + sl)).bitcast(
                                    cutlass.Int32
                                )
                            ) & cutlass.Int64(4294967295)
                            _st_relaxed_u64(
                                lgbuf.subview(
                                    tidx * cutlass.Int32(LG_STRIDE)
                                    + (r0 + cutlass.Int32(sl % GP_ROWS)) * cutlass.Int32(E_LOCAL)
                                    + e0
                                    + cutlass.Int32(sl // GP_ROWS)
                                )
                                .data_ptr()
                                .toint(),
                                lw,
                            )
                    if tidx == 0:
                        _stamp(tdbg, bx, 21)
                    if cutlass.const_expr(LG_LATE):
                        _bar_arrive(LGW_BAR, THREADS)
            for rg in cutlass.range_constexpr(0 if GEMV_PAIR else NGEMV):
                eg = bx + cutlass.Int32(rg * NCTA)
                if (eg < cutlass.Int32(NROUTE)) & (tidx < cutlass.Int32(GEMV_THREADS)):
                    accs = [cutlass.Float32(0.0) for _ in range(M_MAX)]
                    xsrc = xb32
                    if cutlass.const_expr(GEMV_SMEM and XSTAGE_X):
                        _wait(x_bar.subview(0), 0)
                        xsrc = cutlass.Array(
                            s_big.data_ptr(0),
                            shape=(M_MAX * H // 2,),
                            dtype=cutlass.Int32,
                            alignment=16,
                        )
                    for j in cutlass.range_constexpr(H // 1024):
                        for t in cutlass.range_constexpr(M_MAX):
                            xw = xsrc.load(
                                idx=cutlass.Int32(t * (H // 2) + 512 * j) + tidx * cutlass.Int32(2),
                                vector_size=2,
                                alignment=8,
                            )
                            x0 = cutlass.Int32(xw[0])
                            x1 = cutlass.Int32(xw[1])
                            a = accs[t]
                            a = _fma_rn(
                                (x0 << cutlass.Int32(16)).bitcast(cutlass.Float32),
                                cutlass.Float32(rwv[rg][j][0]),
                                a,
                            )
                            a = _fma_rn(
                                (x0 & cutlass.Int32(-65536)).bitcast(cutlass.Float32),
                                cutlass.Float32(rwv[rg][j][1]),
                                a,
                            )
                            a = _fma_rn(
                                (x1 << cutlass.Int32(16)).bitcast(cutlass.Float32),
                                cutlass.Float32(rwv[rg][j][2]),
                                a,
                            )
                            a = _fma_rn(
                                (x1 & cutlass.Int32(-65536)).bitcast(cutlass.Float32),
                                cutlass.Float32(rwv[rg][j][3]),
                                a,
                            )
                            accs[t] = a
                    for t in cutlass.range_constexpr(M_MAX):
                        v = accs[t]
                        for off in (16, 8, 4, 2, 1):
                            v = _add_rn(v, cute.arch.shuffle_sync_bfly(v, off))
                        if lane == 0:
                            s_red.store(v, idx=warp * cutlass.Int32(M_MAX) + cutlass.Int32(t))
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=GEMV_BAR, number_of_threads=GEMV_THREADS)
                    if tidx < M_MAX:
                        sacc = cutlass.Float32(0.0)
                        for w in cutlass.range_constexpr(8):
                            sacc = _add_rn(sacc, s_red.load(idx=cutlass.Int32(w * M_MAX) + tidx))
                        s_red.store(sacc, idx=cutlass.Int32(8 * M_MAX) + tidx)
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=GEMV_BAR, number_of_threads=GEMV_THREADS)
                    if tidx < LG_REPL:
                        for t in cutlass.range_constexpr(M_MAX):
                            lw = ltag | cutlass.Int64(
                                cutlass.Float32(s_red.load(idx=8 * M_MAX + t)).bitcast(
                                    cutlass.Int32
                                )
                            ) & cutlass.Int64(4294967295)
                            _st_relaxed_u64(
                                lgbuf.subview(
                                    tidx * cutlass.Int32(LG_STRIDE)
                                    + cutlass.Int32(t * E_LOCAL)
                                    + eg
                                )
                                .data_ptr()
                                .toint(),
                                lw,
                            )
                    if cutlass.const_expr(NGEMV > 1):
                        cute.arch.sync_warp()
                        cute.arch.barrier(barrier_id=GEMV_BAR, number_of_threads=GEMV_THREADS)
                    if tidx == 0:
                        _stamp(tdbg, bx, 21)
        if (warp >= W_WARP) & (warp < cutlass.Int32(W_WARP + NRW0)) | (warp >= cutlass.Int32(8)) & (
            warp < cutlass.Int32(8 + RW_EXTRA)
        ):
            rw_i = cutlass.select_(
                warp < cutlass.Int32(8), warp - cutlass.Int32(W_WARP), warp - cutlass.Int32(4)
            )
            if cutlass.const_expr(B1WIDE):
                if cutlass.const_expr(B1_XWAIT):
                    _wait(x_bar.subview(0), 0)
                xw32 = cutlass.Array(
                    s_big.data_ptr(0), shape=(M_MAX * H // 2,), dtype=cutlass.Int32, alignment=16
                )
                _b1_take(tidx, THREADS, xw32, sfsc, sB1, s_xsf, xsf32)
                _bar_arrive(B1W_BAR, THREADS)
            if cutlass.const_expr(LG_LATE):
                if warp >= cutlass.Int32(8):
                    cute.arch.barrier(barrier_id=LGW_BAR, number_of_threads=THREADS)
            lgv_all = []
            t_all = []
            for tr in cutlass.range_constexpr((M_MAX + NRW - 1) // NRW):
                t = rw_i + cutlass.Int32(NRW * tr)
                if cutlass.const_expr(M_MAX % NRW != 0):
                    t = cutlass.select_(t < cutlass.Int32(M_MAX), t, cutlass.Int32(M_MAX - 1))
                t_all.append(t)
                lgv = []
                if cutlass.const_expr(FUSED_ROUTER):
                    want = ltag >> cutlass.Int64(32)
                    rbase = (
                        bx % cutlass.Int32(LG_REPL) * cutlass.Int32(LG_STRIDE)
                        + t * cutlass.Int32(E_LOCAL)
                        + lane
                    )
                    done = cutlass.Int32(0)
                    res = [cutlass.Int64(0) for _ in range(4)]
                    while done == cutlass.Int32(0):
                        ok = cutlass.Boolean(True)
                        for z in cutlass.range_constexpr(4):
                            res[z] = _ld_relaxed_u64(
                                lgbuf.subview(cutlass.Int32(z * 32) + rbase).data_ptr().toint()
                            )
                            ok = ok & (res[z] >> cutlass.Int64(32) == want)
                        if prims.vote_sync(4294967295, ok, prims.VoteSync.BALLOT) == cutlass.Int32(
                            -1
                        ):
                            done = cutlass.Int32(1)
                        else:
                            _nanosleep(POLL_NS)
                    for z in cutlass.range_constexpr(4):
                        lgv.append(cutlass.Int32(res[z]).bitcast(cutlass.Float32))
                    if (lane == 0) & (warp == cutlass.Int32(W_WARP)):
                        _stamp(tdbg, bx, 22)
                else:
                    for i in cutlass.range_constexpr(4):
                        lgv.append(
                            cutlass.Float32(
                                logits.load(
                                    idx=t * cutlass.Int32(E_LOCAL) + cutlass.Int32(i * 32) + lane
                                )
                            )
                        )
                lgv_all.append(lgv)
            if (lane == 0) & (warp == cutlass.Int32(W_WARP)):
                _stamp(tdbg, bx, 61)
            res_all = []
            for tr in cutlass.range_constexpr((M_MAX + NRW - 1) // NRW):
                t = t_all[tr]
                lgv = lgv_all[tr]
                own = rw_i + cutlass.Int32(NRW * tr) < cutlass.Int32(M_MAX)
                keys = []
                for i in cutlass.range_constexpr(4):
                    sg = _fma_rn(
                        cutlass.Float32(0.5),
                        cute.math.tanh(_mul_rn(cutlass.Float32(0.5), lgv[i])),
                        cutlass.Float32(0.5),
                    )
                    keys.append(_add_rn(sg, s_bias.load(idx=i * 32 + lane)))
                hi = [_twiddle(keys[i]) for i in range(4)]
                taken = [cutlass.Boolean(False) for _ in range(4)]
                ids_t = []
                kt_t = []
                if cutlass.const_expr(TOPK_FAST):
                    # the lane's candidates (twiddled key, 65535 - expert, key), sorted best first
                    ch = [hi[i] for i in range(4)]
                    cl = [cutlass.Int32(65535 - i * 32) - lane for i in range(4)]
                    ck = [keys[i] for i in range(4)]
                    for ca, cb in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
                        sw = (cutlass.Uint32(ch[cb]) > cutlass.Uint32(ch[ca])) | (
                            ch[cb] == ch[ca]
                        ) & (cutlass.Uint32(cl[cb]) > cutlass.Uint32(cl[ca]))
                        ch[ca], ch[cb] = (
                            cutlass.select_(sw, ch[cb], ch[ca]),
                            cutlass.select_(sw, ch[ca], ch[cb]),
                        )
                        cl[ca], cl[cb] = (
                            cutlass.select_(sw, cl[cb], cl[ca]),
                            cutlass.select_(sw, cl[ca], cl[cb]),
                        )
                        ck[ca], ck[cb] = (
                            cutlass.select_(sw, ck[cb], ck[ca]),
                            cutlass.select_(sw, ck[ca], ck[cb]),
                        )
                    for k in cutlass.range_constexpr(TOP_K):
                        mh = _redux_max_u32(ch[0])
                        ml = _redux_max_u32(cutlass.select_(ch[0] == mh, cl[0], cutlass.Int32(0)))
                        e_k = cutlass.Int32(65535) - ml
                        ids_t.append(e_k)
                        kt_t.append(cute.arch.shuffle_sync(ck[0], e_k % cutlass.Int32(32)))
                        if cutlass.const_expr(k < TOP_K - 1):
                            win = cl[0] == ml
                            for j in cutlass.range_constexpr(3):
                                ch[j] = cutlass.select_(win, ch[j + 1], ch[j])
                                cl[j] = cutlass.select_(win, cl[j + 1], cl[j])
                                ck[j] = cutlass.select_(win, ck[j + 1], ck[j])
                            ch[3] = cutlass.select_(win, cutlass.Int32(0), ch[3])
                            cl[3] = cutlass.select_(win, cutlass.Int32(0), cl[3])
                for k in cutlass.range_constexpr(0 if TOPK_FAST else TOP_K):
                    bh = cutlass.Int32(0)
                    bl = cutlass.Int32(0)
                    for i in cutlass.range_constexpr(4):
                        lo_i = cutlass.Int32(65535 - i * 32) - lane
                        hv = cutlass.select_(taken[i], cutlass.Int32(0), hi[i])
                        lv = cutlass.select_(taken[i], cutlass.Int32(0), lo_i)
                        better = (cutlass.Uint32(hv) > cutlass.Uint32(bh)) | (hv == bh) & (
                            cutlass.Uint32(lv) > cutlass.Uint32(bl)
                        )
                        bh = cutlass.select_(better, hv, bh)
                        bl = cutlass.select_(better, lv, bl)
                    mh = _redux_max_u32(bh)
                    ml = _redux_max_u32(cutlass.select_(bh == mh, bl, cutlass.Int32(0)))
                    e_k = cutlass.Int32(65535) - ml
                    for i in cutlass.range_constexpr(4):
                        taken[i] = taken[i] | (e_k == cutlass.Int32(i * 32) + lane)
                    ids_t.append(e_k)
                    kv = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(4):
                        kv = cutlass.select_(e_k == cutlass.Int32(i * 32) + lane, keys[i], kv)
                    kt_t.append(cute.arch.shuffle_sync(kv, e_k % cutlass.Int32(32)))
                sig = cutlass.Float32(0.0)
                e_l = cutlass.Int32(0)
                for k in cutlass.range_constexpr(TOP_K):
                    sk = _sub_rn(kt_t[k], s_bias.load(idx=ids_t[k]))
                    sig = cutlass.select_(lane == cutlass.Int32(k), sk, sig)
                    e_l = cutlass.select_(lane == cutlass.Int32(k), ids_t[k], e_l)
                total = sig
                for off in (16, 8, 4, 2, 1):
                    total = _add_rn(total, cute.arch.shuffle_sync_bfly(total, off))
                wv = _bf16_round(
                    _div_rn(
                        _mul_rn(sig, cutlass.Float32(ROUTE_SCALE)),
                        _add_rn(total, cutlass.Float32(SUM_EPS)),
                    )
                )
                res_all.append((t, own, wv, e_l))
            if (lane == 0) & (warp == cutlass.Int32(W_WARP)):
                _stamp(tdbg, bx, 62)
            for tr in cutlass.range_constexpr((M_MAX + NRW - 1) // NRW):
                t, own, wv, e_l = res_all[tr]
                if (lane < TOP_K) & own:
                    s_w.store(wv, idx=t * cutlass.Int32(TOP_K) + lane)
                    s_ids.store(e_l, idx=t * cutlass.Int32(TOP_K) + lane)
                    if bx == 0:
                        route_dbg.store(
                            wv.bitcast(cutlass.Int32),
                            idx=t * cutlass.Int32(8) + cutlass.Int32(4) + lane,
                        )
            cute.arch.sync_warp()
            if cutlass.const_expr(EARLY0 and (not E0_OFFLOAD)):
                if warp == cutlass.Int32(W_WARP):
                    if cutlass.const_expr(XSTAGE_X):
                        _wait(x_bar.subview(1), 0)
                    if lane == 0:
                        _stamp(tdbg, bx, 56)
                    n0 = cutlass.Int32(0)
                    w0 = s_plan_all.load(idx=G_CAP * (NG_CAP + 1))
                    ei0 = w0 & cutlass.Int32(65535)
                    ei1 = w0 >> cutlass.Int32(16)
                    e0go = cutlass.Int32(1)
                    for k in range(_nsegs(ei0, ei1)):
                        ug, j0, j1 = _seg(ei0, ei1, k)
                        if cutlass.const_expr(WIDE_PHASE):
                            # a phase covers 8 experts, the early issue knows token 0's (slots 0..3) only
                            e0go = cutlass.select_(
                                ug < cutlass.Int32(4 * U1), e0go, cutlass.Int32(0)
                            )
                        c = ug - ug // cutlass.Int32(U1) * cutlass.Int32(U1)
                        e = s_ids.load(idx=ug // cutlass.Int32(U1))
                        sf_line = (
                            (e * cutlass.Int32(SF1_RB) + (c >> cutlass.Int32(2)))
                            * cutlass.Int32(SF1_KA)
                            + j0 * cutlass.Int32(C1 * NUM_KB)
                        ) * cutlass.Int32(4)
                        kx = j0 * cutlass.Int32(C1 * KT_BYTES)
                        row = c * cutlass.Int32(R1)
                        je = _e0_end(j0, j1, n0, e0go)
                        for j in cutlass.range(j0, je, unroll=1):
                            if (n0 < cutlass.Int32(min(STAGES, EARLY0_N))) & (
                                e0go != cutlass.Int32(0)
                            ):
                                if prims.elect_sync():
                                    prims.mbarrier_arrive_expect_tx(
                                        ab_full.subview(n0),
                                        NUM_BYTES_A if SFA_CP else NUM_BYTES_A + NUM_BYTES_SFA_RAW,
                                    )
                                    for q in cutlass.range_constexpr(C1):
                                        prims.cp_async_bulk_tensor_shared_cta_global(
                                            sA.subview(
                                                n0 * cutlass.Int32(NUM_BYTES_A)
                                                + cutlass.Int32(q * NUM_BYTES_BOX1)
                                            ),
                                            tma_a1_desc.get_ptr(),
                                            (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                            ab_full.subview(n0),
                                            l2_cache_hint=EVICT_FIRST,
                                        )
                                    if cutlass.const_expr(not SFA_CP):
                                        prims.cp_async_bulk_tensor_shared_cta_global(
                                            sSFAraw.subview(n0 * cutlass.Int32(NUM_WORDS_SFA_RAW)),
                                            tma_s1_desc.get_ptr(),
                                            (cutlass.Int32(0), sf_line),
                                            ab_full.subview(n0),
                                        )
                                if cutlass.const_expr(SFA_CP):
                                    _sf1_cp(lane, n0, sf_line, c, sSFA, s1w, ab_full)
                                n0 = n0 + cutlass.Int32(1)
                            kx = kx + cutlass.Int32(C1 * KT_BYTES)
                            sf_line = sf_line + cutlass.Int32(NUM_BYTES_SFA_RAW // 128)
                    if lane == 0:
                        s_misc.store(n0, idx=0)
                    cute.arch.sync_warp()
            if cutlass.const_expr(E0_OFFLOAD):
                if warp == cutlass.Int32(W_WARP):
                    _bar_arrive(E0_BAR, 64)
            if cutlass.const_expr(B1_AFTER_TOPK):
                _bar_arrive(TOPK2_BAR, 128 + 32 * NRW)
            cute.arch.barrier(barrier_id=TOPK_BAR, number_of_threads=32 * NRW)
        if cutlass.const_expr(E0_OFFLOAD):
            if warp == cutlass.Int32(E0_WARP):
                cute.arch.barrier(barrier_id=E0_BAR, number_of_threads=64)
                if cutlass.const_expr(XSTAGE):
                    _wait(x_bar.subview(1), 0)
                if lane == 0:
                    _stamp(tdbg, bx, 56)
                n0 = cutlass.Int32(0)
                w0 = s_plan_all.load(idx=G_CAP * (NG_CAP + 1))
                ei0 = w0 & cutlass.Int32(65535)
                ei1 = w0 >> cutlass.Int32(16)
                e0go = cutlass.Int32(1)
                for k in range(_nsegs(ei0, ei1)):
                    ug, j0, j1 = _seg(ei0, ei1, k)
                    if cutlass.const_expr(WIDE_PHASE):
                        # a phase covers 8 experts, the early issue knows token 0's (slots 0..3) only
                        e0go = cutlass.select_(ug < cutlass.Int32(4 * U1), e0go, cutlass.Int32(0))
                    c = ug - ug // cutlass.Int32(U1) * cutlass.Int32(U1)
                    e = s_ids.load(idx=ug // cutlass.Int32(U1))
                    sf_line = (
                        (e * cutlass.Int32(SF1_RB) + (c >> cutlass.Int32(2)))
                        * cutlass.Int32(SF1_KA)
                        + j0 * cutlass.Int32(C1 * NUM_KB)
                    ) * cutlass.Int32(4)
                    kx = j0 * cutlass.Int32(C1 * KT_BYTES)
                    row = c * cutlass.Int32(R1)
                    je = _e0_end(j0, j1, n0, e0go)
                    for j in cutlass.range(j0, je, unroll=1):
                        if (n0 < cutlass.Int32(min(STAGES, EARLY0_N))) & (e0go != cutlass.Int32(0)):
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(
                                    ab_full.subview(n0),
                                    NUM_BYTES_A if SFA_CP else NUM_BYTES_A + NUM_BYTES_SFA_RAW,
                                )
                                for q in cutlass.range_constexpr(C1):
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        sA.subview(
                                            n0 * cutlass.Int32(NUM_BYTES_A)
                                            + cutlass.Int32(q * NUM_BYTES_BOX1)
                                        ),
                                        tma_a1_desc.get_ptr(),
                                        (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                        ab_full.subview(n0),
                                        l2_cache_hint=EVICT_FIRST,
                                    )
                                if cutlass.const_expr(not SFA_CP):
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        sSFAraw.subview(n0 * cutlass.Int32(NUM_WORDS_SFA_RAW)),
                                        tma_s1_desc.get_ptr(),
                                        (cutlass.Int32(0), sf_line),
                                        ab_full.subview(n0),
                                    )
                            if cutlass.const_expr(SFA_CP):
                                _sf1_cp(lane, n0, sf_line, c, sSFA, s1w, ab_full)
                            n0 = n0 + cutlass.Int32(1)
                        kx = kx + cutlass.Int32(C1 * KT_BYTES)
                        sf_line = sf_line + cutlass.Int32(NUM_BYTES_SFA_RAW // 128)
                if lane == 0:
                    s_misc.store(n0, idx=0)
                cute.arch.sync_warp()
                _bar_arrive(E1_BAR, 64)
        if warp == W_WARP:
            if lane == 0:
                _stamp(tdbg, bx, 20)
            valid = lane < cutlass.Int32(TOP_K * M_MAX)
            my_e = cutlass.select_(
                valid,
                s_ids.load(idx=cutlass.select_(valid, lane, cutlass.Int32(0))),
                cutlass.Int32(-1) - lane,
            )
            same = _match_any(my_e)
            leader = cute.arch.popc((same & cutlass.Int32(0) - same) - cutlass.Int32(1))
            first = valid & (lane == leader)
            bal = prims.vote_sync(4294967295, first, prims.VoteSync.BALLOT)
            rank = cute.arch.popc(bal & cutlass.Int32(cute.arch.lanemask_lt()))
            slot_l = cute.arch.shuffle_sync(rank, leader)
            for z in cutlass.range_constexpr((G_CAP * M_MAX + 31) // 32):
                if lane + cutlass.Int32(32 * z) < cutlass.Int32(G_CAP * M_MAX):
                    s_kpos.store(cutlass.Int32(-1), idx=lane + cutlass.Int32(32 * z))
            cute.arch.sync_warp()
            if cutlass.const_expr(ESR):
                # the group's slots [esr_lo, esr_hi) of the D distinct experts, renumbered from 0
                esr_d = cute.arch.popc(bal)
                esr_split = esr_d >= cutlass.Int32(ESR_MIN_D)
                esr_half = esr_d + cutlass.Int32(1) >> cutlass.Int32(1)
                esr_lo = (
                    cutlass.select_(esr_split, esr_half, cutlass.Int32(0))
                    if ESR == 2
                    else cutlass.Int32(0)
                )
                esr_hi = cutlass.select_(esr_split, esr_half, esr_d) if ESR == 1 else esr_d
                esr_own = (slot_l >= esr_lo) & (slot_l < esr_hi)
                # (row, k) positions this group adds in the combine; unsplit calls: group 1 only
                esr_add = esr_own & esr_split if ESR == 2 else esr_own
                esr_mask = prims.vote_sync(4294967295, valid & esr_add, prims.VoteSync.BALLOT)
                if first & esr_own:
                    s_el.store(my_e, idx=rank - esr_lo)
                if valid & esr_own:
                    s_kpos.store(
                        lane % cutlass.Int32(TOP_K),
                        idx=(slot_l - esr_lo) * cutlass.Int32(M_MAX) + lane // cutlass.Int32(TOP_K),
                    )
            else:
                if first:
                    s_el.store(my_e, idx=rank)
            if valid:
                if cutlass.const_expr(not ESR):
                    s_kpos.store(
                        lane % cutlass.Int32(TOP_K),
                        idx=slot_l * cutlass.Int32(M_MAX) + lane // cutlass.Int32(TOP_K),
                    )
                if bx == 0:
                    route_dbg.store(
                        my_e,
                        idx=lane // cutlass.Int32(TOP_K) * cutlass.Int32(8)
                        + lane % cutlass.Int32(TOP_K),
                    )
            if cutlass.const_expr(L2WARM):
                if bx == 0:
                    l2w.store(my_e, idx=lane)
            gcnt = cute.arch.popc(bal)
            if cutlass.const_expr(ESR):
                gcnt = esr_hi - esr_lo
                if lane == 0:
                    s_el.store(esr_mask, idx=G_CAP + 1)
            if lane == 0:
                s_el.store(gcnt, idx=G_CAP)
            if lane < cutlass.Int32(NG_CAP + 1):
                s_plan.store(s_plan_all.load(idx=gcnt * cutlass.Int32(NG_CAP + 1) + lane), idx=lane)
            cute.arch.sync_warp()
            if cutlass.const_expr(B2IMG):
                if (bx == 0) & (lane < cutlass.Int32(NG_CAP)):
                    nh = gcnt - lane * cutlass.Int32(4)
                    nh = cutlass.select_(nh > cutlass.Int32(4), cutlass.Int32(4), nh)
                    nh = cutlass.select_(nh < cutlass.Int32(0), cutlass.Int32(0), nh)
                    pad = cutlass.Int32(CNT_PER_CALL) - nh * cutlass.Int32(UNITS_ROW)
                    if pad > cutlass.Int32(0):
                        _red_release_add(
                            b2cnt.subview(lane * cutlass.Int32(8)).data_ptr().toint(), pad
                        )
                cute.arch.sync_warp()
            if lane == 0:
                _stamp(tdbg, bx, 24)
            cute.arch.sync_warp()
            _bar_arrive(ROUTE_BAR, THREADS)
        if warp < 4:
            if cutlass.const_expr(B1_AFTER_TOPK):
                cute.arch.barrier(barrier_id=TOPK2_BAR, number_of_threads=128 + 32 * NRW)
            if cutlass.const_expr(FUSED_ROUTER):
                if tidx == 0:
                    _stamp(tdbg, bx, 57)
                if cutlass.const_expr(XSTAGE):
                    if cutlass.const_expr(B1_XWAIT):
                        _wait(x_bar.subview(0), 0)
                    if tidx == 0:
                        _stamp(tdbg, bx, 58)
                    xs32 = cutlass.Array(
                        s_big.data_ptr(0),
                        shape=(M_MAX * H // 2,),
                        dtype=cutlass.Int32,
                        alignment=16,
                    )
                    if cutlass.const_expr(B1WIDE):
                        _b1_take(tidx, THREADS, xs32, sfsc, sB1, s_xsf, xsf32)
                        cute.arch.barrier(barrier_id=B1W_BAR, number_of_threads=THREADS)
                        _sfb1_to_tmem(warp, lane, base_row, base_col, s_xsf, b1_ready)
                    if cutlass.const_expr(not B1WIDE):
                        _build_b1_fused(
                            tidx, warp, lane, base_row, base_col, xs32, sfsc, sB1, s_xsf, b1_ready
                        )
                    if cutlass.const_expr(XSTAGE_X and not B1_XWAIT):
                        # b1img 2: B1 did not read the staged x; the ring is released only once it landed
                        _wait(x_bar.subview(0), 0)
                    prims.mbarrier_arrive(x_bar.subview(1))
                else:
                    _build_b1_fused(
                        tidx, warp, lane, base_row, base_col, xb32, sfsc, sB1, s_xsf, b1_ready
                    )
                if tidx == 0:
                    _stamp(tdbg, bx, 23)
            else:
                _build_b1(tidx, warp, lane, base_row, base_col, x32, xsf32, sB1, b1_ready)
        if warp != W_WARP:
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=ROUTE_BAR, number_of_threads=THREADS)
        if cutlass.const_expr(EARLY_EPOCH):
            if tidx == 0:
                epochs.store(ep + cutlass.Int32(1), idx=bx)
        if tidx == 0:
            _stamp(tdbg, bx, 2)
            if cutlass.const_expr(TIMING):
                tdbg.store(
                    cutlass.Int64(s_el.load(idx=G_CAP)),
                    idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(28),
                )
        g_n = s_el.load(idx=G_CAP)
        ng = g_n + cutlass.Int32(3) >> cutlass.Int32(2)
        pr2 = s_plan.load(idx=NG_CAP)
        blk0 = pr2 & cutlass.Int32(65535)
        nb = pr2 >> cutlass.Int32(16)
        if warp == W_WARP:
            if cutlass.const_expr(XSTAGE):
                _wait(x_bar.subview(1), 0)
            stage = cutlass.Int32(0)
            phase = cutlass.Int32(1)
            skip = cutlass.Int32(0)
            if cutlass.const_expr(E0_OFFLOAD):
                cute.arch.barrier(barrier_id=E1_BAR, number_of_threads=64)
            if cutlass.const_expr(EARLY0):
                skip = s_misc.load(idx=0)
                stage = cutlass.select_(skip == cutlass.Int32(STAGES), cutlass.Int32(0), skip)
                phase = cutlass.select_(
                    skip == cutlass.Int32(STAGES), cutlass.Int32(0), cutlass.Int32(1)
                )
            for q in range(ng + cutlass.Int32(LAG) + _lfe_on(ng)):
                p, p2 = _sched(q, ng)
                if _fc1_step(p, ng):
                    pe = _fc1_entry(p)
                    i0, i1 = _plan_range(s_plan, pe)
                    for k in range(_nsegs(i0, i1)):
                        ug, j0, j1 = _seg(i0, i1, k)
                        slot = pe * cutlass.Int32(4 * GW) + ug // cutlass.Int32(U1)
                        c = ug - ug // cutlass.Int32(U1) * cutlass.Int32(U1)
                        e = s_el.load(idx=slot)
                        sf_line = (
                            (e * cutlass.Int32(SF1_RB) + (c >> cutlass.Int32(2)))
                            * cutlass.Int32(SF1_KA)
                            + j0 * cutlass.Int32(C1 * NUM_KB)
                        ) * cutlass.Int32(4)
                        kx = j0 * cutlass.Int32(C1 * KT_BYTES)
                        row = c * cutlass.Int32(R1)
                        for j in cutlass.range(j0, j1, unroll=1):
                            if skip > cutlass.Int32(0):
                                skip = skip - cutlass.Int32(1)
                            else:
                                _waitd(ab_empty.subview(stage), phase, tdbg, 1)
                                if prims.elect_sync():
                                    prims.mbarrier_arrive_expect_tx(
                                        ab_full.subview(stage),
                                        NUM_BYTES_A if SFA_CP else NUM_BYTES_A + NUM_BYTES_SFA_RAW,
                                    )
                                    for q in cutlass.range_constexpr(C1):
                                        prims.cp_async_bulk_tensor_shared_cta_global(
                                            sA.subview(
                                                stage * cutlass.Int32(NUM_BYTES_A)
                                                + cutlass.Int32(q * NUM_BYTES_BOX1)
                                            ),
                                            tma_a1_desc.get_ptr(),
                                            (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                            ab_full.subview(stage),
                                            l2_cache_hint=EVICT_FIRST,
                                        )
                                    if cutlass.const_expr(not SFA_CP):
                                        prims.cp_async_bulk_tensor_shared_cta_global(
                                            sSFAraw.subview(
                                                stage * cutlass.Int32(NUM_WORDS_SFA_RAW)
                                            ),
                                            tma_s1_desc.get_ptr(),
                                            (cutlass.Int32(0), sf_line),
                                            ab_full.subview(stage),
                                        )
                                if cutlass.const_expr(SFA_CP):
                                    _sf1_cp(lane, stage, sf_line, c, sSFA, s1w, ab_full)
                                stage, phase = _adv(stage, phase)
                            kx = kx + cutlass.Int32(C1 * KT_BYTES)
                            sf_line = sf_line + cutlass.Int32(NUM_BYTES_SFA_RAW // 128)
                if p2 >= cutlass.Int32(LAG):
                    g = p2 - cutlass.Int32(LAG)
                    n_here = g_n - g * cutlass.Int32(4)
                    n_here = cutlass.select_(n_here > cutlass.Int32(4), cutlass.Int32(4), n_here)
                    for bb in range(nb):
                        blk = blk0 + bb
                        for t2 in cutlass.range_constexpr(KT2):
                            _waitd(ab_empty.subview(stage), phase, tdbg, 2)
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(
                                    ab_full.subview(stage),
                                    n_here
                                    * cutlass.Int32(
                                        NUM_BYTES_BOX1
                                        if SFA_CP
                                        else NUM_BYTES_BOX1 + NUM_BYTES_SFA_RAW // 4
                                    ),
                                )
                                for jj in cutlass.range_constexpr(4):
                                    if cutlass.Int32(jj) < n_here:
                                        e = s_el.load(idx=g * cutlass.Int32(4) + cutlass.Int32(jj))
                                        prims.cp_async_bulk_tensor_shared_cta_global(
                                            sA.subview(
                                                stage * cutlass.Int32(NUM_BYTES_A)
                                                + cutlass.Int32(jj * NUM_BYTES_BOX1)
                                            ),
                                            tma_a2_desc.get_ptr(),
                                            (
                                                cutlass.Int32(t2 * KT_BYTES),
                                                blk * cutlass.Int32(R2),
                                                e,
                                            ),
                                            ab_full.subview(stage),
                                            l2_cache_hint=EVICT_FIRST,
                                        )
                                        if cutlass.const_expr(not SFA_CP):
                                            prims.cp_async_bulk_tensor_shared_cta_global(
                                                sSFAraw.subview(
                                                    stage * cutlass.Int32(NUM_WORDS_SFA_RAW)
                                                    + cutlass.Int32(jj * NUM_WORDS_SFA_RAW // 4)
                                                ),
                                                tma_s2_desc.get_ptr(),
                                                (
                                                    cutlass.Int32(0),
                                                    (
                                                        (
                                                            e * cutlass.Int32(SF2_RB)
                                                            + (blk >> cutlass.Int32(2))
                                                        )
                                                        * cutlass.Int32(SF2_KA)
                                                        + cutlass.Int32(4 * t2)
                                                    )
                                                    * cutlass.Int32(4),
                                                ),
                                                ab_full.subview(stage),
                                            )
                            if cutlass.const_expr(SFA_CP):
                                _sf2_cp(lane, stage, g, blk, t2, n_here, s_el, sSFA, s2w, ab_full)
                            stage, phase = _adv(stage, phase)
            if lane == 0:
                _stamp(tdbg, bx, 3)
            if cutlass.const_expr(TAIL_TRIGGER):
                if ar_on:
                    cute.arch.griddepcontrol_launch_dependents()
        if (warp == S_WARP) & cutlass.Boolean(not SFA_CP):
            s2t_shape, s2t_mc = prims.S2TCopyMode.S2T_32x128b_WARPX4
            stage = cutlass.Int32(0)
            phase = cutlass.Int32(0)
            for p in range(ng + cutlass.Int32(LAG)):
                i0 = cutlass.Int32(0)
                i1 = cutlass.Int32(0)
                for part in cutlass.range_constexpr(2):
                    cnt = cutlass.Int32(0)
                    m1 = cutlass.Int32(0)
                    nk = cutlass.Int32(0)
                    if cutlass.const_expr(part == 0):
                        if p < ng:
                            i0, i1 = _plan_range(s_plan, p)
                            nk = _nsegs(i0, i1)
                    elif p >= cutlass.Int32(LAG):
                        nk = nb
                    for k in range(nk):
                        if cutlass.const_expr(part == 0):
                            ug, j0, j1 = _seg(i0, i1, k)
                            m1 = ug - ug // cutlass.Int32(U1) * cutlass.Int32(U1) & cutlass.Int32(3)
                            cnt = j1 - j0
                        else:
                            m1 = blk0 + k & cutlass.Int32(3)
                            cnt = cutlass.Int32(KT2)
                        for _j in cutlass.range(cnt, unroll=1):
                            _waitd(ab_full.subview(stage), phase, tdbg, 3)
                            raw0 = (
                                stage * cutlass.Int32(NUM_WORDS_SFA_RAW)
                                + lane * cutlass.Int32(4)
                                + m1
                            )
                            dst0 = stage * cutlass.Int32(NUM_WORDS_SFA) + lane * cutlass.Int32(4)
                            for kb in cutlass.range_constexpr(NUM_KB):
                                w0 = sSFAraw.load(idx=raw0 + cutlass.Int32((0 * 4 + kb) * 128))
                                w1 = sSFAraw.load(idx=raw0 + cutlass.Int32((1 * 4 + kb) * 128))
                                w2 = sSFAraw.load(idx=raw0 + cutlass.Int32((2 * 4 + kb) * 128))
                                w3 = sSFAraw.load(idx=raw0 + cutlass.Int32((3 * 4 + kb) * 128))
                                sSFA.store(
                                    (
                                        cutlass.Int32(w0),
                                        cutlass.Int32(w1),
                                        cutlass.Int32(w2),
                                        cutlass.Int32(w3),
                                    ),
                                    idx=dst0 + cutlass.Int32(kb * 128),
                                    alignment=16,
                                )
                            prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
                            cute.arch.sync_warp()
                            if prims.elect_sync():
                                sd0 = prims.Tcgen05SmemDesc.build(
                                    sSFA.subview(stage * cutlass.Int32(NUM_WORDS_SFA)),
                                    leading_byte_offset=16,
                                    stride_byte_offset=128,
                                    base_offset=0,
                                    layout=0,
                                )
                                for kb in cutlass.range_constexpr(NUM_KB):
                                    prims.tcgen05_cp(
                                        s2t_shape,
                                        _tptr(
                                            base_row,
                                            base_col
                                            + SFA1_COL
                                            + stage * cutlass.Int32(16)
                                            + kb * 4,
                                        ),
                                        sd0 + (kb * 512 >> 4),
                                        multicast=s2t_mc,
                                    )
                                prims.tcgen05_commit(sfa_ready.subview(stage))
                            stage, phase = _adv(stage, phase)
        if cutlass.const_expr(B2IMG):
            if warp == cutlass.Int32(S_WARP):
                for p in range(ng):
                    i0, i1 = _plan_range(s_plan, p)
                    n_done = cutlass.Int32(0)
                    for k in range(_nsegs(i0, i1)):
                        ug, j0, j1 = _seg(i0, i1, k)
                        n_done = n_done + cutlass.select_(
                            (j0 != cutlass.Int32(0)) | (j1 == cutlass.Int32(S1)),
                            cutlass.Int32(1),
                            cutlass.Int32(0),
                        )
                    _wait(
                        fc1_done.subview(p & cutlass.Int32(NFD - 1)),
                        p >> cutlass.Int32(FD_SH) & cutlass.Int32(1),
                    )
                    if cutlass.const_expr(B2_DLY > 0):
                        t0d = _gtime()
                        dl = cutlass.Int64(
                            (
                                bx * cutlass.Int32(37) + p * cutlass.Int32(11) + ep
                                & cutlass.Int32(63)
                            )
                            * cutlass.Int32(B2_DLY // 64)
                        )
                        while _gtime() - t0d < dl:
                            pass
                    if (lane == 0) & (n_done > cutlass.Int32(0)):
                        _fence_proxy_async_global()
                        _red_release_add(
                            b2cnt.subview(p * cutlass.Int32(8)).data_ptr().toint(), n_done
                        )
                    cute.arch.sync_warp()
            if warp == cutlass.Int32(X_WARP):
                s2t_shape, s2t_mc = prims.S2TCopyMode.S2T_32x128b_WARPX4
                cnt_target = (ep + cutlass.Int32(1)) * cutlass.Int32(CNT_PER_CALL)
                for g in range(ng):
                    buf = g & cutlass.Int32(1)
                    if g >= cutlass.Int32(2):
                        _waitd(
                            b2_free.subview(buf),
                            (g >> cutlass.Int32(1)) - cutlass.Int32(1) & cutlass.Int32(1),
                            tdbg,
                            101,
                        )
                    if lane == 0:
                        _stamp(tdbg, bx, 29)
                    caddr = b2cnt.subview(g * cutlass.Int32(8)).data_ptr().toint()
                    if lane == 0:
                        cv = _ld_acquire_u32(caddr)
                        while cv - cnt_target < cutlass.Int32(0):
                            _nanosleep(B2IMG_NS)
                            cv = _ld_acquire_u32(caddr)
                        _fence_proxy_async_global()
                        prims.mbarrier_arrive_expect_tx(img_bar.subview(buf), IMG_BYTES)
                        prims.cp_async_bulk_shared_cluster_global(
                            sB2.subview(buf * cutlass.Int32(IMG_B2)),
                            img32.subview(g * cutlass.Int32(IMG_BYTES // 4)),
                            img_bar.subview(buf),
                            IMG_B2,
                        )
                        prims.cp_async_bulk_shared_cluster_global(
                            sSFB2.subview(buf * cutlass.Int32(IMG_SF // 4)),
                            img32.subview(
                                g * cutlass.Int32(IMG_BYTES // 4) + cutlass.Int32(IMG_B2 // 4)
                            ),
                            img_bar.subview(buf),
                            IMG_SF,
                        )
                    cute.arch.sync_warp()
                    _waitd(
                        img_bar.subview(buf), g >> cutlass.Int32(1) & cutlass.Int32(1), tdbg, 108
                    )
                    if prims.elect_sync():
                        sd0 = prims.Tcgen05SmemDesc.build(
                            sSFB2.subview(0),
                            leading_byte_offset=16,
                            stride_byte_offset=128,
                            base_offset=0,
                            layout=0,
                        )
                        for a in cutlass.range_constexpr(KT2 * NUM_KB):
                            prims.tcgen05_cp(
                                s2t_shape,
                                _tptr(
                                    base_row,
                                    base_col
                                    + SFB2_COL
                                    + buf * cutlass.Int32(KT2 * NUM_KB * 4)
                                    + a * 4,
                                ),
                                sd0
                                + cutlass.Int64(
                                    (buf * cutlass.Int32(KT2 * NUM_KB) + cutlass.Int32(a))
                                    * cutlass.Int32(512 >> 4)
                                ),
                                multicast=s2t_mc,
                            )
                        prims.tcgen05_commit(b2_ready.subview(buf))
                    cute.arch.sync_warp()
                    if lane == 0:
                        _stamp(tdbg, bx, 25)
        if ((warp == X_WARP) | (warp >= cutlass.Int32(8))) & cutlass.Boolean(not B2IMG):
            xi = cutlass.select_(
                warp == cutlass.Int32(X_WARP), cutlass.Int32(0), warp - cutlass.Int32(7)
            )
            if cutlass.const_expr(G_CAP > TOP_K):
                if (bx == 0) & (xi == cutlass.Int32(0)):
                    for i in range(
                        g_n * cutlass.Int32(M_MAX * UNITS_ROW) + lane,
                        cutlass.Int32(G_CAP * M_MAX * UNITS_ROW),
                        32,
                    ):
                        for rr in cutlass.range_constexpr(HB_REPL):
                            hbuf32.store(
                                (
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                ),
                                idx=i * cutlass.Int32(4)
                                + (cutlass.Int32(rr * HB_STRIDE) if rr else 0),
                                alignment=16,
                            )
            s2t_shape, s2t_mc = prims.S2TCopyMode.S2T_32x128b_WARPX4
            sSFB2_8 = cutlass.Array(
                sSFB2.data_ptr(0), shape=(2 * KT2 * NUM_KB * 512,), dtype=cutlass.Int8, alignment=16
            )
            sB2_32 = cutlass.Array(
                sB2.data_ptr(0),
                shape=(2 * KT2 * NUM_BYTES_B2 // 4,),
                dtype=cutlass.Int32,
                alignment=16,
            )
            nrec_cap = 4 * M_MAX * UNITS_ROW
            hb_off = cutlass.Int32(0)
            if cutlass.const_expr(HB_REPL > 1):
                hb_off = bx % cutlass.Int32(HB_REPL) * cutlass.Int32(HB_STRIDE)
            NZ = (nrec_cap + 32 * XW - 1) // (32 * XW)
            for g in range(ng):
                buf = g & cutlass.Int32(1)
                if g >= cutlass.Int32(2):
                    _waitd(
                        b2_free.subview(buf),
                        (g >> cutlass.Int32(1)) - cutlass.Int32(1) & cutlass.Int32(1),
                        tdbg,
                        101,
                    )
                _waitd(
                    fc1_done.subview(g & cutlass.Int32(NFD - 1)),
                    g >> cutlass.Int32(FD_SH) & cutlass.Int32(1),
                    tdbg,
                    4,
                )
                if cutlass.const_expr(TIMING):
                    if (lane == 0) & (xi == cutlass.Int32(0)) & (g < cutlass.Int32(8)):
                        tdbg.store(
                            _gtime(), idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(32) + g
                        )
                n_here = g_n - g * cutlass.Int32(4)
                n_here = cutlass.select_(n_here > cutlass.Int32(4), cutlass.Int32(4), n_here)
                nrec = n_here * cutlass.Int32(M_MAX * UNITS_ROW)
                if cutlass.const_expr(VPOLL):
                    # this warp's list of the group's used B rows (lane = j M + t uses (slot 4 g + j, token t))
                    l_ok = lane < cutlass.Int32(4 * M_MAX)
                    kpv = s_kpos.load(
                        idx=cutlass.select_(
                            l_ok, g * cutlass.Int32(4 * M_MAX) + lane, cutlass.Int32(0)
                        )
                    )
                    vok = l_ok & (kpv >= cutlass.Int32(0))
                    vbal = prims.vote_sync(4294967295, vok, prims.VoteSync.BALLOT)
                    if vok:
                        s_vrow.store(
                            lane,
                            idx=xi * cutlass.Int32(32)
                            + cute.arch.popc(vbal & cutlass.Int32(cute.arch.lanemask_lt())),
                        )
                    cute.arch.sync_warp()
                    nrec = cute.arch.popc(vbal) * cutlass.Int32(UNITS_ROW)
                rec0 = g * cutlass.Int32(4 * M_MAX * UNITS_ROW)
                done = cutlass.Int32(0)
                rspin = cutlass.Int32(0)
                if (lane == 0) & (xi == cutlass.Int32(0)):
                    _stamp(tdbg, bx, 29)
                npoll = cutlass.Int32(0)
                got = [[cutlass.Int32(0) for _ in range(3)] for _ in range(NZ)]
                while done == cutlass.Int32(0):
                    ok = cutlass.Boolean(True)
                    for z in cutlass.range_constexpr(NZ):
                        qi = lane + cutlass.Int32(32 * XW * z) + cutlass.Int32(32) * xi
                        if qi < nrec:
                            v4 = prims.load_ext(
                                hbuf32.subview(
                                    (rec0 + _vrec(qi, xi, s_vrow)) * cutlass.Int32(4)
                                    + (hb_off if HB_REPL > 1 else 0)
                                ),
                                dtype=cutlass.Int32,
                                count=4,
                                order="relaxed",
                                scope="gpu",
                            )
                            for wq in cutlass.range_constexpr(3):
                                got[z][wq] = cutlass.Int32(v4[wq])
                            ok = ok & (
                                (got[z][0] ^ tagv | got[z][1] ^ tagv | got[z][2] ^ tagv)
                                & cutlass.Int32(-16777216)
                                == cutlass.Int32(0)
                            )
                    npoll = npoll + cutlass.Int32(1)
                    if prims.vote_sync(4294967295, ok, prims.VoteSync.BALLOT) == cutlass.Int32(-1):
                        done = cutlass.Int32(1)
                    else:
                        _nanosleep(B2_POLL_NS)
                        if cutlass.const_expr(HANG_DBG):
                            rspin = rspin + cutlass.Int32(1)
                            if rspin > cutlass.Int32(1 << 14):
                                done = cutlass.Int32(1)
                                tdbg.store(
                                    cutlass.Int64(200),
                                    idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(24) + warp,
                                )
                for z in cutlass.range_constexpr(NZ):
                    qi = lane + cutlass.Int32(32 * XW * z) + cutlass.Int32(32) * xi
                    if qi < nrec:
                        w0, w1, w2 = (got[z][0], got[z][1], got[z][2])
                        rqz = _vrec(qi, xi, s_vrow)
                        rr = rqz // cutlass.Int32(UNITS_ROW)
                        c = rqz - rr * cutlass.Int32(UNITS_ROW)
                        t2 = c >> cutlass.Int32(4)
                        cc = c >> cutlass.Int32(1) & cutlass.Int32(7)
                        lo = w0 & cutlass.Int32(16777215) | w1 << cutlass.Int32(24)
                        hi = w1 >> cutlass.Int32(8) & cutlass.Int32(65535) | (
                            w2 & cutlass.Int32(65535)
                        ) << cutlass.Int32(16)
                        sB2_32.store(
                            (lo, hi),
                            idx=(
                                (buf * cutlass.Int32(KT2) + t2) * cutlass.Int32(NUM_BYTES_B2)
                                + rr * cutlass.Int32(KT_BYTES)
                                + (cc ^ rr & cutlass.Int32(7)) * cutlass.Int32(16)
                                + (c & cutlass.Int32(1)) * cutlass.Int32(8)
                            )
                            // cutlass.Int32(4),
                            alignment=8,
                        )
                        sSFB2_8.store(
                            cutlass.Int8(w2 >> cutlass.Int32(16) & cutlass.Int32(255)),
                            idx=(
                                (
                                    (buf * cutlass.Int32(KT2) + t2) * cutlass.Int32(NUM_KB)
                                    + ((c & cutlass.Int32(15)) >> cutlass.Int32(2))
                                )
                                * cutlass.Int32(128)
                                + rr * cutlass.Int32(4)
                            )
                            * cutlass.Int32(4)
                            + (c & cutlass.Int32(3)),
                        )
                prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
                if cutlass.const_expr(XW > 1):
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=B2_BAR, number_of_threads=32 * XW)
                cute.arch.sync_warp()
                if (xi == cutlass.Int32(0)) & prims.elect_sync():
                    sd0 = prims.Tcgen05SmemDesc.build(
                        sSFB2.subview(0),
                        leading_byte_offset=16,
                        stride_byte_offset=128,
                        base_offset=0,
                        layout=0,
                    )
                    for a in cutlass.range_constexpr(KT2 * NUM_KB):
                        prims.tcgen05_cp(
                            s2t_shape,
                            _tptr(
                                base_row,
                                base_col + SFB2_COL + buf * cutlass.Int32(KT2 * NUM_KB * 4) + a * 4,
                            ),
                            sd0
                            + cutlass.Int64(
                                (buf * cutlass.Int32(KT2 * NUM_KB) + cutlass.Int32(a))
                                * cutlass.Int32(512 >> 4)
                            ),
                            multicast=s2t_mc,
                        )
                    prims.tcgen05_commit(b2_ready.subview(buf))
                if (lane == 0) & (xi == cutlass.Int32(0)):
                    _stamp(tdbg, bx, 25)
                    if cutlass.const_expr(TIMING):
                        if g < cutlass.Int32(8):
                            tdbg.store(
                                _gtime(), idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(11) + g
                            )
                    if cutlass.const_expr(TIMING):
                        tdbg.store(
                            cutlass.Int64(npoll),
                            idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(30),
                        )
        if warp == MMA_WARP:
            idesc1 = prims.Tcgen05MxOmmaInstrDesc.build(
                a_dtype=cutlass.Float4E2M1FN,
                b_dtype=cutlass.Float4E2M1FN,
                scale_format=0,
                n_dim=N1,
                m_dim=MMA_M,
                sparsity_version=0,
            )
            idesc2 = prims.Tcgen05MxOmmaInstrDesc.build(
                a_dtype=cutlass.Float4E2M1FN,
                b_dtype=cutlass.Float4E2M1FN,
                scale_format=0,
                n_dim=N2,
                m_dim=MMA_M,
                sparsity_version=0,
            )
            desc_a0 = prims.Tcgen05SmemDesc.build(
                sA.subview(0),
                leading_byte_offset=16,
                stride_byte_offset=1024,
                base_offset=0,
                layout=2,
            )
            desc_b10 = prims.Tcgen05SmemDesc.build(
                sB1.subview(0),
                leading_byte_offset=16,
                stride_byte_offset=1024,
                base_offset=0,
                layout=2,
            )
            desc_b20 = prims.Tcgen05SmemDesc.build(
                sB2.subview(0),
                leading_byte_offset=16,
                stride_byte_offset=1024,
                base_offset=0,
                layout=2,
            )
            tcol = base_row << 16 | base_col
            _waitd(b1_ready, 0, tdbg, 5)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            stage = cutlass.Int32(0)
            phase = cutlass.Int32(0)
            k1 = cutlass.Int32(0)
            k2 = cutlass.Int32(0)
            acc_b2 = cutlass.Int64(0)
            acc_sf = cutlass.Int64(0)
            for q in range(ng + cutlass.Int32(LAG) + _lfe_on(ng)):
                p, p2 = _sched(q, ng)
                if _fc1_step(p, ng):
                    pe = _fc1_entry(p)
                    i0, i1 = _plan_range(s_plan, pe)
                    jsw = _split_word(s_plan, pe)
                    sk = cutlass.Int32(0)
                    sh = cutlass.Int32(0)
                    for k in range(_npieces(i0, i1, jsw)):
                        ug, j0, j1, sk, sh = _piece(i0, i1, jsw, k, sk, sh)
                        ab = k1 & cutlass.Int32(1)
                        _waitd(
                            acc_empty.subview(ab),
                            k1 >> cutlass.Int32(1) & cutlass.Int32(1) ^ cutlass.Int32(1),
                            tdbg,
                            102,
                        )
                        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        acc_ptr = cutlass.inttoptr(
                            tcol + ACC1_COL + ab * cutlass.Int32(N1), 6, cutlass.Float32
                        )
                        for j in cutlass.range(j0, j1, unroll=1):
                            tw0 = _gtime() if cutlass.const_expr(TIMING) else cutlass.Int64(0)
                            if cutlass.const_expr(SFA_CP):
                                _waitd(ab_full.subview(stage), phase, tdbg, 6)
                                prims.fence_proxy(
                                    "async_shared", space=prims.SharedSpace.shared_cta
                                )
                            else:
                                _waitd(sfa_ready.subview(stage), phase, tdbg, 6)
                            if cutlass.const_expr(TIMING):
                                acc_sf = acc_sf + (_gtime() - tw0)
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                            da = desc_a0 + cutlass.Int64(stage * cutlass.Int32(NUM_BYTES_A >> 4))
                            db = desc_b10 + cutlass.Int64(j * cutlass.Int32(NUM_BYTES_B1 >> 4))
                            sfa_c = tcol + SFA1_COL + stage * cutlass.Int32(16)
                            sfb_c = tcol + SFB1_COL + j * cutlass.Int32(NUM_KB * 4)
                            if prims.elect_sync():
                                if cutlass.const_expr(SFA_CP):
                                    _sfa_to_tmem(sSFA, stage, base_row, base_col)
                                for kb in cutlass.range_constexpr(NUM_KB):
                                    prims.tcgen05_mma_block_scale(
                                        prims.MMABlockScaleKind.MXF4NVF4,
                                        prims.CTAGroup.CTA_1,
                                        acc_ptr,
                                        da + INC_K * kb,
                                        db + INC_K * kb,
                                        idesc1,
                                        (j > j0) | cutlass.Boolean(kb > 0),
                                        cutlass.inttoptr(sfa_c + kb * 4, 6, cutlass.Int32),
                                        cutlass.inttoptr(sfb_c + kb * 4, 6, cutlass.Int32),
                                        scale_vec_size=prims.Tcgen05MMABlockScale.BLOCK16,
                                    )
                                prims.tcgen05_commit(ab_empty.subview(stage))
                            stage, phase = _adv(stage, phase)
                        if prims.elect_sync():
                            prims.tcgen05_commit(acc_full.subview(ab))
                        k1 = k1 + cutlass.Int32(1)
                if p2 >= cutlass.Int32(LAG):
                    g = p2 - cutlass.Int32(LAG)
                    buf = g & cutlass.Int32(1)
                    tw2 = _gtime() if cutlass.const_expr(TIMING) else cutlass.Int64(0)
                    _waitd(
                        b2_ready.subview(buf), g >> cutlass.Int32(1) & cutlass.Int32(1), tdbg, 103
                    )
                    if cutlass.const_expr(TIMING):
                        acc_b2 = acc_b2 + (_gtime() - tw2)
                        if (lane == 0) & (g == ng - cutlass.Int32(1)):
                            _stamp(tdbg, bx, 4)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    for bb in range(nb):
                        a2 = k2 & cutlass.Int32(1)
                        _waitd(
                            acc2_empty.subview(a2),
                            k2 >> cutlass.Int32(1) & cutlass.Int32(1) ^ cutlass.Int32(1),
                            tdbg,
                            104,
                        )
                        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        acc2_ptr = cutlass.inttoptr(
                            tcol + ACC2_COL + a2 * cutlass.Int32(N2), 6, cutlass.Float32
                        )
                        for t2 in cutlass.range_constexpr(KT2):
                            tw1 = _gtime() if cutlass.const_expr(TIMING) else cutlass.Int64(0)
                            if cutlass.const_expr(SFA_CP):
                                _waitd(ab_full.subview(stage), phase, tdbg, 7)
                                prims.fence_proxy(
                                    "async_shared", space=prims.SharedSpace.shared_cta
                                )
                            else:
                                _waitd(sfa_ready.subview(stage), phase, tdbg, 7)
                            if cutlass.const_expr(TIMING):
                                acc_sf = acc_sf + (_gtime() - tw1)
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                            da = desc_a0 + cutlass.Int64(stage * cutlass.Int32(NUM_BYTES_A >> 4))
                            db = desc_b20 + cutlass.Int64(
                                (buf * cutlass.Int32(KT2) + cutlass.Int32(t2))
                                * cutlass.Int32(NUM_BYTES_B2 >> 4)
                            )
                            sfa_c = tcol + SFA1_COL + stage * cutlass.Int32(16)
                            sfb_c = (
                                tcol
                                + SFB2_COL
                                + buf * cutlass.Int32(KT2 * NUM_KB * 4)
                                + cutlass.Int32(t2 * NUM_KB * 4)
                            )
                            if prims.elect_sync():
                                if cutlass.const_expr(SFA_CP):
                                    _sfa_to_tmem(sSFA, stage, base_row, base_col)
                                for kb in cutlass.range_constexpr(_nkb2(t2)):
                                    prims.tcgen05_mma_block_scale(
                                        prims.MMABlockScaleKind.MXF4NVF4,
                                        prims.CTAGroup.CTA_1,
                                        acc2_ptr,
                                        da + INC_K * kb,
                                        db + INC_K * kb,
                                        idesc2,
                                        cutlass.Boolean(t2 > 0 or kb > 0),
                                        cutlass.inttoptr(sfa_c + kb * 4, 6, cutlass.Int32),
                                        cutlass.inttoptr(sfb_c + kb * 4, 6, cutlass.Int32),
                                        scale_vec_size=prims.Tcgen05MMABlockScale.BLOCK16,
                                    )
                                prims.tcgen05_commit(ab_empty.subview(stage))
                            stage, phase = _adv(stage, phase)
                        if prims.elect_sync():
                            prims.tcgen05_commit(acc2_full.subview(a2))
                        k2 = k2 + cutlass.Int32(1)
            if cutlass.const_expr(TIMING):
                if lane == 0:
                    tdbg.store(acc_b2, idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(26))
                    tdbg.store(acc_sf, idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(27))
        if warp < 4:
            row_w = base_row + warp * 32
            for r in cutlass.range_constexpr((6 * G_CAP + EPI_THREADS - 1) // EPI_THREADS):
                qi = tidx + cutlass.Int32(r * EPI_THREADS)
                sl_e = qi // cutlass.Int32(6)
                if (qi < cutlass.Int32(6 * G_CAP)) & (sl_e < g_n):
                    fld = qi - sl_e * cutlass.Int32(6)
                    s_esc.store(
                        cutlass.Float32(
                            escal.load(idx=fld * cutlass.Int32(E_LOCAL) + s_el.load(idx=sl_e))
                        ),
                        idx=sl_e * cutlass.Int32(8) + fld,
                    )
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
            k1 = cutlass.Int32(0)
            k2 = cutlass.Int32(0)
            SH_ADD = SHARED
            wys = [cutlass.Int32(0) for _ in range(NB2_CAP * M_MAX // 4 + 1)]
            vh = [cutlass.Float32(0.0) for _ in range((M_MAX + 3) // 4)]
            pars = [cutlass.Int32(0) for _ in range(NB2_CAP * M_MAX // 4 + 1)]
            ard = (cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0))
            for q in range(ng + cutlass.Int32(LAG) + _lfe_on(ng)):
                p, p2 = _sched(q, ng)
                if cutlass.const_expr(AR_PRE):
                    if (p2 == ng + cutlass.Int32(LAG - 1)) & ar_on:
                        ard = tuple(
                            (
                                cutlass.Int64(_ld_relaxed_u64(arp.subview(i_).data_ptr().toint()))
                                for i_ in (1, 3, 4, 5)
                            )
                        )
                        for bt in cutlass.range_constexpr((NB2_CAP * M_MAX + 3) // 4):
                            f_pair = warp + cutlass.Int32(bt * 4)
                            f_bb = f_pair // cutlass.Int32(M_MAX)
                            f_t = f_pair - f_bb * cutlass.Int32(M_MAX)
                            f_cl = cutlass.select_(
                                f_bb < nb, (blk0 + f_bb) * cutlass.Int32(R2), cutlass.Int32(0)
                            )
                            pars[bt] = _ar_parity(arp, f_t, f_cl)
                if cutlass.const_expr(SH_ADD):
                    if p2 == ng + cutlass.Int32(LAG - 1):
                        for bt in cutlass.range_constexpr((NB2_CAP * M_MAX + 3) // 4):
                            f_pair = warp + cutlass.Int32(bt * 4)
                            f_bb = f_pair // cutlass.Int32(M_MAX)
                            f_t = f_pair - f_bb * cutlass.Int32(M_MAX)
                            f_ch = cutlass.select_(
                                f_bb < nb,
                                f_t * cutlass.Int32(H)
                                + (blk0 + f_bb) * cutlass.Int32(R2)
                                + cutlass.Int32(4) * (lane & cutlass.Int32(7))
                                + (lane >> cutlass.Int32(3)),
                                cutlass.Int32(0),
                            )
                            wys[bt] = _ld_relaxed_u32(dnx.subview(f_ch).data_ptr().toint())
                if _fc1_step(p, ng):
                    pe = _fc1_entry(p)
                    i0, i1 = _plan_range(s_plan, pe)
                    jsw = _split_word(s_plan, pe)
                    sk = cutlass.Int32(0)
                    sh = cutlass.Int32(0)
                    for k in range(_npieces(i0, i1, jsw)):
                        ug, j0, j1, sk, sh = _piece(i0, i1, jsw, k, sk, sh)
                        ab = k1 & cutlass.Int32(1)
                        slot = pe * cutlass.Int32(4 * GW) + ug // cutlass.Int32(U1)
                        cblk = ug - ug // cutlass.Int32(U1) * cutlass.Int32(U1)
                        unit = slot * cutlass.Int32(U1) + cblk
                        if cutlass.const_expr(KEEP_SPLITS):
                            # the unit lies wholly in this CTA's range: a split one is summed here, not exchanged
                            u_lo = ug * cutlass.Int32(S1)
                            vin = (u_lo >= i0) & (u_lo + cutlass.Int32(S1) <= i1)
                            vout = (u_lo < i0) | (u_lo + cutlass.Int32(S1) > i1)
                        if cutlass.const_expr(READER_FAST):
                            # rows warp and warp + 4 of this warp (row 1 only when M_MAX > 4); a row past M_MAX
                            # reads row 0's word and is never used
                            rv0 = warp < cutlass.Int32(M_MAX)
                            rv1 = warp + cutlass.Int32(4) < cutlass.Int32(M_MAX)
                            ra0 = (
                                partials.subview(
                                    (
                                        unit * cutlass.Int32(M_MAX)
                                        + cutlass.select_(rv0, warp, cutlass.Int32(0))
                                    )
                                    * cutlass.Int32(R1)
                                    + lane
                                )
                                .data_ptr()
                                .toint()
                            )
                            ra1 = (
                                partials.subview(
                                    (
                                        unit * cutlass.Int32(M_MAX)
                                        + cutlass.select_(
                                            rv1, warp + cutlass.Int32(4), cutlass.Int32(0)
                                        )
                                    )
                                    * cutlass.Int32(R1)
                                    + lane
                                )
                                .data_ptr()
                                .toint()
                            )
                            rq0 = cutlass.Int32(PARTIAL_EMPTY)
                            rq1 = cutlass.Int32(0)
                            if j0 != cutlass.Int32(0):
                                rq0 = _ld_relaxed_u32(ra0)
                                if cutlass.const_expr(M_MAX > 4):
                                    rq1 = _ld_relaxed_u32(ra1)
                        _waitd(
                            acc_full.subview(ab),
                            k1 >> cutlass.Int32(1) & cutlass.Int32(1),
                            tdbg,
                            105,
                        )
                        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        acc = prims.tcgen05_ld(
                            "32x32b",
                            _tptr(
                                row_w, base_col + ACC1_COL + ab * cutlass.Int32(N1), cutlass.Float32
                            ),
                            num=N1,
                        )
                        prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        prims.mbarrier_arrive(acc_empty.subview(ab))
                        pb = ab * cutlass.Int32(M_MAX * C1 * R1)
                        for t in cutlass.range_constexpr(M_MAX):
                            part = cutlass.Float32(0.0)
                            for w in cutlass.range_constexpr(4):
                                part = cutlass.select_(
                                    warp == cutlass.Int32(w), cutlass.Float32(acc[QS * w + t]), part
                                )
                            s_part.store(part, idx=pb + (t * C1 + warp) * R1 + lane)
                        cute.arch.sync_warp()
                        cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
                        if cutlass.const_expr(EPI_STRAIGHT):
                            # rows ta = warp and tb = warp + 4 (both < M_MAX = 8); per row the operations of the loop
                            # below, in its order
                            ta = warp
                            tb = warp + cutlass.Int32(4)
                            xa = _add_rn(
                                _add_rn(
                                    _add_rn(
                                        s_part.load(idx=pb + (ta * C1 + 0) * R1 + lane),
                                        s_part.load(idx=pb + (ta * C1 + 1) * R1 + lane),
                                    ),
                                    s_part.load(idx=pb + (ta * C1 + 2) * R1 + lane),
                                ),
                                s_part.load(idx=pb + (ta * C1 + 3) * R1 + lane),
                            )
                            xb = _add_rn(
                                _add_rn(
                                    _add_rn(
                                        s_part.load(idx=pb + (tb * C1 + 0) * R1 + lane),
                                        s_part.load(idx=pb + (tb * C1 + 1) * R1 + lane),
                                    ),
                                    s_part.load(idx=pb + (tb * C1 + 2) * R1 + lane),
                                ),
                                s_part.load(idx=pb + (tb * C1 + 3) * R1 + lane),
                            )
                            fin_ab = cutlass.Int32(1)
                            split_ab = (j0 != cutlass.Int32(0)) | (j1 != cutlass.Int32(S1))
                            if cutlass.const_expr(KEEP_SPLITS):
                                if vin & (j1 != cutlass.Int32(S1)):
                                    vh[0] = xa
                                    vh[1] = xb
                                    fin_ab = cutlass.Int32(0)
                                if vin & (j0 != cutlass.Int32(0)):
                                    xa = _add_rn(vh[0], xa)
                                    xb = _add_rn(vh[1], xb)
                                split_ab = split_ab & vout
                            if split_ab:
                                pa_addr = (
                                    partials.subview(
                                        (unit * cutlass.Int32(M_MAX) + ta) * cutlass.Int32(R1)
                                        + lane
                                    )
                                    .data_ptr()
                                    .toint()
                                )
                                pb_addr = (
                                    partials.subview(
                                        (unit * cutlass.Int32(M_MAX) + tb) * cutlass.Int32(R1)
                                        + lane
                                    )
                                    .data_ptr()
                                    .toint()
                                )
                                if j0 == cutlass.Int32(0):
                                    _st_relaxed_u32(pa_addr, xa.bitcast(cutlass.Int32))
                                    _st_relaxed_u32(pb_addr, xb.bitcast(cutlass.Int32))
                                    fin_ab = cutlass.Int32(0)
                                else:
                                    if cutlass.const_expr(READER_FAST):
                                        qa = rq0
                                        qb = rq1
                                    else:
                                        qa = _ld_relaxed_u32(pa_addr)
                                        qb = _ld_relaxed_u32(pb_addr)
                                    while qa == cutlass.Int32(PARTIAL_EMPTY):
                                        qa = _ld_relaxed_u32(pa_addr)
                                    _st_relaxed_u32(pa_addr, cutlass.Int32(PARTIAL_EMPTY))
                                    xa = _add_rn(qa.bitcast(cutlass.Float32), xa)
                                    cute.arch.sync_warp()
                                    while qb == cutlass.Int32(PARTIAL_EMPTY):
                                        qb = _ld_relaxed_u32(pb_addr)
                                    _st_relaxed_u32(pb_addr, cutlass.Int32(PARTIAL_EMPTY))
                                    xb = _add_rn(qb.bitcast(cutlass.Float32), xb)
                                    cute.arch.sync_warp()
                            if cutlass.const_expr(XVDUMP):
                                partials.store(
                                    xa.bitcast(cutlass.Int32),
                                    idx=(unit * cutlass.Int32(M_MAX) + ta) * cutlass.Int32(R1)
                                    + lane,
                                )
                                partials.store(
                                    xb.bitcast(cutlass.Int32),
                                    idx=(unit * cutlass.Int32(M_MAX) + tb) * cutlass.Int32(R1)
                                    + lane,
                                )
                            if fin_ab == cutlass.Int32(1):
                                ga = cute.arch.shuffle_sync_bfly(xa, 8)
                                gb = cute.arch.shuffle_sync_bfly(xb, 8)
                                up_ab = lane >> cutlass.Int32(3) & cutlass.Int32(
                                    1
                                ) == cutlass.Int32(0)
                                es_ab = slot * cutlass.Int32(8)
                                ea = s_esc.load(idx=es_ab)
                                ec = s_esc.load(idx=es_ab + cutlass.Int32(1))
                                ealpha = s_esc.load(idx=es_ab + cutlass.Int32(2))
                                ebeta = s_esc.load(idx=es_ab + cutlass.Int32(3))
                                elim = s_esc.load(idx=es_ab + cutlass.Int32(4))
                                qva, sfqa = _swiglu_quant(
                                    xa, ga, up_ab, ea, ec, ealpha, ebeta, elim
                                )
                                qvb, sfqb = _swiglu_quant(
                                    xb, gb, up_ab, ea, ec, ealpha, ebeta, elim
                                )
                                bya = _e2m1x2(cute.arch.shuffle_sync_down(qva, 16), qva)
                                byb = _e2m1x2(cute.arch.shuffle_sync_down(qvb, 16), qvb)
                                bta = [
                                    cute.arch.shuffle_sync(bya, i) & cutlass.Int32(255)
                                    for i in range(8)
                                ]
                                btb = [
                                    cute.arch.shuffle_sync(byb, i) & cutlass.Int32(255)
                                    for i in range(8)
                                ]
                                for rt, rb, rs in ((ta, bta, sfqa), (tb, btb, sfqb)):
                                    rcw0 = (
                                        rb[0]
                                        | rb[1] << cutlass.Int32(8)
                                        | rb[2] << cutlass.Int32(16)
                                        | tagv
                                    )
                                    rcw1 = (
                                        rb[3]
                                        | rb[4] << cutlass.Int32(8)
                                        | rb[5] << cutlass.Int32(16)
                                        | tagv
                                    )
                                    rcw2 = (
                                        rb[6]
                                        | rb[7] << cutlass.Int32(8)
                                        | (rs & cutlass.Int32(255)) << cutlass.Int32(16)
                                        | tagv
                                    )
                                    ridx = (
                                        (slot * cutlass.Int32(M_MAX) + rt)
                                        * cutlass.Int32(UNITS_ROW)
                                        + cblk
                                    ) * cutlass.Int32(4)
                                    if cutlass.const_expr(HB_REPL == 1):
                                        if lane == 0:
                                            hbuf32.store(
                                                (rcw0, rcw1, rcw2, tagv), idx=ridx, alignment=16
                                            )
                                    elif lane < HB_REPL:
                                        hbuf32.store(
                                            (rcw0, rcw1, rcw2, tagv),
                                            idx=ridx + lane * cutlass.Int32(HB_STRIDE),
                                            alignment=16,
                                        )
                        for tr in cutlass.range_constexpr(0 if EPI_STRAIGHT else (M_MAX + 3) // 4):
                            t = warp + cutlass.Int32(4 * tr)
                            if t < cutlass.Int32(M_MAX):
                                xv = _add_rn(
                                    _add_rn(
                                        _add_rn(
                                            s_part.load(idx=pb + (t * C1 + 0) * R1 + lane),
                                            s_part.load(idx=pb + (t * C1 + 1) * R1 + lane),
                                        ),
                                        s_part.load(idx=pb + (t * C1 + 2) * R1 + lane),
                                    ),
                                    s_part.load(idx=pb + (t * C1 + 3) * R1 + lane),
                                )
                                finish = cutlass.Int32(1)
                                split = (j0 != cutlass.Int32(0)) | (j1 != cutlass.Int32(S1))
                                if cutlass.const_expr(KEEP_SPLITS):
                                    if vin & (j1 != cutlass.Int32(S1)):
                                        vh[tr] = xv
                                        finish = cutlass.Int32(0)
                                    if vin & (j0 != cutlass.Int32(0)):
                                        xv = _add_rn(vh[tr], xv)
                                    split = split & vout
                                if split:
                                    paddr = (
                                        partials.subview(
                                            (unit * cutlass.Int32(M_MAX) + t) * cutlass.Int32(R1)
                                            + lane
                                        )
                                        .data_ptr()
                                        .toint()
                                    )
                                    if j0 == cutlass.Int32(0):
                                        _st_relaxed_u32(paddr, xv.bitcast(cutlass.Int32))
                                        finish = cutlass.Int32(0)
                                    else:
                                        if cutlass.const_expr(READER_FAST):
                                            pbits = [rq0, rq1][tr]
                                        else:
                                            pbits = _ld_relaxed_u32(paddr)
                                        spins = cutlass.Int32(0)
                                        while pbits == cutlass.Int32(PARTIAL_EMPTY):
                                            pbits = _ld_relaxed_u32(paddr)
                                            spins = spins + cutlass.Int32(1)
                                        _st_relaxed_u32(paddr, cutlass.Int32(PARTIAL_EMPTY))
                                        xv = _add_rn(pbits.bitcast(cutlass.Float32), xv)
                                        cute.arch.sync_warp()
                                if cutlass.const_expr(XVDUMP):
                                    partials.store(
                                        xv.bitcast(cutlass.Int32),
                                        idx=(unit * cutlass.Int32(M_MAX) + t) * cutlass.Int32(R1)
                                        + lane,
                                    )
                                if finish == cutlass.Int32(1):
                                    gate_raw = cute.arch.shuffle_sync_bfly(xv, 8)
                                    is_up = lane >> cutlass.Int32(3) & cutlass.Int32(
                                        1
                                    ) == cutlass.Int32(0)
                                    es = slot * cutlass.Int32(8)
                                    qv, sfb = _swiglu_quant(
                                        xv,
                                        gate_raw,
                                        is_up,
                                        s_esc.load(idx=es),
                                        s_esc.load(idx=es + cutlass.Int32(1)),
                                        s_esc.load(idx=es + cutlass.Int32(2)),
                                        s_esc.load(idx=es + cutlass.Int32(3)),
                                        s_esc.load(idx=es + cutlass.Int32(4)),
                                    )
                                    byte = _e2m1x2(cute.arch.shuffle_sync_down(qv, 16), qv)
                                    bt = [
                                        cute.arch.shuffle_sync(byte, i) & cutlass.Int32(255)
                                        for i in range(8)
                                    ]
                                    rw0 = (
                                        bt[0]
                                        | bt[1] << cutlass.Int32(8)
                                        | bt[2] << cutlass.Int32(16)
                                        | tagv
                                    )
                                    rw1 = (
                                        bt[3]
                                        | bt[4] << cutlass.Int32(8)
                                        | bt[5] << cutlass.Int32(16)
                                        | tagv
                                    )
                                    rw2 = (
                                        bt[6]
                                        | bt[7] << cutlass.Int32(8)
                                        | (sfb & cutlass.Int32(255)) << cutlass.Int32(16)
                                        | tagv
                                    )
                                    if cutlass.const_expr(B2IMG):
                                        if lane == 0:
                                            n = ug // cutlass.Int32(U1) * cutlass.Int32(M_MAX) + t
                                            t2i = cblk >> cutlass.Int32(4)
                                            cci = cblk >> cutlass.Int32(1) & cutlass.Int32(7)
                                            gbase = p * cutlass.Int32(IMG_BYTES)
                                            lo = (
                                                bt[0]
                                                | bt[1] << cutlass.Int32(8)
                                                | bt[2] << cutlass.Int32(16)
                                                | bt[3] << cutlass.Int32(24)
                                            )
                                            hi = (
                                                bt[4]
                                                | bt[5] << cutlass.Int32(8)
                                                | bt[6] << cutlass.Int32(16)
                                                | bt[7] << cutlass.Int32(24)
                                            )
                                            img32.store(
                                                (lo, hi),
                                                idx=(
                                                    gbase
                                                    + t2i * cutlass.Int32(NUM_BYTES_B2)
                                                    + n * cutlass.Int32(KT_BYTES)
                                                    + (cci ^ n & cutlass.Int32(7))
                                                    * cutlass.Int32(16)
                                                    + (cblk & cutlass.Int32(1)) * cutlass.Int32(8)
                                                )
                                                // cutlass.Int32(4),
                                                alignment=8,
                                            )
                                            img8 = cutlass.Array(
                                                img32.data_ptr(0),
                                                shape=(NG_CAP * IMG_BYTES,),
                                                dtype=cutlass.Int8,
                                                alignment=16,
                                            )
                                            img8.store(
                                                cutlass.Int8(sfb & cutlass.Int32(255)),
                                                idx=gbase
                                                + cutlass.Int32(IMG_B2)
                                                + (
                                                    t2i * cutlass.Int32(NUM_KB)
                                                    + (
                                                        (cblk & cutlass.Int32(15))
                                                        >> cutlass.Int32(2)
                                                    )
                                                )
                                                * cutlass.Int32(512)
                                                + n * cutlass.Int32(16)
                                                + (cblk & cutlass.Int32(3)),
                                            )
                                    elif cutlass.const_expr(HB_REPL == 1):
                                        if lane == 0:
                                            hbuf32.store(
                                                (rw0, rw1, rw2, tagv),
                                                idx=(
                                                    (slot * cutlass.Int32(M_MAX) + t)
                                                    * cutlass.Int32(UNITS_ROW)
                                                    + cblk
                                                )
                                                * cutlass.Int32(4),
                                                alignment=16,
                                            )
                                    elif lane < HB_REPL:
                                        hbuf32.store(
                                            (rw0, rw1, rw2, tagv),
                                            idx=(
                                                (slot * cutlass.Int32(M_MAX) + t)
                                                * cutlass.Int32(UNITS_ROW)
                                                + cblk
                                            )
                                            * cutlass.Int32(4)
                                            + lane * cutlass.Int32(HB_STRIDE),
                                            alignment=16,
                                        )
                        k1 = k1 + cutlass.Int32(1)
                    if cutlass.const_expr(GW == 1):
                        prims.mbarrier_arrive(fc1_done.subview(p & cutlass.Int32(NFD - 1)))
                    else:
                        for gv in cutlass.range_constexpr(GW):
                            if p + cutlass.Int32(gv) < ng:
                                prims.mbarrier_arrive(
                                    fc1_done.subview(p + cutlass.Int32(gv) & cutlass.Int32(NFD - 1))
                                )
                    if tidx == 0:
                        _stamp(tdbg, bx, 10)
                        if cutlass.const_expr(TIMING):
                            if p < cutlass.Int32(8):
                                tdbg.store(
                                    _gtime(),
                                    idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(40) + p,
                                )
                if p2 >= cutlass.Int32(LAG):
                    g = p2 - cutlass.Int32(LAG)
                    for bb in range(nb):
                        a2 = k2 & cutlass.Int32(1)
                        _waitd(
                            acc2_full.subview(a2),
                            k2 >> cutlass.Int32(1) & cutlass.Int32(1),
                            tdbg,
                            106,
                        )
                        if cutlass.const_expr(TIMING):
                            if (tidx == 0) & (g == ng - cutlass.Int32(1)):
                                tdbg.store(
                                    _gtime(),
                                    idx=bx * cutlass.Int32(TD_STRIDE) + cutlass.Int32(8) + bb,
                                )
                        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        yv = prims.tcgen05_ld(
                            "32x32b",
                            _tptr(
                                row_w,
                                base_col
                                + ACC2_COL
                                + a2 * cutlass.Int32(N2)
                                + warp * cutlass.Int32(M_MAX),
                                cutlass.Float32,
                            ),
                            num=LD_POW2,
                        )
                        prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        prims.mbarrier_arrive(acc2_empty.subview(a2))
                        sl = g * cutlass.Int32(4) + warp
                        if sl < g_n:
                            a2s = s_esc.load(idx=sl * cutlass.Int32(8) + cutlass.Int32(5))
                            for t in cutlass.range_constexpr(M_MAX):
                                kp = s_kpos.load(idx=sl * cutlass.Int32(M_MAX) + cutlass.Int32(t))
                                if kp >= cutlass.Int32(0):
                                    ys.store(
                                        _bf16_round(_mul_rn(cutlass.Float32(yv[t]), a2s)),
                                        idx=(
                                            (bb * cutlass.Int32(M_MAX) + cutlass.Int32(t))
                                            * cutlass.Int32(TOP_K)
                                            + kp
                                        )
                                        * cutlass.Int32(R2)
                                        + lane,
                                    )
                        k2 = k2 + cutlass.Int32(1)
                    prims.mbarrier_arrive(b2_free.subview(g & cutlass.Int32(1)))
            if tidx == 0:
                _stamp(tdbg, bx, 6)
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
            if tidx == 0:
                _stamp(tdbg, bx, 19)
            if cutlass.const_expr(ESR):
                esr_mask = s_el.load(idx=G_CAP + 1)
            for bt in cutlass.range_constexpr((NB2_CAP * M_MAX + 3) // 4):
                pair = warp + cutlass.Int32(bt * 4)
                bb = pair // cutlass.Int32(M_MAX)
                t = pair - bb * cutlass.Int32(M_MAX)
                if bb < nb:
                    acc_o = cutlass.Float32(0.0)
                    for k in cutlass.range_constexpr(TOP_K):
                        if cutlass.const_expr(ESR):
                            acc_keep = acc_o
                        acc_o = _fma_rn(
                            s_w.load(idx=t * cutlass.Int32(TOP_K) + cutlass.Int32(k)),
                            ys.load(
                                idx=(
                                    (bb * cutlass.Int32(M_MAX) + t) * cutlass.Int32(TOP_K)
                                    + cutlass.Int32(k)
                                )
                                * cutlass.Int32(R2)
                                + lane
                            ),
                            acc_o,
                        )
                        if cutlass.const_expr(ESR):
                            acc_o = cutlass.select_(
                                esr_mask >> (t * cutlass.Int32(TOP_K) + cutlass.Int32(k))
                                & cutlass.Int32(1)
                                != cutlass.Int32(0),
                                acc_o,
                                acc_keep,
                            )
                        if cutlass.const_expr(YDUMP):
                            partials.store(
                                cutlass.Float32(
                                    ys.load(
                                        idx=(
                                            (bb * cutlass.Int32(M_MAX) + t) * cutlass.Int32(TOP_K)
                                            + cutlass.Int32(k)
                                        )
                                        * cutlass.Int32(R2)
                                        + lane
                                    )
                                ).bitcast(cutlass.Int32),
                                idx=(t * cutlass.Int32(TOP_K) + cutlass.Int32(k)) * cutlass.Int32(H)
                                + (blk0 + bb) * cutlass.Int32(R2)
                                + cutlass.Int32(4) * (lane & cutlass.Int32(7))
                                + (lane >> cutlass.Int32(3)),
                            )
                    ch = (
                        t * cutlass.Int32(H)
                        + (blk0 + bb) * cutlass.Int32(R2)
                        + cutlass.Int32(4) * (lane & cutlass.Int32(7))
                        + (lane >> cutlass.Int32(3))
                    )
                    if cutlass.const_expr(SH_ADD):
                        wy = wys[bt]
                        while wy >> cutlass.Int32(16) & cutlass.Int32(65535) != tag16:
                            wy = _ld_relaxed_u32(dnx.subview(ch).data_ptr().toint())
                        acc_o = _add_rn(
                            (wy << cutlass.Int32(16)).bitcast(cutlass.Float32), _bf16_round(acc_o)
                        )
                    out.store(cutlass.BFloat16(acc_o), idx=ch)
                    if ar_on:
                        cl = (
                            (blk0 + bb) * cutlass.Int32(R2)
                            + cutlass.Int32(4) * (lane & cutlass.Int32(7))
                            + (lane >> cutlass.Int32(3))
                        )
                        if cutlass.const_expr(AR_PRE):
                            _ar_push_pre(
                                ard,
                                pars[bt],
                                _bf16_round(acc_o),
                                lane >> cutlass.Int32(3) & cutlass.Int32(1) == cutlass.Int32(0),
                                t,
                                cl,
                            )
                        else:
                            _ar_push(
                                arp,
                                _bf16_round(acc_o),
                                lane >> cutlass.Int32(3) & cutlass.Int32(1) == cutlass.Int32(0),
                                t,
                                cl,
                            )
        if tidx == 0:
            _stamp(tdbg, bx, 7)
            if cutlass.const_expr(not EARLY_EPOCH):
                epochs.store(ep + cutlass.Int32(1), idx=bx)
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.sync_warp()
        prims.barrier_cta_sync(0)
        if ar_on | cutlass.Boolean(LATE_TRIGGER):
            cute.arch.griddepcontrol_launch_dependents()
        if warp == MMA_WARP:
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            prims.tcgen05_dealloc(
                cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Float32), TMEM_COLS
            )
    if cutlass.const_expr(AR2_FUSE):
        if (bx >= cutlass.Int32(NCTA)) & (bx < cutlass.Int32(NCTA + 2 * M_MAX)):
            if (arp.load(idx=0) != cutlass.Int64(0)) & (
                (arp.load(idx=6) & cutlass.Int64(1)) != cutlass.Int64(0)
            ):
                _ar2_role(
                    tidx,
                    warp,
                    lane,
                    (bx - cutlass.Int32(NCTA)) // cutlass.Int32(2),
                    arp,
                    f_uc,
                    f_res,
                    f_nw,
                    f_on,
                    f_ores,
                    f_q,
                    f_sf,
                    s_arb,
                    s_arws,
                    s_arcs,
                    tdbg,
                    bx,
                )


@cute.jit
def m3_moe(
    a1_tensor: cute.Tensor,
    sfa1_tensor: cute.Tensor,
    a2_tensor: cute.Tensor,
    sfa2_tensor: cute.Tensor,
    logits: cute.Tensor,
    bias: cute.Tensor,
    x32: cute.Tensor,
    xsf32: cute.Tensor,
    escal: cute.Tensor,
    plan: cute.Tensor,
    partials: cute.Tensor,
    hbuf32: cute.Tensor,
    epochs: cute.Tensor,
    out: cute.Tensor,
    route_dbg: cute.Tensor,
    tdbg: cute.Tensor,
    xb32: cute.Tensor,
    rw: cute.Tensor,
    sfsc: cute.Tensor,
    lgbuf: cute.Tensor,
    guw: cute.Tensor,
    gusf: cute.Tensor,
    dnw: cute.Tensor,
    dnsf: cute.Tensor,
    hx: cute.Tensor,
    dnx: cute.Tensor,
    arp: cute.Tensor,
    s1w: cute.Tensor,
    s2w: cute.Tensor,
    img32: cute.Tensor,
    b2cnt: cute.Tensor,
    w1f: cute.Tensor,
    w2f: cute.Tensor,
    l2w: cute.Tensor,
    f_uc: cute.Tensor,
    f_res: cute.Tensor,
    f_nw: cute.Tensor,
    f_on: cute.Tensor,
    f_ores: cute.Tensor,
    f_q: cute.Tensor,
    f_sf: cute.Tensor,
    stream: cuda_driver.CUstream,
):
    tma_a1_desc = cuda.create_tensor_map_tiled(
        global_address=a1_tensor.iterator.toint(),
        dtype=cutlass.Uint8,
        global_dims=[H // 2, TWO_I, E_LOCAL],
        global_strides=[H // 2 // 16, TWO_I * (H // 2) // 16],
        box_dims=(KT_BYTES, R1, 1),
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    tma_a2_desc = cuda.create_tensor_map_tiled(
        global_address=a2_tensor.iterator.toint(),
        dtype=cutlass.Uint8,
        global_dims=[I_TP // 2, H, E_LOCAL],
        global_strides=[I_TP // 2 // 16, H * (I_TP // 2) // 16],
        box_dims=(KT_BYTES, R2, 1),
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    tma_s1_desc = cuda.create_tensor_map_tiled(
        global_address=sfa1_tensor.iterator.toint(),
        dtype=cutlass.Uint8,
        global_dims=[128, E_LOCAL * TWO_I * (H // 16) // 128],
        global_strides=[128 // 16],
        box_dims=(128, NUM_BYTES_SFA_RAW // 128),
        swizzle=cuda.TensorMapSwizzle.none,
    )
    tma_s2_desc = cuda.create_tensor_map_tiled(
        global_address=sfa2_tensor.iterator.toint(),
        dtype=cutlass.Uint8,
        global_dims=[128, E_LOCAL * H * (I_TP // 16) // 128],
        global_strides=[128 // 16],
        box_dims=(128, NUM_BYTES_SFA_RAW // 4 // 128),
        swizzle=cuda.TensorMapSwizzle.none,
    )
    tma_gu_desc = tma_a1_desc
    tma_dn_desc = tma_a2_desc
    if cutlass.const_expr(SHARED and (not SH_PRETILE)):
        tma_gu_desc = cuda.create_tensor_map_tiled(
            global_address=guw.iterator.toint(),
            dtype=cutlass.Uint8,
            global_dims=[H, 2 * SH_I],
            global_strides=[H // 16],
            box_dims=(KT_BYTES, 32),
            swizzle=cuda.TensorMapSwizzle.s128b,
        )
        tma_dn_desc = cuda.create_tensor_map_tiled(
            global_address=dnw.iterator.toint(),
            dtype=cutlass.Uint8,
            global_dims=[SH_I, H],
            global_strides=[SH_I // 16],
            box_dims=(KT_BYTES, 128),
            swizzle=cuda.TensorMapSwizzle.s128b,
        )
    m3_moe_kernel(
        tma_a1_desc,
        tma_a2_desc,
        tma_s1_desc,
        tma_s2_desc,
        tma_gu_desc,
        tma_dn_desc,
        logits,
        bias,
        x32,
        xsf32,
        escal,
        plan,
        partials,
        hbuf32,
        epochs,
        out,
        route_dbg,
        tdbg,
        xb32,
        rw,
        sfsc,
        lgbuf,
        guw,
        gusf,
        dnw,
        dnsf,
        hx,
        dnx,
        arp,
        s1w,
        s2w,
        img32,
        b2cnt,
        w1f,
        w2f,
        l2w,
        f_uc,
        f_res,
        f_nw,
        f_on,
        f_ores,
        f_q,
        f_sf,
    ).launch(
        grid=(NCTA + NSH, 1, 1),
        block=(THREADS, 1, 1),
        cluster=(CLUSTER_N, 1, 1),
        stream=stream,
        use_pdl=True,
    )
