# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): SM103 152-SM single-domain specialization of
# ../../mistral_large_4_nvfp4__sm_107__tp/kernels/moe/_ml4_moe_dsl.py (LOCALITY_MODE=0 and
# sm103a scheduling); sm_103 and sm_107 targets are tuned independently.
"""Mistral Large 4 persistent CuTe DSL MoE kernel for 1..8 decode tokens on GB300 (SM103, 152 SMs).

Single persistent kernel fusing:
1. BF16 router GEMV (in-place over ML4's BF16 ``router`` weights ``[128, 6144]``, FP32 logits),
2. ML4 softmax top-4 renormalized routing (exact tie-breaking to lower expert id, matching
   ``renorm_moe_routing_op``),
3. NVFP4 activation quantization (matching ``fp4_quantize``),
4. Group-phased NVFP4 FC1 + standard SwiGLU (``silu(gate) * up``) + NVFP4 requantization,
5. NVFP4 FC2 + routing-weighted top-4 finalize,
6. Optional fused shared expert on 24 dedicated CTAs (ML4 ``FP8_PB_WO`` weights expanded to UE8M0
   R128c4 + exact 1x128 activation quantization + standard SwiGLU),
7. Uniform single-domain execution on SM103 (``LOCALITY_MODE == 0``, 128 routed + 24 shared CTAs),
8. Optional direct multicast all-reduce push (``ar_push_desc``: mode 0 two-slot exchange and mode 1
   three-slot ``LamportWorkspace`` buffer, parameterized ``world_size`` in ``{4, 8, 16}``).

Trace-time configuration is supplied via module global ``ML4_CONFIG``.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

_CFG = globals().get("ML4_CONFIG") or {}


def _cfg(key: str, default):
    return type(default)(_CFG.get(key, default))


# Compatibility enum lookup across CuTe DSL primitive API revisions.
_SCALE_VEC_ENUM = getattr(
    prims, "Tcgen05MMABlockScale", getattr(prims, "Tcgen05MMAScaleVecSize", None)
)
_SCALE_VEC_BLOCK16 = _SCALE_VEC_ENUM.BLOCK16

# =============================================================================
# Problem geometry and trace-time constants.
# =============================================================================
H = 6144
I_TP = _cfg("i_tp", 768)  # 384 (TP16), 768 (TP8), 1536 (TP4)
TWO_I = 2 * I_TP
assert I_TP in (384, 768, 1536), f"unsupported ML4 per-rank intermediate width: {I_TP}"
E_LOCAL = 128
HALF_E = E_LOCAL // 2  # 64 experts per die in expert_half mode
TOP_K = 4
M_MAX = _cfg("m_max", 4)
NCTA = _cfg("num_ctas", 188)
FUSED_ROUTER = bool(_cfg("fused_router", 1))
NROUTE = E_LOCAL if FUSED_ROUTER else 0
NGEMV = (NROUTE + NCTA - 1) // NCTA
TIMING = bool(_cfg("timing", 0))
USE_PDL = bool(_cfg("use_pdl", 1))
LAG = _cfg("lag", 2)
G_CAP = TOP_K * M_MAX
NG_CAP = M_MAX
XW = _cfg("xw", 5 if M_MAX > 4 else (4 if M_MAX > 2 else 1))
THREADS = 256 + 32 * (XW - 1)
GEMV_THREADS = 256

# Paradigm-B die-aware uGPU locality mode:
#   0 = unplaced (stock contiguous weights, bx = blockIdx.x)
#   1 = n_split (die 0 owns FC1 units [0, U1/2) & FC2 blocks [0, 96); die 1 owns upper halves)
#   2 = expert_half (experts [0, 64) on die 0, [64, 128) on die 1; interleaved die-pair slots)
LOCALITY_MODE = _cfg("locality_mode", 0)
assert LOCALITY_MODE in (0, 1, 2), LOCALITY_MODE
HALF_NCTA = NCTA // 2
if LOCALITY_MODE > 0:
    assert NCTA % 2 == 0, f"die-aware locality requires even num_ctas, got {NCTA}"

SHARED = bool(_cfg("shared", 1))
NSH = _cfg("nsh", 24) if SHARED else 0
GRID_CTAS = _cfg("grid_ctas", NCTA + NSH)
assert GRID_CTAS >= NCTA + NSH, (GRID_CTAS, NCTA, NSH)

# 4-slot lock-free bijective CTA claim workspace layout for LOCALITY_MODE > 0:
#   [0, 4 * LOC_CLAIM_STRIDE)              : per-slot claimed[GRID_CTAS] flags (0 = free, 1 = taken)
#   [LOC_ENTER_OFF, LOC_EP_OFF)            : per-slot entered counters (128B cache-line padded)
#   [LOC_EP_OFF, LOC_EP_OFF + GRID_CTAS)   : per-raw_bx monotonic launch epoch (mod 4 -> ring slot)
LOC_CLAIM_STRIDE = ((GRID_CTAS + 31) // 32) * 32
LOC_ENTER_STRIDE = 32
LOC_ENTER_OFF = 4 * LOC_CLAIM_STRIDE
LOC_EP_OFF = LOC_ENTER_OFF + 4 * LOC_ENTER_STRIDE
LOC_STATE_WORDS = LOC_EP_OFF + GRID_CTAS
CLAIM_TID = THREADS - 1

LATE_TRIGGER = bool(_cfg("late_trigger", 1))
TAIL_TRIGGER = bool(_cfg("tail_trigger", 1)) and I_TP >= 768
NHEAVY = (H // 32) % NCTA if NCTA < H // 32 else 0
EARLY_AR = bool(_cfg("early_ar", 0))
AR_PRE = bool(_cfg("ar_pre", 1))
XSTAGE = bool(_cfg("xstage", 1)) and FUSED_ROUTER

SH_I = _cfg("sh_i", I_TP)
_NSH_EFF = NSH if SHARED else 24
SH_DN_JT = (H // 128) // _NSH_EFF
SH_ROWS = SH_I // _NSH_EFF
SH_GU_PASSES = 1 if 2 * SH_ROWS <= 128 else (SH_ROWS + 63) // 64
SH_PASS_ROWS = SH_ROWS // SH_GU_PASSES
SH_GU_ROW_STRIDE = SH_PASS_ROWS if SH_GU_PASSES == 1 else 64
SH_SPLIT = 128 // (2 * SH_PASS_ROWS) if SH_GU_PASSES == 1 else 1
SH_NB = 8 * SH_SPLIT
SH_KB = H // 32
SH_DKB = SH_I // 32
SH_DKT = SH_I // 128
SH_GT = SH_KB // 4 // SH_SPLIT
SH_GU_TOTAL = SH_GU_PASSES * SH_GT
SH_STAGES = SH_GU_TOTAL + SH_DN_JT * SH_DKT
SHX_BAR = 6
# Pre-tiled shared weights unify TP4/TP8/TP16 into one fast bulk-copy path.
SH_PRETILE = bool(_cfg("sh_pretile", 1))
if SHARED:
    assert SH_I in (384, 768, 1536), SH_I
    assert NSH > 0 and (H // 128) % NSH == 0 and SH_I % NSH == 0, (NSH, SH_I)
    assert SH_ROWS % SH_GU_PASSES == 0 and SH_PASS_ROWS <= 64, (SH_ROWS, SH_GU_PASSES)
    if SH_GU_PASSES == 1:
        assert 128 % (2 * SH_PASS_ROWS) == 0, (NSH, SH_I, SH_PASS_ROWS)
    assert SH_PRETILE, "ml4_moe_kernel uses pre-tiled shared weights for all TP widths"
SH_STAGE_BYTES = 16384 + 512

MMA_M = 128
KT_BYTES = 128
INC_K = 2
NUM_KB = 4

# FC1 geometry
N1 = 16 if M_MAX <= 4 else 32
QS = N1 // 4
R1 = 32
C1 = 4
U1 = TWO_I // R1  # 24 (TP16), 48 (TP8), 96 (TP4)
HALF_U1 = U1 // 2  # 12 (TP16), 24 (TP8), 48 (TP4)
K1_TILES = H // 256
S1 = K1_TILES // C1  # 6 stages per unit
NUM_BYTES_A = MMA_M * KT_BYTES
NUM_BYTES_BOX1 = R1 * KT_BYTES
SF1_KA = H // 64
SF1_RB = TWO_I // 128
SF1_RB_HALF = I_TP // 128  # 3 (TP16), 6 (TP8), 12 (TP4) -- exact for all 3 widths!
NUM_BYTES_SFA_RAW = 16 * 512
NUM_WORDS_SFA_RAW = NUM_BYTES_SFA_RAW // 4
NUM_BYTES_SFA = NUM_KB * 512
NUM_WORDS_SFA = NUM_BYTES_SFA // 4
NUM_BYTES_B1 = N1 * KT_BYTES
NUM_SFB1_ATOMS = S1 * NUM_KB

# FC2 geometry
R2 = 32
NB2 = H // R2  # 192
HALF_NB2 = NB2 // 2  # 96
KT2 = (I_TP + 255) // 256  # 2 (TP16), 3 (TP8), 6 (TP4)
KB2_LAST = (I_TP - 256 * (KT2 - 1)) // 64  # 2 (TP16), 4 (TP8), 4 (TP4)


def _nkb2(t2: int) -> int:
    return NUM_KB if t2 < KT2 - 1 else KB2_LAST


SF2_KA = I_TP // 64
SF2_RB = H // 128  # 48
SF2_RB_HALF = (H // 2) // 128  # 24
N2 = max(8, (4 * M_MAX + 7) // 8 * 8)
NUM_BYTES_B2 = N2 * KT_BYTES
NB2_CAP = _cfg("nb2_cap", 2)
UNITS_ROW = TWO_I // R1
H_ROW = UNITS_ROW * 16
HB_REPL = _cfg("hb_repl", 1)
assert 1 <= HB_REPL <= 32, HB_REPL
HB_STRIDE = (G_CAP * M_MAX * UNITS_ROW * 4 + 255) // 256 * 256 + 32
PARTIAL_EMPTY = -1

EPI_THREADS = 128
EPI_BAR = 1
ROUTE_BAR = 2
GEMV_BAR = 3
TOPK_BAR = 4
B2_BAR = 5
E0_BAR = 8
E1_BAR = 9
TD_STRIDE = 64

# In expert_half mode slots 0..3 are reordered by die after all tokens finish top-k, so disable early0.
EARLY0 = bool(_cfg("early0", 1)) and LOCALITY_MODE != 2
EARLY0_N = _cfg("early0_n", 99)
RW_EXTRA = max(0, min(M_MAX - 4, (THREADS // 32) - 8)) if bool(_cfg("rw_extra", 1)) else 0
NRW0 = min(4, M_MAX)
NRW = NRW0 + RW_EXTRA
LG_REPL = _cfg("lg_repl", 16 if M_MAX <= 4 else 32)
GEMV_SMEM = bool(_cfg("gemv_smem", 1))
LG_STRIDE = M_MAX * E_LOCAL + 32
POLL_NS = _cfg("poll_ns", 150)
HANG_NS = _cfg("hang_ms", 2000) * 1000000
B2_POLL_NS = _cfg("b2_poll_ns", 200)

SFA_CP = True
B2IMG = bool(_cfg("b2img", 0))
IMG_B2 = KT2 * NUM_BYTES_B2
IMG_SF = KT2 * NUM_KB * 512
IMG_BYTES = IMG_B2 + IMG_SF
CNT_PER_CALL = 4 * (TWO_I // R1)
B2IMG_NS = _cfg("b2img_ns", 16)

W_WARP = 4
X_WARP = 5
S_WARP = 6
MMA_WARP = 7
E0_M4 = bool(_cfg("e0_m4", 1)) and NRW0 == 4 and RW_EXTRA == 0 and THREADS // 32 > 8
E0_WARP = 8 if E0_M4 else MMA_WARP
E0_OFFLOAD = EARLY0 and (NRW0 <= 3 or E0_M4) and bool(_cfg("e0_off", 1))

EVICT_FIRST = 0x12F0000000000000
_LOG2E = 1.4426950408889634
_RCP6 = 0.16666667163372039795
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
_STAGE_SMEM = NUM_BYTES_A + NUM_BYTES_SFA
_STAGES_FIT = (227 * 1024 - _FIXED_SMEM - (128 if SHARED else 0)) // _STAGE_SMEM
ACC1_COL = 0
ACC2_COL = 2 * N1
SFB1_COL = ACC2_COL + 2 * N2
SFB2_COL = SFB1_COL + NUM_SFB1_ATOMS * 4
SFA1_COL = SFB2_COL + 2 * KT2 * NUM_KB * 4
STAGES = min(_cfg("stages", 12), _STAGES_FIT, (512 - SFA1_COL) // 16)
TMEM_COLS = 512
assert 1 <= M_MAX <= 8, M_MAX
assert STAGES >= 3, (STAGES, _STAGES_FIT, SFA1_COL)
if XSTAGE and M_MAX * H * 2 > STAGES * _STAGE_SMEM:
    XSTAGE = False

_OFF_SFA = STAGES * NUM_BYTES_A
_OFF_B1 = _OFF_SFA + STAGES * NUM_BYTES_SFA
_OFF_B2 = _OFF_B1 + S1 * NUM_BYTES_B1
_OFF_SFB2 = _OFF_B2 + 2 * KT2 * NUM_BYTES_B2
BIG = _OFF_SFB2 + 2 * KT2 * NUM_KB * 512

# Shared CTA SMEM overlay inside BIG.
_SH_XCH_BYTES = (SH_SPLIT - 1) * 2 * SH_GU_ROW_STRIDE * 8 * 4
_SH_FIX = (
    SH_GT * SH_NB * 128
    + SH_DKT * 8 * 128
    + M_MAX * SH_KB
    + M_MAX * SH_DKB
    + _SH_XCH_BYTES
    + 2 * SH_GU_ROW_STRIDE * 8 * 4
    + 1024
)
SH_NST = min(8, (BIG - _SH_FIX) // (NUM_BYTES_A + 512)) if SHARED else 1
_SB_SPL = SH_NST * NUM_BYTES_A
_SB_BX = (_SB_SPL + SH_NST * 512 + 1023) // 1024 * 1024
_SB_BH = _SB_BX + SH_GT * SH_NB * 128
_SB_XC = _SB_BH + SH_DKT * 8 * 128
_SB_HC = _SB_XC + M_MAX * SH_KB
_SB_XCH = (_SB_HC + M_MAX * SH_DKB + 15) // 16 * 16
_SB_GU = _SB_XCH + _SH_XCH_BYTES
_SB_END = _SB_GU + 2 * SH_GU_ROW_STRIDE * 8 * 4

SH_ACC_GU = 0
SH_ACC_DN = SH_NB * SH_GU_PASSES
SH_SFA = SH_ACC_DN + SH_DN_JT * 8
SH_SFB_GU = SH_SFA + 4 * 8
SH_SFB_DN = SH_SFB_GU + 4 * SH_GT
SH_PF = max(2, (SH_STAGES - SH_NST + 31) // 32) if SHARED else 2
SH_TMEM = 256 if SH_SFB_DN + 4 * SH_DKT <= 256 else 512
if SHARED:
    assert FUSED_ROUTER, "shared expert requires fused router"
    assert SH_NST >= 3 and _SB_END <= BIG and SH_SFB_DN + 4 * SH_DKT <= SH_TMEM, (
        SH_NST,
        _SB_END,
        BIG,
        SH_SFB_DN + 4 * SH_DKT,
        SH_TMEM,
    )


# =============================================================================
# Inline-PTX helpers.
# =============================================================================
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
        _asm(
            _T.i32(),
            [cutlass.Int64(addr)],
            "ld.acquire.gpu.global.s32 $0, [$1];",
            "=r,l,~{memory}",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _multimem_st_v4_f32_if(addr, w0, w1, w2, w3, pred, *, loc=None, ip=None):
    _asm(
        None,
        [
            cutlass.Int64(addr),
            cutlass.Int32(w0),
            cutlass.Int32(w1),
            cutlass.Int32(w2),
            cutlass.Int32(w3),
            cutlass.Int32(pred),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\t"
        "@p multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};\n\t}",
        "l,r,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _bf16x2_word(lo, hi, *, loc=None, ip=None):
    """bf16(lo) | bf16(hi) << 16 (RN), mapping -0.0 halves to +0.0 (0x8000 is the empty sentinel)."""
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(hi), cutlass.Float32(lo)],
            "{\n\t.reg .b32 w, l, h;\n\t.reg .pred pl, ph;\n\tcvt.rn.bf16x2.f32 w, $1, $2;\n\t"
            "and.b32 l, w, 0xFFFF;\n\tsetp.eq.u32 pl, l, 0x8000;\n\t@pl and.b32 w, w, 0xFFFF0000;\n\t"
            "shr.u32 h, w, 16;\n\tsetp.eq.u32 ph, h, 0x8000;\n\t@ph and.b32 w, w, 0x0000FFFF;\n\t"
            "mov.b32 $0, w;\n\t}",
            "=r,f,f",
            False,
            loc,
            ip,
        )
    )


def _ar_slot_word(arp, mode, t, cl):
    """Load slot/parity word for AR push:
    * mode 0: 2-slot parity per (t, slice)
    * mode 1: 3-slot LamportWorkspace ``state[1]``
    * mode 2: 3-slot McastGPUBuffer ``buffer_flags[0]``
    """
    flags_base = arp.load(idx=2)
    addr_m0 = flags_base + cutlass.Int64(4) * cutlass.Int64(
        t * cutlass.Int32(8) + cl // cutlass.Int32(H // 8)
    )
    addr_m1 = flags_base + cutlass.Int64(4)
    addr_m2 = flags_base
    addr = cutlass.select_(
        mode == cutlass.Int64(0),
        addr_m0,
        cutlass.select_(mode == cutlass.Int64(1), addr_m1, addr_m2),
    )
    return _ld_volatile_s32(addr)


def _ar_push_pre(ard, slot_raw, v, lane, t, cl):
    """Push 8 contiguous bf16 channels via 128-bit ``multimem.st.relaxed.sys.global.v4.f32``.

    ``cl = (blk0 + bb) * 32 + 4 * (lane & 7) + (lane >> 3)`` maps 32 warp lanes onto 32
    contiguous channels: 3 butterfly shuffles pack 4 consecutive bf16x2 words onto lanes
    ``{0, 2, 4, 6}`` (``(lane & 25) == 0``), each holding a 16-byte aligned vector at ``cl``.

    ``ard = (mc, rank, world, maxt, mode, stride_bytes)`` supports:
    * ``mode == 0``: 2-slot parity exchange (``world`` in {4, 8, 16})
    * ``mode == 1``: 3-slot ``LamportWorkspace`` ``[3, world, maxt * H]``
    * ``mode == 2``: 3-slot ``McastGPUBuffer`` ``[3][t][rank][H]``
    """
    hi = cute.arch.shuffle_sync_bfly(v, 8)
    w0 = _bf16x2_word(v, hi)
    w1 = cute.arch.shuffle_sync_bfly(w0, 16)
    w2 = cute.arch.shuffle_sync_bfly(w0, 1)
    w3 = cute.arch.shuffle_sync_bfly(w1, 1)
    is_vec = (lane & cutlass.Int32(25)) == cutlass.Int32(0)
    pred = cutlass.select_(is_vec, cutlass.Int32(1), cutlass.Int32(0))
    cs = cutlass.select_(is_vec, cl, cutlass.Int32(0))
    mc, rk, world, maxt, mode, stride_b = ard
    parity = cutlass.Int64(slot_raw & cutlass.Int32(1))
    slot3 = cutlass.Int64(slot_raw % cutlass.Int32(3))
    off_m0 = (
        parity * maxt * world * cutlass.Int64(H // 2)
        + (cutlass.Int64(t) * world + rk) * cutlass.Int64(H // 2)
        + cutlass.Int64(cs // cutlass.Int32(2))
    )
    off_m1 = ((slot3 * world + rk) * maxt + cutlass.Int64(t)) * cutlass.Int64(
        H // 2
    ) + cutlass.Int64(cs // cutlass.Int32(2))
    byte_m2 = slot3 * stride_b + (
        (cutlass.Int64(t) * world + rk) * cutlass.Int64(H) + cutlass.Int64(cs)
    ) * cutlass.Int64(2)
    byte_off = cutlass.select_(
        mode == cutlass.Int64(0),
        off_m0 * cutlass.Int64(4),
        cutlass.select_(mode == cutlass.Int64(1), off_m1 * cutlass.Int64(4), byte_m2),
    )
    _multimem_st_v4_f32_if(mc + byte_off, w0, w1, w2, w3, pred)


@dsl_user_op
def _bar_arrive(bar_id: int, threads: int, *, loc=None, ip=None):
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
def _trap_after(elapsed, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [cutlass.Int64(elapsed).ir_value(loc=loc, ip=ip)],
        f"{{ .reg .pred p; setp.gt.s64 p, $0, {HANG_NS}; @p trap; }}",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _hang_tick(t0):
    now = _gtime()
    t1 = cutlass.select_(t0 == cutlass.Int64(0), now, t0)
    _trap_after(now - t1)
    return t1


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
    ) & cutlass.Int32(0xFF)


@dsl_user_op
def _e4m3_to_f32(b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _T.f32(),
            [cutlass.Int32(b)],
            "{\n.reg .b16 t, l, u;\n.reg .b32 h;\ncvt.u16.u32 t, $1;\ncvt.rn.f16x2.e4m3x2 h, t;\nmov.b32 {l, u}, h;\n"
            "cvt.f32.f16 $0, l;\n}",
            "=f,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _e2m1x2(hi, lo, *, loc=None, ip=None):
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
def _e4m3x2(hi, lo, *, loc=None, ip=None):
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
def _ex2(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(x)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", False, loc, ip)
    )


@dsl_user_op
def _ex2_full(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(x)], "ex2.approx.f32 $0, $1;", "=f,f", False, loc, ip)
    )


@dsl_user_op
def _bf16_round(x, *, loc=None, ip=None):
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
def _bf16_bits(x, *, loc=None, ip=None):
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
def _match_any(value, *, loc=None, ip=None):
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


@dsl_user_op
def _l2_prefetch(addr, nbytes, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(addr), cutlass.Int32(nbytes)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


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
def _atom_exch_relaxed_u32(addr, val, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Int64(addr), cutlass.Int32(val)],
            "atom.relaxed.gpu.global.exch.b32 $0, [$1], $2;",
            "=r,l,r",
            True,
            loc,
            ip,
        )
    )


@cute.jit
def _pdl_launch_dependents(loc_state: cutlass.Array, loc_slot, tidx):
    """Release PDL dependents from thread 0 only once all ``GRID_CTAS`` CTAs have entered."""
    if cutlass.const_expr(LOCALITY_MODE > 0):
        if tidx == cutlass.Int32(0):
            ent = _ld_acquire_u32(
                loc_state.subview(
                    cutlass.Int32(LOC_ENTER_OFF) + loc_slot * cutlass.Int32(LOC_ENTER_STRIDE)
                )
                .data_ptr()
                .toint()
            )
            if ent == cutlass.Int32(GRID_CTAS):
                cute.arch.griddepcontrol_launch_dependents()
    else:
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _claim_cta_slot(raw_bx, pref, loc_state: cutlass.Array, s_loc: cutlass.Array):
    """Claim a unique logical CTA slot in the active 4-slot ring; fast path hits ``pref``."""
    ep_addr = loc_state.subview(cutlass.Int32(LOC_EP_OFF) + raw_bx).data_ptr().toint()
    my_launch = _ld_relaxed_u32(ep_addr)
    slot = my_launch & cutlass.Int32(3)
    slot_off = slot * cutlass.Int32(LOC_CLAIM_STRIDE)
    claimed_bx = pref
    if _atom_exch_relaxed_u32(
        loc_state.subview(slot_off + pref).data_ptr().toint(), cutlass.Int32(1)
    ) != cutlass.Int32(0):
        found = cutlass.Int32(0)
        cand = pref
        rem_steps = cutlass.Int32(GRID_CTAS - 1)
        while (found == cutlass.Int32(0)) & (rem_steps > cutlass.Int32(0)):
            cand = cand + cutlass.Int32(1)
            if cand >= cutlass.Int32(GRID_CTAS):
                cand = cutlass.Int32(0)
            rem_steps = rem_steps - cutlass.Int32(1)
            caddr = loc_state.subview(slot_off + cand).data_ptr().toint()
            if _ld_relaxed_u32(caddr) == cutlass.Int32(0):
                if _atom_exch_relaxed_u32(caddr, cutlass.Int32(1)) == cutlass.Int32(0):
                    claimed_bx = cand
                    found = cutlass.Int32(1)
    if cutlass.const_expr(GRID_CTAS > NCTA + NSH):
        claimed_bx = cutlass.select_(
            claimed_bx < cutlass.Int32(NCTA + NSH), claimed_bx, cutlass.Int32(-1)
        )
    s_loc.store(claimed_bx, idx=0)
    s_loc.store(slot, idx=1)
    s_loc.store(my_launch + cutlass.Int32(1), idx=2)


@cute.jit
def _publish_cta_entry(raw_bx, loc_slot, next_launch, loc_state: cutlass.Array):
    """Advance ``launch_ep[raw_bx]``, clear quiescent slot ``(loc_slot + 2) & 3``, and signal arrival."""
    clr_slot = (loc_slot + cutlass.Int32(2)) & cutlass.Int32(3)
    _st_relaxed_u32(
        loc_state.subview(cutlass.Int32(LOC_EP_OFF) + raw_bx).data_ptr().toint(),
        next_launch,
    )
    _st_relaxed_u32(
        loc_state.subview(clr_slot * cutlass.Int32(LOC_CLAIM_STRIDE) + raw_bx).data_ptr().toint(),
        cutlass.Int32(0),
    )
    if raw_bx == cutlass.Int32(0):
        _st_relaxed_u32(
            loc_state.subview(
                cutlass.Int32(LOC_ENTER_OFF) + clr_slot * cutlass.Int32(LOC_ENTER_STRIDE)
            )
            .data_ptr()
            .toint(),
            cutlass.Int32(0),
        )
    _red_release_add(
        loc_state.subview(cutlass.Int32(LOC_ENTER_OFF) + loc_slot * cutlass.Int32(LOC_ENTER_STRIDE))
        .data_ptr()
        .toint(),
        cutlass.Int32(1),
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.global;", "", True, loc, ip)


@dsl_user_op
def _fence_proxy_alias(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.alias;", "~{memory}", True, loc, ip)


def _k128_osc(amax128):
    """ML4 1x128 FP8 quantization scale: amax floored at 1e-10, UE8M0 = ceil_pow2(amax / 448),
    exact inverse power of two (matching ``fp8_quantize_1x128_packed_ue8m0``)."""
    floored = cute.arch.fmax(amax128, cutlass.Float32(1.0e-10))
    raw = _mul_rn(floored, _rcp(cutlass.Float32(448.0))).bitcast(cutlass.Int32)
    code = ((raw >> cutlass.Int32(23)) & cutlass.Int32(0xFF)) + cutlass.select_(
        (raw & cutlass.Int32(0x7FFFFF)) != cutlass.Int32(0), cutlass.Int32(1), cutlass.Int32(0)
    )
    code = cutlass.select_(code > cutlass.Int32(254), cutlass.Int32(254), code)
    osc = ((cutlass.Int32(254) - code) << cutlass.Int32(23)).bitcast(cutlass.Float32)
    return code, osc


def _mx_words(v, osc):
    words = []
    for t in range(len(v) // 4):
        lo = _e4m3x2(_mul_rn(v[4 * t + 1], osc), _mul_rn(v[4 * t], osc))
        hi = _e4m3x2(_mul_rn(v[4 * t + 3], osc), _mul_rn(v[4 * t + 2], osc))
        words.append(lo | (hi << cutlass.Int32(16)))
    return words


def _twiddle(score):
    """Map fp32 bits so unsigned order matches fp32 order (cub TwiddleIn)."""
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
    return cutlass.inttoptr((base_row << 16) | col, 6, dtype)


@cute.jit
def _adv(stage, phase):
    stage = stage + cutlass.Int32(1)
    wrap = stage == cutlass.Int32(STAGES)
    return cutlass.select_(wrap, cutlass.Int32(0), stage), cutlass.select_(
        wrap, phase ^ cutlass.Int32(1), phase
    )


@cute.jit
def _seg(i0, i1, k):
    uf = i0 // cutlass.Int32(S1)
    ul = (i1 - cutlass.Int32(1)) // cutlass.Int32(S1)
    unit = uf + k - cutlass.Int32(1)
    unit = cutlass.select_(k == cutlass.Int32(0), ul, unit)
    unit = cutlass.select_(ul == uf, uf, unit)
    j0 = i0 - unit * cutlass.Int32(S1)
    j0 = cutlass.select_(j0 < cutlass.Int32(0), cutlass.Int32(0), j0)
    j1 = i1 - unit * cutlass.Int32(S1)
    j1 = cutlass.select_(j1 > cutlass.Int32(S1), cutlass.Int32(S1), j1)
    return unit, j0, j1


@cute.jit
def _nsegs(i0, i1):
    n = (i1 - cutlass.Int32(1)) // cutlass.Int32(S1) - i0 // cutlass.Int32(S1) + cutlass.Int32(1)
    return cutlass.select_(i1 > i0, n, cutlass.Int32(0))


@cute.jit
def _plan_range(s_plan: cutlass.Array, p):
    w = s_plan.load(idx=p)
    return w & cutlass.Int32(0xFFFF), w >> cutlass.Int32(16)


@cute.jit
def _sfb1_to_tmem(warp, lane, base_row, base_col, src: cutlass.Array, b1_ready: cutlass.Array):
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
    kt = kb16 >> cutlass.Int32(4)
    j = kt >> cutlass.Int32(2)
    n = (kt & cutlass.Int32(3)) * cutlass.Int32(QS) + t
    cc = (kb16 >> cutlass.Int32(1)) & cutlass.Int32(7)
    return (
        j * cutlass.Int32(NUM_BYTES_B1)
        + n * cutlass.Int32(KT_BYTES)
        + (cc ^ (n & cutlass.Int32(7))) * cutlass.Int32(16)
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
    """Quantize BF16 hidden states to NVFP4 matching ``fp4_quantize(x, gscale, 16)``."""
    sB1_32 = cutlass.Array(
        sB1.data_ptr(0), shape=(S1 * NUM_BYTES_B1 // 4,), dtype=cutlass.Int32, alignment=16
    )
    s_xsf8 = cutlass.Array(
        s_xsf.data_ptr(0), shape=(M_MAX * (H // 16),), dtype=cutlass.Int8, alignment=16
    )
    sc = cutlass.Float32(sfsc.load(idx=0))
    rsc = _rcp(sc)
    rsix = _rcp(cutlass.Float32(6.0))
    NBLK = M_MAX * (H // 16) // EPI_THREADS
    QB = 3 if NBLK % 3 == 0 else (2 if NBLK % 2 == 0 else 1)
    for rg in cutlass.range(NBLK // QB, unroll=1):
        wall = []
        for rr in cutlass.range_constexpr(QB):
            bq = tidx + (rg * cutlass.Int32(QB) + cutlass.Int32(rr)) * cutlass.Int32(EPI_THREADS)
            for h in cutlass.range_constexpr(2):
                wall.append(
                    xb32.load(
                        idx=bq * cutlass.Int32(8) + cutlass.Int32(4 * h),
                        vector_size=4,
                        alignment=16,
                    )
                )
        for rr in cutlass.range_constexpr(QB):
            b = tidx + (rg * cutlass.Int32(QB) + cutlass.Int32(rr)) * cutlass.Int32(EPI_THREADS)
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
                _e2m1x2(_mul_rn(xs[2 * z + 1], osc), _mul_rn(xs[2 * z], osc)) & cutlass.Int32(0xFF)
                for z in range(8)
            ]
            lo = (
                by[0]
                | (by[1] << cutlass.Int32(8))
                | (by[2] << cutlass.Int32(16))
                | (by[3] << cutlass.Int32(24))
            )
            hi = (
                by[4]
                | (by[5] << cutlass.Int32(8))
                | (by[6] << cutlass.Int32(16))
                | (by[7] << cutlass.Int32(24))
            )
            sB1_32.store((lo, hi), idx=_b1_addr(t, kb), alignment=8)
            s_xsf8.store(cutlass.Int8(sfb), idx=b)
    cute.arch.sync_warp()
    cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
    _sfb1_to_tmem(warp, lane, base_row, base_col, s_xsf, b1_ready)


@cute.jit
def _swiglu_quant_ml4(xv, gate_raw, is_up, out1_gate, out1):
    """ML4 standard SwiGLU FC1 epilogue + NVFP4 requantization (matching TRTLLM-Gen act_type=0).

    ``out1_gate = isc1 * ws2_13`` dequantizes ``gate_raw``; ``out1 = isc1 * ws2_13 / isc2``
    dequantizes ``up_raw`` (``xv``) and folds in the FC2 global quantizer scale ``1 / isc2``.
    Computes ``hc = (xv * out1) * silu(gate_raw * out1_gate)`` and quantizes each 16-element
    up-lane block to E2M1 + E4M3 scale.
    """
    g = _mul_rn(gate_raw, out1_gate)
    sgm = _rcp(_add_rn(_ex2(-_mul_rn(g, cutlass.Float32(_LOG2E))), cutlass.Float32(1.0)))
    silu_g = _mul_rn(g, sgm)
    hc = _mul_rn(_mul_rn(xv, out1), silu_g)
    hc = cutlass.select_(is_up, hc, cutlass.Float32(0.0))
    amax = cute.arch.fmax(cute.math.abs(hc), cutlass.Float32(0.0))
    for off in (16, 8, 4, 2, 1):
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, off))
    sfb = _e4m3_bits(_mul_rn(amax, cutlass.Float32(_RCP6)))
    sff = _e4m3_to_f32(sfb)
    osc = cutlass.select_(sff != cutlass.Float32(0.0), _rcp(sff), cutlass.Float32(0.0))
    return _mul_rn(hc, osc), sfb


@cute.jit
def _sfa_to_tmem(sSFA: cutlass.Array, stage, base_row, base_col):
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
def _sf1_cp_array(
    lane, stage, sf_line, c, sSFA: cutlass.Array, s1w: cutlass.Array, ab_full: cutlass.Array
):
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
    blk_loc,
    t2: cutlass.Constexpr,
    n_here,
    is_d1,
    s_el: cutlass.Array,
    sSFA: cutlass.Array,
    s2w_d0: cutlass.Array,
    s2w_d1: cutlass.Array,
    ab_full: cutlass.Array,
):
    dst0 = stage * cutlass.Int32(NUM_WORDS_SFA) + lane * cutlass.Int32(4)
    rb_stride = SF2_RB_HALF if LOCALITY_MODE == 1 else SF2_RB
    for jj in cutlass.range_constexpr(4):
        if cutlass.Int32(jj) < n_here:
            e = s_el.load(idx=g * cutlass.Int32(4) + cutlass.Int32(jj))
            if cutlass.const_expr(LOCALITY_MODE == 2):
                e_d1 = e >= cutlass.Int32(HALF_E)
                e_loc = cutlass.select_(e_d1, e - cutlass.Int32(HALF_E), e)
                src0 = (
                    (
                        (e_loc * cutlass.Int32(SF2_RB) + (blk_loc >> cutlass.Int32(2)))
                        * cutlass.Int32(SF2_KA)
                        + cutlass.Int32(4 * t2)
                    )
                    * cutlass.Int32(128)
                    + lane * cutlass.Int32(4)
                    + (blk_loc & cutlass.Int32(3))
                )
                for kb in cutlass.range_constexpr(_nkb2(t2)):
                    if e_d1:
                        prims.cp_async_shared_global(
                            sSFA.subview(dst0 + cutlass.Int32(kb * 128 + jj)),
                            s2w_d1.subview(src0 + cutlass.Int32(kb * 128)),
                            4,
                            "ca",
                        )
                    else:
                        prims.cp_async_shared_global(
                            sSFA.subview(dst0 + cutlass.Int32(kb * 128 + jj)),
                            s2w_d0.subview(src0 + cutlass.Int32(kb * 128)),
                            4,
                            "ca",
                        )
            else:
                src0 = (
                    (
                        (e * cutlass.Int32(rb_stride) + (blk_loc >> cutlass.Int32(2)))
                        * cutlass.Int32(SF2_KA)
                        + cutlass.Int32(4 * t2)
                    )
                    * cutlass.Int32(128)
                    + lane * cutlass.Int32(4)
                    + (blk_loc & cutlass.Int32(3))
                )
                for kb in cutlass.range_constexpr(_nkb2(t2)):
                    if cutlass.const_expr(LOCALITY_MODE == 1):
                        if is_d1:
                            prims.cp_async_shared_global(
                                sSFA.subview(dst0 + cutlass.Int32(kb * 128 + jj)),
                                s2w_d1.subview(src0 + cutlass.Int32(kb * 128)),
                                4,
                                "ca",
                            )
                        else:
                            prims.cp_async_shared_global(
                                sSFA.subview(dst0 + cutlass.Int32(kb * 128 + jj)),
                                s2w_d0.subview(src0 + cutlass.Int32(kb * 128)),
                                4,
                                "ca",
                            )
                    else:
                        prims.cp_async_shared_global(
                            sSFA.subview(dst0 + cutlass.Int32(kb * 128 + jj)),
                            s2w_d0.subview(src0 + cutlass.Int32(kb * 128)),
                            4,
                            "ca",
                        )
    prims.cp_async_mbarrier_arrive(ab_full.subview(stage), noinc=True)
    cute.arch.sync_warp()


@cute.jit
def _sh_issue(
    lane, sid, g, s_big: cutlass.Array, sh_full: cutlass.Array, sh_pretiled: cutlass.Array
):
    st = g % cutlass.Int32(SH_NST)
    bar = sh_full.subview(st)
    if lane == 0:
        src = (sid * cutlass.Int32(SH_STAGES) + g) * cutlass.Int32(SH_STAGE_BYTES)
        prims.mbarrier_arrive_expect_tx(bar, SH_STAGE_BYTES)
        prims.cp_async_bulk_shared_cluster_global(
            s_big.subview(st * cutlass.Int32(NUM_BYTES_A)), sh_pretiled.subview(src), bar, 16384
        )
        prims.cp_async_bulk_shared_cluster_global(
            s_big.subview(cutlass.Int32(_SB_SPL) + st * cutlass.Int32(512)),
            sh_pretiled.subview(src + cutlass.Int32(16384)),
            bar,
            512,
        )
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
    sh_pretiled: cutlass.Array,
    hx: cutlass.Array,
    dnx: cutlass.Array,
    arp: cutlass.Array,
    tmem_ptr_i32: cutlass.Array,
    loc_state: cutlass.Array,
    loc_slot,
):
    """ML4 shared expert CTA (24 dedicated CTAs): FP8_PB_WO (replicated K128 -> K32 UE8M0) + exact
    1x128 activation quantization + standard SwiGLU (``silu(gate) * up``)."""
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
    base_col = tmem_raw & 0xFFFF
    base_row = tmem_raw >> 16

    if warp == 0:
        for g in cutlass.range_constexpr(SH_NST):
            _sh_issue(lane, sid, cutlass.Int32(g), s_big, sh_full, sh_pretiled)
        for r in cutlass.range_constexpr(SH_PF):
            pg = cutlass.Int32(SH_NST) + lane * cutlass.Int32(SH_PF) + cutlass.Int32(r)
            if pg < cutlass.Int32(SH_STAGES):
                _l2_prefetch(
                    sh_pretiled.subview(
                        (sid * cutlass.Int32(SH_STAGES) + pg) * cutlass.Int32(SH_STAGE_BYTES)
                    )
                    .data_ptr()
                    .toint(),
                    SH_STAGE_BYTES,
                )

    cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(not LATE_TRIGGER):
        if arp.load(idx=0) == cutlass.Int64(0):
            if cutlass.const_expr(LOCALITY_MODE > 0):
                if sid == cutlass.Int32(0):
                    _pdl_launch_dependents(loc_state, loc_slot, tidx)
            else:
                cute.arch.griddepcontrol_launch_dependents()
    if tidx == 0:
        _stamp(tdbg, bx, 1)
    ep = epochs.load(idx=bx)
    tag16 = (ep & cutlass.Int32(0x7FFF)) | cutlass.Int32(0x8000)
    NQ = THREADS - 64

    if warp == 0:
        for g in cutlass.range(SH_NST, SH_STAGES, unroll=1):
            _wait(
                sh_empty.subview(g % cutlass.Int32(SH_NST)),
                ((g // cutlass.Int32(SH_NST)) - cutlass.Int32(1)) & cutlass.Int32(1),
            )
            _sh_issue(lane, sid, g, s_big, sh_full, sh_pretiled)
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
        tcol = (base_row << 16) | base_col
        _wait(b_gu_rdy, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        for g in cutlass.range(SH_STAGES, unroll=1):
            st = g % cutlass.Int32(SH_NST)
            if g == cutlass.Int32(SH_GU_TOTAL):
                _wait(b_dn_rdy, 0)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            _wait(sh_full.subview(st), (g // cutlass.Int32(SH_NST)) & cutlass.Int32(1))
            cute.arch.sync_warp()
            prims.mbarrier_arrive(sh_empty.subview(st))
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            if prims.elect_sync():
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
                if g < cutlass.Int32(SH_GU_TOTAL):
                    if cutlass.const_expr(SH_GU_PASSES == 1):
                        gp = cutlass.Int32(0)
                        gg = g
                    else:
                        gp = g // cutlass.Int32(SH_GT)
                        gg = g - gp * cutlass.Int32(SH_GT)
                    db = desc_bx + cutlass.Int64(gg * cutlass.Int32(SH_NB * 128 >> 4))
                    for kb in cutlass.range_constexpr(4):
                        prims.tcgen05_mma_block_scale(
                            prims.MMABlockScaleKind.MXF8F6F4,
                            prims.CTAGroup.CTA_1,
                            cutlass.inttoptr(
                                tcol + SH_ACC_GU + gp * cutlass.Int32(8), 6, cutlass.Float32
                            ),
                            da + 2 * kb,
                            db + 2 * kb,
                            idesc_gu.set_sf_ids(a_sf_id=kb, b_sf_id=kb),
                            (gg > cutlass.Int32(0)) | cutlass.Boolean(kb > 0),
                            cutlass.inttoptr(
                                tcol + SH_SFA + st * cutlass.Int32(4), 6, cutlass.Int32
                            ),
                            cutlass.inttoptr(
                                tcol + SH_SFB_GU + gg * cutlass.Int32(4), 6, cutlass.Int32
                            ),
                        )
                    prims.tcgen05_commit(sh_empty.subview(st))
                    if g == cutlass.Int32(SH_GU_TOTAL - 1):
                        prims.tcgen05_commit(acc_gu)
                else:
                    gd = g - cutlass.Int32(SH_GU_TOTAL)
                    jt = gd // cutlass.Int32(SH_DKT)
                    kt = gd - jt * cutlass.Int32(SH_DKT)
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
        # Exact ML4 1x128 activation quantization: consecutive 4 lanes hold the 4 K32 sub-blocks
        # of one K128 block, so 2 butterfly shuffles compute the exact K128 amax.
        qt = tidx - cutlass.Int32(64)
        for r in cutlass.range_constexpr((M_MAX * SH_KB + NQ - 1) // NQ):
            q_ = qt + cutlass.Int32(r * NQ)
            vals = [cutlass.Float32(0.0) for _ in range(32)]
            amax = cutlass.Float32(0.0)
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
                for z in cutlass.range_constexpr(4):
                    v4 = wv[z]
                    for y in cutlass.range_constexpr(4):
                        w0 = cutlass.Int32(v4[y])
                        lo = (w0 << cutlass.Int32(16)).bitcast(cutlass.Float32)
                        hi = (w0 & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
                        vals[8 * z + 2 * y] = lo
                        vals[8 * z + 2 * y + 1] = hi
                        amax = cute.arch.fmax(amax, cute.math.abs(lo))
                        amax = cute.arch.fmax(amax, cute.math.abs(hi))
            # Full-warp butterfly reduction outside the guard so all 32 lanes converge for shfl.sync.
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1))
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 2))
            code, osc = _k128_osc(amax)
            if q_ < cutlass.Int32(M_MAX * SH_KB):
                t = q_ // cutlass.Int32(SH_KB)
                b = q_ - t * cutlass.Int32(SH_KB)
                words = _mx_words(vals, osc)
                kt = b >> cutlass.Int32(2)
                sl = kt // cutlass.Int32(SH_GT)
                it = kt - sl * cutlass.Int32(SH_GT)
                n = sl * cutlass.Int32(8) + t
                c0 = (b & cutlass.Int32(3)) * cutlass.Int32(2)
                rw = (
                    cutlass.Int32(_SB_BX) + it * cutlass.Int32(SH_NB * 128) + n * cutlass.Int32(128)
                ) >> cutlass.Int32(2)
                big32.store(
                    (words[0], words[1], words[2], words[3]),
                    idx=rw + ((c0 ^ (n & cutlass.Int32(7))) << cutlass.Int32(2)),
                    alignment=16,
                )
                big32.store(
                    (words[4], words[5], words[6], words[7]),
                    idx=rw
                    + (((c0 + cutlass.Int32(1)) ^ (n & cutlass.Int32(7))) << cutlass.Int32(2)),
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
                    idx=(
                        cutlass.Int32(_SB_XC)
                        + cutlass.select_(ok, t, cutlass.Int32(0)) * cutlass.Int32(SH_KB)
                        + kt * cutlass.Int32(4)
                    )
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

            _wait(acc_gu, 0)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for gp in cutlass.range_constexpr(SH_GU_PASSES):
                if cutlass.const_expr(SH_SPLIT == 1):
                    av = prims.tcgen05_ld(
                        "32x32b",
                        _tptr(
                            base_row + qd * cutlass.Int32(32),
                            base_col + SH_ACC_GU + gp * 8,
                            cutlass.Float32,
                        ),
                        num=8,
                    )
                    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                    for tt in cutlass.range_constexpr(8):
                        tot = _add_rn(cutlass.Float32(0.0), cutlass.Float32(av[tt]))
                        bigf.store(
                            _bf16_round(tot),
                            idx=cutlass.Int32(_SB_GU // 4)
                            + (qd * cutlass.Int32(32) + lane) * cutlass.Int32(8)
                            + cutlass.Int32(tt),
                        )
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
                elif cutlass.const_expr(SH_SPLIT == 2):
                    av = prims.tcgen05_ld(
                        "32x32b",
                        _tptr(
                            base_row + qd * cutlass.Int32(32),
                            base_col + SH_ACC_GU,
                            cutlass.Float32,
                        ),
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

                # Standard SwiGLU: h = silu(gate) * up = (ga / (1 + exp(-ga))) * up
                for r in cutlass.range_constexpr((SH_PASS_ROWS * M_MAX + 127) // 128):
                    pq = et + cutlass.Int32(r * 128)
                    if pq < cutlass.Int32(SH_PASS_ROWS * M_MAX):
                        p = pq // cutlass.Int32(M_MAX)
                        tt = pq - p * cutlass.Int32(M_MAX)
                        ga = cutlass.Float32(
                            bigf.load(idx=cutlass.Int32(_SB_GU // 4) + p * cutlass.Int32(8) + tt)
                        )
                        up = cutlass.Float32(
                            bigf.load(
                                idx=cutlass.Int32(_SB_GU // 4)
                                + (cutlass.Int32(SH_GU_ROW_STRIDE) + p) * cutlass.Int32(8)
                                + tt
                            )
                        )
                        q_e2 = _ex2_full(_mul_rn(-ga, cutlass.Float32(_LOG2E)))
                        q_sg = _div_full(cutlass.Float32(1.0), _add_rn(q_e2, cutlass.Float32(1.0)))
                        q_h = _mul_rn(up, _mul_rn(q_sg, ga))
                        _st_relaxed_u32(
                            hx.subview(
                                tt * cutlass.Int32(SH_I)
                                + sid * cutlass.Int32(SH_ROWS)
                                + cutlass.Int32(gp * SH_PASS_ROWS)
                                + p
                            )
                            .data_ptr()
                            .toint(),
                            (tag16 << cutlass.Int32(16)) | _bf16_bits(q_h),
                        )
                if cutlass.const_expr(SH_GU_PASSES > 1 and gp < SH_GU_PASSES - 1):
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)

            # Gather shared h across all 24 shared CTAs and quantize exact 1x128 FP8 for down.
            for rr in cutlass.range_constexpr((M_MAX * SH_DKB + 127) // 128):
                q_ = et + cutlass.Int32(rr * 128)
                vals = [cutlass.Float32(0.0) for _ in range(32)]
                amax = cutlass.Float32(0.0)
                if q_ < cutlass.Int32(M_MAX * SH_DKB):
                    t = q_ // cutlass.Int32(SH_DKB)
                    kb = q_ - t * cutlass.Int32(SH_DKB)
                    base = t * cutlass.Int32(SH_I) + kb * cutlass.Int32(32)
                    hv = [cutlass.Int32(0) for _ in range(32)]
                    pend = cutlass.Int32(1)
                    t0h = cutlass.Int64(0)
                    while pend != cutlass.Int32(0):
                        t0h = _hang_tick(t0h)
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
                            okw = okw & (
                                ((hv[z] >> cutlass.Int32(16)) & cutlass.Int32(0xFFFF)) == tag16
                            )
                        pend = cutlass.select_(okw, cutlass.Int32(0), cutlass.Int32(1))
                    for z in cutlass.range_constexpr(32):
                        v_z = (hv[z] << cutlass.Int32(16)).bitcast(cutlass.Float32)
                        vals[z] = v_z
                        amax = cute.arch.fmax(amax, cute.math.abs(v_z))
                # Full-warp butterfly reduction outside the guard so all 32 lanes converge for shfl.sync.
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1))
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 2))
                code, osc = _k128_osc(amax)
                if q_ < cutlass.Int32(M_MAX * SH_DKB):
                    t = q_ // cutlass.Int32(SH_DKB)
                    kb = q_ - t * cutlass.Int32(SH_DKB)
                    words = _mx_words(vals, osc)
                    kt = kb >> cutlass.Int32(2)
                    c0 = (kb & cutlass.Int32(3)) * cutlass.Int32(2)
                    rw = (
                        cutlass.Int32(_SB_BH) + kt * cutlass.Int32(1024) + t * cutlass.Int32(128)
                    ) >> cutlass.Int32(2)
                    big32.store(
                        (words[0], words[1], words[2], words[3]),
                        idx=rw + ((c0 ^ t) << cutlass.Int32(2)),
                        alignment=16,
                    )
                    big32.store(
                        (words[4], words[5], words[6], words[7]),
                        idx=rw + (((c0 + cutlass.Int32(1)) ^ t) << cutlass.Int32(2)),
                        alignment=16,
                    )
                    big8.store(cutlass.Int8(code), idx=cutlass.Int32(_SB_HC) + q_)
            prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=SHX_BAR + 1, number_of_threads=128)
            okh = lane < cutlass.Int32(M_MAX)
            for kt in cutlass.range_constexpr(SH_DKT):
                wsf = big32.load(
                    idx=(
                        cutlass.Int32(_SB_HC)
                        + cutlass.select_(okh, lane, cutlass.Int32(0)) * cutlass.Int32(SH_DKB)
                        + cutlass.Int32(4 * kt)
                    )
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

            _wait(acc_dn, 0)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for jt in cutlass.range_constexpr(SH_DN_JT):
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
                    sid * cutlass.Int32(128 * SH_DN_JT)
                    + cutlass.Int32(128 * jt)
                    + qd * cutlass.Int32(32)
                    + lane
                )
                for tt in cutlass.range_constexpr(M_MAX):
                    _st_relaxed_u32(
                        dnx.subview(cutlass.Int32(tt * H) + rowo).data_ptr().toint(),
                        (tag16 << cutlass.Int32(16)) | _bf16_bits(cutlass.Float32(dv[tt])),
                    )
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)

    cute.arch.sync_warp()
    prims.barrier_cta_sync(0)
    if warp == 1:
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        prims.tcgen05_dealloc(cutlass.inttoptr(tmem_raw, 6, cutlass.Float32), SH_TMEM)
    if tidx == 0:
        epochs.store(ep + cutlass.Int32(1), idx=bx)
    if cutlass.const_expr(
        LOCALITY_MODE > 0 and ((not LATE_TRIGGER) or (TAIL_TRIGGER and NHEAVY > 0))
    ):
        if (sid == cutlass.Int32(0)) & (arp.load(idx=0) == cutlass.Int64(0)):
            _pdl_launch_dependents(loc_state, loc_slot, tidx)


@cute.kernel
def ml4_moe_kernel(
    tma_a1_d0: cutlass.GridConstant[cuda.TensorMap],
    tma_a1_d1: cutlass.GridConstant[cuda.TensorMap],
    tma_a2_d0: cutlass.GridConstant[cuda.TensorMap],
    tma_a2_d1: cutlass.GridConstant[cuda.TensorMap],
    logits: cutlass.Array,  # f32 [M, 128] (when not FUSED_ROUTER)
    x32: cutlass.Array,  # int32 words of x_fp4 (when not FUSED_ROUTER)
    xsf32: cutlass.Array,  # int32 words of x_sf (when not FUSED_ROUTER)
    escal: cutlass.Array,  # f32 [4, 128]: out1_gate, out1, out2, pad
    plan: cutlass.Array,  # int32 [4 M + 1, NCTA, NG_CAP + 1]
    partials: cutlass.Array,  # int32 [G_CAP * U1, M, 32]
    hbuf32: cutlass.Array,  # int32 [HB_REPL * HB_STRIDE]
    epochs: cutlass.Array,  # int32 [NCTA + NSH]
    out: cutlass.Array,  # bf16 [M * 6144]
    route_dbg: cutlass.Array,  # int32 [M, 8]
    tdbg: cutlass.Array,  # int64 [NCTA + NSH, 64]
    xb32: cutlass.Array,  # FUSED_ROUTER: bf16 hidden [M, 6144] as int32 pairs
    rw32: cutlass.Array,  # FUSED_ROUTER: bf16 router weight [128, 6144] as int32 pairs
    sfsc: cutlass.Array,  # FUSED_ROUTER: f32 [1] gscale = 1 / isc1
    lgbuf: cutlass.Array,  # FUSED_ROUTER: int64 [LG_REPL * LG_STRIDE]
    sh_pretiled: cutlass.Array,  # SHARED: uint8 pre-tiled shared weights
    hx: cutlass.Array,  # SHARED: int32 [M * SH_I]
    dnx: cutlass.Array,  # SHARED: int32 [M * H]
    arp: cutlass.Array,  # int64 [8]: [enable, mc, flags_or_state, rank, world, maxt, mode, 0]
    s1w_d0: cutlass.Array,  # int32 words of fc1_s (or die-0 half in n_split)
    s1w_d1: cutlass.Array,  # int32 words of fc1_s die-1 half (n_split)
    s2w_d0: cutlass.Array,  # int32 words of fc2_s (or die-0 half in n_split / expert_half)
    s2w_d1: cutlass.Array,  # int32 words of fc2_s die-1 half (n_split / expert_half)
    img32: cutlass.Array,  # B2IMG: int32 [NG_CAP * IMG_BYTES // 4]
    b2cnt: cutlass.Array,  # B2IMG: int32 [NG_CAP * 8 + 8]
    lmap: cutlass.Array,  # LOCALITY_MODE > 0: int32 [GRID_CTAS] smid -> preferred slot [0, GRID_CTAS)
    loc_state: cutlass.Array,  # LOCALITY_MODE > 0: int32 [LOC_STATE_WORDS] 4-slot claim ring
):
    tidx, _, _ = cute.arch.thread_idx()
    raw_bx, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tidx % 32

    s_big = cutlass.Array(cutlass.Int8, BIG, space=cutlass.AddressSpace.smem, alignment=1024)
    sA = cutlass.Array(
        s_big.data_ptr(0), shape=(NUM_BYTES_A * STAGES,), dtype=cutlass.Int8, alignment=1024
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
        s_big.data_ptr(_OFF_B2),
        shape=(2 * KT2 * NUM_BYTES_B2,),
        dtype=cutlass.Int8,
        alignment=1024,
    )
    sSFB2 = cutlass.Array(
        s_big.data_ptr(_OFF_SFB2),
        shape=(2 * KT2 * NUM_KB * 128,),
        dtype=cutlass.Int32,
        alignment=1024,
    )
    ys = cutlass.Array(
        cutlass.Float32,
        NB2_CAP * M_MAX * TOP_K * R2,
        space=cutlass.AddressSpace.smem,
        alignment=16,
    )
    s_part = cutlass.Array(
        cutlass.Float32, 2 * M_MAX * C1 * R1, space=cutlass.AddressSpace.smem, alignment=16
    )
    s_red = cutlass.Array(cutlass.Float32, 9 * M_MAX, space=cutlass.AddressSpace.smem, alignment=16)
    s_xsf = cutlass.Array(
        cutlass.Int32,
        M_MAX * (H // 64) if FUSED_ROUTER else 4,
        space=cutlass.AddressSpace.smem,
        alignment=16,
    )
    ab_full = cutlass.Array(cutlass.Int64, STAGES, space=cutlass.AddressSpace.smem, alignment=8)
    ab_empty = cutlass.Array(cutlass.Int64, STAGES, space=cutlass.AddressSpace.smem, alignment=8)
    acc_full = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    acc_empty = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    acc2_full = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    acc2_empty = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b2_ready = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b2_free = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    fc1_done = cutlass.Array(cutlass.Int64, 4, space=cutlass.AddressSpace.smem, alignment=8)
    b1_ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    x_bar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    img_bar = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
    s_el = cutlass.Array(cutlass.Int32, G_CAP + 1, space=cutlass.AddressSpace.smem, alignment=16)
    s_kpos = cutlass.Array(
        cutlass.Int32, G_CAP * M_MAX, space=cutlass.AddressSpace.smem, alignment=16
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
    s_esc = cutlass.Array(cutlass.Float32, 4 * G_CAP, space=cutlass.AddressSpace.smem, alignment=16)
    if cutlass.const_expr(SHARED):
        sh_bar = cutlass.Array(cutlass.Int64, 32, space=cutlass.AddressSpace.smem, alignment=8)

    if cutlass.const_expr(LOCALITY_MODE > 0):
        s_loc = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
        pref = cute.arch.make_warp_uniform(lmap.load(idx=_smid()))
        need_claim = pref < cutlass.Int32(NCTA)
        bx = pref
        loc_slot = cutlass.Int32(0)
        if not need_claim:
            if tidx == cutlass.Int32(CLAIM_TID):
                _claim_cta_slot(raw_bx, pref, loc_state, s_loc)
            prims.barrier_cta_sync(0)
            bx = cute.arch.make_warp_uniform(s_loc.load(idx=0))
            loc_slot = cute.arch.make_warp_uniform(s_loc.load(idx=1))
            if tidx == cutlass.Int32(CLAIM_TID):
                _publish_cta_entry(raw_bx, loc_slot, s_loc.load(idx=2), loc_state)
        is_routed = (bx >= cutlass.Int32(0)) & (bx < cutlass.Int32(NCTA))
    else:
        pref = raw_bx
        need_claim = cutlass.Boolean(False)
        bx = raw_bx
        loc_slot = cutlass.Int32(0)
        is_routed = (
            bx < cutlass.Int32(NCTA) if cutlass.const_expr(SHARED) else cutlass.Boolean(True)
        )

    if is_routed:
        # Routed SMs (pref < NCTA) overlap atomic slot claim on CLAIM_TID with mbarrier/TMEM/rwv init.
        if cutlass.const_expr(LOCALITY_MODE > 0):
            if need_claim & (tidx == cutlass.Int32(CLAIM_TID)):
                _claim_cta_slot(raw_bx, pref, loc_state, s_loc)
        is_d1 = bx >= cutlass.Int32(HALF_NCTA)
        die_i = cutlass.select_(is_d1, cutlass.Int32(1), cutlass.Int32(0))
        u1_local = HALF_U1 if LOCALITY_MODE == 1 else U1
        sf1_rb_local = SF1_RB_HALF if LOCALITY_MODE == 1 else SF1_RB

        if warp == 0:
            if tidx < STAGES:
                prims.mbarrier_init(ab_full.subview(tidx), 33)
                prims.mbarrier_init(ab_empty.subview(tidx), 1)
            if tidx < 2:
                prims.mbarrier_init(acc_full.subview(tidx), 1)
                prims.mbarrier_init(acc_empty.subview(tidx), EPI_THREADS)
                prims.mbarrier_init(acc2_full.subview(tidx), 1)
                prims.mbarrier_init(acc2_empty.subview(tidx), EPI_THREADS)
                prims.mbarrier_init(b2_ready.subview(tidx), 1)
                prims.mbarrier_init(b2_free.subview(tidx), EPI_THREADS)
                if cutlass.const_expr(B2IMG):
                    prims.mbarrier_init(img_bar.subview(tidx), 1)
            if tidx < 4:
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
            if cutlass.const_expr(LOCALITY_MODE == 1):
                if is_d1:
                    prims.prefetch_tensormap(tma_a1_d1.get_ptr())
                    prims.prefetch_tensormap(tma_a2_d1.get_ptr())
                else:
                    prims.prefetch_tensormap(tma_a1_d0.get_ptr())
                    prims.prefetch_tensormap(tma_a2_d0.get_ptr())
            else:
                prims.prefetch_tensormap(tma_a1_d0.get_ptr())
                prims.prefetch_tensormap(tma_a2_d0.get_ptr())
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

        # Preload BF16 router weight pairs before PDL wait (2x less bandwidth than FP32).
        rwv = []
        if cutlass.const_expr(FUSED_ROUTER):
            tg = cutlass.select_(tidx < cutlass.Int32(GEMV_THREADS), tidx, cutlass.Int32(0))
            for rg in cutlass.range_constexpr(NGEMV):
                eg = bx + cutlass.Int32(rg * NCTA)
                rbx = cutlass.select_(eg < cutlass.Int32(NROUTE), eg, cutlass.Int32(0))
                rwv.append(
                    [
                        rw32.load(
                            idx=rbx * cutlass.Int32(H // 2)
                            + tg * cutlass.Int32(2)
                            + cutlass.Int32(512 * j),
                            vector_size=2,
                            alignment=8,
                        )
                        for j in range(H // 1024)
                    ]
                )

        prims.fence_mbarrier_init()
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.sync_warp()
        prims.barrier_cta_sync(0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)

        run_routed = cutlass.Boolean(True)
        rwv_valid = cutlass.Boolean(True)
        if cutlass.const_expr(LOCALITY_MODE > 0):
            if need_claim:
                bx = cute.arch.make_warp_uniform(s_loc.load(idx=0))
                loc_slot = cute.arch.make_warp_uniform(s_loc.load(idx=1))
                if tidx == cutlass.Int32(CLAIM_TID):
                    _publish_cta_entry(raw_bx, loc_slot, s_loc.load(idx=2), loc_state)
                if bx != pref:
                    if (bx >= cutlass.Int32(0)) & (bx < cutlass.Int32(NCTA)):
                        rwv_valid = cutlass.Boolean(False)
                        is_d1 = bx >= cutlass.Int32(HALF_NCTA)
                        die_i = cutlass.select_(is_d1, cutlass.Int32(1), cutlass.Int32(0))
                        if warp == W_WARP:
                            if cutlass.const_expr(LOCALITY_MODE == 1):
                                if is_d1:
                                    prims.prefetch_tensormap(tma_a1_d1.get_ptr())
                                    prims.prefetch_tensormap(tma_a2_d1.get_ptr())
                                else:
                                    prims.prefetch_tensormap(tma_a1_d0.get_ptr())
                                    prims.prefetch_tensormap(tma_a2_d0.get_ptr())
                            for i in cutlass.range_constexpr(
                                ((G_CAP + 1) * (NG_CAP + 1) + 31) // 32
                            ):
                                q = lane + cutlass.Int32(32 * i)
                                if q < cutlass.Int32((G_CAP + 1) * (NG_CAP + 1)):
                                    gq = q // cutlass.Int32(NG_CAP + 1)
                                    s_plan_all.store(
                                        plan.load(
                                            idx=(gq * cutlass.Int32(NCTA) + bx)
                                            * cutlass.Int32(NG_CAP + 1)
                                            + q
                                            - gq * cutlass.Int32(NG_CAP + 1)
                                        ),
                                        idx=q,
                                    )
                        prims.barrier_cta_sync(0)
                    else:
                        if warp == MMA_WARP:
                            prims.tcgen05_dealloc(
                                cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Float32),
                                TMEM_COLS,
                            )
                        prims.barrier_cta_sync(0)
                        run_routed = cutlass.Boolean(False)

        if run_routed:
            tmem_raw = tmem_ptr_i32.load()
            base_col = tmem_raw & 0xFFFF
            base_row = tmem_raw >> 16

            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(XSTAGE):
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
            ar_on = arp.load(idx=0) != cutlass.Int64(0)
            ar_off = arp.load(idx=0) == cutlass.Int64(0)
            if cutlass.const_expr(not LATE_TRIGGER):
                if ar_off:
                    if cutlass.const_expr(LOCALITY_MODE > 0):
                        if bx < cutlass.Int32(4):
                            _pdl_launch_dependents(loc_state, loc_slot, tidx)
                    else:
                        cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(LATE_TRIGGER and TAIL_TRIGGER and NHEAVY > 0):
                if ar_off & (bx < cutlass.Int32(NHEAVY)):
                    _pdl_launch_dependents(loc_state, loc_slot, tidx)
            if cutlass.const_expr(EARLY_AR):
                if ar_on:
                    if cutlass.const_expr(LOCALITY_MODE > 0):
                        if bx < cutlass.Int32(4):
                            _pdl_launch_dependents(loc_state, loc_slot, tidx)
                    else:
                        cute.arch.griddepcontrol_launch_dependents()

            ep = epochs.load(idx=bx)
            tagv = ((ep & cutlass.Int32(0x7F)) | cutlass.Int32(0x80)) << cutlass.Int32(24)
            tag16 = (ep & cutlass.Int32(0x7FFF)) | cutlass.Int32(0x8000)
            ltag = cutlass.Int64(ep + cutlass.Int32(1)) << cutlass.Int64(32)

            # ---- Fused BF16 router GEMV -> FP32 logits
            if cutlass.const_expr(FUSED_ROUTER):
                for rg in cutlass.range_constexpr(NGEMV):
                    eg = bx + cutlass.Int32(rg * NCTA)
                    if (eg < cutlass.Int32(NROUTE)) & (tidx < cutlass.Int32(GEMV_THREADS)):
                        accs = [cutlass.Float32(0.0) for _ in range(M_MAX)]
                        xsrc = xb32
                        if cutlass.const_expr(GEMV_SMEM and XSTAGE):
                            _wait(x_bar.subview(0), 0)
                            xsrc = cutlass.Array(
                                s_big.data_ptr(0),
                                shape=(M_MAX * H // 2,),
                                dtype=cutlass.Int32,
                                alignment=16,
                            )
                        for j in cutlass.range_constexpr(H // 1024):
                            r0 = cutlass.Int32(rwv[rg][j][0])
                            r1 = cutlass.Int32(rwv[rg][j][1])
                            if cutlass.const_expr(LOCALITY_MODE > 0):
                                if not rwv_valid:
                                    rw_c = rw32.load(
                                        idx=eg * cutlass.Int32(H // 2)
                                        + tidx * cutlass.Int32(2)
                                        + cutlass.Int32(512 * j),
                                        vector_size=2,
                                        alignment=8,
                                    )
                                    r0 = cutlass.Int32(rw_c[0])
                                    r1 = cutlass.Int32(rw_c[1])
                            w0 = (r0 << cutlass.Int32(16)).bitcast(cutlass.Float32)
                            w1 = (r0 & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
                            w2 = (r1 << cutlass.Int32(16)).bitcast(cutlass.Float32)
                            w3 = (r1 & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
                            for t in cutlass.range_constexpr(M_MAX):
                                xw = xsrc.load(
                                    idx=cutlass.Int32(t * (H // 2) + 512 * j)
                                    + tidx * cutlass.Int32(2),
                                    vector_size=2,
                                    alignment=8,
                                )
                                x0 = cutlass.Int32(xw[0])
                                x1 = cutlass.Int32(xw[1])
                                a = accs[t]
                                a = _fma_rn(
                                    (x0 << cutlass.Int32(16)).bitcast(cutlass.Float32), w0, a
                                )
                                a = _fma_rn(
                                    (x0 & cutlass.Int32(-65536)).bitcast(cutlass.Float32), w1, a
                                )
                                a = _fma_rn(
                                    (x1 << cutlass.Int32(16)).bitcast(cutlass.Float32), w2, a
                                )
                                a = _fma_rn(
                                    (x1 & cutlass.Int32(-65536)).bitcast(cutlass.Float32), w3, a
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
                                sacc = _add_rn(
                                    sacc, s_red.load(idx=cutlass.Int32(w * M_MAX) + tidx)
                                )
                            s_red.store(sacc, idx=cutlass.Int32(8 * M_MAX) + tidx)
                        cute.arch.sync_warp()
                        cute.arch.barrier(barrier_id=GEMV_BAR, number_of_threads=GEMV_THREADS)
                        if tidx < LG_REPL:
                            for t in cutlass.range_constexpr(M_MAX):
                                lw = ltag | (
                                    cutlass.Int64(
                                        cutlass.Float32(s_red.load(idx=8 * M_MAX + t)).bitcast(
                                            cutlass.Int32
                                        )
                                    )
                                    & cutlass.Int64(0xFFFFFFFF)
                                )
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

            # ---- ML4 Softmax Top-4 Renormalized Routing (exact tie-break to lower expert id)
            if ((warp >= W_WARP) & (warp < cutlass.Int32(W_WARP + NRW0))) | (
                (warp >= cutlass.Int32(8)) & (warp < cutlass.Int32(8 + RW_EXTRA))
            ):
                rw_i = cutlass.select_(
                    warp < cutlass.Int32(8), warp - cutlass.Int32(W_WARP), warp - cutlass.Int32(4)
                )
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
                            (bx % cutlass.Int32(LG_REPL)) * cutlass.Int32(LG_STRIDE)
                            + t * cutlass.Int32(E_LOCAL)
                            + lane
                        )
                        done = cutlass.Int32(0)
                        res = [cutlass.Int64(0) for _ in range(4)]
                        t0h = cutlass.Int64(0)
                        while done == cutlass.Int32(0):
                            t0h = _hang_tick(t0h)
                            ok = cutlass.Boolean(True)
                            for z in cutlass.range_constexpr(4):
                                res[z] = _ld_relaxed_u64(
                                    lgbuf.subview(cutlass.Int32(z * 32) + rbase).data_ptr().toint()
                                )
                                ok = ok & ((res[z] >> cutlass.Int64(32)) == want)
                            if prims.vote_sync(
                                0xFFFFFFFF, ok, prims.VoteSync.BALLOT
                            ) == cutlass.Int32(-1):
                                done = cutlass.Int32(1)
                            else:
                                _nanosleep(POLL_NS)
                        for z in cutlass.range_constexpr(4):
                            lgv.append(cutlass.Int32(res[z]).bitcast(cutlass.Float32))
                    else:
                        for i in cutlass.range_constexpr(4):
                            lgv.append(
                                cutlass.Float32(
                                    logits.load(
                                        idx=t * cutlass.Int32(E_LOCAL)
                                        + cutlass.Int32(i * 32)
                                        + lane
                                    )
                                )
                            )
                    lgv_all.append(lgv)

                res_all = []
                for tr in cutlass.range_constexpr((M_MAX + NRW - 1) // NRW):
                    t = t_all[tr]
                    lgv = lgv_all[tr]
                    own = (rw_i + cutlass.Int32(NRW * tr)) < cutlass.Int32(M_MAX)
                    # Top-4 directly over raw fp32 router logits, ties to lower expert id.
                    hi = [_twiddle(lgv[i]) for i in range(4)]
                    taken = [cutlass.Boolean(False) for _ in range(4)]
                    ids_t = []
                    kt_t = []
                    for _k in cutlass.range_constexpr(TOP_K):
                        bh = cutlass.Int32(0)
                        bl = cutlass.Int32(0)
                        for i in cutlass.range_constexpr(4):
                            lo_i = cutlass.Int32(65535 - i * 32) - lane
                            hv = cutlass.select_(taken[i], cutlass.Int32(0), hi[i])
                            lv = cutlass.select_(taken[i], cutlass.Int32(0), lo_i)
                            better = (cutlass.Uint32(hv) > cutlass.Uint32(bh)) | (
                                (hv == bh) & (cutlass.Uint32(lv) > cutlass.Uint32(bl))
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
                            kv = cutlass.select_(e_k == cutlass.Int32(i * 32) + lane, lgv[i], kv)
                        kt_t.append(cute.arch.shuffle_sync(kv, e_k % cutlass.Int32(32)))

                    # FP32 softmax over the selected top-4 logits, rounded to bf16.
                    max_l = kt_t[0]
                    sel_l = cutlass.Float32(0.0)
                    e_l = cutlass.Int32(0)
                    for k in cutlass.range_constexpr(TOP_K):
                        sel_l = cutlass.select_(lane == cutlass.Int32(k), kt_t[k], sel_l)
                        e_l = cutlass.select_(lane == cutlass.Int32(k), ids_t[k], e_l)
                    exp_v = _ex2_full(_mul_rn(_sub_rn(sel_l, max_l), cutlass.Float32(_LOG2E)))
                    exp_v = cutlass.select_(
                        lane < cutlass.Int32(TOP_K), exp_v, cutlass.Float32(0.0)
                    )
                    total = exp_v
                    total = _add_rn(total, cute.arch.shuffle_sync_bfly(total, 2))
                    total = _add_rn(total, cute.arch.shuffle_sync_bfly(total, 1))
                    wv = _bf16_round(_div_rn(exp_v, total))
                    res_all.append((t, own, wv, e_l))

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

                if cutlass.const_expr(EARLY0 and not E0_OFFLOAD):
                    if warp == cutlass.Int32(W_WARP):
                        if cutlass.const_expr(XSTAGE):
                            _wait(x_bar.subview(1), 0)
                        n0 = cutlass.Int32(0)
                        w0 = s_plan_all.load(idx=G_CAP * (NG_CAP + 1))
                        ei0 = w0 & cutlass.Int32(0xFFFF)
                        ei1 = w0 >> cutlass.Int32(16)
                        for k in range(_nsegs(ei0, ei1)):
                            ug, j0, j1 = _seg(ei0, ei1, k)
                            c = ug - (ug // cutlass.Int32(u1_local)) * cutlass.Int32(u1_local)
                            e = s_ids.load(idx=ug // cutlass.Int32(u1_local))
                            sf_line = (
                                (e * cutlass.Int32(sf1_rb_local) + (c >> cutlass.Int32(2)))
                                * cutlass.Int32(SF1_KA)
                                + j0 * cutlass.Int32(C1 * NUM_KB)
                            ) * cutlass.Int32(4)
                            kx = j0 * cutlass.Int32(C1 * KT_BYTES)
                            row = c * cutlass.Int32(R1)
                            for j in cutlass.range(j0, j1, unroll=1):
                                if n0 < cutlass.Int32(min(STAGES, EARLY0_N)):
                                    if prims.elect_sync():
                                        prims.mbarrier_arrive_expect_tx(
                                            ab_full.subview(n0), NUM_BYTES_A
                                        )
                                        for q in cutlass.range_constexpr(C1):
                                            if cutlass.const_expr(LOCALITY_MODE == 1):
                                                if is_d1:
                                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                                        sA.subview(
                                                            n0 * cutlass.Int32(NUM_BYTES_A)
                                                            + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                        ),
                                                        tma_a1_d1.get_ptr(),
                                                        (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                        ab_full.subview(n0),
                                                        l2_cache_hint=EVICT_FIRST,
                                                    )
                                                else:
                                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                                        sA.subview(
                                                            n0 * cutlass.Int32(NUM_BYTES_A)
                                                            + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                        ),
                                                        tma_a1_d0.get_ptr(),
                                                        (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                        ab_full.subview(n0),
                                                        l2_cache_hint=EVICT_FIRST,
                                                    )
                                            else:
                                                prims.cp_async_bulk_tensor_shared_cta_global(
                                                    sA.subview(
                                                        n0 * cutlass.Int32(NUM_BYTES_A)
                                                        + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                    ),
                                                    tma_a1_d0.get_ptr(),
                                                    (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                    ab_full.subview(n0),
                                                    l2_cache_hint=EVICT_FIRST,
                                                )
                                    if cutlass.const_expr(LOCALITY_MODE == 1):
                                        if is_d1:
                                            _sf1_cp_array(
                                                lane, n0, sf_line, c, sSFA, s1w_d1, ab_full
                                            )
                                        else:
                                            _sf1_cp_array(
                                                lane, n0, sf_line, c, sSFA, s1w_d0, ab_full
                                            )
                                    else:
                                        _sf1_cp_array(lane, n0, sf_line, c, sSFA, s1w_d0, ab_full)
                                    n0 = n0 + cutlass.Int32(1)
                                kx = kx + cutlass.Int32(C1 * KT_BYTES)
                                sf_line = sf_line + cutlass.Int32(NUM_BYTES_SFA_RAW // 128)
                        if lane == 0:
                            s_misc.store(n0, idx=0)
                        cute.arch.sync_warp()
                if cutlass.const_expr(E0_OFFLOAD):
                    if warp == cutlass.Int32(W_WARP):
                        _bar_arrive(E0_BAR, 64)
                cute.arch.barrier(barrier_id=TOPK_BAR, number_of_threads=32 * NRW)

            if cutlass.const_expr(E0_OFFLOAD):
                if warp == cutlass.Int32(E0_WARP):
                    cute.arch.barrier(barrier_id=E0_BAR, number_of_threads=64)
                    if cutlass.const_expr(XSTAGE):
                        _wait(x_bar.subview(1), 0)
                    n0 = cutlass.Int32(0)
                    w0 = s_plan_all.load(idx=G_CAP * (NG_CAP + 1))
                    ei0 = w0 & cutlass.Int32(0xFFFF)
                    ei1 = w0 >> cutlass.Int32(16)
                    for k in range(_nsegs(ei0, ei1)):
                        ug, j0, j1 = _seg(ei0, ei1, k)
                        c = ug - (ug // cutlass.Int32(u1_local)) * cutlass.Int32(u1_local)
                        e = s_ids.load(idx=ug // cutlass.Int32(u1_local))
                        sf_line = (
                            (e * cutlass.Int32(sf1_rb_local) + (c >> cutlass.Int32(2)))
                            * cutlass.Int32(SF1_KA)
                            + j0 * cutlass.Int32(C1 * NUM_KB)
                        ) * cutlass.Int32(4)
                        kx = j0 * cutlass.Int32(C1 * KT_BYTES)
                        row = c * cutlass.Int32(R1)
                        for j in cutlass.range(j0, j1, unroll=1):
                            if n0 < cutlass.Int32(min(STAGES, EARLY0_N)):
                                if prims.elect_sync():
                                    prims.mbarrier_arrive_expect_tx(
                                        ab_full.subview(n0), NUM_BYTES_A
                                    )
                                    for q in cutlass.range_constexpr(C1):
                                        if cutlass.const_expr(LOCALITY_MODE == 1):
                                            if is_d1:
                                                prims.cp_async_bulk_tensor_shared_cta_global(
                                                    sA.subview(
                                                        n0 * cutlass.Int32(NUM_BYTES_A)
                                                        + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                    ),
                                                    tma_a1_d1.get_ptr(),
                                                    (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                    ab_full.subview(n0),
                                                    l2_cache_hint=EVICT_FIRST,
                                                )
                                            else:
                                                prims.cp_async_bulk_tensor_shared_cta_global(
                                                    sA.subview(
                                                        n0 * cutlass.Int32(NUM_BYTES_A)
                                                        + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                    ),
                                                    tma_a1_d0.get_ptr(),
                                                    (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                    ab_full.subview(n0),
                                                    l2_cache_hint=EVICT_FIRST,
                                                )
                                        else:
                                            prims.cp_async_bulk_tensor_shared_cta_global(
                                                sA.subview(
                                                    n0 * cutlass.Int32(NUM_BYTES_A)
                                                    + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                ),
                                                tma_a1_d0.get_ptr(),
                                                (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                ab_full.subview(n0),
                                                l2_cache_hint=EVICT_FIRST,
                                            )
                                if cutlass.const_expr(LOCALITY_MODE == 1):
                                    if is_d1:
                                        _sf1_cp_array(lane, n0, sf_line, c, sSFA, s1w_d1, ab_full)
                                    else:
                                        _sf1_cp_array(lane, n0, sf_line, c, sSFA, s1w_d0, ab_full)
                                else:
                                    _sf1_cp_array(lane, n0, sf_line, c, sSFA, s1w_d0, ab_full)
                                n0 = n0 + cutlass.Int32(1)
                            kx = kx + cutlass.Int32(C1 * KT_BYTES)
                            sf_line = sf_line + cutlass.Int32(NUM_BYTES_SFA_RAW // 128)
                    if lane == 0:
                        s_misc.store(n0, idx=0)
                    cute.arch.sync_warp()
                    _bar_arrive(E1_BAR, 64)

            if warp == W_WARP:
                valid = lane < cutlass.Int32(TOP_K * M_MAX)
                my_e = cutlass.select_(
                    valid,
                    s_ids.load(idx=cutlass.select_(valid, lane, cutlass.Int32(0))),
                    cutlass.Int32(-1) - lane,
                )
                same = _match_any(my_e)
                leader = cute.arch.popc((same & (cutlass.Int32(0) - same)) - cutlass.Int32(1))
                first = valid & (lane == leader)
                bal = prims.vote_sync(0xFFFFFFFF, first, prims.VoteSync.BALLOT)
                gcnt = cute.arch.popc(bal)
                if cutlass.const_expr(LOCALITY_MODE == 2):
                    # Interleave die-0 (e < 64) and die-1 (e >= 64) pairs per 4-expert group so
                    # slots [0, 1] land on die-0 CTAs and slots [2, 3] land on die-1 CTAs.
                    first_d0 = first & (my_e < cutlass.Int32(HALF_E))
                    first_d1 = first & (my_e >= cutlass.Int32(HALF_E))
                    bal0 = prims.vote_sync(0xFFFFFFFF, first_d0, prims.VoteSync.BALLOT)
                    bal1 = prims.vote_sync(0xFFFFFFFF, first_d1, prims.VoteSync.BALLOT)
                    n0_d = cute.arch.popc(bal0)
                    n1_d = cute.arch.popc(bal1)
                    lm = cutlass.Int32(cute.arch.lanemask_lt())
                    r0 = cute.arch.popc(bal0 & lm)
                    r1 = cute.arch.popc(bal1 & lm)
                    kp = cutlass.select_(
                        (n0_d >> cutlass.Int32(1)) < (n1_d >> cutlass.Int32(1)),
                        n0_d >> cutlass.Int32(1),
                        n1_d >> cutlass.Int32(1),
                    )
                    twok = kp << cutlass.Int32(1)
                    slot_d0 = cutlass.select_(
                        r0 < twok,
                        ((r0 >> cutlass.Int32(1)) << cutlass.Int32(2)) + (r0 & cutlass.Int32(1)),
                        (kp << cutlass.Int32(2)) + (r0 - twok),
                    )
                    slot_d1 = cutlass.select_(
                        r1 < twok,
                        ((r1 >> cutlass.Int32(1)) << cutlass.Int32(2))
                        + cutlass.Int32(2)
                        + (r1 & cutlass.Int32(1)),
                        (kp << cutlass.Int32(2)) + (n0_d - twok) + (r1 - twok),
                    )
                    rank = cutlass.select_(my_e < cutlass.Int32(HALF_E), slot_d0, slot_d1)
                else:
                    rank = cute.arch.popc(bal & cutlass.Int32(cute.arch.lanemask_lt()))
                slot_l = cute.arch.shuffle_sync(rank, leader)
                for z in cutlass.range_constexpr((G_CAP * M_MAX + 31) // 32):
                    if lane + cutlass.Int32(32 * z) < cutlass.Int32(G_CAP * M_MAX):
                        s_kpos.store(cutlass.Int32(-1), idx=lane + cutlass.Int32(32 * z))
                cute.arch.sync_warp()
                if first:
                    s_el.store(my_e, idx=rank)
                if valid:
                    s_kpos.store(
                        lane % cutlass.Int32(TOP_K),
                        idx=slot_l * cutlass.Int32(M_MAX) + lane // cutlass.Int32(TOP_K),
                    )
                    if bx == 0:
                        route_dbg.store(
                            my_e,
                            idx=(lane // cutlass.Int32(TOP_K)) * cutlass.Int32(8)
                            + lane % cutlass.Int32(TOP_K),
                        )
                if lane == 0:
                    s_el.store(gcnt, idx=G_CAP)
                if lane < cutlass.Int32(NG_CAP + 1):
                    s_plan.store(
                        s_plan_all.load(idx=gcnt * cutlass.Int32(NG_CAP + 1) + lane), idx=lane
                    )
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
                cute.arch.sync_warp()
                _bar_arrive(ROUTE_BAR, THREADS)

            if warp < 4:
                if cutlass.const_expr(FUSED_ROUTER):
                    if cutlass.const_expr(XSTAGE):
                        _wait(x_bar.subview(0), 0)
                        xs32 = cutlass.Array(
                            s_big.data_ptr(0),
                            shape=(M_MAX * H // 2,),
                            dtype=cutlass.Int32,
                            alignment=16,
                        )
                        _build_b1_fused(
                            tidx, warp, lane, base_row, base_col, xs32, sfsc, sB1, s_xsf, b1_ready
                        )
                        prims.mbarrier_arrive(x_bar.subview(1))
                    else:
                        _build_b1_fused(
                            tidx, warp, lane, base_row, base_col, xb32, sfsc, sB1, s_xsf, b1_ready
                        )
                else:
                    _build_b1(tidx, warp, lane, base_row, base_col, x32, xsf32, sB1, b1_ready)

            if warp != W_WARP:
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=ROUTE_BAR, number_of_threads=THREADS)

            g_n = s_el.load(idx=G_CAP)
            ng = (g_n + cutlass.Int32(3)) >> cutlass.Int32(2)
            pr2 = s_plan.load(idx=NG_CAP)
            blk0 = pr2 & cutlass.Int32(0xFFFF)
            nb = pr2 >> cutlass.Int32(16)

            # ---- Weights producer (warp 4)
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
                for p in range(ng + cutlass.Int32(LAG)):
                    if p < ng:
                        i0, i1 = _plan_range(s_plan, p)
                        for k in range(_nsegs(i0, i1)):
                            ug, j0, j1 = _seg(i0, i1, k)
                            slot = p * cutlass.Int32(4) + ug // cutlass.Int32(u1_local)
                            c = ug - (ug // cutlass.Int32(u1_local)) * cutlass.Int32(u1_local)
                            e = s_el.load(idx=slot)
                            sf_line = (
                                (e * cutlass.Int32(sf1_rb_local) + (c >> cutlass.Int32(2)))
                                * cutlass.Int32(SF1_KA)
                                + j0 * cutlass.Int32(C1 * NUM_KB)
                            ) * cutlass.Int32(4)
                            kx = j0 * cutlass.Int32(C1 * KT_BYTES)
                            row = c * cutlass.Int32(R1)
                            for j in cutlass.range(j0, j1, unroll=1):
                                if skip > cutlass.Int32(0):
                                    skip = skip - cutlass.Int32(1)
                                else:
                                    _wait(ab_empty.subview(stage), phase)
                                    if prims.elect_sync():
                                        prims.mbarrier_arrive_expect_tx(
                                            ab_full.subview(stage), NUM_BYTES_A
                                        )
                                        for q in cutlass.range_constexpr(C1):
                                            if cutlass.const_expr(LOCALITY_MODE == 1):
                                                if is_d1:
                                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                                        sA.subview(
                                                            stage * cutlass.Int32(NUM_BYTES_A)
                                                            + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                        ),
                                                        tma_a1_d1.get_ptr(),
                                                        (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                        ab_full.subview(stage),
                                                        l2_cache_hint=EVICT_FIRST,
                                                    )
                                                else:
                                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                                        sA.subview(
                                                            stage * cutlass.Int32(NUM_BYTES_A)
                                                            + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                        ),
                                                        tma_a1_d0.get_ptr(),
                                                        (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                        ab_full.subview(stage),
                                                        l2_cache_hint=EVICT_FIRST,
                                                    )
                                            else:
                                                prims.cp_async_bulk_tensor_shared_cta_global(
                                                    sA.subview(
                                                        stage * cutlass.Int32(NUM_BYTES_A)
                                                        + cutlass.Int32(q * NUM_BYTES_BOX1)
                                                    ),
                                                    tma_a1_d0.get_ptr(),
                                                    (kx + cutlass.Int32(q * KT_BYTES), row, e),
                                                    ab_full.subview(stage),
                                                    l2_cache_hint=EVICT_FIRST,
                                                )
                                    if cutlass.const_expr(LOCALITY_MODE == 1):
                                        if is_d1:
                                            _sf1_cp_array(
                                                lane, stage, sf_line, c, sSFA, s1w_d1, ab_full
                                            )
                                        else:
                                            _sf1_cp_array(
                                                lane, stage, sf_line, c, sSFA, s1w_d0, ab_full
                                            )
                                    else:
                                        _sf1_cp_array(
                                            lane, stage, sf_line, c, sSFA, s1w_d0, ab_full
                                        )
                                    stage, phase = _adv(stage, phase)
                                kx = kx + cutlass.Int32(C1 * KT_BYTES)
                                sf_line = sf_line + cutlass.Int32(NUM_BYTES_SFA_RAW // 128)
                    if p >= cutlass.Int32(LAG):
                        g = p - cutlass.Int32(LAG)
                        n_here = g_n - g * cutlass.Int32(4)
                        n_here = cutlass.select_(
                            n_here > cutlass.Int32(4), cutlass.Int32(4), n_here
                        )
                        for bb in range(nb):
                            blk = blk0 + bb
                            blk_loc = (
                                blk - die_i * cutlass.Int32(HALF_NB2)
                                if cutlass.const_expr(LOCALITY_MODE == 1)
                                else blk
                            )
                            for t2 in cutlass.range_constexpr(KT2):
                                _wait(ab_empty.subview(stage), phase)
                                if prims.elect_sync():
                                    prims.mbarrier_arrive_expect_tx(
                                        ab_full.subview(stage),
                                        n_here * cutlass.Int32(NUM_BYTES_BOX1),
                                    )
                                    for jj in cutlass.range_constexpr(4):
                                        if cutlass.Int32(jj) < n_here:
                                            e = s_el.load(
                                                idx=g * cutlass.Int32(4) + cutlass.Int32(jj)
                                            )
                                            if cutlass.const_expr(LOCALITY_MODE == 1):
                                                if is_d1:
                                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                                        sA.subview(
                                                            stage * cutlass.Int32(NUM_BYTES_A)
                                                            + cutlass.Int32(jj * NUM_BYTES_BOX1)
                                                        ),
                                                        tma_a2_d1.get_ptr(),
                                                        (
                                                            cutlass.Int32(t2 * KT_BYTES),
                                                            blk_loc * cutlass.Int32(R2),
                                                            e,
                                                        ),
                                                        ab_full.subview(stage),
                                                        l2_cache_hint=EVICT_FIRST,
                                                    )
                                                else:
                                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                                        sA.subview(
                                                            stage * cutlass.Int32(NUM_BYTES_A)
                                                            + cutlass.Int32(jj * NUM_BYTES_BOX1)
                                                        ),
                                                        tma_a2_d0.get_ptr(),
                                                        (
                                                            cutlass.Int32(t2 * KT_BYTES),
                                                            blk_loc * cutlass.Int32(R2),
                                                            e,
                                                        ),
                                                        ab_full.subview(stage),
                                                        l2_cache_hint=EVICT_FIRST,
                                                    )
                                            else:
                                                prims.cp_async_bulk_tensor_shared_cta_global(
                                                    sA.subview(
                                                        stage * cutlass.Int32(NUM_BYTES_A)
                                                        + cutlass.Int32(jj * NUM_BYTES_BOX1)
                                                    ),
                                                    tma_a2_d0.get_ptr(),
                                                    (
                                                        cutlass.Int32(t2 * KT_BYTES),
                                                        blk_loc * cutlass.Int32(R2),
                                                        e,
                                                    ),
                                                    ab_full.subview(stage),
                                                    l2_cache_hint=EVICT_FIRST,
                                                )
                                _sf2_cp(
                                    lane,
                                    stage,
                                    g,
                                    blk_loc,
                                    t2,
                                    n_here,
                                    is_d1,
                                    s_el,
                                    sSFA,
                                    s2w_d0,
                                    s2w_d1,
                                    ab_full,
                                )
                                stage, phase = _adv(stage, phase)

            # ---- B2IMG or tagged-record FC2 B builders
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
                            fc1_done.subview(p & cutlass.Int32(3)),
                            (p >> cutlass.Int32(2)) & cutlass.Int32(1),
                        )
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
                            _wait(
                                b2_free.subview(buf),
                                ((g >> cutlass.Int32(1)) - cutlass.Int32(1)) & cutlass.Int32(1),
                            )
                        caddr = b2cnt.subview(g * cutlass.Int32(8)).data_ptr().toint()
                        if lane == 0:
                            cv = _ld_acquire_u32(caddr)
                            t0h = cutlass.Int64(0)
                            while (cv - cnt_target) < cutlass.Int32(0):
                                t0h = _hang_tick(t0h)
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
                        _wait(img_bar.subview(buf), (g >> cutlass.Int32(1)) & cutlass.Int32(1))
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
                    sSFB2.data_ptr(0),
                    shape=(2 * KT2 * NUM_KB * 512,),
                    dtype=cutlass.Int8,
                    alignment=16,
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
                    hb_off = (bx % cutlass.Int32(HB_REPL)) * cutlass.Int32(HB_STRIDE)
                NZ = (nrec_cap + 32 * XW - 1) // (32 * XW)
                for g in range(ng):
                    buf = g & cutlass.Int32(1)
                    if g >= cutlass.Int32(2):
                        _wait(
                            b2_free.subview(buf),
                            ((g >> cutlass.Int32(1)) - cutlass.Int32(1)) & cutlass.Int32(1),
                        )
                    _wait(
                        fc1_done.subview(g & cutlass.Int32(3)),
                        (g >> cutlass.Int32(2)) & cutlass.Int32(1),
                    )
                    n_here = g_n - g * cutlass.Int32(4)
                    n_here = cutlass.select_(n_here > cutlass.Int32(4), cutlass.Int32(4), n_here)
                    nrec = n_here * cutlass.Int32(M_MAX * UNITS_ROW)
                    rec0 = g * cutlass.Int32(4 * M_MAX * UNITS_ROW)
                    done = cutlass.Int32(0)
                    got = [[cutlass.Int32(0) for _ in range(3)] for _ in range(NZ)]
                    t0h = cutlass.Int64(0)
                    while done == cutlass.Int32(0):
                        t0h = _hang_tick(t0h)
                        ok = cutlass.Boolean(True)
                        for z in cutlass.range_constexpr(NZ):
                            qi = lane + cutlass.Int32(32 * XW * z) + cutlass.Int32(32) * xi
                            if qi < nrec:
                                v4 = prims.load_ext(
                                    hbuf32.subview(
                                        (rec0 + qi) * cutlass.Int32(4)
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
                                    (
                                        (
                                            (got[z][0] ^ tagv)
                                            | (got[z][1] ^ tagv)
                                            | (got[z][2] ^ tagv)
                                        )
                                        & cutlass.Int32(-16777216)
                                    )
                                    == cutlass.Int32(0)
                                )
                        if prims.vote_sync(0xFFFFFFFF, ok, prims.VoteSync.BALLOT) == cutlass.Int32(
                            -1
                        ):
                            done = cutlass.Int32(1)
                        else:
                            _nanosleep(B2_POLL_NS)
                    for z in cutlass.range_constexpr(NZ):
                        qi = lane + cutlass.Int32(32 * XW * z) + cutlass.Int32(32) * xi
                        if qi < nrec:
                            w0, w1, w2 = got[z][0], got[z][1], got[z][2]
                            rr = qi // cutlass.Int32(UNITS_ROW)
                            c = qi - rr * cutlass.Int32(UNITS_ROW)
                            t2 = c >> cutlass.Int32(4)
                            cc = (c >> cutlass.Int32(1)) & cutlass.Int32(7)
                            lo = (w0 & cutlass.Int32(0xFFFFFF)) | (w1 << cutlass.Int32(24))
                            hi = ((w1 >> cutlass.Int32(8)) & cutlass.Int32(0xFFFF)) | (
                                (w2 & cutlass.Int32(0xFFFF)) << cutlass.Int32(16)
                            )
                            sB2_32.store(
                                (lo, hi),
                                idx=(
                                    (buf * cutlass.Int32(KT2) + t2) * cutlass.Int32(NUM_BYTES_B2)
                                    + rr * cutlass.Int32(KT_BYTES)
                                    + (cc ^ (rr & cutlass.Int32(7))) * cutlass.Int32(16)
                                    + (c & cutlass.Int32(1)) * cutlass.Int32(8)
                                )
                                // cutlass.Int32(4),
                                alignment=8,
                            )
                            sSFB2_8.store(
                                cutlass.Int8((w2 >> cutlass.Int32(16)) & cutlass.Int32(0xFF)),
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

            # ---- MMA warp (warp 7)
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
                tcol = (base_row << 16) | base_col
                _wait(b1_ready, 0)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                stage = cutlass.Int32(0)
                phase = cutlass.Int32(0)
                k1 = cutlass.Int32(0)
                k2 = cutlass.Int32(0)
                for p in range(ng + cutlass.Int32(LAG)):
                    if p < ng:
                        i0, i1 = _plan_range(s_plan, p)
                        for k in range(_nsegs(i0, i1)):
                            ug, j0, j1 = _seg(i0, i1, k)
                            ab = k1 & cutlass.Int32(1)
                            _wait(
                                acc_empty.subview(ab),
                                ((k1 >> cutlass.Int32(1)) & cutlass.Int32(1)) ^ cutlass.Int32(1),
                            )
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                            acc_ptr = cutlass.inttoptr(
                                tcol + ACC1_COL + ab * cutlass.Int32(N1), 6, cutlass.Float32
                            )
                            for j in cutlass.range(j0, j1, unroll=1):
                                _wait(ab_full.subview(stage), phase)
                                prims.fence_proxy(
                                    "async_shared", space=prims.SharedSpace.shared_cta
                                )
                                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                                da = desc_a0 + cutlass.Int64(
                                    stage * cutlass.Int32(NUM_BYTES_A >> 4)
                                )
                                db = desc_b10 + cutlass.Int64(j * cutlass.Int32(NUM_BYTES_B1 >> 4))
                                sfa_c = tcol + SFA1_COL + stage * cutlass.Int32(16)
                                sfb_c = tcol + SFB1_COL + j * cutlass.Int32(NUM_KB * 4)
                                if prims.elect_sync():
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
                                            scale_vec_size=_SCALE_VEC_BLOCK16,
                                        )
                                    prims.tcgen05_commit(ab_empty.subview(stage))
                                stage, phase = _adv(stage, phase)
                            if prims.elect_sync():
                                prims.tcgen05_commit(acc_full.subview(ab))
                            k1 = k1 + cutlass.Int32(1)
                    if p >= cutlass.Int32(LAG):
                        g = p - cutlass.Int32(LAG)
                        buf = g & cutlass.Int32(1)
                        _wait(b2_ready.subview(buf), (g >> cutlass.Int32(1)) & cutlass.Int32(1))
                        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        for bb in range(nb):
                            a2 = k2 & cutlass.Int32(1)
                            _wait(
                                acc2_empty.subview(a2),
                                ((k2 >> cutlass.Int32(1)) & cutlass.Int32(1)) ^ cutlass.Int32(1),
                            )
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                            acc2_ptr = cutlass.inttoptr(
                                tcol + ACC2_COL + a2 * cutlass.Int32(N2), 6, cutlass.Float32
                            )
                            for t2 in cutlass.range_constexpr(KT2):
                                _wait(ab_full.subview(stage), phase)
                                prims.fence_proxy(
                                    "async_shared", space=prims.SharedSpace.shared_cta
                                )
                                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                                da = desc_a0 + cutlass.Int64(
                                    stage * cutlass.Int32(NUM_BYTES_A >> 4)
                                )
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
                                            scale_vec_size=_SCALE_VEC_BLOCK16,
                                        )
                                    prims.tcgen05_commit(ab_empty.subview(stage))
                                stage, phase = _adv(stage, phase)
                            if prims.elect_sync():
                                prims.tcgen05_commit(acc2_full.subview(a2))
                            k2 = k2 + cutlass.Int32(1)

            # ---- Epilogue warps (0..3)
            if warp < 4:
                row_w = base_row + warp * 32
                for r in cutlass.range_constexpr((4 * G_CAP + EPI_THREADS - 1) // EPI_THREADS):
                    qi = tidx + cutlass.Int32(r * EPI_THREADS)
                    sl_e = qi >> cutlass.Int32(2)
                    if (qi < cutlass.Int32(4 * G_CAP)) & (sl_e < g_n):
                        fld = qi & cutlass.Int32(3)
                        s_esc.store(
                            cutlass.Float32(
                                escal.load(idx=fld * cutlass.Int32(E_LOCAL) + s_el.load(idx=sl_e))
                            ),
                            idx=qi,
                        )
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
                k1 = cutlass.Int32(0)
                k2 = cutlass.Int32(0)
                wys = [cutlass.Int32(0) for _ in range(NB2_CAP * M_MAX // 4 + 1)]
                pars = [cutlass.Int32(0) for _ in range(NB2_CAP * M_MAX // 4 + 1)]
                ard = (
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                )
                for p in range(ng + cutlass.Int32(LAG)):
                    if cutlass.const_expr(AR_PRE):
                        if (p == ng + cutlass.Int32(LAG - 1)) & ar_on:
                            ard = tuple(
                                cutlass.Int64(_ld_relaxed_u64(arp.subview(i_).data_ptr().toint()))
                                for i_ in (1, 3, 4, 5, 6, 7)
                            )
                            for bt in cutlass.range_constexpr((NB2_CAP * M_MAX + 3) // 4):
                                f_pair = warp + cutlass.Int32(bt * 4)
                                f_bb = f_pair // cutlass.Int32(M_MAX)
                                f_t = f_pair - f_bb * cutlass.Int32(M_MAX)
                                f_cl = cutlass.select_(
                                    f_bb < nb, (blk0 + f_bb) * cutlass.Int32(R2), cutlass.Int32(0)
                                )
                                pars[bt] = _ar_slot_word(arp, ard[4], f_t, f_cl)
                    if cutlass.const_expr(SHARED):
                        if p == ng + cutlass.Int32(LAG - 1):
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

                    if p < ng:
                        i0, i1 = _plan_range(s_plan, p)
                        for k in range(_nsegs(i0, i1)):
                            ug, j0, j1 = _seg(i0, i1, k)
                            ab = k1 & cutlass.Int32(1)
                            slot = p * cutlass.Int32(4) + ug // cutlass.Int32(u1_local)
                            c_loc = ug - (ug // cutlass.Int32(u1_local)) * cutlass.Int32(u1_local)
                            cblk = (
                                die_i * cutlass.Int32(HALF_U1) + c_loc
                                if cutlass.const_expr(LOCALITY_MODE == 1)
                                else c_loc
                            )
                            unit = slot * cutlass.Int32(U1) + cblk
                            _wait(acc_full.subview(ab), (k1 >> cutlass.Int32(1)) & cutlass.Int32(1))
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                            acc = prims.tcgen05_ld(
                                "32x32b",
                                _tptr(
                                    row_w,
                                    base_col + ACC1_COL + ab * cutlass.Int32(N1),
                                    cutlass.Float32,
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
                                        warp == cutlass.Int32(w),
                                        cutlass.Float32(acc[QS * w + t]),
                                        part,
                                    )
                                s_part.store(part, idx=pb + (t * C1 + warp) * R1 + lane)
                            cute.arch.sync_warp()
                            cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)
                            for tr in cutlass.range_constexpr((M_MAX + 3) // 4):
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
                                    if (j0 != cutlass.Int32(0)) | (j1 != cutlass.Int32(S1)):
                                        paddr = (
                                            partials.subview(
                                                (unit * cutlass.Int32(M_MAX) + t)
                                                * cutlass.Int32(R1)
                                                + lane
                                            )
                                            .data_ptr()
                                            .toint()
                                        )
                                        if j0 == cutlass.Int32(0):
                                            _st_relaxed_u32(paddr, xv.bitcast(cutlass.Int32))
                                            finish = cutlass.Int32(0)
                                        else:
                                            pbits = _ld_relaxed_u32(paddr)
                                            t0h = cutlass.Int64(0)
                                            while pbits == cutlass.Int32(PARTIAL_EMPTY):
                                                t0h = _hang_tick(t0h)
                                                pbits = _ld_relaxed_u32(paddr)
                                            _st_relaxed_u32(paddr, cutlass.Int32(PARTIAL_EMPTY))
                                            xv = _add_rn(pbits.bitcast(cutlass.Float32), xv)
                                            cute.arch.sync_warp()
                                    if finish == cutlass.Int32(1):
                                        gate_raw = cute.arch.shuffle_sync_bfly(xv, 8)
                                        is_up = (
                                            (lane >> cutlass.Int32(3)) & cutlass.Int32(1)
                                        ) == cutlass.Int32(0)
                                        es = slot * cutlass.Int32(4)
                                        qv, sfb = _swiglu_quant_ml4(
                                            xv,
                                            gate_raw,
                                            is_up,
                                            s_esc.load(idx=es),
                                            s_esc.load(idx=es + cutlass.Int32(1)),
                                        )
                                        byte = _e2m1x2(cute.arch.shuffle_sync_down(qv, 16), qv)
                                        bt = [
                                            cute.arch.shuffle_sync(byte, i) & cutlass.Int32(0xFF)
                                            for i in range(8)
                                        ]
                                        rw0 = (
                                            bt[0]
                                            | (bt[1] << cutlass.Int32(8))
                                            | (bt[2] << cutlass.Int32(16))
                                            | tagv
                                        )
                                        rw1 = (
                                            bt[3]
                                            | (bt[4] << cutlass.Int32(8))
                                            | (bt[5] << cutlass.Int32(16))
                                            | tagv
                                        )
                                        rw2 = (
                                            bt[6]
                                            | (bt[7] << cutlass.Int32(8))
                                            | ((sfb & cutlass.Int32(0xFF)) << cutlass.Int32(16))
                                            | tagv
                                        )
                                        if cutlass.const_expr(B2IMG):
                                            if lane == 0:
                                                n = (ug // cutlass.Int32(u1_local)) * cutlass.Int32(
                                                    M_MAX
                                                ) + t
                                                t2i = cblk >> cutlass.Int32(4)
                                                cci = (cblk >> cutlass.Int32(1)) & cutlass.Int32(7)
                                                gbase = p * cutlass.Int32(IMG_BYTES)
                                                lo = (
                                                    bt[0]
                                                    | (bt[1] << cutlass.Int32(8))
                                                    | (bt[2] << cutlass.Int32(16))
                                                    | (bt[3] << cutlass.Int32(24))
                                                )
                                                hi = (
                                                    bt[4]
                                                    | (bt[5] << cutlass.Int32(8))
                                                    | (bt[6] << cutlass.Int32(16))
                                                    | (bt[7] << cutlass.Int32(24))
                                                )
                                                img32.store(
                                                    (lo, hi),
                                                    idx=(
                                                        gbase
                                                        + t2i * cutlass.Int32(NUM_BYTES_B2)
                                                        + n * cutlass.Int32(KT_BYTES)
                                                        + (cci ^ (n & cutlass.Int32(7)))
                                                        * cutlass.Int32(16)
                                                        + (cblk & cutlass.Int32(1))
                                                        * cutlass.Int32(8)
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
                                                    cutlass.Int8(sfb & cutlass.Int32(0xFF)),
                                                    idx=gbase
                                                    + cutlass.Int32(IMG_B2)
                                                    + (
                                                        (
                                                            t2i * cutlass.Int32(NUM_KB)
                                                            + (
                                                                (cblk & cutlass.Int32(15))
                                                                >> cutlass.Int32(2)
                                                            )
                                                        )
                                                        * cutlass.Int32(512)
                                                    )
                                                    + n * cutlass.Int32(16)
                                                    + (cblk & cutlass.Int32(3)),
                                                )
                                        else:
                                            if cutlass.const_expr(HB_REPL == 1):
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
                                            else:
                                                if lane < HB_REPL:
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
                        prims.mbarrier_arrive(fc1_done.subview(p & cutlass.Int32(3)))

                    if p >= cutlass.Int32(LAG):
                        g = p - cutlass.Int32(LAG)
                        for bb in range(nb):
                            a2 = k2 & cutlass.Int32(1)
                            _wait(
                                acc2_full.subview(a2),
                                (k2 >> cutlass.Int32(1)) & cutlass.Int32(1),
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
                                a2s = s_esc.load(idx=sl * cutlass.Int32(4) + cutlass.Int32(2))
                                for t in cutlass.range_constexpr(M_MAX):
                                    kp = s_kpos.load(
                                        idx=sl * cutlass.Int32(M_MAX) + cutlass.Int32(t)
                                    )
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

                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=EPI_THREADS)

                # Finalize: fma chain over top-4 in original top-k order + optional shared add + optional AR push.
                if ar_on:
                    _fence_proxy_alias()
                for bt in cutlass.range_constexpr((NB2_CAP * M_MAX + 3) // 4):
                    pair = warp + cutlass.Int32(bt * 4)
                    bb = pair // cutlass.Int32(M_MAX)
                    t = pair - bb * cutlass.Int32(M_MAX)
                    if bb < nb:
                        acc_o = cutlass.Float32(0.0)
                        for k in cutlass.range_constexpr(TOP_K):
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
                        cl = (
                            (blk0 + bb) * cutlass.Int32(R2)
                            + cutlass.Int32(4) * (lane & cutlass.Int32(7))
                            + (lane >> cutlass.Int32(3))
                        )
                        ch = t * cutlass.Int32(H) + cl
                        if cutlass.const_expr(SHARED):
                            wy = wys[bt]
                            t0h = cutlass.Int64(0)
                            while ((wy >> cutlass.Int32(16)) & cutlass.Int32(0xFFFF)) != tag16:
                                t0h = _hang_tick(t0h)
                                wy = _ld_relaxed_u32(dnx.subview(ch).data_ptr().toint())
                            acc_o = _add_rn(
                                (wy << cutlass.Int32(16)).bitcast(cutlass.Float32),
                                _bf16_round(acc_o),
                            )
                        if ar_on:
                            if cutlass.const_expr(AR_PRE):
                                _ar_push_pre(ard, pars[bt], _bf16_round(acc_o), lane, t, cl)
                            else:
                                ard_now = tuple(
                                    cutlass.Int64(
                                        _ld_relaxed_u64(arp.subview(i_).data_ptr().toint())
                                    )
                                    for i_ in (1, 3, 4, 5, 6, 7)
                                )
                                slot_now = _ar_slot_word(arp, ard_now[4], t, cl)
                                _ar_push_pre(ard_now, slot_now, _bf16_round(acc_o), lane, t, cl)
                        else:
                            out.store(cutlass.BFloat16(acc_o), idx=ch)
                if ar_on:
                    _fence_proxy_alias()

            if tidx == 0:
                epochs.store(ep + cutlass.Int32(1), idx=bx)
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            cute.arch.sync_warp()
            prims.barrier_cta_sync(0)
            if ar_on | cutlass.Boolean(LATE_TRIGGER) | cutlass.Boolean(LOCALITY_MODE > 0):
                if cutlass.const_expr(LOCALITY_MODE > 0):
                    if (bx & cutlass.Int32(15)) == cutlass.Int32(0):
                        _pdl_launch_dependents(loc_state, loc_slot, tidx)
                else:
                    cute.arch.griddepcontrol_launch_dependents()
            if warp == MMA_WARP:
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                prims.tcgen05_dealloc(
                    cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Float32), TMEM_COLS
                )

    if cutlass.const_expr(SHARED):
        if bx >= cutlass.Int32(NCTA):
            _shared_cta(
                tidx,
                warp,
                lane,
                bx - cutlass.Int32(NCTA),
                s_big,
                sh_bar,
                epochs,
                tdbg,
                bx,
                xb32,
                sh_pretiled,
                hx,
                dnx,
                arp,
                tmem_ptr_i32,
                loc_state,
                loc_slot,
            )


@cute.jit
def ml4_moe(
    a1_d0: cute.Tensor,
    a1_d1: cute.Tensor,
    a2_d0: cute.Tensor,
    a2_d1: cute.Tensor,
    logits: cute.Tensor,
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
    rw32: cute.Tensor,
    sfsc: cute.Tensor,
    lgbuf: cute.Tensor,
    sh_pretiled: cute.Tensor,
    hx: cute.Tensor,
    dnx: cute.Tensor,
    arp: cute.Tensor,
    s1w_d0: cute.Tensor,
    s1w_d1: cute.Tensor,
    s2w_d0: cute.Tensor,
    s2w_d1: cute.Tensor,
    img32: cute.Tensor,
    b2cnt: cute.Tensor,
    lmap: cute.Tensor,
    loc_state: cute.Tensor,
    stream: cuda_driver.CUstream,
):
    a1_rows = I_TP if LOCALITY_MODE == 1 else TWO_I
    a2_rows = H // 2 if LOCALITY_MODE == 1 else H
    tma_a1_d0 = cuda.create_tensor_map_tiled(
        global_address=a1_d0.iterator.toint(),
        dtype=cutlass.Uint8,
        global_dims=[H // 2, a1_rows, E_LOCAL],
        global_strides=[H // 2 // 16, a1_rows * (H // 2) // 16],
        box_dims=(KT_BYTES, R1, 1),
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    tma_a1_d1 = (
        cuda.create_tensor_map_tiled(
            global_address=a1_d1.iterator.toint(),
            dtype=cutlass.Uint8,
            global_dims=[H // 2, a1_rows, E_LOCAL],
            global_strides=[H // 2 // 16, a1_rows * (H // 2) // 16],
            box_dims=(KT_BYTES, R1, 1),
            swizzle=cuda.TensorMapSwizzle.s128b,
        )
        if cutlass.const_expr(LOCALITY_MODE == 1)
        else tma_a1_d0
    )
    tma_a2_d0 = cuda.create_tensor_map_tiled(
        global_address=a2_d0.iterator.toint(),
        dtype=cutlass.Uint8,
        global_dims=[I_TP // 2, a2_rows, E_LOCAL],
        global_strides=[I_TP // 2 // 16, a2_rows * (I_TP // 2) // 16],
        box_dims=(KT_BYTES, R2, 1),
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    tma_a2_d1 = (
        cuda.create_tensor_map_tiled(
            global_address=a2_d1.iterator.toint(),
            dtype=cutlass.Uint8,
            global_dims=[I_TP // 2, a2_rows, E_LOCAL],
            global_strides=[I_TP // 2 // 16, a2_rows * (I_TP // 2) // 16],
            box_dims=(KT_BYTES, R2, 1),
            swizzle=cuda.TensorMapSwizzle.s128b,
        )
        if cutlass.const_expr(LOCALITY_MODE == 1)
        else tma_a2_d0
    )
    ml4_moe_kernel(
        tma_a1_d0,
        tma_a1_d1,
        tma_a2_d0,
        tma_a2_d1,
        logits,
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
        rw32,
        sfsc,
        lgbuf,
        sh_pretiled,
        hx,
        dnx,
        arp,
        s1w_d0,
        s1w_d1,
        s2w_d0,
        s2w_d1,
        img32,
        b2cnt,
        lmap,
        loc_state,
    ).launch(
        grid=(GRID_CTAS if LOCALITY_MODE > 0 else NCTA + NSH, 1, 1),
        block=(THREADS, 1, 1),
        cluster=(1, 1, 1),
        stream=stream,
        use_pdl=USE_PDL,
    )
