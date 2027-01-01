# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure CuTe-DSL 1-kernel histogram-exchange ISS-4/8/16 decode Top-K with device-side bypass.

Selects the exact global top-2048 keys per verify row across a tensor-parallel MNNVL group
(world_size in 2..16) in a single kernel launch without a 2-phase local-top-2048 pass:

- ``kCtas = 8`` CTAs per row (rows <= 8) or ``kCtas = 4`` CTAs per row (rows = 9..64) x
  ``kThreads = 1024`` threads with persistent single-wave cluster looping (<= SM count CTAs,
  deadlock-free across all ranks for ``B = 1..16``, ``rows = 1..64``).
- Full 1,048,576+8 context support across TP4/TEP4/TP8/TEP8/TP16:
  ``W = 8/16`` uses ``MAX_SHARD = 131,200`` (131,072 + 128 tail; ``VECS = 4`` on 8-CTA, ``VECS = 8``
  on 4-CTA); ``W = 4`` uses ``MAX_SHARD_W4 = 262,272`` (262,144 + 128 tail; ``VECS = 8`` on 8-CTA
  in ~185 KiB SMEM, and fast SMEM-resident up to 524,800 + exact streaming 2-pass fallback up to
  1,049,088 on 4-CTA with zero extra SMEM).
- World-size-scaled 3-slot symmetric workspace (~26.1 MiB on TP4 for ``MAX_ROWS = 64``).
- Non-saturating 32-bit histogram bins (2048 L0/L1, 1024 L2) + 32-bin coarse group summaries.
- Sound system-scope PTX: ``multimem.st.relaxed.sys.global`` broadcasts, ``ld.relaxed.sys``
  spin-polling followed by ``fence.acquire.sys``, and 3-slot per-row Lamport rotation with
  ``st.relaxed.sys.global.L2::cache_hint`` (``L2::evict_first``) + ``fence.release.sys`` hidden
  behind NVLink flight #2.
- Device-side bypass inside one captured CUDA graph: any sequence with ``kv_len <= l_thresh``
  runs purely local cluster radix Top-K on the full unsharded logits without touching the MNNVL
  workspace or Lamport state.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir as _ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

#: Number of selected indices per row.
TOP_K = 2048
#: Maximum supported TP ranks.
MAX_RANKS = 16
#: Maximum supported rows per launch (B=1..16 x next_n=4).
MAX_ROWS = 64
#: Default CTAs per row (one portable cluster); supported variants are 4 and 8.
CTAS_PER_ROW = 8
SUPPORTED_CTAS_PER_ROW = (4, 8)
#: Threads per CTA (32 warps).
THREADS = 1024
#: Shard alignment in keys (divisible by page sizes 32/64 and CTAS_PER_ROW * 4).
SHARD_ALIGN = 128
#: Default float4 vectors loaded per thread (for CTAS_PER_ROW = 8 on W >= 8; 4-CTA & W=4 8-CTA use 8).
VECS = 4
#: Default keys per thread (4 * VECS).
KEYS_PER_THREAD = 4 * VECS
#: Base shard capacity per rank handled by the main k-loop on W >= 8 (8 * 1024 * 16 = 131,072).
BASE_MAX_SHARD = CTAS_PER_ROW * THREADS * KEYS_PER_THREAD
#: Base shard capacity per rank for W = 4 8-CTA SMEM residency (8 * 1024 * 32 = 262,144).
BASE_MAX_SHARD_W4 = 2 * BASE_MAX_SHARD
#: Tail shard headroom (1 aligned shard step) covering DSpark max_seq_len = 1,048,576 + 8.
TAIL_SHARD = SHARD_ALIGN
#: Maximum shard capacity per rank on W >= 8 (131,200 -> up to 1,049,600 on TP8, 2,099,200 on TP16).
MAX_SHARD = BASE_MAX_SHARD + TAIL_SHARD
#: Maximum shard capacity per rank on W = 4 (262,272 -> up to 1,049,088 on TP4/TEP4).
MAX_SHARD_W4 = BASE_MAX_SHARD_W4 + TAIL_SHARD
#: Maximum uint16 entries buffered by L0 bucketing (16 KiB; >= TOP_K + BOUNDARY_CAP = 6144).
_STAGE_CAP = 8192
_STAGE_WORDS = _STAGE_CAP // 2
#: Maximum boundary pairs exchanged per row before refining to the next radix digit.
BOUNDARY_CAP = 4096
#: Number of Lamport ring slots per row.
NUM_BUFFERS = 3
#: Histogram bins for levels 0 and 1 (11 bits); level 2 uses 1024 (10 bits).
BINS = 2048
#: Bins per coarse summary group.
GROUP_BINS = 32
#: Coarse groups for a 2048-bin level.
MAX_GROUPS = BINS // GROUP_BINS
#: 32-bit bin words per (level, row, rank) histogram (non-saturating).
FINE_WORDS = BINS
#: Total uint32 words per (level, row, rank) histogram: 2048 bins + 64 group totals.
HIST_WORDS = FINE_WORDS + MAX_GROUPS
#: Radix levels (11 + 11 + 10 = 32 bits).
LEVELS = 3
#: Output tokens copied per CTA.
OUT_PER_CTA = TOP_K // CTAS_PER_ROW
#: Direct O(n^2) rank threshold inside resolveBoundary.
SMALL_RANK = 64
#: Suffix-sum push row width (32 + 1 padded to 16B = 9 uint4s).
PRE_ROW = GROUP_BINS + 4
#: Empty Lamport sentinel.
EMPTY_U32 = 0xFFFFFFFF

# Per-row device state layout (8 int32 words per row + 4 global header words):
#   header[0]: error word (atomicExch on timeout / mismatch)
#   row_state[row * 8 + 0..1]: uint64 CTA arrival count (epoch = arrivals >> 3)
#   row_state[row * 8 + 2]: prev levelsUsed
#   row_state[row * 8 + 3]: prev outWords (totalSel)
#   row_state[row * 8 + 4]: prev bndPairs
STATE_HEADER_WORDS = 4
ROW_STATE_WORDS = 8


def max_shard_for_world(world_size: int) -> int:
    """Maximum per-rank shard width supported for ``world_size`` (covers 1,048,576 + 8)."""
    if 2 <= world_size <= 4:
        return MAX_SHARD_W4
    return MAX_SHARD


def buffer_words(world_size: int, max_rows: int = MAX_ROWS) -> int:
    """Single Lamport ring slot size in uint32 words, scaled to ``world_size`` and ``max_rows``."""
    hist_region = max_rows * world_size * HIST_WORDS
    out_region = max_rows * TOP_K
    bnd_region = max_rows * BOUNDARY_CAP * 2
    return LEVELS * hist_region + out_region + bnd_region


def workspace_words(world_size: int, max_rows: int = MAX_ROWS) -> int:
    """Total 3-slot symmetric workspace size in uint32 words for ``world_size`` and ``max_rows``."""
    return NUM_BUFFERS * buffer_words(world_size, max_rows)


def state_words(max_rows: int = MAX_ROWS) -> int:
    """Per-row device state size in int32 words for ``max_rows``."""
    return STATE_HEADER_WORDS + max_rows * ROW_STATE_WORDS


HIST_REGION_WORDS = MAX_ROWS * MAX_RANKS * HIST_WORDS
OUT_REGION_WORDS = MAX_ROWS * TOP_K
BND_REGION_WORDS = MAX_ROWS * BOUNDARY_CAP * 2
BUFFER_WORDS = buffer_words(MAX_RANKS, MAX_ROWS)
WORKSPACE_WORDS = workspace_words(MAX_RANKS, MAX_ROWS)
STATE_WORDS = state_words(MAX_ROWS)

# Default wait timeout (120 seconds in ns).
DEFAULT_TIMEOUT_NS = 120_000_000_000

# Cut modes.
_MODE_IDENTITY = 0
_MODE_FULL = 1
_MODE_TIES = 2
_MODE_CAND = 3
_MODE_NEXT = 4

# Default shared-memory layout for CTAS_PER_ROW = 8 (uint32 word offsets, 16-byte aligned).
_SMEM_HIST = 0
_SMEM_SUFF = _SMEM_HIST + BINS
_SMEM_KEYS = _SMEM_SUFF + BINS + 4
_SMEM_STAGE = _SMEM_KEYS + KEYS_PER_THREAD * THREADS + TAIL_SHARD // CTAS_PER_ROW
_SMEM_RHIST = _SMEM_STAGE + _STAGE_WORDS
_SMEM_SLOTS = _SMEM_RHIST + BINS
_SMEM_FINE = _SMEM_SLOTS + BINS
_SMEM_GSUM = _SMEM_FINE + MAX_RANKS * GROUP_BINS
_SMEM_PRE = _SMEM_GSUM + 2 * MAX_GROUPS
_SMEM_WS = _SMEM_PRE + LEVELS * CTAS_PER_ROW * PRE_ROW
_SMEM_RED = _SMEM_WS + 256
_SMEM_CUT = _SMEM_RED + 272
_SMEM_OFFS = _SMEM_CUT + 32
_SMEM_MISC = _SMEM_OFFS + 8
_SMEM_SMALL = _SMEM_MISC + 16
_SMEM_BAR = _SMEM_SMALL + 2 * SMALL_RANK
_SMEM_WORDS = _SMEM_BAR + 32
SMEM_BYTES = _SMEM_WORDS * 4

# Cut slot indices inside _SMEM_CUT.
_CUT_BIN = 0
_CUT_ABOVE_ALL = 1
_CUT_BIN_ALL = 2
_CUT_ABOVE_LOW = 3
_CUT_GROUP = 4
_CUT_GROUP_ABOVE = 5
_CUT_GROUP_ABOVE_LOW = 6
_CUT_BND_RANK_OFF = 7
_CUT_TIES_OFF = 8
_CUT_TAKE_RANK = 9

# Offset slot indices inside _SMEM_OFFS.
_OFFS_OUT = 0
_OFFS_BND = 1
_OFFS_TAKE = 2
_OFFS_BND_CTA = 3
_OFFS_ABOVE_CTA = 4
_OFFS_TAIL_SEL = 5

# Misc slot indices inside _SMEM_MISC.
_MISC_LEVEL_BIN = 0  # [3]
_MISC_SMALL_COUNT = 4
_MISC_BUCKET_BIN = 5
_MISC_REC = 6  # [3]
_MISC_LEVEL_GROUP = 9  # [3]

# Mbarrier indices inside _SMEM_BAR (each uint64 = 2 uint32 words = 8 bytes).
_MBAR_HIST = 0  # 0..2
_MBAR_PRE = 3  # 3..5
_MBAR_LOC_COARSE = 6  # 6..8
_MBAR_LOC_CUT = 9  # 9..11

_LEVEL_SPECS = ((21, 11, 2048, 0x7FF), (10, 11, 2048, 0x7FF), (0, 10, 1024, 0x3FF))


# --------------------------------------------------------------------------- PTX primitives
@dsl_user_op
def _ordered_key(val, *, loc=None, ip=None):
    """Order-preserving uint32 key of FP32 ``val`` (larger float -> larger key; clamped < 0xFFFFFFFF)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .b32 b, k1, k2, k;\n\t"
            ".reg .pred neg;\n\t"
            "mov.b32 b, $1;\n\t"
            "setp.lt.s32 neg, b, 0;\n\t"
            "not.b32 k1, b;\n\t"
            "or.b32 k2, b, 0x80000000;\n\t"
            "selp.b32 k, k1, k2, neg;\n\t"
            "min.u32 $0, k, 0xfffffffe;\n\t"
            "}",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldcg_v4_f32(addr, *, loc=None, ip=None):
    """L1-bypassing L2-cached 16B float4 load."""
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(f32,f32,f32,f32)>"),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_relaxed_gpu_v4_u32(addr, *, loc=None, ip=None):
    """GPU-scope relaxed 16B load (bypasses L1, coherent at L2 across cluster CTAs)."""
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.gpu.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_relaxed_gpu_u32(addr, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_u32(addr, w0, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Uint32(w0).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_gpu_v2_u32(addr, w0, w1, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.gpu.global.v2.u32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_relaxed_sys_v4_u32(addr, *, loc=None, ip=None):
    """System-scope relaxed 16B load for Lamport polling."""
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_relaxed_gpu_u64(addr, *, loc=None, ip=None):
    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u64 $0, [$1];",
            "=l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atom_add_relaxed_gpu_u64(addr, val, *, loc=None, ip=None):
    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.relaxed.gpu.global.add.u64 $0, [$1], $2;",
            "=l,l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atom_exch_relaxed_gpu_s32(addr, val, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.relaxed.gpu.global.exch.b32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_v1_u32(addr, w0, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Uint32(w0).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v4_u32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _multimem_st_v1_u32(mc_addr, w0, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(mc_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.relaxed.sys.global.b32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _multimem_st_v2_u32(mc_addr, w0, w1, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(mc_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.relaxed.sys.global.v2.f32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _multimem_st_v4_u32(mc_addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(mc_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _create_evict_first_policy(*, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_evict_first_v4_u32(addr, w0, w1, w2, w3, policy, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.L2::cache_hint.v4.b32 [$0], {$1, $2, $3, $4}, $5;",
        "l,r,r,r,r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acquire_sys(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acquire.sys;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_release_sys(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.release.sys;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.sys;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_alias(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.alias;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _globaltimer(*, loc=None, ip=None):
    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _trap(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mapa(saddr, rank, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(rank).ir_value(loc=loc, ip=ip),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bar_init(saddr, count, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_arrive_expect_tx(saddr, nbytes, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_wait(saddr, parity, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(parity).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .pred done;\n\t"
        "L_MBAR_WAIT:\n\t"
        "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 done, [$0], $1;\n\t"
        "@!done bra L_MBAR_WAIT;\n\t"
        "}",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_mbarrier_init(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_v4(remote_dst, w0, w1, w2, w3, remote_mbar, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(remote_dst).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(remote_mbar).ir_value(loc=loc, ip=ip),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_arrive_relaxed(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.arrive.relaxed.aligned;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_arrive_release(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.arrive.release.aligned;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_wait(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.wait.acquire.aligned;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_named(bar_id, count, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip),
            cutlass.Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "bar.sync $0, $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_smem_u32(saddr, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(saddr).ir_value(loc=loc, ip=ip)],
            "ld.shared::cta.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_smem_u32(saddr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared::cta.u32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_smem_v4_u32(saddr, *, loc=None, ip=None):
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [cutlass.Int32(saddr).ir_value(loc=loc, ip=ip)],
        "ld.shared::cta.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _st_smem_v4_u32(saddr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared::cta.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_smem_u16(saddr, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(saddr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .u16 v;\n\tld.shared::cta.u16 v, [$1];\n\tcvt.u32.u16 $0, v;\n\t}",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_smem_u16(saddr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .u16 v;\n\tcvt.u16.u32 v, $1;\n\tst.shared::cta.u16 [$0], v;\n\t}",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_smem_u32(saddr, val, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(saddr).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared::cta.add.u32 $0, [$1], $2;",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(x, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _low_bit(x, *, loc=None, ip=None):
    """Zero-based index of the lowest set bit of non-zero uint32 ``x``."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b32 r;\n\tbrev.b32 r, $1;\n\tclz.b32 $0, r;\n\t}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _redux_add_u32(x, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "redux.sync.add.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_up_u32(x, delta, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Uint32(x).ir_value(loc=loc, ip=ip),
                cutlass.Int32(delta).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.up.b32 $0, $1, $2, 0x0, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_down_u32(x, delta, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Uint32(x).ir_value(loc=loc, ip=ip),
                cutlass.Int32(delta).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.down.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_u32(x, lane, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Uint32(x).ir_value(loc=loc, ip=ip),
                cutlass.Int32(lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ballot_u32(pred, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(pred).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, $1, 0;\n\tvote.sync.ballot.b32 $0, p, 0xffffffff;\n\t}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# --------------------------------------------------------------------------- Offset helpers
@cute.jit
def _any_empty(w0, w1, w2, w3, valid):
    emp = cutlass.Uint32(EMPTY_U32)
    e0 = (valid > cutlass.Int32(0)) & (w0 == emp)
    e1 = (valid > cutlass.Int32(1)) & (w1 == emp)
    e2 = (valid > cutlass.Int32(2)) & (w2 == emp)
    e3 = (valid > cutlass.Int32(3)) & (w3 == emp)
    return e0 | e1 | e2 | e3


@cute.jit
def _nibble_count(mask, k: cutlass.Constexpr[int]):
    return _popc_u32((mask >> cutlass.Uint32(4 * k)) & cutlass.Uint32(0xF))


class Ml4DsaHistTopkKernel:
    """Pure CuTe-DSL 1-kernel histogram-exchange ISS-4/8/16 decode Top-K with device-side bypass."""

    def __init__(
        self,
        next_n: int,
        world_size: int,
        rank: int,
        use_pdl: bool = True,
        ctas_per_row: int = CTAS_PER_ROW,
        max_rows: int = MAX_ROWS,
        max_clusters: int = 38,
    ):
        assert next_n in (1, 4)
        assert 1 <= world_size <= MAX_RANKS
        assert 0 <= rank < world_size
        assert ctas_per_row in SUPPORTED_CTAS_PER_ROW
        assert 1 <= max_rows <= MAX_ROWS
        assert max_clusters >= 1
        self.next_n = int(next_n)
        self.world = int(world_size)
        self.rank = int(rank)
        self.use_pdl = bool(use_pdl)
        self.ctas_per_row = int(ctas_per_row)
        self.max_rows = int(max_rows)
        self.max_clusters = int(max_clusters)
        self.log2_ctas = self.ctas_per_row.bit_length() - 1
        self.max_shard = max_shard_for_world(self.world)
        if self.ctas_per_row == 8 and 2 <= self.world <= 4:
            self.base_max_smem_shard = BASE_MAX_SHARD_W4
        else:
            self.base_max_smem_shard = BASE_MAX_SHARD
        self.vecs = self.base_max_smem_shard // (self.ctas_per_row * THREADS * 4)
        self.keys_per_thread = 4 * self.vecs
        self.base_keys_per_cta = self.keys_per_thread * THREADS
        self.tail_keys_per_cta = TAIL_SHARD // self.ctas_per_row
        self.tail_vecs_per_cta = self.tail_keys_per_cta // 4
        self.keys_per_cta = self.base_keys_per_cta + self.tail_keys_per_cta
        self.max_smem_shard = self.base_max_smem_shard + TAIL_SHARD
        self.allow_streaming = self.max_shard > self.max_smem_shard
        self.out_per_cta = TOP_K // self.ctas_per_row
        self.arrival_step = 8 // self.ctas_per_row

        # Per-world-size, per-max-rows symmetric workspace offsets (uint32 words).
        self._hist_region_words = self.max_rows * self.world * HIST_WORDS
        self._out_region_words = self.max_rows * TOP_K
        self._bnd_region_words = self.max_rows * BOUNDARY_CAP * 2
        self._buffer_words = (
            LEVELS * self._hist_region_words + self._out_region_words + self._bnd_region_words
        )

        # Per-variant 16-byte aligned shared-memory offsets (uint32 words).
        self._smem_hist = 0
        self._smem_suff = self._smem_hist + BINS
        self._smem_keys = self._smem_suff + BINS + 4
        self._smem_stage = self._smem_keys + self.keys_per_cta
        self._smem_rhist = self._smem_stage + _STAGE_WORDS
        self._smem_slots = self._smem_rhist + BINS
        self._smem_fine = self._smem_slots + BINS
        self._smem_gsum = self._smem_fine + MAX_RANKS * GROUP_BINS
        self._smem_pre = self._smem_gsum + 2 * MAX_GROUPS
        self._smem_ws = self._smem_pre + LEVELS * self.ctas_per_row * PRE_ROW
        self._smem_red = self._smem_ws + 256
        self._smem_cut = self._smem_red + (BINS // self.ctas_per_row + 16)
        self._smem_offs = self._smem_cut + 32
        self._smem_misc = self._smem_offs + 8
        self._smem_small = self._smem_misc + 16
        self._smem_bar = self._smem_small + 2 * SMALL_RANK
        self._smem_words = self._smem_bar + 32

    @cute.jit
    def _hist_off(self, buf, level, row, rank):
        return (
            cutlass.Int64(buf) * cutlass.Int64(self._buffer_words)
            + (cutlass.Int64(level) * cutlass.Int64(self.max_rows) + cutlass.Int64(row))
            * cutlass.Int64(self.world * HIST_WORDS)
            + cutlass.Int64(rank) * cutlass.Int64(HIST_WORDS)
        )

    @cute.jit
    def _out_off(self, buf, row):
        return (
            cutlass.Int64(buf) * cutlass.Int64(self._buffer_words)
            + cutlass.Int64(LEVELS * self._hist_region_words)
            + cutlass.Int64(row) * cutlass.Int64(TOP_K)
        )

    @cute.jit
    def _bnd_off(self, buf, row):
        return (
            cutlass.Int64(buf) * cutlass.Int64(self._buffer_words)
            + cutlass.Int64(LEVELS * self._hist_region_words + self._out_region_words)
            + cutlass.Int64(row) * cutlass.Int64(BOUNDARY_CAP * 2)
        )

    @cute.jit
    def _abort(self, state_ptr, what):
        _atom_exch_relaxed_gpu_s32(state_ptr, cutlass.Int32(what))
        _fence_acq_rel_sys()
        _trap()

    @cute.jit
    def _poll_vec(self, addr, valid, state_ptr, what):
        w0, w1, w2, w3 = _ld_relaxed_sys_v4_u32(addr)
        start = cutlass.Uint64(0)
        iters = cutlass.Int32(0)
        while _any_empty(w0, w1, w2, w3, valid):
            iters = iters + cutlass.Int32(1)
            if (iters & cutlass.Int32(255)) == cutlass.Int32(0):
                now = _globaltimer()
                if start == cutlass.Uint64(0):
                    start = now
                elif now - start > cutlass.Uint64(DEFAULT_TIMEOUT_NS):
                    self._abort(state_ptr, what)
            w0, w1, w2, w3 = _ld_relaxed_sys_v4_u32(addr)
        return w0, w1, w2, w3

    @cute.jit
    def _block_excl_suffix(self, v, ws_addr, tid):
        """Exclusive suffix sum in thread order across 1024 threads; returns (above, total)."""
        lane = tid & cutlass.Int32(31)
        warp = tid >> cutlass.Int32(5)
        x = cutlass.Uint32(v)
        for o in cutlass.range_constexpr(5):
            delta = cutlass.const_expr(1 << o)
            y = _shfl_down_u32(x, cutlass.Int32(delta))
            if lane + cutlass.Int32(delta) < cutlass.Int32(32):
                x = x + y
        if lane == cutlass.Int32(0):
            _st_smem_u32(ws_addr + warp * cutlass.Int32(4), x)
        cute.arch.barrier()
        w = _ld_smem_u32(ws_addr + lane * cutlass.Int32(4))
        y = w
        for o in cutlass.range_constexpr(5):
            delta = cutlass.const_expr(1 << o)
            z = _shfl_down_u32(y, cutlass.Int32(delta))
            if lane + cutlass.Int32(delta) < cutlass.Int32(32):
                y = y + z
        total = _shfl_idx_u32(y, cutlass.Int32(0))
        above = _shfl_idx_u32(y - w, warp) + x - cutlass.Uint32(v)
        return above, total

    @cute.jit
    def _block_excl_scan1(self, v0, ws_addr, tid):
        lane = tid & cutlass.Int32(31)
        warp = tid >> cutlass.Int32(5)
        x0 = cutlass.Uint32(v0)
        for o in cutlass.range_constexpr(5):
            delta = cutlass.const_expr(1 << o)
            y0 = _shfl_up_u32(x0, cutlass.Int32(delta))
            if lane >= cutlass.Int32(delta):
                x0 = x0 + y0
        if lane == cutlass.Int32(31):
            _st_smem_u32(ws_addr + warp * cutlass.Int32(4), x0)
        cute.arch.barrier()
        w0 = _ld_smem_u32(ws_addr + lane * cutlass.Int32(4))
        y0 = w0
        for o in cutlass.range_constexpr(5):
            delta = cutlass.const_expr(1 << o)
            z0 = _shfl_up_u32(y0, cutlass.Int32(delta))
            if lane >= cutlass.Int32(delta):
                y0 = y0 + z0
        tot0 = _shfl_idx_u32(y0, cutlass.Int32(31))
        pre0 = _shfl_idx_u32(y0 - w0, warp) + x0 - cutlass.Uint32(v0)
        return pre0, tot0

    @cute.jit
    def _block_excl_scan4(self, v0, v1, v2, v3, ws_addr, tid):
        lane = tid & cutlass.Int32(31)
        warp = tid >> cutlass.Int32(5)
        x0, x1, x2, x3 = (
            cutlass.Uint32(v0),
            cutlass.Uint32(v1),
            cutlass.Uint32(v2),
            cutlass.Uint32(v3),
        )
        for o in cutlass.range_constexpr(5):
            delta = cutlass.const_expr(1 << o)
            d = cutlass.Int32(delta)
            y0 = _shfl_up_u32(x0, d)
            y1 = _shfl_up_u32(x1, d)
            y2 = _shfl_up_u32(x2, d)
            y3 = _shfl_up_u32(x3, d)
            if lane >= d:
                x0 = x0 + y0
                x1 = x1 + y1
                x2 = x2 + y2
                x3 = x3 + y3
        if lane == cutlass.Int32(31):
            _st_smem_u32(ws_addr + warp * cutlass.Int32(4), x0)
            _st_smem_u32(ws_addr + (cutlass.Int32(32) + warp) * cutlass.Int32(4), x1)
            _st_smem_u32(ws_addr + (cutlass.Int32(64) + warp) * cutlass.Int32(4), x2)
            _st_smem_u32(ws_addr + (cutlass.Int32(96) + warp) * cutlass.Int32(4), x3)
        cute.arch.barrier()
        w0 = _ld_smem_u32(ws_addr + lane * cutlass.Int32(4))
        w1 = _ld_smem_u32(ws_addr + (cutlass.Int32(32) + lane) * cutlass.Int32(4))
        w2 = _ld_smem_u32(ws_addr + (cutlass.Int32(64) + lane) * cutlass.Int32(4))
        w3 = _ld_smem_u32(ws_addr + (cutlass.Int32(96) + lane) * cutlass.Int32(4))
        y0, y1, y2, y3 = w0, w1, w2, w3
        for o in cutlass.range_constexpr(5):
            delta = cutlass.const_expr(1 << o)
            d = cutlass.Int32(delta)
            z0 = _shfl_up_u32(y0, d)
            z1 = _shfl_up_u32(y1, d)
            z2 = _shfl_up_u32(y2, d)
            z3 = _shfl_up_u32(y3, d)
            if lane >= d:
                y0 = y0 + z0
                y1 = y1 + z1
                y2 = y2 + z2
                y3 = y3 + z3
        t0 = _shfl_idx_u32(y0, cutlass.Int32(31))
        t1 = _shfl_idx_u32(y1, cutlass.Int32(31))
        t2 = _shfl_idx_u32(y2, cutlass.Int32(31))
        t3 = _shfl_idx_u32(y3, cutlass.Int32(31))
        p0 = _shfl_idx_u32(y0 - w0, warp) + x0 - cutlass.Uint32(v0)
        p1 = _shfl_idx_u32(y1 - w1, warp) + x1 - cutlass.Uint32(v1)
        p2 = _shfl_idx_u32(y2 - w2, warp) + x2 - cutlass.Uint32(v2)
        p3 = _shfl_idx_u32(y3 - w3, warp) + x3 - cutlass.Uint32(v3)
        return p0, p1, p2, p3, t0, t1, t2, t3

    @cute.jit
    def _scan_mask8(self, m, ws_addr, tid):
        """Position bases in increasing column order for an 8-vec mask ``m``."""
        v0 = _nibble_count(m, 0) | (_nibble_count(m, 1) << cutlass.Uint32(16))
        v1 = _nibble_count(m, 2) | (_nibble_count(m, 3) << cutlass.Uint32(16))
        v2 = _nibble_count(m, 4) | (_nibble_count(m, 5) << cutlass.Uint32(16))
        v3 = _nibble_count(m, 6) | (_nibble_count(m, 7) << cutlass.Uint32(16))
        p0, p1, p2, p3, t0, t1, t2, t3 = self._block_excl_scan4(v0, v1, v2, v3, ws_addr, tid)
        lo_m = cutlass.Uint32(0xFFFF)
        c0 = t0 & lo_m
        c1 = t0 >> cutlass.Uint32(16)
        c2 = t1 & lo_m
        c3 = t1 >> cutlass.Uint32(16)
        c4 = t2 & lo_m
        c5 = t2 >> cutlass.Uint32(16)
        c6 = t3 & lo_m
        c7 = t3 >> cutlass.Uint32(16)
        s1 = c0
        s2 = s1 + c1
        s3 = s2 + c2
        s4 = s3 + c3
        s5 = s4 + c4
        s6 = s5 + c5
        s7 = s6 + c6
        b0 = p0 & lo_m
        b1 = s1 + (p0 >> cutlass.Uint32(16))
        b2 = s2 + (p1 & lo_m)
        b3 = s3 + (p1 >> cutlass.Uint32(16))
        b4 = s4 + (p2 & lo_m)
        b5 = s5 + (p2 >> cutlass.Uint32(16))
        b6 = s6 + (p3 & lo_m)
        b7 = s7 + (p3 >> cutlass.Uint32(16))
        return (b0, b1, b2, b3, b4, b5, b6, b7), s7 + c7

    @cute.jit
    def _position_bases(self, ma, mb, ws_addr, tid):
        """Position bases in increasing column order for ``self.vecs``-vec masks ``ma`` and ``mb``."""
        if cutlass.const_expr(self.vecs == 4):
            v0 = _nibble_count(ma, 0) | (_nibble_count(ma, 1) << cutlass.Uint32(16))
            v1 = _nibble_count(ma, 2) | (_nibble_count(ma, 3) << cutlass.Uint32(16))
            v2 = _nibble_count(mb, 0) | (_nibble_count(mb, 1) << cutlass.Uint32(16))
            v3 = _nibble_count(mb, 2) | (_nibble_count(mb, 3) << cutlass.Uint32(16))
            p0, p1, p2, p3, t0, t1, t2, t3 = self._block_excl_scan4(v0, v1, v2, v3, ws_addr, tid)
            lo_m = cutlass.Uint32(0xFFFF)
            ta0 = t0 & lo_m
            ta1 = t0 >> cutlass.Uint32(16)
            ta2 = t1 & lo_m
            ta3 = t1 >> cutlass.Uint32(16)
            tb0 = t2 & lo_m
            tb1 = t2 >> cutlass.Uint32(16)
            tb2 = t3 & lo_m
            tb3 = t3 >> cutlass.Uint32(16)
            ba0 = p0 & lo_m
            ba1 = ta0 + (p0 >> cutlass.Uint32(16))
            ba2 = ta0 + ta1 + (p1 & lo_m)
            ba3 = ta0 + ta1 + ta2 + (p1 >> cutlass.Uint32(16))
            bb0 = p2 & lo_m
            bb1 = tb0 + (p2 >> cutlass.Uint32(16))
            bb2 = tb0 + tb1 + (p3 & lo_m)
            bb3 = tb0 + tb1 + tb2 + (p3 >> cutlass.Uint32(16))
            na = ta0 + ta1 + ta2 + ta3
            nb = tb0 + tb1 + tb2 + tb3
            return (ba0, ba1, ba2, ba3), (bb0, bb1, bb2, bb3), na, nb
        ba, na = self._scan_mask8(ma, ws_addr, tid)
        bb, nb = self._scan_mask8(mb, ws_addr + cutlass.Int32(128 * 4), tid)
        return ba, bb, na, nb

    @cute.jit
    def _find_local_cut(self, h_addr, nbins, need, ws_addr, cut_addr, tid):
        has = cutlass.Int32(2) * tid < nbins
        c0 = cutlass.Uint32(0)
        c1 = cutlass.Uint32(0)
        if has:
            c0 = _ld_smem_u32(h_addr + (cutlass.Int32(2) * tid) * cutlass.Int32(4))
            c1 = _ld_smem_u32(
                h_addr + (cutlass.Int32(2) * tid + cutlass.Int32(1)) * cutlass.Int32(4)
            )
        above1, _ = self._block_excl_suffix(c0 + c1, ws_addr, tid)
        above0 = above1 + c1
        if has:
            if (above1 < need) & (need <= above1 + c1):
                _st_smem_u32(cut_addr, cutlass.Uint32(cutlass.Int32(2) * tid + cutlass.Int32(1)))
                _st_smem_u32(cut_addr + cutlass.Int32(4), above1)
                _st_smem_u32(cut_addr + cutlass.Int32(8), c1)
            elif (above0 < need) & (need <= above0 + c0):
                _st_smem_u32(cut_addr, cutlass.Uint32(cutlass.Int32(2) * tid))
                _st_smem_u32(cut_addr + cutlass.Int32(4), above0)
                _st_smem_u32(cut_addr + cutlass.Int32(8), c0)
        cute.arch.barrier()

    @cute.jit
    def _local_suffix(
        self,
        hist_addr,
        nbins,
        suff_addr,
        ws_addr,
        bucket_bin_addr,
        set_bucket: cutlass.Constexpr[bool],
        tid,
    ):
        has = cutlass.Int32(2) * tid < nbins
        c0 = cutlass.Uint32(0)
        c1 = cutlass.Uint32(0)
        if has:
            c0 = _ld_smem_u32(hist_addr + (cutlass.Int32(2) * tid) * cutlass.Int32(4))
            c1 = _ld_smem_u32(
                hist_addr + (cutlass.Int32(2) * tid + cutlass.Int32(1)) * cutlass.Int32(4)
            )
        above, total = self._block_excl_suffix(c0 + c1, ws_addr, tid)
        if has:
            _st_smem_u32(
                suff_addr + (cutlass.Int32(2) * tid + cutlass.Int32(1)) * cutlass.Int32(4),
                above + c1,
            )
            _st_smem_u32(
                suff_addr + (cutlass.Int32(2) * tid) * cutlass.Int32(4),
                above + c1 + c0,
            )
            if cutlass.const_expr(set_bucket):
                thr = cutlass.Uint32(TOP_K)
                if total < thr:
                    thr = total
                if (thr > cutlass.Uint32(0)) & (above < thr):
                    if above + c1 >= thr:
                        _st_smem_u32(
                            bucket_bin_addr,
                            cutlass.Uint32(cutlass.Int32(2) * tid + cutlass.Int32(1)),
                        )
                    elif above + c1 + c0 >= thr:
                        _st_smem_u32(bucket_bin_addr, cutlass.Uint32(cutlass.Int32(2) * tid))
        if tid == cutlass.Int32(0):
            _st_smem_u32(suff_addr + nbins * cutlass.Int32(4), cutlass.Uint32(0))
            if cutlass.const_expr(set_bucket):
                if total == cutlass.Uint32(0):
                    _st_smem_u32(bucket_bin_addr, cutlass.Uint32(nbins))
        cute.arch.barrier()

    @cute.jit
    def _push_and_send_iss(self, smem_base, nbins, bar_addr, mc_level_ptr, c, tid):
        """Cluster st.async histogram push -> owner reduce -> group-first register multimem.st."""
        hist_addr = smem_base + cutlass.Int32(self._smem_hist * 4)
        slots_addr = smem_base + cutlass.Int32(self._smem_slots * 4)
        red_addr = smem_base + cutlass.Int32(self._smem_red * 4)
        per_cta = nbins // cutlass.Int32(self.ctas_per_row)
        vecs = per_cta >> cutlass.Int32(2)
        total_vecs = cutlass.Int32(self.ctas_per_row) * vecs
        if tid < total_vecs:
            q = tid // vecs
            if q != c:
                k = tid - q * vecs
                src_off = (q * per_cta + (k << cutlass.Int32(2))) * cutlass.Int32(4)
                w0, w1, w2, w3 = _ld_smem_v4_u32(hist_addr + src_off)
                dst_off = (c * per_cta + (k << cutlass.Int32(2))) * cutlass.Int32(4)
                _st_async_v4(_mapa(slots_addr + dst_off, q), w0, w1, w2, w3, _mapa(bar_addr, q))
        if tid < per_cta:
            _bar_wait(bar_addr, cutlass.Int32(0))
            s = _ld_smem_u32(hist_addr + (c * per_cta + tid) * cutlass.Int32(4))
            for q in cutlass.range_constexpr(self.ctas_per_row):
                if cutlass.Int32(q) != c:
                    s = s + _ld_smem_u32(
                        slots_addr + (cutlass.Int32(q) * per_cta + tid) * cutlass.Int32(4)
                    )
            group = _redux_add_u32(s)
            if (tid & cutlass.Int32(31)) == cutlass.Int32(0):
                _st_smem_u32(red_addr + (tid >> cutlass.Int32(5)) * cutlass.Int32(4), group)
            groups_per_cta = per_cta >> cutlass.Int32(5)
            _bar_sync_named(cutlass.Int32(2), per_cta)
            _fence_proxy_alias()
            if tid < (groups_per_cta >> cutlass.Int32(2)):
                g0, g1, g2, g3 = _ld_smem_v4_u32(red_addr + (tid << cutlass.Int32(4)))
                _multimem_st_v4_u32(
                    mc_level_ptr
                    + cutlass.Int64(FINE_WORDS + c * groups_per_cta + (tid << cutlass.Int32(2)))
                    * cutlass.Int64(4),
                    g0,
                    g1,
                    g2,
                    g3,
                )
            # Directly pack 4 adjacent 32-bit bins via warp shuffle and multicast from registers.
            s1 = _shfl_down_u32(s, cutlass.Int32(1))
            s2 = _shfl_down_u32(s, cutlass.Int32(2))
            s3 = _shfl_down_u32(s, cutlass.Int32(3))
            if (tid & cutlass.Int32(3)) == cutlass.Int32(0):
                _multimem_st_v4_u32(
                    mc_level_ptr + cutlass.Int64(c * per_cta + tid) * cutlass.Int64(4),
                    s,
                    s1,
                    s2,
                    s3,
                )
            _fence_proxy_alias()

    @cute.jit
    def _cut_offsets(
        self, smem_base, level, mode, low_tot, c, is_local: cutlass.Constexpr[bool], tid
    ):
        """Warp 0: compute this CTA's output/boundary offsets after the final cut."""
        misc_addr = smem_base + cutlass.Int32(self._smem_misc * 4)
        pre_addr = smem_base + cutlass.Int32(self._smem_pre * 4)
        cut_addr = smem_base + cutlass.Int32(self._smem_cut * 4)
        offs_addr = smem_base + cutlass.Int32(self._smem_offs * 4)
        pre_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_PRE * 2) * 4)
        lane = tid & cutlass.Int32(31)
        lv = cutlass.Int32(0)
        while lv <= level:
            _bar_wait(pre_bar0 + lv * cutlass.Int32(8), cutlass.Int32(0))
            lv = lv + cutlass.Int32(1)
        above_q = cutlass.Uint32(0)
        bnd_q = cutlass.Uint32(0)
        if lane < cutlass.Int32(self.ctas_per_row):
            lv = cutlass.Int32(0)
            while lv < level:
                lbin = _ld_smem_u32(
                    misc_addr + (cutlass.Int32(_MISC_LEVEL_BIN) + lv) * cutlass.Int32(4)
                )
                lgrp = _ld_smem_u32(
                    misc_addr + (cutlass.Int32(_MISC_LEVEL_GROUP) + lv) * cutlass.Int32(4)
                )
                j = cutlass.Int32(lbin) - cutlass.Int32(lgrp) * cutlass.Int32(GROUP_BINS)
                above_q = above_q + _ld_smem_u32(
                    pre_addr
                    + (
                        (lv * cutlass.Int32(self.ctas_per_row) + lane) * cutlass.Int32(PRE_ROW)
                        + j
                        + cutlass.Int32(1)
                    )
                    * cutlass.Int32(4)
                )
                lv = lv + cutlass.Int32(1)
            cbin = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN * 4))
            cgrp = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4))
            j = cutlass.Int32(cbin) - cutlass.Int32(cgrp) * cutlass.Int32(GROUP_BINS)
            pq_off = (
                (level * cutlass.Int32(self.ctas_per_row) + lane) * cutlass.Int32(PRE_ROW)
            ) * cutlass.Int32(4)
            p_j1 = _ld_smem_u32(pre_addr + pq_off + (j + cutlass.Int32(1)) * cutlass.Int32(4))
            p_j0 = _ld_smem_u32(pre_addr + pq_off + j * cutlass.Int32(4))
            above_q = above_q + p_j1
            bnd_q = p_j0 - p_j1
        rank_off = cutlass.Uint32(low_tot)
        bnd_rank_off = cutlass.Uint32(0)
        take_q = cutlass.Uint32(0)
        if mode == cutlass.Int32(_MODE_TIES):
            if cutlass.const_expr(not is_local):
                rank_off = rank_off + _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_TIES_OFF * 4))
            take_rank = cutlass.Int32(_ld_smem_u32(cut_addr + cutlass.Int32(_CUT_TAKE_RANK * 4)))
            xq = bnd_q
            for o in cutlass.range_constexpr(self.log2_ctas):
                delta = cutlass.const_expr(1 << o)
                y = _shfl_down_u32(xq, cutlass.Int32(delta))
                if lane + cutlass.Int32(delta) < cutlass.Int32(self.ctas_per_row):
                    xq = xq + y
            higher_q = cutlass.Int32(xq - bnd_q)
            rem = take_rank - higher_q
            if rem < cutlass.Int32(0):
                rem = cutlass.Int32(0)
            if rem > cutlass.Int32(bnd_q):
                rem = cutlass.Int32(bnd_q)
            take_q = cutlass.Uint32(rem)
        else:
            if cutlass.const_expr(not is_local):
                bnd_rank_off = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_BND_RANK_OFF * 4))
            if mode == cutlass.Int32(_MODE_FULL):
                rank_off = rank_off + bnd_rank_off
                take_q = bnd_q
        out_add = cutlass.Uint32(0)
        bnd_add = cutlass.Uint32(0)
        if lane < c:
            out_add = above_q + take_q
            bnd_add = bnd_q
        out_off_c = rank_off + _redux_add_u32(out_add)
        bnd_off_c = bnd_rank_off + _redux_add_u32(bnd_add)
        take_c = _shfl_idx_u32(take_q, c)
        bnd_c = _shfl_idx_u32(bnd_q, c)
        above_c = _shfl_idx_u32(above_q, c)
        if lane == cutlass.Int32(0):
            _st_smem_u32(offs_addr + cutlass.Int32(_OFFS_OUT * 4), out_off_c)
            _st_smem_u32(offs_addr + cutlass.Int32(_OFFS_BND * 4), bnd_off_c)
            _st_smem_u32(offs_addr + cutlass.Int32(_OFFS_TAKE * 4), take_c)
            _st_smem_u32(offs_addr + cutlass.Int32(_OFFS_BND_CTA * 4), bnd_c)
            _st_smem_u32(offs_addr + cutlass.Int32(_OFFS_ABOVE_CTA * 4), above_c)

    @cute.jit
    def _receive_cut_iss(
        self, smem_base, uc_level_ptr, nbins, level, need, low_tot_prev, state_ptr, what, c, tid
    ):
        """Poll peers' 32-bit group totals & winning-group bins (sound .sys), push pre, find cut."""
        suff_addr = smem_base + cutlass.Int32(self._smem_suff * 4)
        fine_addr = smem_base + cutlass.Int32(self._smem_fine * 4)
        gsum_addr = smem_base + cutlass.Int32(self._smem_gsum * 4)
        pre_addr = smem_base + cutlass.Int32(self._smem_pre * 4)
        cut_addr = smem_base + cutlass.Int32(self._smem_cut * 4)
        pre_bar = (
            smem_base
            + cutlass.Int32((self._smem_bar + _MBAR_PRE * 2) * 4)
            + level * cutlass.Int32(8)
        )
        pre_l = pre_addr + level * cutlass.Int32(self.ctas_per_row * PRE_ROW * 4)

        ngroups = nbins >> cutlass.Int32(5)  # 64 or 32
        vecs_per_rank = ngroups >> cutlass.Int32(2)  # 16 or 8
        g_all_addr = gsum_addr
        g_low_addr = gsum_addr + cutlass.Int32(MAX_GROUPS * 4)
        if tid == cutlass.Int32(0):
            _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4), cutlass.Uint32(EMPTY_U32))
            _st_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN * 4), cutlass.Uint32(EMPTY_U32))

        # 1. Poll all ranks' group totals (16B vectors).
        if tid < cutlass.Int32(self.world) * vecs_per_rank:
            r = tid // vecs_per_rank
            vi = tid - r * vecs_per_rank
            addr = uc_level_ptr + (
                cutlass.Int64(r) * cutlass.Int64(HIST_WORDS)
                + cutlass.Int64(FINE_WORDS)
                + cutlass.Int64(vi * cutlass.Int32(4))
            ) * cutlass.Int64(4)
            v0, v1, v2, v3 = self._poll_vec(addr, cutlass.Int32(4), state_ptr, what)
            _fence_acquire_sys()
            base_g = vi << cutlass.Int32(2)
            _atom_add_smem_u32(g_all_addr + base_g * cutlass.Int32(4), v0)
            _atom_add_smem_u32(g_all_addr + (base_g + cutlass.Int32(1)) * cutlass.Int32(4), v1)
            _atom_add_smem_u32(g_all_addr + (base_g + cutlass.Int32(2)) * cutlass.Int32(4), v2)
            _atom_add_smem_u32(g_all_addr + (base_g + cutlass.Int32(3)) * cutlass.Int32(4), v3)
            if r < cutlass.Int32(self.rank):
                _atom_add_smem_u32(g_low_addr + base_g * cutlass.Int32(4), v0)
                _atom_add_smem_u32(g_low_addr + (base_g + cutlass.Int32(1)) * cutlass.Int32(4), v1)
                _atom_add_smem_u32(g_low_addr + (base_g + cutlass.Int32(2)) * cutlass.Int32(4), v2)
                _atom_add_smem_u32(g_low_addr + (base_g + cutlass.Int32(3)) * cutlass.Int32(4), v3)
        cute.arch.barrier()

        # 2. Warp 0 finds the crossing group g.
        if tid < cutlass.Int32(32):
            g0 = cutlass.Int32(2) * tid
            g1 = g0 + cutlass.Int32(1)
            ga0 = cutlass.Uint32(0)
            ga1 = cutlass.Uint32(0)
            gl0 = cutlass.Uint32(0)
            gl1 = cutlass.Uint32(0)
            if g0 < ngroups:
                ga0 = _ld_smem_u32(g_all_addr + g0 * cutlass.Int32(4))
                gl0 = _ld_smem_u32(g_low_addr + g0 * cutlass.Int32(4))
            if g1 < ngroups:
                ga1 = _ld_smem_u32(g_all_addr + g1 * cutlass.Int32(4))
                gl1 = _ld_smem_u32(g_low_addr + g1 * cutlass.Int32(4))
            xa = ga0 + ga1
            xl = gl0 + gl1
            for o in cutlass.range_constexpr(5):
                delta = cutlass.const_expr(1 << o)
                d = cutlass.Int32(delta)
                ya = _shfl_down_u32(xa, d)
                yl = _shfl_down_u32(xl, d)
                if tid + d < cutlass.Int32(32):
                    xa = xa + ya
                    xl = xl + yl
            a_above1 = xa - ga0 - ga1
            l_above1 = xl - gl0 - gl1
            if (a_above1 < need) & (need <= a_above1 + ga1):
                _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4), cutlass.Uint32(g1))
                _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE * 4), a_above1)
                _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE_LOW * 4), l_above1)
            elif (a_above1 + ga1 < need) & (need <= a_above1 + ga1 + ga0):
                _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4), cutlass.Uint32(g0))
                _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE * 4), a_above1 + ga1)
                _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE_LOW * 4), l_above1 + gl1)
        cute.arch.barrier()

        g = cutlass.Int32(_ld_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4)))
        if (g < cutlass.Int32(0)) | (g >= ngroups):
            self._abort(state_ptr, cutlass.Int32(200) + what)
        need_in_group = need - _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE * 4))

        # Overlap: warps 4..(3 + ctas_per_row - 1) push this CTA's suffix sums for group g to every CTA's preL.
        if (tid >= cutlass.Int32(128)) & (tid < cutlass.Int32(128 + 32 * (self.ctas_per_row - 1))):
            lane = tid & cutlass.Int32(31)
            qi = (tid >> cutlass.Int32(5)) - cutlass.Int32(4)
            q = qi
            if qi >= c:
                q = qi + cutlass.Int32(1)
            if lane < cutlass.Int32(PRE_ROW // 4):
                src_addr = suff_addr + (
                    g * cutlass.Int32(GROUP_BINS) + (lane << cutlass.Int32(2))
                ) * cutlass.Int32(4)
                s0, s1, s2, s3 = _ld_smem_v4_u32(src_addr)
                slot_addr = pre_l + (
                    c * cutlass.Int32(PRE_ROW) + (lane << cutlass.Int32(2))
                ) * cutlass.Int32(4)
                if qi == cutlass.Int32(0):
                    _st_smem_v4_u32(slot_addr, s0, s1, s2, s3)
                _st_async_v4(_mapa(slot_addr, q), s0, s1, s2, s3, _mapa(pre_bar, q))

        # 3. Warps 0..3 poll all ranks' 32 exact 32-bit bins for group g (8 uint4s per rank).
        if tid < cutlass.Int32(128):
            if tid < cutlass.Int32(self.world * 8):
                r = tid >> cutlass.Int32(3)
                vi = tid & cutlass.Int32(7)
                addr = uc_level_ptr + (
                    cutlass.Int64(r) * cutlass.Int64(HIST_WORDS)
                    + cutlass.Int64(g * cutlass.Int32(GROUP_BINS) + (vi << cutlass.Int32(2)))
                ) * cutlass.Int64(4)
                v0, v1, v2, v3 = self._poll_vec(addr, cutlass.Int32(4), state_ptr, what)
                _fence_acquire_sys()
                _st_smem_v4_u32(
                    fine_addr
                    + (r * cutlass.Int32(GROUP_BINS) + (vi << cutlass.Int32(2))) * cutlass.Int32(4),
                    v0,
                    v1,
                    v2,
                    v3,
                )
        # Sync warps 0..3 (fine_addr polls) and warp 4 (local pre_l[c] store) before warp 0 reads them.
        if tid < cutlass.Int32(160):
            _bar_sync_named(cutlass.Int32(1), cutlass.Int32(160))

        # 4. Warp 0 finds the cut bin w in group g and computes cut[] + cutOffsets if final cut.
        if tid < cutlass.Int32(32):
            all_c = cutlass.Uint32(0)
            low_c = cutlass.Uint32(0)
            for r in cutlass.range_constexpr(self.world):
                x = _ld_smem_u32(
                    fine_addr + (cutlass.Int32(r * GROUP_BINS) + tid) * cutlass.Int32(4)
                )
                all_c = all_c + x
                if cutlass.const_expr(r < self.rank):
                    low_c = low_c + x
            xa = all_c
            xl = low_c
            for o in cutlass.range_constexpr(5):
                delta = cutlass.const_expr(1 << o)
                d = cutlass.Int32(delta)
                ya = _shfl_down_u32(xa, d)
                yl = _shfl_down_u32(xl, d)
                if tid + d < cutlass.Int32(32):
                    xa = xa + ya
                    xl = xl + yl
            a_above = xa - all_c
            l_above = xl - low_c
            hit = cutlass.Int32(0)
            if (a_above < need_in_group) & (need_in_group <= a_above + all_c):
                hit = cutlass.Int32(1)
            holder = _ballot_u32(hit)
            if holder != cutlass.Uint32(0):
                w = _low_bit(holder)
                a_above_w = _shfl_idx_u32(a_above, w)
                all_w = _shfl_idx_u32(all_c, w)
                l_above_w = _shfl_idx_u32(l_above, w)
                bc = cutlass.Uint32(0)
                if tid < cutlass.Int32(self.world):
                    bc = _ld_smem_u32(
                        fine_addr + (tid * cutlass.Int32(GROUP_BINS) + w) * cutlass.Int32(4)
                    )
                bnd_add = cutlass.Uint32(0)
                if tid < cutlass.Int32(self.rank):
                    bnd_add = bc
                bnd_rank_off = _redux_add_u32(bnd_add)
                need_bin = need_in_group - a_above_w
                xs = bc
                for o in cutlass.range_constexpr(4):
                    delta = cutlass.const_expr(1 << o)
                    d = cutlass.Int32(delta)
                    y = _shfl_down_u32(xs, d)
                    if tid + d < cutlass.Int32(self.world):
                        xs = xs + y
                higher = cutlass.Int32(xs - bc)
                take = cutlass.Int32(need_bin) - higher
                if take < cutlass.Int32(0):
                    take = cutlass.Int32(0)
                if take > cutlass.Int32(bc):
                    take = cutlass.Int32(bc)
                take_u = cutlass.Uint32(take)
                ties_add = cutlass.Uint32(0)
                if tid < cutlass.Int32(self.rank):
                    ties_add = take_u
                ties_off = _redux_add_u32(ties_add)
                take_rank = _shfl_idx_u32(take_u, cutlass.Int32(self.rank))
                above_all = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE * 4)) + a_above_w
                above_low = (
                    _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE_LOW * 4)) + l_above_w
                )
                if tid == cutlass.Int32(0):
                    _st_smem_u32(
                        cut_addr + cutlass.Int32(_CUT_BIN * 4),
                        cutlass.Uint32(g * cutlass.Int32(GROUP_BINS) + w),
                    )
                    _st_smem_u32(cut_addr + cutlass.Int32(_CUT_ABOVE_ALL * 4), above_all)
                    _st_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN_ALL * 4), all_w)
                    _st_smem_u32(cut_addr + cutlass.Int32(_CUT_ABOVE_LOW * 4), above_low)
                    _st_smem_u32(cut_addr + cutlass.Int32(_CUT_BND_RANK_OFF * 4), bnd_rank_off)
                    _st_smem_u32(cut_addr + cutlass.Int32(_CUT_TIES_OFF * 4), ties_off)
                    _st_smem_u32(cut_addr + cutlass.Int32(_CUT_TAKE_RANK * 4), take_rank)
                cute.arch.sync_warp()
                need_after = need - above_all
                mode = cutlass.Int32(_MODE_NEXT)
                if need_after == all_w:
                    mode = cutlass.Int32(_MODE_FULL)
                elif level == cutlass.Int32(LEVELS - 1):
                    mode = cutlass.Int32(_MODE_TIES)
                elif all_w <= cutlass.Uint32(BOUNDARY_CAP):
                    mode = cutlass.Int32(_MODE_CAND)
                if mode != cutlass.Int32(_MODE_NEXT):
                    self._cut_offsets(
                        smem_base, level, mode, low_tot_prev + above_low, c, False, tid
                    )
        cute.arch.barrier()

    @cute.jit
    def _clear_previous(
        self,
        uc_base,
        buf,
        row,
        rec_levels,
        rec_out,
        rec_bnd,
        state_ptr,
        policy,
        cta_idx,
        cta_cnt,
        tid,
    ):
        """Clear previous exchange launch's slot on local uc_base using L2::evict_first."""
        emp = cutlass.Uint32(EMPTY_U32)
        if rec_levels > cutlass.Int32(0):
            for lv in cutlass.range_constexpr(LEVELS):
                if cutlass.Int32(lv) < rec_levels:
                    nbins = cutlass.const_expr(_LEVEL_SPECS[lv][2])
                    fine_vecs = cutlass.const_expr(nbins // 4)
                    grp_vecs = cutlass.const_expr(nbins // (4 * GROUP_BINS))
                    rank_vecs = cutlass.const_expr(fine_vecs + grp_vecs)
                    base_ptr = uc_base + self._hist_off(
                        buf, cutlass.Int32(lv), row, cutlass.Int32(0)
                    ) * cutlass.Int64(4)
                    total_v = cutlass.Int32(self.world * rank_vecs)
                    i = cta_idx * cutlass.Int32(THREADS) + tid
                    step = cta_cnt * cutlass.Int32(THREADS)
                    while i < total_v:
                        r = i // cutlass.Int32(rank_vecs)
                        j = i - r * cutlass.Int32(rank_vecs)
                        word_off = j << cutlass.Int32(2)
                        if j >= cutlass.Int32(fine_vecs):
                            word_off = cutlass.Int32(FINE_WORDS) + (
                                (j - cutlass.Int32(fine_vecs)) << cutlass.Int32(2)
                            )
                        w_ptr = base_ptr + (
                            cutlass.Int64(r) * cutlass.Int64(HIST_WORDS) + cutlass.Int64(word_off)
                        ) * cutlass.Int64(4)
                        self._poll_vec(w_ptr, cutlass.Int32(4), state_ptr, cutlass.Int32(50))
                        _st_evict_first_v4_u32(w_ptr, emp, emp, emp, emp, policy)
                        i = i + step
        if rec_out > cutlass.Int32(0):
            out_vecs = (rec_out + cutlass.Int32(3)) >> cutlass.Int32(2)
            o_ptr = uc_base + self._out_off(buf, row) * cutlass.Int64(4)
            i = cta_idx * cutlass.Int32(THREADS) + tid
            step = cta_cnt * cutlass.Int32(THREADS)
            while i < out_vecs:
                _st_evict_first_v4_u32(
                    o_ptr + cutlass.Int64(i) * cutlass.Int64(16), emp, emp, emp, emp, policy
                )
                i = i + step
        if rec_bnd > cutlass.Int32(0):
            bnd_vecs = (cutlass.Int32(2) * rec_bnd + cutlass.Int32(3)) >> cutlass.Int32(2)
            b_ptr = uc_base + self._bnd_off(buf, row) * cutlass.Int64(4)
            i = cta_idx * cutlass.Int32(THREADS) + tid
            step = cta_cnt * cutlass.Int32(THREADS)
            while i < bnd_vecs:
                _st_evict_first_v4_u32(
                    b_ptr + cutlass.Int64(i) * cutlass.Int64(16), emp, emp, emp, emp, policy
                )
                i = i + step
        _fence_proxy_alias()
        _fence_release_sys()

    @cute.jit
    def _bucket_l0_keys(
        self,
        keys_addr,
        suff_addr,
        rhist_addr,
        bucket_addr,
        valid_mask,
        has_tail,
        tail_mask,
        bucket_bin,
        shift_now: cutlass.Constexpr[int],
        tid,
    ):
        for k in cutlass.range_constexpr(self.vecs):
            vm = (valid_mask >> cutlass.Uint32(4 * k)) & cutlass.Uint32(0xF)
            if vm != cutlass.Uint32(0):
                q = tid + cutlass.Int32(k * THREADS)
                k0, k1, k2, k3 = _ld_smem_v4_u32(keys_addr + (q << cutlass.Int32(4)))
                ks = (k0, k1, k2, k3)
                for j in cutlass.range_constexpr(4):
                    if ((vm >> cutlass.Uint32(j)) & cutlass.Uint32(1)) != cutlass.Uint32(0):
                        b = ks[j] >> cutlass.Uint32(shift_now)
                        if b >= bucket_bin:
                            pos = _ld_smem_u32(
                                suff_addr + (cutlass.Int32(b) + cutlass.Int32(1)) * cutlass.Int32(4)
                            ) + _atom_add_smem_u32(
                                rhist_addr + cutlass.Int32(b) * cutlass.Int32(4),
                                cutlass.Uint32(1),
                            )
                            _st_smem_u16(
                                bucket_addr + cutlass.Int32(pos) * cutlass.Int32(2),
                                cutlass.Uint32((q << cutlass.Int32(2)) + cutlass.Int32(j)),
                            )
        if has_tail:
            if tail_mask != cutlass.Uint32(0):
                tail_q = tid + cutlass.Int32(self.vecs * THREADS)
                k0, k1, k2, k3 = _ld_smem_v4_u32(keys_addr + (tail_q << cutlass.Int32(4)))
                ks = (k0, k1, k2, k3)
                for j in cutlass.range_constexpr(4):
                    if ((tail_mask >> cutlass.Uint32(j)) & cutlass.Uint32(1)) != cutlass.Uint32(0):
                        b = ks[j] >> cutlass.Uint32(shift_now)
                        if b >= bucket_bin:
                            pos = _ld_smem_u32(
                                suff_addr + (cutlass.Int32(b) + cutlass.Int32(1)) * cutlass.Int32(4)
                            ) + _atom_add_smem_u32(
                                rhist_addr + cutlass.Int32(b) * cutlass.Int32(4),
                                cutlass.Uint32(1),
                            )
                            _st_smem_u16(
                                bucket_addr + cutlass.Int32(pos) * cutlass.Int32(2),
                                cutlass.Uint32((tail_q << cutlass.Int32(2)) + cutlass.Int32(j)),
                            )

    @cute.jit
    def _store_words_mc(self, dst_ptr, src_saddr, n, tid):
        head = cutlass.Int32(
            (cutlass.Int64(4) - ((dst_ptr >> cutlass.Int64(2)) & cutlass.Int64(3)))
            & cutlass.Int64(3)
        )
        if n < head:
            head = n
        vecs = (n - head) >> cutlass.Int32(2)
        tail = n - head - (vecs << cutlass.Int32(2))
        if tid < head:
            _multimem_st_v1_u32(
                dst_ptr + cutlass.Int64(tid) * cutlass.Int64(4),
                _ld_smem_u32(src_saddr + tid * cutlass.Int32(4)),
            )
        i = tid
        while i < vecs:
            j = head + (i << cutlass.Int32(2))
            w0 = _ld_smem_u32(src_saddr + j * cutlass.Int32(4))
            w1 = _ld_smem_u32(src_saddr + (j + cutlass.Int32(1)) * cutlass.Int32(4))
            w2 = _ld_smem_u32(src_saddr + (j + cutlass.Int32(2)) * cutlass.Int32(4))
            w3 = _ld_smem_u32(src_saddr + (j + cutlass.Int32(3)) * cutlass.Int32(4))
            _multimem_st_v4_u32(dst_ptr + cutlass.Int64(j) * cutlass.Int64(4), w0, w1, w2, w3)
            i = i + cutlass.Int32(THREADS)
        if (tid >= cutlass.Int32(64)) & (tid < cutlass.Int32(64) + tail):
            j = head + (vecs << cutlass.Int32(2)) + (tid - cutlass.Int32(64))
            _multimem_st_v1_u32(
                dst_ptr + cutlass.Int64(j) * cutlass.Int64(4),
                _ld_smem_u32(src_saddr + j * cutlass.Int32(4)),
            )

    @cute.jit
    def _store_words_global(self, dst_ptr, src_saddr, n, tid):
        head = cutlass.Int32(
            (cutlass.Int64(4) - ((dst_ptr >> cutlass.Int64(2)) & cutlass.Int64(3)))
            & cutlass.Int64(3)
        )
        if n < head:
            head = n
        vecs = (n - head) >> cutlass.Int32(2)
        tail = n - head - (vecs << cutlass.Int32(2))
        if tid < head:
            _st_global_v1_u32(
                dst_ptr + cutlass.Int64(tid) * cutlass.Int64(4),
                _ld_smem_u32(src_saddr + tid * cutlass.Int32(4)),
            )
        i = tid
        while i < vecs:
            j = head + (i << cutlass.Int32(2))
            w0 = _ld_smem_u32(src_saddr + j * cutlass.Int32(4))
            w1 = _ld_smem_u32(src_saddr + (j + cutlass.Int32(1)) * cutlass.Int32(4))
            w2 = _ld_smem_u32(src_saddr + (j + cutlass.Int32(2)) * cutlass.Int32(4))
            w3 = _ld_smem_u32(src_saddr + (j + cutlass.Int32(3)) * cutlass.Int32(4))
            _st_global_v4_u32(dst_ptr + cutlass.Int64(j) * cutlass.Int64(4), w0, w1, w2, w3)
            i = i + cutlass.Int32(THREADS)
        if (tid >= cutlass.Int32(64)) & (tid < cutlass.Int32(64) + tail):
            j = head + (vecs << cutlass.Int32(2)) + (tid - cutlass.Int32(64))
            _st_global_v1_u32(
                dst_ptr + cutlass.Int64(j) * cutlass.Int64(4),
                _ld_smem_u32(src_saddr + j * cutlass.Int32(4)),
            )

    @cute.jit
    def _store_bucket_tokens_mc(self, dst_ptr, bucket_saddr, token_base, n, tid):
        head = cutlass.Int32(
            (cutlass.Int64(4) - ((dst_ptr >> cutlass.Int64(2)) & cutlass.Int64(3)))
            & cutlass.Int64(3)
        )
        if n < head:
            head = n
        vecs = (n - head) >> cutlass.Int32(2)
        tail = n - head - (vecs << cutlass.Int32(2))
        if tid < head:
            idx = _ld_smem_u16(bucket_saddr + tid * cutlass.Int32(2))
            _multimem_st_v1_u32(dst_ptr + cutlass.Int64(tid) * cutlass.Int64(4), token_base + idx)
        i = tid
        while i < vecs:
            j = head + (i << cutlass.Int32(2))
            b0 = token_base + _ld_smem_u16(bucket_saddr + j * cutlass.Int32(2))
            b1 = token_base + _ld_smem_u16(bucket_saddr + (j + cutlass.Int32(1)) * cutlass.Int32(2))
            b2 = token_base + _ld_smem_u16(bucket_saddr + (j + cutlass.Int32(2)) * cutlass.Int32(2))
            b3 = token_base + _ld_smem_u16(bucket_saddr + (j + cutlass.Int32(3)) * cutlass.Int32(2))
            _multimem_st_v4_u32(dst_ptr + cutlass.Int64(j) * cutlass.Int64(4), b0, b1, b2, b3)
            i = i + cutlass.Int32(THREADS)
        if (tid >= cutlass.Int32(64)) & (tid < cutlass.Int32(64) + tail):
            j = head + (vecs << cutlass.Int32(2)) + (tid - cutlass.Int32(64))
            idx = _ld_smem_u16(bucket_saddr + j * cutlass.Int32(2))
            _multimem_st_v1_u32(dst_ptr + cutlass.Int64(j) * cutlass.Int64(4), token_base + idx)

    @cute.jit
    def _store_bucket_pairs_mc(self, dst_ptr, bucket_saddr, keys_saddr, token_base, n, tid):
        t = (tid + cutlass.Int32(THREADS // 2)) & cutlass.Int32(THREADS - 1)
        head = cutlass.Int32(0)
        if ((dst_ptr >> cutlass.Int64(3)) & cutlass.Int64(1)) != cutlass.Int64(0):
            head = cutlass.Int32(1)
        if n < head:
            head = n
        vecs = (n - head) >> cutlass.Int32(1)
        if t < head:
            a = _ld_smem_u16(bucket_saddr)
            ka = _ld_smem_u32(keys_saddr + cutlass.Int32(a) * cutlass.Int32(4))
            _multimem_st_v2_u32(dst_ptr, ka, token_base + a)
        i = t
        while i < vecs:
            j = head + (i << cutlass.Int32(1))
            a = _ld_smem_u16(bucket_saddr + j * cutlass.Int32(2))
            b = _ld_smem_u16(bucket_saddr + (j + cutlass.Int32(1)) * cutlass.Int32(2))
            ka = _ld_smem_u32(keys_saddr + cutlass.Int32(a) * cutlass.Int32(4))
            kb = _ld_smem_u32(keys_saddr + cutlass.Int32(b) * cutlass.Int32(4))
            _multimem_st_v4_u32(
                dst_ptr + cutlass.Int64(j) * cutlass.Int64(8),
                ka,
                token_base + a,
                kb,
                token_base + b,
            )
            i = i + cutlass.Int32(THREADS)
        if (t == cutlass.Int32(64)) & (head + (vecs << cutlass.Int32(1)) < n):
            j = n - cutlass.Int32(1)
            a = _ld_smem_u16(bucket_saddr + j * cutlass.Int32(2))
            ka = _ld_smem_u32(keys_saddr + cutlass.Int32(a) * cutlass.Int32(4))
            _multimem_st_v2_u32(dst_ptr + cutlass.Int64(j) * cutlass.Int64(8), ka, token_base + a)

    @cute.jit
    def _resolve_boundary(
        self,
        pk0,
        pk1,
        pk2,
        pk3,
        pt0,
        pt1,
        pt2,
        pt3,
        pv,
        need,
        shift,
        key_top,
        smem_base,
        out_row_ptr,
        base_out,
        tid,
    ):
        """Resolver CTA: select the ``need`` largest (key, token) pairs and append tokens to outRow."""
        rh_addr = smem_base + cutlass.Int32(self._smem_rhist * 4)
        ws_addr = smem_base + cutlass.Int32((self._smem_ws + 192) * 4)
        cut_addr = smem_base + cutlass.Int32(self._smem_cut * 4)
        small_addr = smem_base + cutlass.Int32(self._smem_small * 4)
        small_cnt_addr = smem_base + cutlass.Int32((self._smem_misc + _MISC_SMALL_COUNT) * 4)

        w1 = shift
        if w1 > cutlass.Int32(11):
            w1 = cutlass.Int32(11)
        sh1 = shift - w1
        mask1 = (cutlass.Uint32(1) << cutlass.Uint32(w1)) - cutlass.Uint32(1)
        sh1_u = cutlass.Uint32(sh1)

        if (pv & cutlass.Uint32(1)) != cutlass.Uint32(0):
            _atom_add_smem_u32(
                rh_addr + cutlass.Int32((pk0 >> sh1_u) & mask1) * cutlass.Int32(4),
                cutlass.Uint32(1),
            )
        if (pv & cutlass.Uint32(2)) != cutlass.Uint32(0):
            _atom_add_smem_u32(
                rh_addr + cutlass.Int32((pk1 >> sh1_u) & mask1) * cutlass.Int32(4),
                cutlass.Uint32(1),
            )
        if (pv & cutlass.Uint32(4)) != cutlass.Uint32(0):
            _atom_add_smem_u32(
                rh_addr + cutlass.Int32((pk2 >> sh1_u) & mask1) * cutlass.Int32(4),
                cutlass.Uint32(1),
            )
        if (pv & cutlass.Uint32(8)) != cutlass.Uint32(0):
            _atom_add_smem_u32(
                rh_addr + cutlass.Int32((pk3 >> sh1_u) & mask1) * cutlass.Int32(4),
                cutlass.Uint32(1),
            )
        cute.arch.barrier()

        nbins1 = cutlass.Int32(1) << w1
        self._find_local_cut(rh_addr, nbins1, need, ws_addr, cut_addr, tid)
        d1 = _ld_smem_u32(cut_addr)
        need1 = need - _ld_smem_u32(cut_addr + cutlass.Int32(4))
        cnt1 = _ld_smem_u32(cut_addr + cutlass.Int32(8))

        t_key = cutlass.Uint32(0)
        t_tok = cutlass.Uint32(0)
        if cnt1 <= cutlass.Uint32(SMALL_RANK):
            if ((pv & cutlass.Uint32(1)) != cutlass.Uint32(0)) & (((pk0 >> sh1_u) & mask1) == d1):
                slot = cutlass.Int32(_atom_add_smem_u32(small_cnt_addr, cutlass.Uint32(1)))
                _st_smem_u32(small_addr + slot * cutlass.Int32(4), pk0)
                _st_smem_u32(
                    small_addr + (cutlass.Int32(SMALL_RANK) + slot) * cutlass.Int32(4), pt0
                )
            if ((pv & cutlass.Uint32(2)) != cutlass.Uint32(0)) & (((pk1 >> sh1_u) & mask1) == d1):
                slot = cutlass.Int32(_atom_add_smem_u32(small_cnt_addr, cutlass.Uint32(1)))
                _st_smem_u32(small_addr + slot * cutlass.Int32(4), pk1)
                _st_smem_u32(
                    small_addr + (cutlass.Int32(SMALL_RANK) + slot) * cutlass.Int32(4), pt1
                )
            if ((pv & cutlass.Uint32(4)) != cutlass.Uint32(0)) & (((pk2 >> sh1_u) & mask1) == d1):
                slot = cutlass.Int32(_atom_add_smem_u32(small_cnt_addr, cutlass.Uint32(1)))
                _st_smem_u32(small_addr + slot * cutlass.Int32(4), pk2)
                _st_smem_u32(
                    small_addr + (cutlass.Int32(SMALL_RANK) + slot) * cutlass.Int32(4), pt2
                )
            if ((pv & cutlass.Uint32(8)) != cutlass.Uint32(0)) & (((pk3 >> sh1_u) & mask1) == d1):
                slot = cutlass.Int32(_atom_add_smem_u32(small_cnt_addr, cutlass.Uint32(1)))
                _st_smem_u32(small_addr + slot * cutlass.Int32(4), pk3)
                _st_smem_u32(
                    small_addr + (cutlass.Int32(SMALL_RANK) + slot) * cutlass.Int32(4), pt3
                )
            cute.arch.barrier()
            if tid < cutlass.Int32(cnt1):
                k = _ld_smem_u32(small_addr + tid * cutlass.Int32(4))
                tok = _ld_smem_u32(
                    small_addr + (cutlass.Int32(SMALL_RANK) + tid) * cutlass.Int32(4)
                )
                higher = cutlass.Uint32(0)
                j = cutlass.Int32(0)
                while j < cutlass.Int32(cnt1):
                    kj = _ld_smem_u32(small_addr + j * cutlass.Int32(4))
                    tj = _ld_smem_u32(
                        small_addr + (cutlass.Int32(SMALL_RANK) + j) * cutlass.Int32(4)
                    )
                    if (kj > k) | ((kj == k) & (tj > tok)):
                        higher = higher + cutlass.Uint32(1)
                    j = j + cutlass.Int32(1)
                if higher == need1 - cutlass.Uint32(1):
                    _st_smem_u32(cut_addr, k)
                    _st_smem_u32(cut_addr + cutlass.Int32(4), tok)
            cute.arch.barrier()
            t_key = _ld_smem_u32(cut_addr)
            t_tok = _ld_smem_u32(cut_addr + cutlass.Int32(4))
        else:
            need_r = need1
            prefix_r = d1
            tie = cnt1
            if sh1 > cutlass.Int32(0):
                cute.arch.barrier()
                nb2 = cutlass.Int32(1) << sh1
                i = tid
                while i < nb2:
                    _st_smem_u32(rh_addr + i * cutlass.Int32(4), cutlass.Uint32(0))
                    i = i + cutlass.Int32(THREADS)
                cute.arch.barrier()
                mask2 = (cutlass.Uint32(1) << sh1_u) - cutlass.Uint32(1)
                if ((pv & cutlass.Uint32(1)) != cutlass.Uint32(0)) & (
                    ((pk0 >> sh1_u) & mask1) == d1
                ):
                    _atom_add_smem_u32(
                        rh_addr + cutlass.Int32(pk0 & mask2) * cutlass.Int32(4), cutlass.Uint32(1)
                    )
                if ((pv & cutlass.Uint32(2)) != cutlass.Uint32(0)) & (
                    ((pk1 >> sh1_u) & mask1) == d1
                ):
                    _atom_add_smem_u32(
                        rh_addr + cutlass.Int32(pk1 & mask2) * cutlass.Int32(4), cutlass.Uint32(1)
                    )
                if ((pv & cutlass.Uint32(4)) != cutlass.Uint32(0)) & (
                    ((pk2 >> sh1_u) & mask1) == d1
                ):
                    _atom_add_smem_u32(
                        rh_addr + cutlass.Int32(pk2 & mask2) * cutlass.Int32(4), cutlass.Uint32(1)
                    )
                if ((pv & cutlass.Uint32(8)) != cutlass.Uint32(0)) & (
                    ((pk3 >> sh1_u) & mask1) == d1
                ):
                    _atom_add_smem_u32(
                        rh_addr + cutlass.Int32(pk3 & mask2) * cutlass.Int32(4), cutlass.Uint32(1)
                    )
                cute.arch.barrier()
                self._find_local_cut(rh_addr, nb2, need_r, ws_addr, cut_addr, tid)
                prefix_r = (d1 << sh1_u) | _ld_smem_u32(cut_addr)
                need_r = need_r - _ld_smem_u32(cut_addr + cutlass.Int32(4))
                tie = _ld_smem_u32(cut_addr + cutlass.Int32(8))
                cute.arch.barrier()
            k_low = prefix_r
            low_mask = (cutlass.Uint32(1) << cutlass.Uint32(shift)) - cutlass.Uint32(1)
            tok_prefix = cutlass.Uint32(0)
            if need_r != tie:
                rem = cutlass.Int32(21)
                while rem > cutlass.Int32(0):
                    width = rem
                    if width > cutlass.Int32(11):
                        width = cutlass.Int32(11)
                    sh = rem - width
                    match_mask = (
                        cutlass.Uint32(1) << cutlass.Uint32(cutlass.Int32(21) - rem)
                    ) - cutlass.Uint32(1)
                    w_mask = (cutlass.Uint32(1) << cutlass.Uint32(width)) - cutlass.Uint32(1)
                    nb_w = cutlass.Int32(1) << width
                    i = tid
                    while i < nb_w:
                        _st_smem_u32(rh_addr + i * cutlass.Int32(4), cutlass.Uint32(0))
                        i = i + cutlass.Int32(THREADS)
                    cute.arch.barrier()
                    rem_u = cutlass.Uint32(rem)
                    sh_u = cutlass.Uint32(sh)
                    if (
                        ((pv & cutlass.Uint32(1)) != cutlass.Uint32(0))
                        & ((pk0 & low_mask) == k_low)
                        & (((pt0 >> rem_u) & match_mask) == tok_prefix)
                    ):
                        _atom_add_smem_u32(
                            rh_addr + cutlass.Int32((pt0 >> sh_u) & w_mask) * cutlass.Int32(4),
                            cutlass.Uint32(1),
                        )
                    if (
                        ((pv & cutlass.Uint32(2)) != cutlass.Uint32(0))
                        & ((pk1 & low_mask) == k_low)
                        & (((pt1 >> rem_u) & match_mask) == tok_prefix)
                    ):
                        _atom_add_smem_u32(
                            rh_addr + cutlass.Int32((pt1 >> sh_u) & w_mask) * cutlass.Int32(4),
                            cutlass.Uint32(1),
                        )
                    if (
                        ((pv & cutlass.Uint32(4)) != cutlass.Uint32(0))
                        & ((pk2 & low_mask) == k_low)
                        & (((pt2 >> rem_u) & match_mask) == tok_prefix)
                    ):
                        _atom_add_smem_u32(
                            rh_addr + cutlass.Int32((pt2 >> sh_u) & w_mask) * cutlass.Int32(4),
                            cutlass.Uint32(1),
                        )
                    if (
                        ((pv & cutlass.Uint32(8)) != cutlass.Uint32(0))
                        & ((pk3 & low_mask) == k_low)
                        & (((pt3 >> rem_u) & match_mask) == tok_prefix)
                    ):
                        _atom_add_smem_u32(
                            rh_addr + cutlass.Int32((pt3 >> sh_u) & w_mask) * cutlass.Int32(4),
                            cutlass.Uint32(1),
                        )
                    cute.arch.barrier()
                    self._find_local_cut(rh_addr, nb_w, need_r, ws_addr, cut_addr, tid)
                    tok_prefix = (tok_prefix << cutlass.Uint32(width)) | _ld_smem_u32(cut_addr)
                    need_r = need_r - _ld_smem_u32(cut_addr + cutlass.Int32(4))
                    rem = sh
                    cute.arch.barrier()
            t_key = key_top | k_low
            t_tok = tok_prefix

        win = cutlass.Uint32(0)
        if ((pv & cutlass.Uint32(1)) != cutlass.Uint32(0)) & (
            (pk0 > t_key) | ((pk0 == t_key) & (pt0 >= t_tok))
        ):
            win = win | cutlass.Uint32(1)
        if ((pv & cutlass.Uint32(2)) != cutlass.Uint32(0)) & (
            (pk1 > t_key) | ((pk1 == t_key) & (pt1 >= t_tok))
        ):
            win = win | cutlass.Uint32(2)
        if ((pv & cutlass.Uint32(4)) != cutlass.Uint32(0)) & (
            (pk2 > t_key) | ((pk2 == t_key) & (pt2 >= t_tok))
        ):
            win = win | cutlass.Uint32(4)
        if ((pv & cutlass.Uint32(8)) != cutlass.Uint32(0)) & (
            (pk3 > t_key) | ((pk3 == t_key) & (pt3 >= t_tok))
        ):
            win = win | cutlass.Uint32(8)
        v_pack = _popc_u32(win & cutlass.Uint32(3)) | (
            _popc_u32(win >> cutlass.Uint32(2)) << cutlass.Uint32(16)
        )
        pre0, tot0 = self._block_excl_scan1(v_pack, ws_addr, tid)
        p0 = pre0 & cutlass.Uint32(0xFFFF)
        p1 = (tot0 & cutlass.Uint32(0xFFFF)) + (pre0 >> cutlass.Uint32(16))
        if (win & cutlass.Uint32(1)) != cutlass.Uint32(0):
            _st_global_v1_u32(
                out_row_ptr + cutlass.Int64(base_out + cutlass.Int32(p0)) * cutlass.Int64(4), pt0
            )
            p0 = p0 + cutlass.Uint32(1)
        if (win & cutlass.Uint32(2)) != cutlass.Uint32(0):
            _st_global_v1_u32(
                out_row_ptr + cutlass.Int64(base_out + cutlass.Int32(p0)) * cutlass.Int64(4), pt1
            )
        if (win & cutlass.Uint32(4)) != cutlass.Uint32(0):
            _st_global_v1_u32(
                out_row_ptr + cutlass.Int64(base_out + cutlass.Int32(p1)) * cutlass.Int64(4), pt2
            )
            p1 = p1 + cutlass.Uint32(1)
        if (win & cutlass.Uint32(8)) != cutlass.Uint32(0):
            _st_global_v1_u32(
                out_row_ptr + cutlass.Int64(base_out + cutlass.Int32(p1)) * cutlass.Int64(4), pt3
            )

    @cute.jit
    def _classify_and_emit(
        self,
        smem_base,
        valid_mask,
        has_tail,
        tail_mask,
        shift_f,
        prefix,
        mode,
        base_tok,
        cbase,
        dst_out_ptr,
        dst_bnd_ptr,
        use_mc: cutlass.Constexpr[bool],
        tid,
    ):
        """Classify keys above/equal to ``prefix`` at ``shift_f``, stage tokens, and emit."""
        keys_addr = smem_base + cutlass.Int32(self._smem_keys * 4)
        stage_addr = smem_base + cutlass.Int32(self._smem_stage * 4)
        ws_addr = smem_base + cutlass.Int32(self._smem_ws * 4)
        offs_addr = smem_base + cutlass.Int32(self._smem_offs * 4)
        shift_u = cutlass.Uint32(shift_f)
        above_mask = cutlass.Uint32(0)
        bnd_mask = cutlass.Uint32(0)
        for k in cutlass.range_constexpr(self.vecs):
            vm = (valid_mask >> cutlass.Uint32(4 * k)) & cutlass.Uint32(0xF)
            if vm != cutlass.Uint32(0):
                q = tid + cutlass.Int32(k * THREADS)
                k0, k1, k2, k3 = _ld_smem_v4_u32(keys_addr + (q << cutlass.Int32(4)))
                ks = (k0, k1, k2, k3)
                for j in cutlass.range_constexpr(4):
                    if ((vm >> cutlass.Uint32(j)) & cutlass.Uint32(1)) != cutlass.Uint32(0):
                        s = ks[j] >> shift_u
                        bit = cutlass.Uint32(1 << (4 * k + j))
                        if s > prefix:
                            above_mask = above_mask | bit
                        elif s == prefix:
                            bnd_mask = bnd_mask | bit
        tail_above = cutlass.Uint32(0)
        tail_bnd = cutlass.Uint32(0)
        if has_tail:
            if tail_mask != cutlass.Uint32(0):
                tail_q = tid + cutlass.Int32(self.vecs * THREADS)
                k0, k1, k2, k3 = _ld_smem_v4_u32(keys_addr + (tail_q << cutlass.Int32(4)))
                ks = (k0, k1, k2, k3)
                for j in cutlass.range_constexpr(4):
                    if ((tail_mask >> cutlass.Uint32(j)) & cutlass.Uint32(1)) != cutlass.Uint32(0):
                        s = ks[j] >> shift_u
                        bit = cutlass.Uint32(1 << j)
                        if s > prefix:
                            tail_above = tail_above | bit
                        elif s == prefix:
                            tail_bnd = tail_bnd | bit

        sel_mask = above_mask
        bb_buf = cute.make_rmem_tensor(cute.make_layout((self.vecs,)), cutlass.Uint32)
        sb_buf = cute.make_rmem_tensor(cute.make_layout((self.vecs,)), cutlass.Uint32)
        for k in cutlass.range_constexpr(self.vecs):
            bb_buf[k] = cutlass.Uint32(0)
            sb_buf[k] = cutlass.Uint32(0)
        bnd_count_main = cutlass.Uint32(0)
        sel_count = cutlass.Uint32(0)
        if mode != cutlass.Int32(_MODE_TIES):
            if mode == cutlass.Int32(_MODE_FULL):
                sel_mask = sel_mask | bnd_mask
            bb, sb, bnd_count_main, sel_count = self._position_bases(
                bnd_mask, sel_mask, ws_addr, tid
            )
            for k in cutlass.range_constexpr(self.vecs):
                bb_buf[k] = bb[k]
                sb_buf[k] = sb[k]
        else:
            if cutlass.const_expr(self.vecs == 4):
                bb, _, bnd_count_main, _ = self._position_bases(
                    bnd_mask, cutlass.Uint32(0), ws_addr, tid
                )
            else:
                bb, bnd_count_main = self._scan_mask8(bnd_mask, ws_addr, tid)
            first_taken = _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_BND_CTA * 4)) - _ld_smem_u32(
                offs_addr + cutlass.Int32(_OFFS_TAKE * 4)
            )
            for k in cutlass.range_constexpr(self.vecs):
                pos = bb[k]
                for j in cutlass.range_constexpr(4):
                    bit = cutlass.Uint32(1 << (4 * k + j))
                    if (bnd_mask & bit) != cutlass.Uint32(0):
                        if pos >= first_taken:
                            sel_mask = sel_mask | bit
                        pos = pos + cutlass.Uint32(1)
            if cutlass.const_expr(self.vecs == 4):
                sb, _, sel_count, _ = self._position_bases(
                    sel_mask, cutlass.Uint32(0), ws_addr + cutlass.Int32(128 * 4), tid
                )
            else:
                sb, sel_count = self._scan_mask8(sel_mask, ws_addr + cutlass.Int32(128 * 4), tid)
            for k in cutlass.range_constexpr(self.vecs):
                sb_buf[k] = sb[k]

        pair_mask = cutlass.Uint32(0)
        if mode == cutlass.Int32(_MODE_CAND):
            pair_mask = bnd_mask
        any_mask = sel_mask | pair_mask
        for k in cutlass.range_constexpr(self.vecs):
            if ((any_mask >> cutlass.Uint32(4 * k)) & cutlass.Uint32(0xF)) != cutlass.Uint32(0):
                q = tid + cutlass.Int32(k * THREADS)
                k0, k1, k2, k3 = _ld_smem_v4_u32(keys_addr + (q << cutlass.Int32(4)))
                ks = (k0, k1, k2, k3)
                sp = sb_buf[k]
                bp = bb_buf[k]
                for j in cutlass.range_constexpr(4):
                    bit = cutlass.Uint32(1 << (4 * k + j))
                    tok = cutlass.Uint32(
                        base_tok + cbase + (q << cutlass.Int32(2)) + cutlass.Int32(j)
                    )
                    if (sel_mask & bit) != cutlass.Uint32(0):
                        _st_smem_u32(stage_addr + cutlass.Int32(sp) * cutlass.Int32(4), tok)
                        sp = sp + cutlass.Uint32(1)
                    elif (pair_mask & bit) != cutlass.Uint32(0):
                        p_addr = dst_bnd_ptr + cutlass.Int64(bp) * cutlass.Int64(8)
                        if cutlass.const_expr(use_mc):
                            _multimem_st_v2_u32(p_addr, ks[j], tok)
                        else:
                            _st_relaxed_gpu_v2_u32(p_addr, ks[j], tok)
                    if (bnd_mask & bit) != cutlass.Uint32(0):
                        bp = bp + cutlass.Uint32(1)

        if has_tail:
            if tid < cutlass.Int32(32):
                lane = tid
                tb = _popc_u32(tail_bnd)
                tb_incl = tb
                for o in cutlass.range_constexpr(3):
                    delta = cutlass.const_expr(1 << o)
                    up = _shfl_up_u32(tb_incl, cutlass.Int32(delta))
                    if lane >= cutlass.Int32(delta):
                        tb_incl = tb_incl + up
                tb_excl = tb_incl - tb

                tail_sel = tail_above
                if mode == cutlass.Int32(_MODE_FULL):
                    tail_sel = tail_above | tail_bnd
                elif mode == cutlass.Int32(_MODE_TIES):
                    first_taken_t = _ld_smem_u32(
                        offs_addr + cutlass.Int32(_OFFS_BND_CTA * 4)
                    ) - _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_TAKE * 4))
                    pos_t = bnd_count_main + tb_excl
                    for j in cutlass.range_constexpr(4):
                        bit = cutlass.Uint32(1 << j)
                        if (tail_bnd & bit) != cutlass.Uint32(0):
                            if pos_t >= first_taken_t:
                                tail_sel = tail_sel | bit
                            pos_t = pos_t + cutlass.Uint32(1)

                ts = _popc_u32(tail_sel)
                ts_incl = ts
                for o in cutlass.range_constexpr(3):
                    delta = cutlass.const_expr(1 << o)
                    up = _shfl_up_u32(ts_incl, cutlass.Int32(delta))
                    if lane >= cutlass.Int32(delta):
                        ts_incl = ts_incl + up
                ts_excl = ts_incl - ts
                tail_sel_tot = _shfl_idx_u32(ts_incl, cutlass.Int32(7))
                if lane == cutlass.Int32(0):
                    _st_smem_u32(offs_addr + cutlass.Int32(_OFFS_TAIL_SEL * 4), tail_sel_tot)

                tail_pair = cutlass.Uint32(0)
                if mode == cutlass.Int32(_MODE_CAND):
                    tail_pair = tail_bnd
                if (tail_sel | tail_pair) != cutlass.Uint32(0):
                    tail_q = tid + cutlass.Int32(self.vecs * THREADS)
                    k0, k1, k2, k3 = _ld_smem_v4_u32(keys_addr + (tail_q << cutlass.Int32(4)))
                    ks = (k0, k1, k2, k3)
                    sp = sel_count + ts_excl
                    bp = bnd_count_main + tb_excl
                    for j in cutlass.range_constexpr(4):
                        bit = cutlass.Uint32(1 << j)
                        tok = cutlass.Uint32(
                            base_tok + cbase + (tail_q << cutlass.Int32(2)) + cutlass.Int32(j)
                        )
                        if (tail_sel & bit) != cutlass.Uint32(0):
                            _st_smem_u32(stage_addr + cutlass.Int32(sp) * cutlass.Int32(4), tok)
                            sp = sp + cutlass.Uint32(1)
                        elif (tail_pair & bit) != cutlass.Uint32(0):
                            p_addr = dst_bnd_ptr + cutlass.Int64(bp) * cutlass.Int64(8)
                            if cutlass.const_expr(use_mc):
                                _multimem_st_v2_u32(p_addr, ks[j], tok)
                            else:
                                _st_relaxed_gpu_v2_u32(p_addr, ks[j], tok)
                        if (tail_bnd & bit) != cutlass.Uint32(0):
                            bp = bp + cutlass.Uint32(1)

        cute.arch.barrier()
        if has_tail:
            sel_count = sel_count + _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_TAIL_SEL * 4))
        if cutlass.const_expr(use_mc):
            self._store_words_mc(dst_out_ptr, stage_addr, cutlass.Int32(sel_count), tid)
        else:
            self._store_words_global(dst_out_ptr, stage_addr, cutlass.Int32(sel_count), tid)

    @cute.jit
    def _classify_and_emit_streaming(
        self,
        smem_base,
        row_logits_ptr,
        chunk,
        v_cnt,
        shift_f,
        prefix,
        mode,
        base_tok,
        cbase,
        dst_out_ptr,
        dst_bnd_ptr,
        tid,
    ):
        """2-pass global-streaming classify & multicast emit for 4-CTA shards > 131,200."""
        stage_addr = smem_base + cutlass.Int32(self._smem_stage * 4)
        ws_addr = smem_base + cutlass.Int32(self._smem_ws * 4)
        offs_addr = smem_base + cutlass.Int32(self._smem_offs * 4)
        shift_u = cutlass.Uint32(shift_f)
        first_taken = cutlass.Uint32(0)
        if mode == cutlass.Int32(_MODE_TIES):
            first_taken = _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_BND_CTA * 4)) - _ld_smem_u32(
                offs_addr + cutlass.Int32(_OFFS_TAKE * 4)
            )

        sel_running = cutlass.Uint32(0)
        bnd_running = cutlass.Uint32(0)
        tile_base = cutlass.Int32(0)
        while (tile_base << cutlass.Int32(2)) < chunk:
            q = tile_base + tid
            col = cbase + (q << cutlass.Int32(2))
            above_m = cutlass.Uint32(0)
            bnd_m = cutlass.Uint32(0)
            k0 = cutlass.Uint32(0)
            k1 = cutlass.Uint32(0)
            k2 = cutlass.Uint32(0)
            k3 = cutlass.Uint32(0)
            if ((q << cutlass.Int32(2)) < chunk) & (col < v_cnt):
                x0, x1, x2, x3 = _ldcg_v4_f32(row_logits_ptr + cutlass.Int64(q) * cutlass.Int64(16))
                k0 = _ordered_key(x0)
                k1 = _ordered_key(x1)
                k2 = _ordered_key(x2)
                k3 = _ordered_key(x3)
                ks = (k0, k1, k2, k3)
                for j in cutlass.range_constexpr(4):
                    if col + cutlass.Int32(j) < v_cnt:
                        s = ks[j] >> shift_u
                        bit = cutlass.Uint32(1 << j)
                        if s > prefix:
                            above_m = above_m | bit
                        elif s == prefix:
                            bnd_m = bnd_m | bit

            v_ab = _popc_u32(bnd_m) | (_popc_u32(above_m) << cutlass.Uint32(16))
            pre_ab, tot_ab = self._block_excl_scan1(v_ab, ws_addr, tid)
            bnd_off_t = bnd_running + (pre_ab & cutlass.Uint32(0xFFFF))
            above_off_t = pre_ab >> cutlass.Uint32(16)
            tot_bnd_t = tot_ab & cutlass.Uint32(0xFFFF)
            tot_above_t = tot_ab >> cutlass.Uint32(16)

            sel_m = above_m
            sel_off_t = sel_running + above_off_t
            tot_sel_t = tot_above_t
            if mode == cutlass.Int32(_MODE_FULL):
                sel_m = above_m | bnd_m
                sel_off_t = sel_running + above_off_t + (pre_ab & cutlass.Uint32(0xFFFF))
                tot_sel_t = tot_above_t + tot_bnd_t
            elif mode == cutlass.Int32(_MODE_TIES):
                pos_t = bnd_off_t
                for j in cutlass.range_constexpr(4):
                    bit = cutlass.Uint32(1 << j)
                    if (bnd_m & bit) != cutlass.Uint32(0):
                        if pos_t >= first_taken:
                            sel_m = sel_m | bit
                        pos_t = pos_t + cutlass.Uint32(1)
                pre_s, tot_s = self._block_excl_scan1(
                    _popc_u32(sel_m), ws_addr + cutlass.Int32(64 * 4), tid
                )
                sel_off_t = sel_running + pre_s
                tot_sel_t = tot_s

            pair_m = cutlass.Uint32(0)
            if mode == cutlass.Int32(_MODE_CAND):
                pair_m = bnd_m
            if (sel_m | pair_m) != cutlass.Uint32(0):
                ks = (k0, k1, k2, k3)
                sp = sel_off_t
                bp = bnd_off_t
                for j in cutlass.range_constexpr(4):
                    bit = cutlass.Uint32(1 << j)
                    tok = cutlass.Uint32(base_tok + col + cutlass.Int32(j))
                    if (sel_m & bit) != cutlass.Uint32(0):
                        _st_smem_u32(stage_addr + cutlass.Int32(sp) * cutlass.Int32(4), tok)
                        sp = sp + cutlass.Uint32(1)
                    elif (pair_m & bit) != cutlass.Uint32(0):
                        p_addr = dst_bnd_ptr + cutlass.Int64(bp) * cutlass.Int64(8)
                        _multimem_st_v2_u32(p_addr, ks[j], tok)
                    if (bnd_m & bit) != cutlass.Uint32(0):
                        bp = bp + cutlass.Uint32(1)

            sel_running = sel_running + tot_sel_t
            bnd_running = bnd_running + tot_bnd_t
            tile_base = tile_base + cutlass.Int32(THREADS)
            cute.arch.barrier()

        self._store_words_mc(dst_out_ptr, stage_addr, cutlass.Int32(sel_running), tid)

    @cute.jit
    def _run_local_bypass(
        self,
        smem_base,
        valid_mask,
        cbase,
        out_row_ptr,
        local_bnd_row_ptr,
        c,
        tid,
        is_last,
    ):
        """Purely local cluster radix Top-K for kv_len <= l_thresh (zero MNNVL)."""
        hist_addr = smem_base + cutlass.Int32(self._smem_hist * 4)
        suff_addr = smem_base + cutlass.Int32(self._smem_suff * 4)
        keys_addr = smem_base + cutlass.Int32(self._smem_keys * 4)
        slots_addr = smem_base + cutlass.Int32(self._smem_slots * 4)
        fine_addr = smem_base + cutlass.Int32(self._smem_fine * 4)
        pre_addr = smem_base + cutlass.Int32(self._smem_pre * 4)
        ws_addr = smem_base + cutlass.Int32(self._smem_ws * 4)
        red_addr = smem_base + cutlass.Int32(self._smem_red * 4)
        cut_addr = smem_base + cutlass.Int32(self._smem_cut * 4)
        offs_addr = smem_base + cutlass.Int32(self._smem_offs * 4)
        misc_addr = smem_base + cutlass.Int32(self._smem_misc * 4)
        hist_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_HIST * 2) * 4)
        pre_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_PRE * 2) * 4)
        loc_coarse_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_LOC_COARSE * 2) * 4)
        loc_cut_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_LOC_CUT * 2) * 4)

        need = cutlass.Uint32(TOP_K)
        above_all_tot = cutlass.Uint32(0)
        prefix = cutlass.Uint32(0)
        mode = cutlass.Int32(_MODE_NEXT)
        final_level = cutlass.Int32(0)
        final_shift = cutlass.Int32(21)
        nb_final = cutlass.Uint32(0)

        for lv in cutlass.range_constexpr(LEVELS):
            if mode == cutlass.Int32(_MODE_NEXT):
                shift_now = cutlass.const_expr(_LEVEL_SPECS[lv][0])
                bits_now = cutlass.const_expr(_LEVEL_SPECS[lv][1])
                nbins = cutlass.const_expr(_LEVEL_SPECS[lv][2])
                mask_now = cutlass.const_expr(_LEVEL_SPECS[lv][3])
                shift_prev = cutlass.const_expr(0 if lv == 0 else _LEVEL_SPECS[lv - 1][0])
                per_cta = cutlass.const_expr(nbins // self.ctas_per_row)
                groups_per_cta = cutlass.const_expr(per_cta // GROUP_BINS)
                ngroups = cutlass.const_expr(nbins // GROUP_BINS)

                # Build CTA local histogram for lv > 0 (lv == 0 already fused in staging).
                if cutlass.const_expr(lv > 0):
                    for k in cutlass.range_constexpr(self.vecs):
                        vm = (valid_mask >> cutlass.Uint32(4 * k)) & cutlass.Uint32(0xF)
                        if vm != cutlass.Uint32(0):
                            q = tid + cutlass.Int32(k * THREADS)
                            k0, k1, k2, k3 = _ld_smem_v4_u32(keys_addr + (q << cutlass.Int32(4)))
                            ks = (k0, k1, k2, k3)
                            for j in cutlass.range_constexpr(4):
                                if (
                                    (vm >> cutlass.Uint32(j)) & cutlass.Uint32(1)
                                ) != cutlass.Uint32(0):
                                    if (ks[j] >> cutlass.Uint32(shift_prev)) == prefix:
                                        b = (ks[j] >> cutlass.Uint32(shift_now)) & cutlass.Uint32(
                                            mask_now
                                        )
                                        _atom_add_smem_u32(
                                            hist_addr + cutlass.Int32(b) * cutlass.Int32(4),
                                            cutlass.Uint32(1),
                                        )
                cute.arch.barrier()

                # Cluster st.async histogram push & owner reduction.
                hbar = hist_bar0 + cutlass.Int32(lv * 8)
                cbar = loc_coarse_bar0 + cutlass.Int32(lv * 8)
                kbar = loc_cut_bar0 + cutlass.Int32(lv * 8)
                pbar = pre_bar0 + cutlass.Int32(lv * 8)
                coarse_lv = fine_addr + cutlass.Int32(lv * MAX_GROUPS * 4)
                vecs = cutlass.const_expr(per_cta // 4)
                if tid < cutlass.Int32(self.ctas_per_row * vecs):
                    q = tid // cutlass.Int32(vecs)
                    if q != c:
                        k_v = tid - q * cutlass.Int32(vecs)
                        w0, w1, w2, w3 = _ld_smem_v4_u32(
                            hist_addr
                            + (q * cutlass.Int32(per_cta) + (k_v << cutlass.Int32(2)))
                            * cutlass.Int32(4)
                        )
                        dst_off = (
                            c * cutlass.Int32(per_cta) + (k_v << cutlass.Int32(2))
                        ) * cutlass.Int32(4)
                        _st_async_v4(_mapa(slots_addr + dst_off, q), w0, w1, w2, w3, _mapa(hbar, q))

                if tid < cutlass.Int32(per_cta):
                    _bar_wait(hbar, cutlass.Int32(0))
                    s = _ld_smem_u32(
                        hist_addr + (c * cutlass.Int32(per_cta) + tid) * cutlass.Int32(4)
                    )
                    for q in cutlass.range_constexpr(self.ctas_per_row):
                        if cutlass.Int32(q) != c:
                            s = s + _ld_smem_u32(
                                slots_addr + (cutlass.Int32(q * per_cta) + tid) * cutlass.Int32(4)
                            )
                    _st_smem_u32(red_addr + (cutlass.Int32(16) + tid) * cutlass.Int32(4), s)
                    grp = _redux_add_u32(s)
                    if (tid & cutlass.Int32(31)) == cutlass.Int32(0):
                        g_local = tid >> cutlass.Int32(5)
                        _st_smem_u32(red_addr + g_local * cutlass.Int32(4), grp)
                        _st_smem_u32(
                            coarse_lv
                            + (c * cutlass.Int32(groups_per_cta) + g_local) * cutlass.Int32(4),
                            grp,
                        )
                    _bar_sync_named(cutlass.Int32(2), cutlass.Int32(per_cta))
                    # Push this CTA's group totals to all peer CTAs via st.async.
                    g_vecs = cutlass.const_expr(groups_per_cta // 4)
                    if tid < cutlass.Int32((self.ctas_per_row - 1) * g_vecs):
                        qi = tid // cutlass.Int32(g_vecs)
                        gv = tid - qi * cutlass.Int32(g_vecs)
                        q = qi
                        if qi >= c:
                            q = qi + cutlass.Int32(1)
                        g0, g1, g2, g3 = _ld_smem_v4_u32(red_addr + (gv << cutlass.Int32(4)))
                        dst_c = coarse_lv + (
                            c * cutlass.Int32(groups_per_cta) + (gv << cutlass.Int32(2))
                        ) * cutlass.Int32(4)
                        _st_async_v4(_mapa(dst_c, q), g0, g1, g2, g3, _mapa(cbar, q))

                # Compute local suffix sums (includes barrier) and clear hist for next level.
                self._local_suffix(
                    hist_addr,
                    cutlass.Int32(nbins),
                    suff_addr,
                    ws_addr + cutlass.Int32(192 * 4),
                    cutlass.Int32(0),
                    False,
                    tid,
                )
                z0 = cutlass.Uint32(0)
                if tid < cutlass.Int32(nbins // 4):
                    _st_smem_v4_u32(hist_addr + (tid << cutlass.Int32(4)), z0, z0, z0, z0)

                # Warp 0 waits for all CTAs' group totals and finds crossing group g.
                if tid < cutlass.Int32(32):
                    _bar_wait(cbar, cutlass.Int32(0))
                    g0_i = cutlass.Int32(2) * tid
                    g1_i = g0_i + cutlass.Int32(1)
                    ga0 = cutlass.Uint32(0)
                    ga1 = cutlass.Uint32(0)
                    if g0_i < cutlass.Int32(ngroups):
                        ga0 = _ld_smem_u32(coarse_lv + g0_i * cutlass.Int32(4))
                    if g1_i < cutlass.Int32(ngroups):
                        ga1 = _ld_smem_u32(coarse_lv + g1_i * cutlass.Int32(4))
                    xa = ga0 + ga1
                    for o in cutlass.range_constexpr(5):
                        delta = cutlass.const_expr(1 << o)
                        d = cutlass.Int32(delta)
                        ya = _shfl_down_u32(xa, d)
                        if tid + d < cutlass.Int32(32):
                            xa = xa + ya
                    a_above1 = xa - ga0 - ga1
                    if (a_above1 < need) & (need <= a_above1 + ga1):
                        _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4), cutlass.Uint32(g1_i))
                        _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE * 4), a_above1)
                    elif (a_above1 + ga1 < need) & (need <= a_above1 + ga1 + ga0):
                        _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4), cutlass.Uint32(g0_i))
                        _st_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE * 4), a_above1 + ga1)
                cute.arch.barrier()

                g = cutlass.Int32(_ld_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4)))
                g_above = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP_ABOVE * 4))
                need_in_group = need - g_above
                owner = g // cutlass.Int32(groups_per_cta)
                local_g = g - owner * cutlass.Int32(groups_per_cta)

                # Warps 4..(3 + ctas_per_row - 1) push this CTA's suffix sums for group g to every CTA's preL.
                if (tid >= cutlass.Int32(128)) & (
                    tid < cutlass.Int32(128 + 32 * (self.ctas_per_row - 1))
                ):
                    lane = tid & cutlass.Int32(31)
                    qi = (tid >> cutlass.Int32(5)) - cutlass.Int32(4)
                    q = qi
                    if qi >= c:
                        q = qi + cutlass.Int32(1)
                    if lane < cutlass.Int32(PRE_ROW // 4):
                        src_a = suff_addr + (
                            g * cutlass.Int32(GROUP_BINS) + (lane << cutlass.Int32(2))
                        ) * cutlass.Int32(4)
                        s0, s1, s2, s3 = _ld_smem_v4_u32(src_a)
                        slot_a = pre_addr + (
                            (cutlass.Int32(lv) * cutlass.Int32(self.ctas_per_row) + c)
                            * cutlass.Int32(PRE_ROW)
                            + (lane << cutlass.Int32(2))
                        ) * cutlass.Int32(4)
                        if qi == cutlass.Int32(0):
                            _st_smem_v4_u32(slot_a, s0, s1, s2, s3)
                        _st_async_v4(_mapa(slot_a, q), s0, s1, s2, s3, _mapa(pbar, q))

                # Owner CTA's warp 0 finds the cut bin w in group g and broadcasts (bin, aboveAll, binAll, g).
                if c == owner:
                    if tid < cutlass.Int32(32):
                        all_c = _ld_smem_u32(
                            red_addr
                            + (cutlass.Int32(16) + local_g * cutlass.Int32(GROUP_BINS) + tid)
                            * cutlass.Int32(4)
                        )
                        xa = all_c
                        for o in cutlass.range_constexpr(5):
                            delta = cutlass.const_expr(1 << o)
                            d = cutlass.Int32(delta)
                            ya = _shfl_down_u32(xa, d)
                            if tid + d < cutlass.Int32(32):
                                xa = xa + ya
                        a_above = xa - all_c
                        hit = cutlass.Int32(0)
                        if (a_above < need_in_group) & (need_in_group <= a_above + all_c):
                            hit = cutlass.Int32(1)
                        holder = _ballot_u32(hit)
                        w = _low_bit(holder)
                        a_above_w = _shfl_idx_u32(a_above, w)
                        all_w = _shfl_idx_u32(all_c, w)
                        cut_bin_u = cutlass.Uint32(g * cutlass.Int32(GROUP_BINS) + w)
                        above_all_u = g_above + a_above_w
                        if tid == cutlass.Int32(0):
                            _st_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN * 4), cut_bin_u)
                            _st_smem_u32(cut_addr + cutlass.Int32(_CUT_ABOVE_ALL * 4), above_all_u)
                            _st_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN_ALL * 4), all_w)
                        if tid < cutlass.Int32(self.ctas_per_row - 1):
                            q = tid
                            if tid >= c:
                                q = tid + cutlass.Int32(1)
                            _st_async_v4(
                                _mapa(cut_addr, q),
                                cut_bin_u,
                                above_all_u,
                                all_w,
                                cutlass.Uint32(0),
                                _mapa(kbar, q),
                            )
                else:
                    if tid == cutlass.Int32(0):
                        _bar_wait(kbar, cutlass.Int32(0))
                cute.arch.barrier()

                bin_u = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN * 4))
                above_all = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_ABOVE_ALL * 4))
                bin_all = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN_ALL * 4))
                if tid == cutlass.Int32(0):
                    _st_smem_u32(misc_addr + cutlass.Int32((_MISC_LEVEL_BIN + lv) * 4), bin_u)
                    _st_smem_u32(
                        misc_addr + cutlass.Int32((_MISC_LEVEL_GROUP + lv) * 4), cutlass.Uint32(g)
                    )
                above_all_tot = above_all_tot + above_all
                need = need - above_all
                if cutlass.const_expr(lv == 0):
                    prefix = bin_u
                else:
                    prefix = (prefix << cutlass.Uint32(bits_now)) | bin_u
                if need == bin_all:
                    mode = cutlass.Int32(_MODE_FULL)
                elif cutlass.const_expr(lv == LEVELS - 1):
                    mode = cutlass.Int32(_MODE_TIES)
                elif bin_all <= cutlass.Uint32(BOUNDARY_CAP):
                    mode = cutlass.Int32(_MODE_CAND)
                else:
                    mode = cutlass.Int32(_MODE_NEXT)
                if mode != cutlass.Int32(_MODE_NEXT):
                    final_level = cutlass.Int32(lv)
                    final_shift = cutlass.Int32(shift_now)
                    nb_final = bin_all
                    if tid == cutlass.Int32(0):
                        _st_smem_u32(cut_addr + cutlass.Int32(_CUT_TAKE_RANK * 4), need)
                    cute.arch.barrier()
                    if tid < cutlass.Int32(32):
                        self._cut_offsets(
                            smem_base, final_level, mode, cutlass.Uint32(0), c, True, tid
                        )
                    cute.arch.barrier()

        total_sel = cutlass.Uint32(TOP_K)
        if mode == cutlass.Int32(_MODE_CAND):
            total_sel = above_all_tot
        out_off_c = _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_OUT * 4))
        bnd_off_c = _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_BND * 4))
        self._classify_and_emit(
            smem_base,
            valid_mask,
            False,
            cutlass.Uint32(0),
            final_shift,
            prefix,
            mode,
            cutlass.Int32(0),
            cbase,
            out_row_ptr + cutlass.Int64(out_off_c) * cutlass.Int64(4),
            local_bnd_row_ptr + cutlass.Int64(bnd_off_c) * cutlass.Int64(8),
            False,
            tid,
        )
        if cutlass.const_expr(self.use_pdl):
            if is_last:
                cute.arch.griddepcontrol_launch_dependents()
        if mode == cutlass.Int32(_MODE_CAND):
            _fence_acq_rel_gpu()
            cute.arch.sync_warp()
            _cluster_arrive_release()
            _cluster_wait()
            _fence_acq_rel_gpu()
            if c == cutlass.Int32(self.ctas_per_row - 1):
                nb = cutlass.Int32(nb_final)
                vecs = (cutlass.Int32(2) * nb + cutlass.Int32(3)) >> cutlass.Int32(2)
                bvalid0 = cutlass.Int32(0)
                bvalid1 = cutlass.Int32(0)
                bv0_0 = cutlass.Uint32(0)
                bv0_1 = cutlass.Uint32(0)
                bv0_2 = cutlass.Uint32(0)
                bv0_3 = cutlass.Uint32(0)
                bv1_0 = cutlass.Uint32(0)
                bv1_1 = cutlass.Uint32(0)
                bv1_2 = cutlass.Uint32(0)
                bv1_3 = cutlass.Uint32(0)
                if tid < vecs:
                    rem0 = cutlass.Int32(2) * nb - (tid << cutlass.Int32(2))
                    bvalid0 = rem0
                    if bvalid0 > cutlass.Int32(4):
                        bvalid0 = cutlass.Int32(4)
                    bv0_0, bv0_1, bv0_2, bv0_3 = _ld_relaxed_gpu_v4_u32(
                        local_bnd_row_ptr + cutlass.Int64(tid) * cutlass.Int64(16)
                    )
                vi1 = tid + cutlass.Int32(THREADS)
                if vi1 < vecs:
                    rem1 = cutlass.Int32(2) * nb - (vi1 << cutlass.Int32(2))
                    bvalid1 = rem1
                    if bvalid1 > cutlass.Int32(4):
                        bvalid1 = cutlass.Int32(4)
                    bv1_0, bv1_1, bv1_2, bv1_3 = _ld_relaxed_gpu_v4_u32(
                        local_bnd_row_ptr + cutlass.Int64(vi1) * cutlass.Int64(16)
                    )
                pv = cutlass.Uint32(0)
                if bvalid0 >= cutlass.Int32(2):
                    pv = pv | cutlass.Uint32(1)
                if bvalid0 == cutlass.Int32(4):
                    pv = pv | cutlass.Uint32(2)
                if bvalid1 >= cutlass.Int32(2):
                    pv = pv | cutlass.Uint32(4)
                if bvalid1 == cutlass.Int32(4):
                    pv = pv | cutlass.Uint32(8)
                self._resolve_boundary(
                    bv0_0,
                    bv0_2,
                    bv1_0,
                    bv1_2,
                    bv0_1,
                    bv0_3,
                    bv1_1,
                    bv1_3,
                    pv,
                    need,
                    final_shift,
                    prefix << cutlass.Uint32(final_shift),
                    smem_base,
                    out_row_ptr,
                    cutlass.Int32(total_sel),
                    tid,
                )

    @cute.jit
    def _run_row(
        self,
        smem_base,
        logits: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        local_bnd: cute.Tensor,
        state: cute.Tensor,
        mc_ptr: cutlass.Int64,
        uc_ptr: cutlass.Int64,
        l_thresh: cutlass.Int32,
        row,
        c,
        tid,
        is_first,
        is_last,
    ):
        hist_addr = smem_base + cutlass.Int32(self._smem_hist * 4)
        suff_addr = smem_base + cutlass.Int32(self._smem_suff * 4)
        keys_addr = smem_base + cutlass.Int32(self._smem_keys * 4)
        bucket_addr = smem_base + cutlass.Int32(self._smem_stage * 4)
        rhist_addr = smem_base + cutlass.Int32(self._smem_rhist * 4)
        gsum_addr = smem_base + cutlass.Int32(self._smem_gsum * 4)
        ws_addr = smem_base + cutlass.Int32(self._smem_ws * 4)
        cut_addr = smem_base + cutlass.Int32(self._smem_cut * 4)
        offs_addr = smem_base + cutlass.Int32(self._smem_offs * 4)
        misc_addr = smem_base + cutlass.Int32(self._smem_misc * 4)
        hist_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_HIST * 2) * 4)
        pre_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_PRE * 2) * 4)
        loc_coarse_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_LOC_COARSE * 2) * 4)
        loc_cut_bar0 = smem_base + cutlass.Int32((self._smem_bar + _MBAR_LOC_CUT * 2) * 4)

        seq_idx = row // cutlass.Int32(self.next_n)
        sub = row - seq_idx * cutlass.Int32(self.next_n)
        kv_len = kv_lens[seq_idx]
        row_win = kv_len - cutlass.Int32(self.next_n) + sub + cutlass.Int32(1)
        is_identity = row_win <= cutlass.Int32(TOP_K)
        use_iss = (not is_identity) & (kv_len > l_thresh) & (mc_ptr != cutlass.Int64(0))
        use_local = (not is_identity) & (not use_iss)

        if tid == cutlass.Int32(0):
            _st_smem_u32(misc_addr + cutlass.Int32(_MISC_SMALL_COUNT * 4), cutlass.Uint32(0))
            if not is_identity:
                for lv in cutlass.range_constexpr(LEVELS):
                    nb_lv = cutlass.const_expr(_LEVEL_SPECS[lv][2])
                    per_lv = cutlass.const_expr(nb_lv // self.ctas_per_row)
                    grp_lv = cutlass.const_expr(per_lv // GROUP_BINS)
                    hb = hist_bar0 + cutlass.Int32(lv * 8)
                    pb = pre_bar0 + cutlass.Int32(lv * 8)
                    _bar_init(hb, cutlass.Int32(1))
                    _bar_init(pb, cutlass.Int32(1))
                    _bar_arrive_expect_tx(hb, cutlass.Int32((self.ctas_per_row - 1) * per_lv * 4))
                    _bar_arrive_expect_tx(pb, cutlass.Int32((self.ctas_per_row - 1) * PRE_ROW * 4))
                    if use_local:
                        cb = loc_coarse_bar0 + cutlass.Int32(lv * 8)
                        kb = loc_cut_bar0 + cutlass.Int32(lv * 8)
                        _bar_init(cb, cutlass.Int32(1))
                        _bar_init(kb, cutlass.Int32(1))
                        _bar_arrive_expect_tx(
                            cb, cutlass.Int32((self.ctas_per_row - 1) * grp_lv * 4)
                        )
                        _bar_arrive_expect_tx(kb, cutlass.Int32(16))
                _fence_mbarrier_init()
        cute.arch.barrier()

        if not is_identity:
            cute.arch.sync_warp()
            _cluster_arrive_relaxed()

        if cutlass.const_expr(self.use_pdl):
            if is_first:
                cute.arch.griddepcontrol_wait()

        out_row_ptr = out[row, None].iterator.toint()
        if is_identity:
            if tid < cutlass.Int32(self.out_per_cta):
                pos = c * cutlass.Int32(self.out_per_cta) + tid
                val = cutlass.Uint32(EMPTY_U32)
                if pos < row_win:
                    val = cutlass.Uint32(pos)
                _st_global_v1_u32(out_row_ptr + cutlass.Int64(pos) * cutlass.Int64(4), val)
            if cutlass.const_expr(self.use_pdl):
                if is_last:
                    cute.arch.griddepcontrol_launch_dependents()
        else:
            state_ptr = state.iterator.toint()
            local_cap = cute.size(logits, mode=[1])
            S = cutlass.Int32(0)
            base_tok = cutlass.Int32(0)
            v_cnt = cutlass.Int32(0)
            if use_iss:
                per_rank = (kv_len + cutlass.Int32(self.world - 1)) // cutlass.Int32(self.world)
                S = (
                    (per_rank + cutlass.Int32(SHARD_ALIGN - 1)) // cutlass.Int32(SHARD_ALIGN)
                ) * cutlass.Int32(SHARD_ALIGN)
                if (S > local_cap) | (S > cutlass.Int32(self.max_shard)):
                    self._abort(state_ptr, cutlass.Int32(400))
                base_tok = cutlass.Int32(self.rank) * S
                n_r = kv_len - base_tok
                if n_r < cutlass.Int32(0):
                    n_r = cutlass.Int32(0)
                if n_r > S:
                    n_r = S
                v_cnt = row_win - base_tok
                if v_cnt < cutlass.Int32(0):
                    v_cnt = cutlass.Int32(0)
                if v_cnt > n_r:
                    v_cnt = n_r
            else:
                S = (
                    (kv_len + cutlass.Int32(SHARD_ALIGN - 1)) // cutlass.Int32(SHARD_ALIGN)
                ) * cutlass.Int32(SHARD_ALIGN)
                if (S > local_cap) | (S > cutlass.Int32(self.base_max_smem_shard)):
                    self._abort(state_ptr, cutlass.Int32(400))
                base_tok = cutlass.Int32(0)
                v_cnt = row_win

            chunk = S >> cutlass.Int32(self.log2_ctas)
            cbase = c * chunk
            row_logits_ptr = logits[row, None].iterator.toint() + cutlass.Int64(
                cbase
            ) * cutlass.Int64(4)
            use_streaming = cutlass.Boolean(False)
            if cutlass.const_expr(self.allow_streaming):
                use_streaming = use_iss & (chunk > cutlass.Int32(self.keys_per_cta))

            # Issue first 4 float4 loads while clusterWait hides mbarrier-init rendezvous.
            f_reg = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Float32)
            if not use_streaming:
                for k in cutlass.range_constexpr(4):
                    q = tid + cutlass.Int32(k * THREADS)
                    if (q << cutlass.Int32(2)) < chunk:
                        x0, x1, x2, x3 = _ldcg_v4_f32(
                            row_logits_ptr + cutlass.Int64(q) * cutlass.Int64(16)
                        )
                        f_reg[4 * k + 0] = x0
                        f_reg[4 * k + 1] = x1
                        f_reg[4 * k + 2] = x2
                        f_reg[4 * k + 3] = x3
                    else:
                        f_reg[4 * k + 0] = cutlass.Float32(0.0)
                        f_reg[4 * k + 1] = cutlass.Float32(0.0)
                        f_reg[4 * k + 2] = cutlass.Float32(0.0)
                        f_reg[4 * k + 3] = cutlass.Float32(0.0)

            # Read per-row epoch and previous clear record (ISS mode only) before clusterWait.
            buf = cutlass.Int32(0)
            prev_buf = cutlass.Int32(0)
            row_state_off = cutlass.Int32(STATE_HEADER_WORDS) + row * cutlass.Int32(ROW_STATE_WORDS)
            row_state_ptr = state_ptr + cutlass.Int64(row_state_off) * cutlass.Int64(4)
            if use_iss:
                arrivals = _ld_relaxed_gpu_u64(row_state_ptr)
                epoch = arrivals >> cutlass.Uint64(3)
                buf = cutlass.Int32(epoch % cutlass.Uint64(NUM_BUFFERS))
                prev_buf = (buf + cutlass.Int32(NUM_BUFFERS - 1)) % cutlass.Int32(NUM_BUFFERS)
                if tid == cutlass.Int32(0):
                    _st_smem_u32(
                        misc_addr + cutlass.Int32(_MISC_REC * 4),
                        _ld_relaxed_gpu_u32(row_state_ptr + cutlass.Int64(8)),
                    )
                    _st_smem_u32(
                        misc_addr + cutlass.Int32((_MISC_REC + 1) * 4),
                        _ld_relaxed_gpu_u32(row_state_ptr + cutlass.Int64(12)),
                    )
                    _st_smem_u32(
                        misc_addr + cutlass.Int32((_MISC_REC + 2) * 4),
                        _ld_relaxed_gpu_u32(row_state_ptr + cutlass.Int64(16)),
                    )

            cute.arch.sync_warp()
            _cluster_wait()

            # Stage ordered keys in SMEM, build validMask, and fuse lv==0 histogram from registers
            # (skipped in streaming mode).
            valid_mask = cutlass.Uint32(0)
            has_tail = cutlass.Boolean(False)
            tail_mask = cutlass.Uint32(0)
            if not use_streaming:
                for k in cutlass.range_constexpr(4):
                    q = tid + cutlass.Int32(k * THREADS)
                    if (q << cutlass.Int32(2)) < chunk:
                        k0 = _ordered_key(f_reg[4 * k + 0])
                        k1 = _ordered_key(f_reg[4 * k + 1])
                        k2 = _ordered_key(f_reg[4 * k + 2])
                        k3 = _ordered_key(f_reg[4 * k + 3])
                        _st_smem_v4_u32(keys_addr + (q << cutlass.Int32(4)), k0, k1, k2, k3)
                        col = cbase + (q << cutlass.Int32(2))
                        if col + cutlass.Int32(3) < v_cnt:
                            valid_mask = valid_mask | cutlass.Uint32(0xF << (4 * k))
                            _atom_add_smem_u32(
                                hist_addr
                                + cutlass.Int32(k0 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                cutlass.Uint32(1),
                            )
                            _atom_add_smem_u32(
                                hist_addr
                                + cutlass.Int32(k1 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                cutlass.Uint32(1),
                            )
                            _atom_add_smem_u32(
                                hist_addr
                                + cutlass.Int32(k2 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                cutlass.Uint32(1),
                            )
                            _atom_add_smem_u32(
                                hist_addr
                                + cutlass.Int32(k3 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                cutlass.Uint32(1),
                            )
                        else:
                            if col < v_cnt:
                                valid_mask = valid_mask | cutlass.Uint32(1 << (4 * k))
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k0 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                            if col + cutlass.Int32(1) < v_cnt:
                                valid_mask = valid_mask | cutlass.Uint32(1 << (4 * k + 1))
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k1 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                            if col + cutlass.Int32(2) < v_cnt:
                                valid_mask = valid_mask | cutlass.Uint32(1 << (4 * k + 2))
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k2 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                            if col + cutlass.Int32(3) < v_cnt:
                                valid_mask = valid_mask | cutlass.Uint32(1 << (4 * k + 3))
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k3 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                if cutlass.const_expr(self.vecs > 4):
                    for k in cutlass.range_constexpr(4, self.vecs):
                        q = tid + cutlass.Int32(k * THREADS)
                        if (q << cutlass.Int32(2)) < chunk:
                            x0, x1, x2, x3 = _ldcg_v4_f32(
                                row_logits_ptr + cutlass.Int64(q) * cutlass.Int64(16)
                            )
                            k0 = _ordered_key(x0)
                            k1 = _ordered_key(x1)
                            k2 = _ordered_key(x2)
                            k3 = _ordered_key(x3)
                            _st_smem_v4_u32(keys_addr + (q << cutlass.Int32(4)), k0, k1, k2, k3)
                            col = cbase + (q << cutlass.Int32(2))
                            if col + cutlass.Int32(3) < v_cnt:
                                valid_mask = valid_mask | cutlass.Uint32(0xF << (4 * k))
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k0 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k1 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k2 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k3 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                            else:
                                if col < v_cnt:
                                    valid_mask = valid_mask | cutlass.Uint32(1 << (4 * k))
                                    _atom_add_smem_u32(
                                        hist_addr
                                        + cutlass.Int32(k0 >> cutlass.Uint32(21))
                                        * cutlass.Int32(4),
                                        cutlass.Uint32(1),
                                    )
                                if col + cutlass.Int32(1) < v_cnt:
                                    valid_mask = valid_mask | cutlass.Uint32(1 << (4 * k + 1))
                                    _atom_add_smem_u32(
                                        hist_addr
                                        + cutlass.Int32(k1 >> cutlass.Uint32(21))
                                        * cutlass.Int32(4),
                                        cutlass.Uint32(1),
                                    )
                                if col + cutlass.Int32(2) < v_cnt:
                                    valid_mask = valid_mask | cutlass.Uint32(1 << (4 * k + 2))
                                    _atom_add_smem_u32(
                                        hist_addr
                                        + cutlass.Int32(k2 >> cutlass.Uint32(21))
                                        * cutlass.Int32(4),
                                        cutlass.Uint32(1),
                                    )
                                if col + cutlass.Int32(3) < v_cnt:
                                    valid_mask = valid_mask | cutlass.Uint32(1 << (4 * k + 3))
                                    _atom_add_smem_u32(
                                        hist_addr
                                        + cutlass.Int32(k3 >> cutlass.Uint32(21))
                                        * cutlass.Int32(4),
                                        cutlass.Uint32(1),
                                    )

                has_tail = chunk > cutlass.Int32(self.base_keys_per_cta)
                if has_tail:
                    if tid < cutlass.Int32(self.tail_vecs_per_cta):
                        tail_q = tid + cutlass.Int32(self.vecs * THREADS)
                        if (tail_q << cutlass.Int32(2)) < chunk:
                            x0, x1, x2, x3 = _ldcg_v4_f32(
                                row_logits_ptr + cutlass.Int64(tail_q) * cutlass.Int64(16)
                            )
                            k0 = _ordered_key(x0)
                            k1 = _ordered_key(x1)
                            k2 = _ordered_key(x2)
                            k3 = _ordered_key(x3)
                            _st_smem_v4_u32(
                                keys_addr + (tail_q << cutlass.Int32(4)), k0, k1, k2, k3
                            )
                            col = cbase + (tail_q << cutlass.Int32(2))
                            if col < v_cnt:
                                tail_mask = tail_mask | cutlass.Uint32(1)
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k0 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                            if col + cutlass.Int32(1) < v_cnt:
                                tail_mask = tail_mask | cutlass.Uint32(2)
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k1 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                            if col + cutlass.Int32(2) < v_cnt:
                                tail_mask = tail_mask | cutlass.Uint32(4)
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k2 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )
                            if col + cutlass.Int32(3) < v_cnt:
                                tail_mask = tail_mask | cutlass.Uint32(8)
                                _atom_add_smem_u32(
                                    hist_addr
                                    + cutlass.Int32(k3 >> cutlass.Uint32(21)) * cutlass.Int32(4),
                                    cutlass.Uint32(1),
                                )

            if use_local:
                local_bnd_row_ptr = local_bnd[row, None].iterator.toint()
                self._run_local_bypass(
                    smem_base, valid_mask, cbase, out_row_ptr, local_bnd_row_ptr, c, tid, is_last
                )
            else:
                # ISS Histogram-Exchange path.
                need = cutlass.Uint32(TOP_K)
                above_all_tot = cutlass.Uint32(0)
                low_tot = cutlass.Uint32(0)
                prefix = cutlass.Uint32(0)
                mode = cutlass.Int32(_MODE_NEXT)
                final_level = cutlass.Int32(0)
                final_shift = cutlass.Int32(21)
                nb_final = cutlass.Uint32(0)

                for lv in cutlass.range_constexpr(LEVELS):
                    if mode == cutlass.Int32(_MODE_NEXT):
                        shift_now = cutlass.const_expr(_LEVEL_SPECS[lv][0])
                        bits_now = cutlass.const_expr(_LEVEL_SPECS[lv][1])
                        nbins = cutlass.const_expr(_LEVEL_SPECS[lv][2])
                        mask_now = cutlass.const_expr(_LEVEL_SPECS[lv][3])
                        shift_prev = cutlass.const_expr(0 if lv == 0 else _LEVEL_SPECS[lv - 1][0])

                        if use_streaming:
                            q = tid
                            while (q << cutlass.Int32(2)) < chunk:
                                col = cbase + (q << cutlass.Int32(2))
                                if col < v_cnt:
                                    x0, x1, x2, x3 = _ldcg_v4_f32(
                                        row_logits_ptr + cutlass.Int64(q) * cutlass.Int64(16)
                                    )
                                    ks = (
                                        _ordered_key(x0),
                                        _ordered_key(x1),
                                        _ordered_key(x2),
                                        _ordered_key(x3),
                                    )
                                    for j in cutlass.range_constexpr(4):
                                        if col + cutlass.Int32(j) < v_cnt:
                                            if cutlass.const_expr(lv == 0):
                                                b = (
                                                    ks[j] >> cutlass.Uint32(shift_now)
                                                ) & cutlass.Uint32(mask_now)
                                                _atom_add_smem_u32(
                                                    hist_addr + cutlass.Int32(b) * cutlass.Int32(4),
                                                    cutlass.Uint32(1),
                                                )
                                            else:
                                                if (ks[j] >> cutlass.Uint32(shift_prev)) == prefix:
                                                    b = (
                                                        ks[j] >> cutlass.Uint32(shift_now)
                                                    ) & cutlass.Uint32(mask_now)
                                                    _atom_add_smem_u32(
                                                        hist_addr
                                                        + cutlass.Int32(b) * cutlass.Int32(4),
                                                        cutlass.Uint32(1),
                                                    )
                                q = q + cutlass.Int32(THREADS)
                        else:
                            if cutlass.const_expr(lv > 0):
                                for k in cutlass.range_constexpr(self.vecs):
                                    vm = (valid_mask >> cutlass.Uint32(4 * k)) & cutlass.Uint32(0xF)
                                    if vm != cutlass.Uint32(0):
                                        q = tid + cutlass.Int32(k * THREADS)
                                        k0, k1, k2, k3 = _ld_smem_v4_u32(
                                            keys_addr + (q << cutlass.Int32(4))
                                        )
                                        ks = (k0, k1, k2, k3)
                                        for j in cutlass.range_constexpr(4):
                                            if (
                                                (vm >> cutlass.Uint32(j)) & cutlass.Uint32(1)
                                            ) != cutlass.Uint32(0):
                                                if (ks[j] >> cutlass.Uint32(shift_prev)) == prefix:
                                                    b = (
                                                        ks[j] >> cutlass.Uint32(shift_now)
                                                    ) & cutlass.Uint32(mask_now)
                                                    _atom_add_smem_u32(
                                                        hist_addr
                                                        + cutlass.Int32(b) * cutlass.Int32(4),
                                                        cutlass.Uint32(1),
                                                    )
                                if has_tail:
                                    if tail_mask != cutlass.Uint32(0):
                                        tail_q = tid + cutlass.Int32(self.vecs * THREADS)
                                        k0, k1, k2, k3 = _ld_smem_v4_u32(
                                            keys_addr + (tail_q << cutlass.Int32(4))
                                        )
                                        ks = (k0, k1, k2, k3)
                                        for j in cutlass.range_constexpr(4):
                                            if (
                                                (tail_mask >> cutlass.Uint32(j)) & cutlass.Uint32(1)
                                            ) != cutlass.Uint32(0):
                                                if (ks[j] >> cutlass.Uint32(shift_prev)) == prefix:
                                                    b = (
                                                        ks[j] >> cutlass.Uint32(shift_now)
                                                    ) & cutlass.Uint32(mask_now)
                                                    _atom_add_smem_u32(
                                                        hist_addr
                                                        + cutlass.Int32(b) * cutlass.Int32(4),
                                                        cutlass.Uint32(1),
                                                    )
                        cute.arch.barrier()

                        # Push cluster hist & multicast group totals + fine bins (NVLink flight #1).
                        mc_lv_ptr = mc_ptr + self._hist_off(
                            buf, cutlass.Int32(lv), row, cutlass.Int32(self.rank)
                        ) * cutlass.Int64(4)
                        uc_lv_ptr = uc_ptr + self._hist_off(
                            buf, cutlass.Int32(lv), row, cutlass.Int32(0)
                        ) * cutlass.Int64(4)
                        self._push_and_send_iss(
                            smem_base,
                            cutlass.Int32(nbins),
                            hist_bar0 + cutlass.Int32(lv * 8),
                            mc_lv_ptr,
                            c,
                            tid,
                        )

                        # Hide gsum zero, localSuffix, hist zero, and L0 bucketing behind flight #1!
                        if tid < cutlass.Int32(2 * MAX_GROUPS):
                            _st_smem_u32(gsum_addr + tid * cutlass.Int32(4), cutlass.Uint32(0))
                        self._local_suffix(
                            hist_addr,
                            cutlass.Int32(nbins),
                            suff_addr,
                            ws_addr + cutlass.Int32(192 * 4),
                            misc_addr + cutlass.Int32(_MISC_BUCKET_BIN * 4),
                            lv == 0,
                            tid,
                        )
                        z0 = cutlass.Uint32(0)
                        if tid < cutlass.Int32(nbins // 4):
                            _st_smem_v4_u32(hist_addr + (tid << cutlass.Int32(4)), z0, z0, z0, z0)

                        if cutlass.const_expr(lv == 0):
                            if use_streaming:
                                if tid == cutlass.Int32(0):
                                    _st_smem_u32(
                                        misc_addr + cutlass.Int32(_MISC_BUCKET_BIN * 4),
                                        cutlass.Uint32(BINS),
                                    )
                            else:
                                bucket_bin = _ld_smem_u32(
                                    misc_addr + cutlass.Int32(_MISC_BUCKET_BIN * 4)
                                )
                                if chunk > cutlass.Int32(16384):
                                    bucket_bin = cutlass.Uint32(BINS)
                                    if tid == cutlass.Int32(0):
                                        _st_smem_u32(
                                            misc_addr + cutlass.Int32(_MISC_BUCKET_BIN * 4),
                                            cutlass.Uint32(BINS),
                                        )
                                if bucket_bin < cutlass.Uint32(BINS):
                                    if _ld_smem_u32(
                                        suff_addr + cutlass.Int32(bucket_bin) * cutlass.Int32(4)
                                    ) > cutlass.Uint32(_STAGE_CAP):
                                        bucket_bin = cutlass.Uint32(BINS)
                                        if tid == cutlass.Int32(0):
                                            _st_smem_u32(
                                                misc_addr + cutlass.Int32(_MISC_BUCKET_BIN * 4),
                                                cutlass.Uint32(BINS),
                                            )
                                if bucket_bin < cutlass.Uint32(BINS):
                                    self._bucket_l0_keys(
                                        keys_addr,
                                        suff_addr,
                                        rhist_addr,
                                        bucket_addr,
                                        valid_mask,
                                        has_tail,
                                        tail_mask,
                                        bucket_bin,
                                        shift_now,
                                        tid,
                                    )

                        self._receive_cut_iss(
                            smem_base,
                            uc_lv_ptr,
                            cutlass.Int32(nbins),
                            cutlass.Int32(lv),
                            need,
                            low_tot,
                            state_ptr,
                            cutlass.Int32(1 + lv),
                            c,
                            tid,
                        )
                        bin_u = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN * 4))
                        if bin_u == cutlass.Uint32(EMPTY_U32):
                            self._abort(state_ptr, cutlass.Int32(300 + lv))
                        above_all = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_ABOVE_ALL * 4))
                        bin_all = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_BIN_ALL * 4))
                        above_low = _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_ABOVE_LOW * 4))
                        if tid == cutlass.Int32(0):
                            _st_smem_u32(
                                misc_addr + cutlass.Int32((_MISC_LEVEL_BIN + lv) * 4), bin_u
                            )
                            _st_smem_u32(
                                misc_addr + cutlass.Int32((_MISC_LEVEL_GROUP + lv) * 4),
                                _ld_smem_u32(cut_addr + cutlass.Int32(_CUT_GROUP * 4)),
                            )
                        above_all_tot = above_all_tot + above_all
                        low_tot = low_tot + above_low
                        need = need - above_all
                        if cutlass.const_expr(lv == 0):
                            prefix = bin_u
                        else:
                            prefix = (prefix << cutlass.Uint32(bits_now)) | bin_u
                        if need == bin_all:
                            mode = cutlass.Int32(_MODE_FULL)
                        elif cutlass.const_expr(lv == LEVELS - 1):
                            mode = cutlass.Int32(_MODE_TIES)
                        elif bin_all <= cutlass.Uint32(BOUNDARY_CAP):
                            mode = cutlass.Int32(_MODE_CAND)
                        else:
                            mode = cutlass.Int32(_MODE_NEXT)
                        if mode != cutlass.Int32(_MODE_NEXT):
                            final_level = cutlass.Int32(lv)
                            final_shift = cutlass.Int32(shift_now)
                            nb_final = bin_all

                levels_used = final_level + cutlass.Int32(1)
                total_sel = cutlass.Uint32(TOP_K)
                if mode == cutlass.Int32(_MODE_CAND):
                    total_sel = above_all_tot
                out_off_c = _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_OUT * 4))
                bnd_off_c = _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_BND * 4))
                mc_out_ptr = mc_ptr + (
                    self._out_off(buf, row) + cutlass.Int64(out_off_c)
                ) * cutlass.Int64(4)
                mc_bnd_ptr = mc_ptr + (
                    self._bnd_off(buf, row) + cutlass.Int64(bnd_off_c) * cutlass.Int64(2)
                ) * cutlass.Int64(4)

                # Multicast selected tokens + boundary pairs (NVLink flight #2).
                _fence_proxy_alias()
                if use_streaming:
                    self._classify_and_emit_streaming(
                        smem_base,
                        row_logits_ptr,
                        chunk,
                        v_cnt,
                        final_shift,
                        prefix,
                        mode,
                        base_tok,
                        cbase,
                        mc_out_ptr,
                        mc_bnd_ptr,
                        tid,
                    )
                else:
                    use_l0_bucket = (final_level == cutlass.Int32(0)) & (
                        _ld_smem_u32(misc_addr + cutlass.Int32(_MISC_BUCKET_BIN * 4))
                        < cutlass.Uint32(BINS)
                    )
                    if use_l0_bucket:
                        n_above = _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_ABOVE_CTA * 4))
                        bnd_cnt = _ld_smem_u32(offs_addr + cutlass.Int32(_OFFS_BND_CTA * 4))
                        sel_cnt = n_above
                        if mode == cutlass.Int32(_MODE_FULL):
                            sel_cnt = n_above + bnd_cnt
                        tok_base = cutlass.Uint32(base_tok + cbase)
                        self._store_bucket_tokens_mc(
                            mc_out_ptr, bucket_addr, tok_base, cutlass.Int32(sel_cnt), tid
                        )
                        if mode == cutlass.Int32(_MODE_CAND):
                            self._store_bucket_pairs_mc(
                                mc_bnd_ptr,
                                bucket_addr + cutlass.Int32(n_above) * cutlass.Int32(2),
                                keys_addr,
                                tok_base,
                                cutlass.Int32(bnd_cnt),
                                tid,
                            )
                    else:
                        self._classify_and_emit(
                            smem_base,
                            valid_mask,
                            has_tail,
                            tail_mask,
                            final_shift,
                            prefix,
                            mode,
                            base_tok,
                            cbase,
                            mc_out_ptr,
                            mc_bnd_ptr,
                            True,
                            tid,
                        )
                _fence_proxy_alias()

                # Advance per-row arrival count off the critical path while flight #2 travels.
                if tid == cutlass.Int32(0):
                    _atom_add_relaxed_gpu_u64(row_state_ptr, cutlass.Uint64(self.arrival_step))
                if cutlass.const_expr(self.use_pdl):
                    if is_last:
                        cute.arch.griddepcontrol_launch_dependents()

                # Hide clearPrevious and resolver prefetch behind flight #2.
                nb = cutlass.Int32(nb_final)
                resolver = (mode == cutlass.Int32(_MODE_CAND)) & (
                    c == cutlass.Int32(self.ctas_per_row - 1)
                )
                uc_bnd_ptr = uc_ptr + self._bnd_off(buf, row) * cutlass.Int64(4)
                uc_out_ptr = uc_ptr + self._out_off(buf, row) * cutlass.Int64(4)
                bv0_0 = cutlass.Uint32(0)
                bv0_1 = cutlass.Uint32(0)
                bv0_2 = cutlass.Uint32(0)
                bv0_3 = cutlass.Uint32(0)
                bv1_0 = cutlass.Uint32(0)
                bv1_1 = cutlass.Uint32(0)
                bv1_2 = cutlass.Uint32(0)
                bv1_3 = cutlass.Uint32(0)
                bvalid0 = cutlass.Int32(0)
                bvalid1 = cutlass.Int32(0)
                if resolver:
                    vecs = (cutlass.Int32(2) * nb + cutlass.Int32(3)) >> cutlass.Int32(2)
                    if tid < vecs:
                        rem0 = cutlass.Int32(2) * nb - (tid << cutlass.Int32(2))
                        bvalid0 = rem0
                        if bvalid0 > cutlass.Int32(4):
                            bvalid0 = cutlass.Int32(4)
                        bv0_0, bv0_1, bv0_2, bv0_3 = _ld_relaxed_sys_v4_u32(
                            uc_bnd_ptr + cutlass.Int64(tid) * cutlass.Int64(16)
                        )
                    vi1 = tid + cutlass.Int32(THREADS)
                    if vi1 < vecs:
                        rem1 = cutlass.Int32(2) * nb - (vi1 << cutlass.Int32(2))
                        bvalid1 = rem1
                        if bvalid1 > cutlass.Int32(4):
                            bvalid1 = cutlass.Int32(4)
                        bv1_0, bv1_1, bv1_2, bv1_3 = _ld_relaxed_sys_v4_u32(
                            uc_bnd_ptr + cutlass.Int64(vi1) * cutlass.Int64(16)
                        )
                    # Reset L0 bucket fill cursors so rhist starts at zero for resolveBoundary.
                    bbin = cutlass.Int32(
                        _ld_smem_u32(misc_addr + cutlass.Int32(_MISC_BUCKET_BIN * 4))
                    )
                    i = bbin + tid
                    while i < cutlass.Int32(BINS):
                        _st_smem_u32(rhist_addr + i * cutlass.Int32(4), cutlass.Uint32(0))
                        i = i + cutlass.Int32(THREADS)
                    cute.arch.barrier()
                else:
                    policy = _create_evict_first_policy()
                    rec_lv = cutlass.Int32(_ld_smem_u32(misc_addr + cutlass.Int32(_MISC_REC * 4)))
                    rec_o = cutlass.Int32(
                        _ld_smem_u32(misc_addr + cutlass.Int32((_MISC_REC + 1) * 4))
                    )
                    rec_b = cutlass.Int32(
                        _ld_smem_u32(misc_addr + cutlass.Int32((_MISC_REC + 2) * 4))
                    )
                    clear_ctas = cutlass.Int32(self.ctas_per_row)
                    if mode == cutlass.Int32(_MODE_CAND):
                        clear_ctas = cutlass.Int32(self.ctas_per_row - 1)
                    self._clear_previous(
                        uc_ptr,
                        prev_buf,
                        row,
                        rec_lv,
                        rec_o,
                        rec_b,
                        state_ptr,
                        policy,
                        c,
                        clear_ctas,
                        tid,
                    )

                # Copy output stage into outRow (each CTA owns out_per_cta words).
                if tid < cutlass.Int32(self.out_per_cta // 4):
                    pos = c * cutlass.Int32(self.out_per_cta) + (tid << cutlass.Int32(2))
                    rem_o = cutlass.Int32(total_sel) - pos
                    valid_o = rem_o
                    if valid_o < cutlass.Int32(0):
                        valid_o = cutlass.Int32(0)
                    if valid_o > cutlass.Int32(4):
                        valid_o = cutlass.Int32(4)
                    if valid_o > cutlass.Int32(0):
                        w0, w1, w2, w3 = self._poll_vec(
                            uc_out_ptr + cutlass.Int64(pos) * cutlass.Int64(4),
                            valid_o,
                            state_ptr,
                            cutlass.Int32(10),
                        )
                        _fence_acquire_sys()
                        if valid_o == cutlass.Int32(4):
                            _st_global_v4_u32(
                                out_row_ptr + cutlass.Int64(pos) * cutlass.Int64(4), w0, w1, w2, w3
                            )
                        else:
                            _st_global_v1_u32(
                                out_row_ptr + cutlass.Int64(pos) * cutlass.Int64(4), w0
                            )
                            if valid_o > cutlass.Int32(1):
                                _st_global_v1_u32(
                                    out_row_ptr
                                    + cutlass.Int64(pos + cutlass.Int32(1)) * cutlass.Int64(4),
                                    w1,
                                )
                            if valid_o > cutlass.Int32(2):
                                _st_global_v1_u32(
                                    out_row_ptr
                                    + cutlass.Int64(pos + cutlass.Int32(2)) * cutlass.Int64(4),
                                    w2,
                                )

                # CTA 7 finishes polling boundary pairs and resolves the boundary bin.
                if resolver:
                    start = cutlass.Uint64(0)
                    iters = cutlass.Int32(0)
                    while _any_empty(bv0_0, bv0_1, bv0_2, bv0_3, bvalid0) | _any_empty(
                        bv1_0, bv1_1, bv1_2, bv1_3, bvalid1
                    ):
                        iters = iters + cutlass.Int32(1)
                        if (iters & cutlass.Int32(255)) == cutlass.Int32(0):
                            now = _globaltimer()
                            if start == cutlass.Uint64(0):
                                start = now
                            elif now - start > cutlass.Uint64(DEFAULT_TIMEOUT_NS):
                                self._abort(state_ptr, cutlass.Int32(11))
                        if _any_empty(bv0_0, bv0_1, bv0_2, bv0_3, bvalid0):
                            bv0_0, bv0_1, bv0_2, bv0_3 = _ld_relaxed_sys_v4_u32(
                                uc_bnd_ptr + cutlass.Int64(tid) * cutlass.Int64(16)
                            )
                        if _any_empty(bv1_0, bv1_1, bv1_2, bv1_3, bvalid1):
                            bv1_0, bv1_1, bv1_2, bv1_3 = _ld_relaxed_sys_v4_u32(
                                uc_bnd_ptr
                                + cutlass.Int64(tid + cutlass.Int32(THREADS)) * cutlass.Int64(16)
                            )
                    _fence_acquire_sys()
                    pv = cutlass.Uint32(0)
                    if bvalid0 >= cutlass.Int32(2):
                        pv = pv | cutlass.Uint32(1)
                    if bvalid0 == cutlass.Int32(4):
                        pv = pv | cutlass.Uint32(2)
                    if bvalid1 >= cutlass.Int32(2):
                        pv = pv | cutlass.Uint32(4)
                    if bvalid1 == cutlass.Int32(4):
                        pv = pv | cutlass.Uint32(8)
                    self._resolve_boundary(
                        bv0_0,
                        bv0_2,
                        bv1_0,
                        bv1_2,
                        bv0_1,
                        bv0_3,
                        bv1_1,
                        bv1_3,
                        pv,
                        need,
                        final_shift,
                        prefix << cutlass.Uint32(final_shift),
                        smem_base,
                        out_row_ptr,
                        cutlass.Int32(total_sel),
                        tid,
                    )

                # Record what this launch wrote for the next exchange launch's clearPrevious.
                if (tid == cutlass.Int32(0)) & (c == cutlass.Int32(0)):
                    _st_relaxed_gpu_u32(
                        row_state_ptr + cutlass.Int64(8), cutlass.Uint32(levels_used)
                    )
                    _st_relaxed_gpu_u32(row_state_ptr + cutlass.Int64(12), total_sel)
                    bnd_rec = cutlass.Int32(0)
                    if mode == cutlass.Int32(_MODE_CAND):
                        bnd_rec = nb
                    _st_relaxed_gpu_u32(row_state_ptr + cutlass.Int64(16), cutlass.Uint32(bnd_rec))

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        local_bnd: cute.Tensor,
        state: cute.Tensor,
        mc_ptr: cutlass.Int64,
        uc_ptr: cutlass.Int64,
        l_thresh: cutlass.Int32,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        c = bid & cutlass.Int32(self.ctas_per_row - 1)
        cid = bid >> cutlass.Int32(self.log2_ctas)
        num_clusters = grid_x >> cutlass.Int32(self.log2_ctas)
        total_rows = cute.size(logits, mode=[0])

        smem = SmemAllocator()
        s_mem = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((self._smem_words,)), 128)
        smem_base = s_mem.iterator.toint()

        hist_addr = smem_base + cutlass.Int32(self._smem_hist * 4)
        rhist_addr = smem_base + cutlass.Int32(self._smem_rhist * 4)

        # Overlap initial SMEM zeroing with predecessor MQA tail (PDL).
        z = cutlass.Uint32(0)
        if tid < cutlass.Int32(BINS // 4):
            _st_smem_v4_u32(hist_addr + (tid << cutlass.Int32(4)), z, z, z, z)
        else:
            _st_smem_v4_u32(
                rhist_addr + ((tid - cutlass.Int32(BINS // 4)) << cutlass.Int32(4)), z, z, z, z
            )

        row = cid
        while row < total_rows:
            is_first = row == cid
            next_row = row + num_clusters
            is_last = next_row >= total_rows
            if not is_first:
                z_r = cutlass.Uint32(0)
                if tid < cutlass.Int32(BINS // 4):
                    _st_smem_v4_u32(hist_addr + (tid << cutlass.Int32(4)), z_r, z_r, z_r, z_r)
                else:
                    _st_smem_v4_u32(
                        rhist_addr + ((tid - cutlass.Int32(BINS // 4)) << cutlass.Int32(4)),
                        z_r,
                        z_r,
                        z_r,
                        z_r,
                    )
            self._run_row(
                smem_base,
                logits,
                kv_lens,
                out,
                local_bnd,
                state,
                mc_ptr,
                uc_ptr,
                l_thresh,
                row,
                c,
                tid,
                is_first,
                is_last,
            )
            if not is_last:
                cute.arch.barrier()
                cute.arch.sync_warp()
                _cluster_arrive_release()
                _cluster_wait()
            row = next_row

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        local_bnd: cute.Tensor,
        state: cute.Tensor,
        mc_ptr: cutlass.Int64,
        uc_ptr: cutlass.Int64,
        l_thresh: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        rows = cute.size(logits, mode=[0])
        num_clusters = rows
        if num_clusters > cutlass.Int32(self.max_clusters):
            num_clusters = cutlass.Int32(self.max_clusters)
        self.kernel(logits, kv_lens, out, local_bnd, state, mc_ptr, uc_ptr, l_thresh).launch(
            grid=(num_clusters * self.ctas_per_row, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.ctas_per_row, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )


Ml4DsaHistTopkKernel.kernel.set_name_prefix(
    Ml4DsaHistTopkKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
