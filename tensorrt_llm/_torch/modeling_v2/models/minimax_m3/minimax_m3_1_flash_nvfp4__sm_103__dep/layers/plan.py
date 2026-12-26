# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The load-time tables of the decode step's kernels and the pure-Python choices made from them.

* The pinned CuTe DSL tactics of the decode-graph MXFP8 GEMMs and the rows at which their producers release them early
  (run by `kernels/solopt_mxfp8_pins`).
* The staged router chain's split-K part count and launch form per row count, and its launch form per attention-DP
  world size (`kernels/m31_router_chain`).
"""

from typing import Dict, Optional, Tuple, Union

from ..megamoe.plan import RESERVE_SMS_TIERS

#: A bucket that keeps FlashInfer's CuTe DSL heuristic config.
HEUR = "heur"

#: (N, K, M bucket = next power of two >= M, min 8) -> tactic or HEUR. QKV (9856, 6144), O projection (6144, 8192),
#: shared gate_up (6144, 6144), shared down (6144, 3072), dense gate_up (24576, 6144) and down (6144, 12288).
Tactic = Tuple[Tuple[int, int], Tuple[int, int], bool, bool, int]
TACTICS: Dict[Tuple[int, int, int], Union[Tactic, str]] = {
    (6144, 3072, 8): HEUR,
    (6144, 3072, 16): HEUR,
    (6144, 3072, 32): HEUR,
    (6144, 3072, 64): ((256, 64), (2, 1), True, False, 1),
    (6144, 3072, 128): ((128, 64), (1, 1), True, False, 1),
    (6144, 3072, 256): ((256, 64), (2, 1), True, False, 1),
    (6144, 6144, 8): HEUR,
    (6144, 6144, 16): HEUR,
    (6144, 6144, 32): HEUR,
    (6144, 6144, 64): ((128, 64), (1, 4), False, True, 1),
    (6144, 6144, 128): ((128, 64), (1, 4), False, True, 1),
    (6144, 6144, 256): ((256, 64), (2, 1), True, False, 1),
    (6144, 8192, 8): HEUR,
    (6144, 8192, 16): HEUR,
    (6144, 8192, 32): HEUR,
    (6144, 8192, 64): ((128, 64), (1, 4), False, True, 1),
    (6144, 8192, 128): ((128, 64), (1, 4), False, True, 1),
    (6144, 8192, 256): ((256, 64), (2, 1), True, False, 1),
    (6144, 12288, 8): HEUR,
    (6144, 12288, 16): HEUR,
    (6144, 12288, 32): HEUR,
    (6144, 12288, 64): ((256, 64), (2, 2), True, True, 1),
    (6144, 12288, 128): ((256, 64), (2, 2), True, True, 1),
    (6144, 12288, 256): ((256, 64), (2, 1), True, False, 1),
    (9856, 6144, 8): HEUR,
    (9856, 6144, 16): HEUR,
    (9856, 6144, 32): HEUR,
    (9856, 6144, 64): ((256, 64), (2, 1), True, False, 1),
    (9856, 6144, 128): ((256, 128), (2, 1), True, False, 1),
    (9856, 6144, 256): ((256, 192), (2, 1), True, False, 1),
    (24576, 6144, 8): HEUR,
    (24576, 6144, 16): HEUR,
    (24576, 6144, 32): HEUR,
    (24576, 6144, 64): ((256, 64), (4, 1), True, False, 1),
    (24576, 6144, 128): ((128, 192), (1, 1), False, False, 1),
    (24576, 6144, 256): ((256, 192), (2, 2), False, False, 1),
}

#: (N, K) -> tactic for 128 < M <= 160; shapes not listed keep the 256-row bucket entry.
TACTICS_B160: Dict[Tuple[int, int], Union[Tactic, str]] = {
    (6144, 6144): ((256, 128), (2, 1), True, False, 1),
}

#: (N, K) -> ((m_lo, m_hi, tactic), ...) for m_lo <= M <= m_hi, ahead of the bucket entries.
TACTICS_M_RANGES: Dict[Tuple[int, int], Tuple[Tuple[int, int, Tactic], ...]] = {
    (9856, 6144): (
        (65, 128, ((128, 128), (1, 4), False, True, 1)),
        (129, 176, ((128, 192), (4, 1), True, True, 1)),
    ),
}

#: The shapes whose pinned entries run on the weight-first kernel (the dense layers keep FlashInfer's kernel).
WEIGHT_FIRST_SHAPES = frozenset({(9856, 6144), (6144, 8192), (6144, 6144), (6144, 3072)})

#: (N, K) -> ((m_lo, m_hi, tactic), ...): rows whose bucket entry is HEUR take the weight-first kernel at the tile
#: FlashInfer's untuned path runs for them, so their tiles, K order and outputs stay the heuristic's.
_LOW_M_16 = ((128, 16), (1, 1), True, False, 1)
_LOW_M_32 = ((128, 32), (1, 1), True, False, 1)
TACTICS_WEIGHT_FIRST_LOW_M: Dict[Tuple[int, int], Tuple[Tuple[int, int, Tactic], ...]] = {
    shape: ((9, 16, _LOW_M_16), (17, 32, _LOW_M_32)) for shape in WEIGHT_FIRST_SHAPES
}

#: (N, K) -> ((m_lo, m_hi, tactic), ...) ahead of TACTICS_WEIGHT_FIRST_LOW_M: the O projection's 64-row weight tile
#: (split_k 1, bitwise equal to the low-M entry).
TACTICS_FILL_LOW_M: Dict[Tuple[int, int], Tuple[Tuple[int, int, Tactic], ...]] = {
    (6144, 8192): ((20, 32, ((128, 64), (1, 4), False, True, 1)),),
}

#: (N, K) -> ((m_lo, m_hi, weight K blocks), ...): the rows at which the producer of the weight-first GEMM's input
#: releases its dependent launch early, and the K blocks `run` then prefetches.
EARLY_PRODUCER_RANGES: Dict[Tuple[int, int], Tuple[Tuple[int, int, int], ...]] = {
    (9856, 6144): ((9, 64, 4), (80, 192, 4), (193, 256, 8)),
    (6144, 8192): ((9, 32, 8), (88, 128, 4)),
    (6144, 6144): ((9, 32, 8), (33, 56, 4), (72, 192, 4)),
    (6144, 3072): ((9, 128, 8), (129, 192, 4)),
}
#: More early-producer ranges in the same form, checked after EARLY_PRODUCER_RANGES.
EARLY_PRODUCER_MID_M_RANGES: Dict[Tuple[int, int], Tuple[Tuple[int, int, int], ...]] = {
    (6144, 8192): ((33, 47, 8), (81, 87, 8)),
    (9856, 6144): ((65, 66, 4), (75, 75, 4), (77, 79, 4)),
}

#: (N, K) -> ((m_lo, m_hi), ...): the rows at which the quantize ahead of the weight-first GEMM runs the CuTe DSL
#: quantizer.
QUANT_CUTE_RANGES: Dict[Tuple[int, int], Tuple[Tuple[int, int], ...]] = {
    (6144, 8192): ((9, 256),),
    (6144, 6144): ((9, 256),),
    (6144, 3072): ((9, 256),),
}

#: Weight K blocks each CTA of the weight-first kernel L2-prefetches before its wait (without an early producer).
WEIGHT_FIRST_K_BLOCKS = 4
SWIGLU_TILE = (128, 64)
#: The MoE shared expert's GEMMs, which run on the aux stream beside MegaMoE.
SHARED_EXPERT_SHAPES = frozenset({(6144, 6144), (6144, 3072)})


def _reserved_sms(rows: int) -> int:
    """The SMs MegaMoE leaves free of its persistent grid at `rows` rows (its first tier whose row ceiling is at or
    above them; a ceiling of 0 takes every count)."""
    for max_rows, sms in RESERVE_SMS_TIERS:
        if max_rows == 0 or rows <= max_rows:
            return sms
    return 0


def shared_expert_max_ctas(m: int, n: int, k: int) -> int:
    """The CTA cap of a weight-first GEMM over `m` rows of an (n, k) weight: the SMs MegaMoE leaves free at `m`
    rows for the MoE shared expert's shapes, else 0 (no cap)."""
    if (n, k) not in SHARED_EXPERT_SHAPES:
        return 0
    return _reserved_sms(m)


def _bucket(m: int) -> int:
    return max(8, 1 << (m - 1).bit_length())


def entry_for(m: int, n: int, k: int) -> Optional[Union[Tactic, str]]:
    """The pinned entry of an [m, k] x [n, k]^T decode GEMM, or None (the caller's own path)."""
    if 128 < m <= 160:
        e = TACTICS_B160.get((n, k))
        if e is not None:
            return e
    for lo, hi, e in TACTICS_M_RANGES.get((n, k), ()):
        if lo <= m <= hi:
            return e
    for lo, hi, e in TACTICS_FILL_LOW_M.get((n, k), ()):
        if lo <= m <= hi:
            return e
    for lo, hi, e in TACTICS_WEIGHT_FIRST_LOW_M.get((n, k), ()):
        if lo <= m <= hi:
            return e
    return TACTICS.get((n, k, _bucket(m)))


def weight_first_takes(m: int, n: int, k: int) -> bool:
    """Whether `run` launches the weight-first kernel for an [m, k] x [n, k]^T call."""
    if (n, k) not in WEIGHT_FIRST_SHAPES:
        return False
    entry = entry_for(m, n, k)
    return entry is not None and entry != HEUR


def early_producer_k_blocks(m: int, n: int, k: int) -> Optional[int]:
    """The K blocks `run` prefetches for an [m, k] x [n, k]^T call whose producer releases its dependent launch early
    (the weight-first kernel at an `EARLY_PRODUCER_RANGES` row count), or None: the producer keeps its own release."""
    if not weight_first_takes(m, n, k):
        return None
    for lo, hi, blocks in EARLY_PRODUCER_RANGES.get((n, k), ()):
        if lo <= m <= hi:
            return blocks
    for lo, hi, blocks in EARLY_PRODUCER_MID_M_RANGES.get((n, k), ()):
        if lo <= m <= hi:
            return blocks
    return None


def swiglu_epilogue_entry(m: int, n: int, k: int) -> Optional[Tactic]:
    """The tactic `run_swiglu_mxfp8` launches for an [m, k] x [n, k]^T call: `run`'s weight-first entry when it is
    the 128 x 64 1-CTA tile without swap, else None."""
    if not weight_first_takes(m, n, k):
        return None
    entry = entry_for(m, n, k)
    mma_tiler_mn, _, swap_ab, _, split_k = entry
    if swap_ab or split_k != 1 or tuple(mma_tiler_mn) != SWIGLU_TILE:
        return None
    return entry


#: Whether the router chain normalizes a routed row's top-k weights with k lanes at once (each lane its own slot), by
#: attention-DP world size.
ROUTER_CHAIN_LANE_WEIGHTS = {16: False, 32: True}

#: rows -> (S, form). S is the split-K part count of the stock cuBLAS router GEMM's tactic at that row count on sm_103,
#: so the chain's logits match cuBLAS bit for bit. Form 0 is the cluster form; 32 or 64 is the counter-gated form with
#: that row tile (the last tile padded when rows % tile != 0).
ROUTER_CHAIN_STAGE_KERNEL: Dict[int, Tuple[int, int]] = {
    8: (16, 0),
    16: (16, 0),
    24: (16, 0),
    32: (16, 0),
    40: (16, 0),
    48: (16, 0),
    56: (16, 0),
    64: (16, 0),
    72: (15, 0),
    80: (15, 0),
    88: (15, 0),
    96: (15, 0),
    104: (15, 0),
    112: (15, 0),
    120: (15, 64),
    128: (15, 64),
    136: (10, 0),
    144: (7, 64),
    152: (10, 0),
    160: (10, 0),
}
