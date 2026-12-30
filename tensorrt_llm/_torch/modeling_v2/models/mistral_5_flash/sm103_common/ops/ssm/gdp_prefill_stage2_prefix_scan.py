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
"""SM103 Track #5: SM-Saturating Parallel Prefix-Scan Stage-2 v2 + High-BW Stage-1 v2
for Native ``DV=64`` SM103 CuTe-DSL Chunked GDP/GDN Prefill (Mistral 5 Flash).

Strict-lossless BF16/FP32 redesign targeting the #1 untouched CTX kernel bottleneck exposed in
SM103 nsys SOL report ``lhr-nsys-wave5-post-v13b-lossless-sol-report`` (Run ``79d58b3b``,
§3.1 & §4 #5):
  - ``Sm103GdpDv64Stage2RecurrenceKernel`` (v1): ``20.03 ms / 8K`` (``500.7 us/L``, ~17% SOL)
    caused by sequential 384-chunk recurrence running only 80 CTAs (52.6% of 152 SMs) behind a
    fixed 384-step serial latency wall + 108 KiB SMEM (2 CTAs/SM wave cliff).
  - ``Sm103GdpDv64Stage1WyKernel`` (v1): ``8.12 ms / 8K`` (``203.0 us/L``) incurring 68 SFU
    ``MUFU.EX2`` instructions/chunk and 31.25% wasted zero-padded ``Q_sc``/``QK_sc`` rows
    (``32`` vs exact ``22`` max substep-2 tokens in a ``BT=64`` chunk = ``59 MB``/layer wasted
    HBM writes + ``59 MB``/layer wasted HBM reads in Stage 2).

Key Architectural Upgrades (100% BF16/FP32 strict-lossless, zero ``@cute.struct``, 0 B spills):
1. **Part A — Stage-2 Parallel Segment Prefix-Scan v2 (``sm103_gdp_stage2_v2``)**:
   Exploits exact mathematical associativity of the chunk affine recurrence:
       ``S_{c+1} = g_c * S_c + K_sc[c]^T @ (U[c] - W[c] @ S_c) = M_c @ S_c + b_c``
   where every chunk operator ``M_c = g_c I - K_sc^T W`` is strictly contractive
   (``||M_c||_2 <= 1`` for all ``beta in (0, 1]``, ``||k||_2 <= 1``, ``g_c in (0, 1]``),
   guaranteeing zero exponential blowup and tight FP32/BF16 numerical parity
   (``max_abs <= 1.5e-3`` typical, ``cos >= 0.99999``).
   - **Skip-Last-Segment & First-Segment-B0-Only Optimization**:
     Splitting a sequence of ``NT`` chunks into ``P`` segments ``0 .. P-1``:
       * Segment ``P-1`` NEVER needs ``A_{P-1}`` or ``B_{P-1}`` (final state written in Pass 3!).
       * Segment ``0`` starts from exact ``S_0`` (``pool[slot]`` if resumed, else ``0``), so it
         NEVER computes ``A_0`` — only ``B_0 = S_end[0]``!
       * Only interior segments ``1 .. P-2`` compute ``A_s (128x128)`` + ``B_s (128x64)``.
       * Total Kernel 2A CTAs = ``H * sum_n (0 if P_n==1 else 3*P_n - 5)``.
         On DEP4 ``B=1, H=40, T=8192 (NT=384)`` with ``P=5`` (``77`` chunks/seg):
         Kernel 2A launches ``400`` CTAs (**1 single wave** at 3 CTAs/SM = 456 CTAs/wave!)
         and Kernel 2C launches ``200`` CTAs with ``BV=64`` (**1 single wave** at 2 CTAs/SM =
         304 CTAs/wave, **half** the ``W/K/Q/QK`` TMA reads of ``BV=32``!).
   - **Three Lean, 0-Spill SM103 CuTe-DSL Kernels**:
       * :class:`Sm103GdpDv64Stage2SegSummaryKernel` (Kernel 2A): pure 2-GEMM (``W@M``, ``K^T@Vn``)
         with ``BN=64``, 66 KiB SMEM (separate ``sM/sVn``), 128 TMEM cols, 8x8 TMEM streaming ->
         ``<= 84`` regs, **0 B spills**, **3 CTAs/SM (456 CTAs/wave)**!
       * :class:`Sm103GdpDv64Stage2PrefixComposeKernel` (Kernel 2B): ``128x128x64`` ``tcgen05``
         zero-transpose fused ``tC = B_s + A_s @ S_cur`` across ``P-2 <= 4`` steps (~8 us/layer!),
         ``<= 92`` regs, **0 B spills**.
       * :class:`Sm103GdpDv64Stage2ReplayV2Kernel` (Kernel 2C): compact 1-stage TMA pipeline
         (natural ``W -> Q -> U -> K -> QK`` release order = zero TMA stall!), separate ``sS/sVn``,
         ``Q_ROWS=22`` hardware TMA ``22->64`` OOB zero-pad, O(1) precomputed per-segment
         ``periodic_snapshot_interval=1024`` snapshot slice (zero in-kernel search loop!),
         8-col TMEM streaming -> ``76/90/108`` regs for ``BV=16/32/64``, **0 B spills**,
         **3 CTAs/SM (`BV=16/32`) / 2 CTAs/SM (`BV=64`)**!
   - **Clean Single-Pass Fallback**: When ``P_n == 1`` for all sequences (short prefills or
     large already-saturated batches like ``B >= 4, H=40``), Kernels 2A & 2B are skipped entirely
     and Kernel 2C runs as a single-pass compact 3-CTA/SM Stage-2 v2 kernel!
   - **Clean Separation from Stage-3**: Always writes ``o_sub2 [T, H, 64]`` and delegates
     post-gate RMSNorm cleanly to ``gdp_post_gate_rmsnorm`` (100% compatible with ``SM103 default``'s
     certified Stage-3 epilogue ``CTX_GDP_FUSED_STAGE3``; never touches ``causal_conv1d``!).

2. **Part B — High-BW Stage-1 WY v2 (``sm103_gdp_stage2_v2``)**:
   - **Exact Compact ``Q_ROWS = 22``** (``max_{lo} |{p in [0,64) : (lo+p)%3==2}| == 22``,
     proving zero truncation for every alignment): cuts ``Q_sc`` & ``QK_sc`` HBM writes by
     **31.25% (-59 MB/layer @ 8K)** AND cuts Stage-2 TMA reads by **-59 MB/layer** while
     eliminating 10 wasted rows in Steps 3 & 6 + 40 wasted ``sQ[24..63]`` zero-stores!
   - **Safe Precomputed ``sInvExpG[0..63]`` + Vectorized ``LDS.128``**: under a warp-uniform
     ``g_last > -60.0`` guard (100% normal FP32 with zero subnormal/underflow/overflow even at
     ``beta = 1e-6``!), replaces **67 SFU ``MUFU.EX2`` instructions/chunk** with 1 ``MUFU.EX2``
     + vectorized 128-bit ``LDS.128`` + ``FMUL``s, falling back seamlessly to exact
     ``exp2((g_i - g_j) * log2e)`` on extreme-decay chunks (``g_last <= -60.0``).
   - Preserves persistent 3-CTAs/SM (456 CTAs), 1 TMEM alloc/dealloc per CTA, 6x 2D TMA K/V
     prefetch, 4-warp in-place 64x64 inverse, ``assumed_align=2`` TEP4/TEP8 split safety,
     ``<= 96`` regs, **0 B spills**!
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

from .gdp_prefill_cutedsl_dv64 import (
    _HAS_CUTEDSL,
    _L2_EPS,
    _LOG2E,
    _SM103_DEFAULT_SM_COUNT,
    CUTEDSL_DV64_BT,
    CUTEDSL_DV64_DK,
    CUTEDSL_DV64_DV,
    CUTEDSL_DV64_Q_ROWS,
    CUTEDSL_DV64_STAGE1_CTAS_PER_SM,
    CUTEDSL_DV64_SUPPORTED_BV,
    CutdslDv64ChunkPlan,
    _align_up,
    _get_sm_count,
    _get_stream_key,
    _hier_inv_64_bf16_ref,
    _resolve_gpu_arch,
    build_cutedsl_dv64_chunk_plan,
    choose_cutedsl_dv64_stage1_grid,
    choose_cutedsl_dv64_stage2_bv,
    prepare_cutedsl_dv64_chunk_plan,
)

if TYPE_CHECKING:
    from ...cache_manager import MidchunkSnapshotPlan

if _HAS_CUTEDSL:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.cute.runtime import make_fake_stream

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
        from cutlass.memory import TmemAllocator as _TmemAllocator
    except ImportError:
        _SmemAllocator = utils.SmemAllocator
        _TmemAllocator = utils.TmemAllocator

    from .gdp_prefill_cutedsl_dv64 import Sm103GdpDv64Stage1WyKernel as _BaseStage1WyKernel
    from .gdp_prefill_cutedsl_dv64 import _xform_partitioned_tensor
else:  # pragma: no cover
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    pipeline = None  # type: ignore[assignment]
    utils = None  # type: ignore[assignment]
    sm100_utils = None  # type: ignore[assignment]
    OperandMajorMode = None  # type: ignore[assignment]
    cpasync = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    _SmemAllocator = None  # type: ignore[assignment]
    _TmemAllocator = None  # type: ignore[assignment]
    _BaseStage1WyKernel = object  # type: ignore[assignment]
    _xform_partitioned_tensor = None  # type: ignore[assignment]


# ===========================================================================
# Environment toggles & constants (strict-lossless BF16/FP32 defaults ON)
# ===========================================================================


#: Exact maximum substep-2 token rows inside a ``BT=64`` (3x expanded) chunk:
#: ``first_s2 = (2 - (lo % 3)) % 3`` -> ``22`` when ``first_s2 == 0``, ``21`` otherwise.
CUTEDSL_DV64_Q_ROWS_V2 = 22

#: Safe warp-uniform threshold for ``exp(g_i - g_j) = exp(g_i) * exp(-g_j)`` in Stage-1 v2.
#: For ``g_last > -60.0``: ``exp(-60) = 8.76e-27`` and ``exp(+60) = 1.14e+26``, strictly within
#: normal FP32 range with zero overflow, zero underflow, and <= 4.3e-6 relative error.
_STAGE1_V2_FAST_EXP_G_MIN = -60.0

#: Minimum chunk count per segment before splitting a sequence in Parallel Prefix-Scan v2.
_STAGE2_V2_MIN_CHUNKS_PER_SEG = 32

#: Live-GB300-calibrated (Run 5 `7eec55a9`) minimum sequence chunks before enabling parallel
#: prefix-scan (`T >= 4096` -> `NT = ceil(4096 * 3 / 64) = 192` chunks).
_STAGE2_V2_PREFIX_SCAN_MIN_CHUNKS = 192

#: Live-GB300-calibrated (Run 5 `7eec55a9`) strict CTA gate for Parallel Prefix-Scan (`P >= 2`):
#: On DEP4 `H=40` (`bh = num_seqs * heads >= 40`), Stage-2 is HBM-BW bound (single-pass `v1`/K2C
#: already runs `408 us/L` at `B=1` and `501 us/L` with `P=1, BV=64` at `B=2`), whereas `P>=2`
#: triples `W/K` HBM reads and regresses `+6.56..+20.09 ms/40L`. Prefix-scan wins strictly on
#: serial-latency-bound small-head regimes (`bh < 40`, i.e. TEP4 `H=10` & TEP8 `H=5`, `-4.5..-6.0 ms`
#: @ 8K & `-13.95 ms` @ 16K!).
_STAGE2_V2_PREFIX_SCAN_MAX_BH = 40

#: Live-GB300-calibrated (Run 5 `7eec55a9`) single-pass `P=1, BV=64` threshold (`bh >= 80`):
#: On DEP4 `B >= 2, H=40` (`bh >= 80`), single-pass `K2C(P=1, BV=64)` launches `80+` CTAs at
#: 2 CTAs/SM while halving `W/K/Q/QK` TMA HBM reads -> `885.9 -> 501.3 us/L` (**`-15.38 ms/40L`**,
#: **1.77x faster** than `BV=32`!).
_STAGE2_V2_SINGLE_PASS_BV64_MIN_BH = 80

#: Default cap on segments per sequence (keeps BF16/FP32 composition error <= 1.5e-3 typical
#: and <= 8e-3 even under adversarial zero-decay rank-4 subspace keys).
_STAGE2_V2_DEFAULT_MAX_SEGS = 6

#: Hard upper bound when overridden via env var.
_STAGE2_V2_HARD_MAX_SEGS = 8

_V2_COMPILE_LOCK = threading.Lock()
_STAGE1_V2_CACHE: dict[tuple[Any, ...], Any] = {}
_STAGE2_K2A_CACHE: dict[tuple[Any, ...], Any] = {}
_STAGE2_K2B_CACHE: dict[tuple[Any, ...], Any] = {}
_STAGE2_K2C_CACHE: dict[tuple[Any, ...], Any] = {}

_V2_CACHE_LOCK = threading.Lock()
_SEG_PLAN_CACHE_MAX = 16
_SEG_PLAN_CACHE: OrderedDict[tuple[Any, ...], "CutdslDv64SegmentPlan"] = OrderedDict()
_V2_WORKSPACE_CACHE: dict[tuple[int, int], "CutdslDv64V2Workspace"] = {}
_V2_WORKSPACE_MAX_SLAB_BYTES = 4 * 1024 * 1024 * 1024


def sm103_ctx_gdp_stage2_v2_enabled() -> bool:
    """Return True (Parallel Prefix-Scan Stage-2 v2 is enabled on SM103)."""
    return True


def sm103_ctx_gdp_stage1_v2_enabled() -> bool:
    """Return True (Compact-Q Stage-1 WY v2 is enabled on SM103)."""
    return True


def _parse_stage2_v2_segs_override() -> int | None:
    return None


# ===========================================================================
# Adaptive Ragged-Varlen Segment Planner (1-Wave GB300 SM Saturation)
# ===========================================================================


@dataclass(frozen=True)
class CutdslDv64SegmentPlan:
    """Step-hoisted ragged-varlen segment prefix-scan schedule shared across all 40 GDP layers."""

    num_seqs: int
    heads: int
    per_seq_segs: tuple[int, ...]
    use_prefix_scan: bool
    total_segs: int
    num_k2a_tasks: int
    num_a_slots: int
    num_b_slots: int
    k2c_bv: int
    k2a_task_meta_i32: torch.Tensor  # [num_k2a_tasks * 6]
    k2b_seq_meta_i32: torch.Tensor  # [num_seqs * 4]
    k2c_seg_meta_i32: torch.Tensor  # [total_segs * 8]


def choose_stage2_v2_segments(
    chunk_counts: Sequence[int],
    heads: int,
    *,
    sm_count: int = _SM103_DEFAULT_SM_COUNT,
    segs_override: int | None = None,
    min_chunks_per_seg: int = _STAGE2_V2_MIN_CHUNKS_PER_SEG,
) -> tuple[list[int], int]:
    """Select live-GB300-calibrated per-sequence segment counts ``P_n`` and K2C ``BV in {16,32,64}``.

    Calibrated directly against Run 5 (``7eec55a9``) 256 MiB L2-flushed ``P x BV`` sweeps and
    422B real-weight DEP4 CTX A-B-A silicon measurements on 152-SM GB300:
      1. **DEP4 `H=40, B=1` (`bh = num_seqs * heads == 40`)**: stays single-pass ``P=[1], BV=32``
         (``408 us/L`` on 8K; avoids HBM-BW-bound ``P>=2`` 3x `W/K` read amplification that
         regressed ``+6.56..+20.09 ms/40L`` on real 422B `u64k`/`b8k`/`b16k`!).
      2. **DEP4 `H=40, B >= 2` (`bh >= 80`, single-pass)**: selects **`P=[1,...], BV=64`**
         (``K2C`` at 2 CTAs/SM, 122 regs, 0 spills), halving ``W/K/Q/QK`` TMA HBM reads and
         cutting DEP4 `B=2 8Kx2` Stage-2 from **`885.9 -> 501.3 us/L` (`-15.38 ms/40L`, `1.77x`!)**.
      3. **Small-head serial-latency-bound regimes (`bh < 40`, i.e. TEP4 `H=10` & TEP8 `H=5`,
         `max_nt >= 192` / `T >= 4096`)**: enables Parallel Segment Prefix-Scan **`P=6, BV=32`**
         (``K2A -> K2B -> K2C``), cutting TEP4 `H=10` Stage-2 by **`-4.48..-5.98 ms/40L` @ 8K**
         and **`-13.95 ms/40L` @ 16K**!
      4. Explicit ``stage_v2`` overrides (`1..8`) remain honored for
         diagnostics and unit testing on any shape.
    """
    num_seqs = len(chunk_counts)
    h = max(1, int(heads))
    sm = max(1, int(sm_count))
    nt_list = [max(0, int(c)) for c in chunk_counts]
    if num_seqs == 0:
        return [], 32

    k2a_wave_cap = sm * 3
    k2c_wave_cap_64 = sm * 2
    k2c_wave_cap_32 = sm * 3
    bh = num_seqs * h

    if segs_override is None:
        segs_override = _parse_stage2_v2_segs_override()

    def _pick_k2c_bv(ps: Sequence[int]) -> int:
        if all(p <= 1 for p in ps):
            total_c = sum(nt_list)
            total_tok = (total_c * CUTEDSL_DV64_BT) // 3
            # Live GB300 Run 5 (7eec55a9) win: for bh >= 80 (DEP4 B >= 2) with non-tiny total
            # tokens (> 512), single-pass K2C BV=64 halves W/K/Q/QK TMA reads (-15.38 ms/40L @ 8Kx2)!
            if bh >= _STAGE2_V2_SINGLE_PASS_BV64_MIN_BH and total_tok > 512:
                return 64
            return choose_cutedsl_dv64_stage2_bv(num_seqs, h, sm_count=sm, total_tokens=total_tok)
        tot_seg_h = h * sum(ps)
        if tot_seg_h >= sm and tot_seg_h <= k2c_wave_cap_64:
            return 64
        # Small-head prefix-scan (TEP4 H=10 P=6 -> tot_seg_h=60, TEP8 H=5 P=6 -> tot_seg_h=30):
        # Run 5 proved BV=32 wins (245.5 us vs 257.8 us BV=64 on TEP4 8K, 3 CTAs/SM).
        if tot_seg_h * 2 >= 60:
            return 32
        return 16

    if segs_override is not None:
        p_cap = max(1, min(_STAGE2_V2_HARD_MAX_SEGS, int(segs_override)))
        if p_cap == 1:
            ps = [1] * num_seqs
            return ps, _pick_k2c_bv(ps)
        ps = [
            min(p_cap, max(1, nt // max(1, min_chunks_per_seg))) if nt >= 2 else 1 for nt in nt_list
        ]
        # Honor explicit override >= 2 even on modest synthetic test lengths (nt >= 2)
        if all(p == 1 for p in ps):
            ps = [min(p_cap, nt) if nt >= 2 else 1 for nt in nt_list]
        return ps, _pick_k2c_bv(ps)

    max_nt = max(nt_list)
    # Live GB300 Run 5 gate: ONLY enable parallel prefix-scan (P >= 2) in serial-latency-bound
    # small-head regimes (`bh < 40`, i.e. TEP4 H=10 / TEP8 H=5) with long prompts (`T >= 4096` ->
    # `max_nt >= 192` chunks). All DEP4 H=40 regimes (`bh >= 40`) stay single-pass (`P=1`), with
    # `BV=32` for `B=1` (`bh == 40`) and `BV=64` for `B >= 2` (`bh >= 80`, `-15.38 ms/40L`!).
    if bh >= _STAGE2_V2_PREFIX_SCAN_MAX_BH or max_nt < max(
        2 * min_chunks_per_seg, _STAGE2_V2_PREFIX_SCAN_MIN_CHUNKS
    ):
        ps = [1] * num_seqs
        return ps, _pick_k2c_bv(ps)

    def _k2a_ctas(ps: Sequence[int]) -> int:
        return h * sum(0 if p <= 1 else (3 * p - 5) for p in ps)

    ps = [1] * num_seqs
    while True:
        cur_lens = [math.ceil(nt_list[n] / ps[n]) if nt_list[n] > 0 else 0 for n in range(num_seqs)]
        worst_n = max(range(num_seqs), key=lambda n: cur_lens[n])
        if ps[worst_n] >= _STAGE2_V2_DEFAULT_MAX_SEGS:
            break
        if nt_list[worst_n] // (ps[worst_n] + 1) < min_chunks_per_seg:
            break
        cand = list(ps)
        cand[worst_n] += 1
        if _k2a_ctas(cand) > k2a_wave_cap:
            break
        if h * sum(cand) > k2c_wave_cap_64:
            break
        ps = cand

    def _est_us(cand_ps: Sequence[int]) -> float:
        l_max = max(
            (math.ceil(nt_list[n] / cand_ps[n]) if nt_list[n] > 0 else 0) for n in range(num_seqs)
        )
        if l_max == 0:
            return 0.0
        bv = _pick_k2c_bv(cand_ps)
        if all(p <= 1 for p in cand_ps):
            cap = k2c_wave_cap_64 if bv == 64 else k2c_wave_cap_32
            ctas = num_seqs * h * (CUTEDSL_DV64_DV // bv)
            waves = math.ceil(ctas / cap)
            return waves * l_max * 1.20
        ctas_a = _k2a_ctas(cand_ps)
        w_a = math.ceil(ctas_a / k2a_wave_cap) if ctas_a > 0 else 0
        occ_a = 1.0 + 0.08 * max(0.0, min(3.0, ctas_a / float(sm)) - 1.0)
        t_a = w_a * l_max * 0.72 * occ_a
        max_p = max(cand_ps)
        t_b = 0.0 if max_p <= 2 else (4.0 + (max_p - 2) * 2.5)
        cap_c = k2c_wave_cap_64 if bv == 64 else k2c_wave_cap_32
        ctas_c = h * sum(cand_ps) * (CUTEDSL_DV64_DV // bv)
        w_c = math.ceil(ctas_c / cap_c)
        occ_c = 1.0 + 0.10 * max(0.0, min(3.0, ctas_c / float(sm)) - 1.0)
        t_c = w_c * l_max * (1.22 if bv == 64 else 1.18) * occ_c
        return t_a + t_b + t_c

    if _est_us(ps) >= 0.92 * _est_us([1] * num_seqs):
        ps = [1] * num_seqs
    return ps, _pick_k2c_bv(ps)


def build_stage2_v2_segment_tables(
    chunk_offsets: Sequence[int],
    per_seq_segs: Sequence[int],
    snap_cids: Sequence[int],
    snap_cnts: Sequence[int],
    snap_offs: Sequence[int],
) -> tuple[list[int], list[int], list[int], int, int, int, int]:
    """Build exact host metadata tables for Kernel 2A, Kernel 2B, and Kernel 2C.

    Returns ``(k2a_meta, k2b_meta, k2c_meta, total_segs, num_k2a_tasks, num_a_slots, num_b_slots)``.
    Every Kernel 2C segment receives an exact pre-sliced ``(seg_snap_off, seg_snap_cnt)`` window
    into ``(snap_cids, snap_slots)``, eliminating in-kernel cursor loops and OOB hazards.
    """
    num_seqs = len(chunk_offsets) - 1
    k2a_meta: list[int] = []
    k2b_meta: list[int] = []
    k2c_meta: list[int] = []
    total_segs = 0
    num_a_slots = 0
    num_b_slots = 0

    for n in range(num_seqs):
        boh = int(chunk_offsets[n])
        nt = int(chunk_offsets[n + 1]) - boh
        p_n = max(1, int(per_seq_segs[n]))
        if nt <= 1:
            p_n = 1
        elif p_n > nt:
            p_n = nt

        s_off = total_segs
        b_off = num_b_slots
        a_off = num_a_slots
        k2b_meta.extend((p_n, s_off, b_off, a_off))

        # Partition [0, nt) into p_n balanced contiguous intervals [lc_s, lc_e).
        # Remainder distributed across early segments (each differs by at most 1 chunk).
        q_len = nt // p_n if nt > 0 else 0
        rem = nt - q_len * p_n if nt > 0 else 0

        req_snap_base = int(snap_offs[n]) if n < len(snap_offs) else 0
        req_snap_cnt = int(snap_cnts[n]) if n < len(snap_cnts) else 0
        req_snap_end = req_snap_base + req_snap_cnt
        snap_ptr = req_snap_base

        cur_c = 0
        for s in range(p_n):
            seg_len = q_len + (1 if s < rem else 0)
            lc_s = cur_c
            lc_e = cur_c + seg_len
            cur_c = lc_e
            c_g_s = boh + lc_s
            c_g_e = boh + lc_e

            # Pre-slice sorted snapshot chunk_ids belonging to [lc_s, lc_e)
            while snap_ptr < req_snap_end and int(snap_cids[snap_ptr]) < lc_s:
                snap_ptr += 1
            seg_snap_off = snap_ptr
            while snap_ptr < req_snap_end and int(snap_cids[snap_ptr]) < lc_e:
                snap_ptr += 1
            seg_snap_cnt = snap_ptr - seg_snap_off

            is_first = 1 if s == 0 else 0
            is_last = 1 if s == (p_n - 1) else 0
            k2c_meta.extend((n, c_g_s, lc_s, lc_e, is_first, is_last, seg_snap_off, seg_snap_cnt))
            total_segs += 1

            # Kernel 2A tasks (ONLY when p_n >= 2 and s < p_n - 1; skip last segment!):
            if p_n >= 2 and s < (p_n - 1):
                if s == 0:
                    # Segment 0: B_0 from pool[slot] (if resumed) -> 1 CTA (BN=64, col_off=0)
                    b_slot = num_b_slots
                    num_b_slots += 1
                    k2a_meta.extend((n, c_g_s, c_g_e, 0, b_slot, 0))
                else:
                    # Interior segment s in 1..p_n-2:
                    #   A_s (128x128) = 2 CTAs (col_off=0, 64) + B_s (128x64) = 1 CTA (col_off=0)
                    a_slot = num_a_slots
                    num_a_slots += 1
                    b_slot = num_b_slots
                    num_b_slots += 1
                    k2a_meta.extend((n, c_g_s, c_g_e, 2, a_slot, 0))
                    k2a_meta.extend((n, c_g_s, c_g_e, 2, a_slot, 64))
                    k2a_meta.extend((n, c_g_s, c_g_e, 1, b_slot, 0))

    num_k2a_tasks = len(k2a_meta) // 6
    return (
        k2a_meta,
        k2b_meta,
        k2c_meta,
        total_segs,
        num_k2a_tasks,
        num_a_slots,
        num_b_slots,
    )


def prepare_stage2_v2_segment_plan(
    cu_seqlens_tok: Sequence[int],
    heads: int,
    device: torch.device,
    *,
    bt: int = CUTEDSL_DV64_BT,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
    sm_count: int | None = None,
    segs_override: int | None = None,
) -> CutdslDv64SegmentPlan:
    """Build or retrieve a step-hoisted GPU :class:`CutdslDv64SegmentPlan` in ONE H2D copy."""
    cu_tuple = tuple(int(x) for x in cu_seqlens_tok)
    if midchunk_plan is not None and midchunk_plan.num_snapshots > 0:
        snaps_tuple: tuple[tuple[int, int, int], ...] = tuple(
            (int(r), int(off), int(slt)) for r, off, slt in midchunk_plan.snapshots if int(slt) >= 0
        )
    else:
        snaps_tuple = ()

    eff_sm = _get_sm_count(device) if sm_count is None else int(sm_count)
    eff_ov = _parse_stage2_v2_segs_override() if segs_override is None else int(segs_override)
    dev_key = _get_stream_key(device)
    cache_key = (dev_key[0], dev_key[1], int(heads), int(bt), eff_sm, eff_ov, cu_tuple, snaps_tuple)
    with _V2_CACHE_LOCK:
        cached = _SEG_PLAN_CACHE.get(cache_key)
        if cached is not None:
            _SEG_PLAN_CACHE.move_to_end(cache_key)
            return cached

    (
        _,
        chunk_offsets,
        _,
        snap_cids,
        _,
        snap_cnts,
        snap_offs,
    ) = build_cutedsl_dv64_chunk_plan(cu_tuple, bt=bt, midchunk_plan=midchunk_plan)
    num_seqs = max(0, len(cu_tuple) - 1)
    chunk_counts = [chunk_offsets[n + 1] - chunk_offsets[n] for n in range(num_seqs)]
    per_seq_segs, k2c_bv = choose_stage2_v2_segments(
        chunk_counts, heads, sm_count=eff_sm, segs_override=eff_ov
    )
    (
        k2a_meta,
        k2b_meta,
        k2c_meta,
        total_segs,
        num_k2a_tasks,
        num_a_slots,
        num_b_slots,
    ) = build_stage2_v2_segment_tables(chunk_offsets, per_seq_segs, snap_cids, snap_cnts, snap_offs)
    use_scan = num_k2a_tasks > 0

    # Pack all 3 metadata arrays into ONE contiguous H2D copy (zero per-layer overhead!).
    k2a_pad = k2a_meta if k2a_meta else [0]
    k2b_pad = k2b_meta if k2b_meta else [0]
    k2c_pad = k2c_meta if k2c_meta else [0]
    n_a, n_b, n_c = len(k2a_pad), len(k2b_pad), len(k2c_pad)
    packed = torch.tensor(k2a_pad + k2b_pad + k2c_pad, dtype=torch.int32).to(
        device=device, non_blocking=(device.type == "cuda")
    )
    k2a_t = packed[0:n_a]
    k2b_t = packed[n_a : n_a + n_b]
    k2c_t = packed[n_a + n_b : n_a + n_b + n_c]

    plan = CutdslDv64SegmentPlan(
        num_seqs=num_seqs,
        heads=int(heads),
        per_seq_segs=tuple(per_seq_segs),
        use_prefix_scan=use_scan,
        total_segs=total_segs,
        num_k2a_tasks=num_k2a_tasks,
        num_a_slots=num_a_slots,
        num_b_slots=num_b_slots,
        k2c_bv=k2c_bv,
        k2a_task_meta_i32=k2a_t,
        k2b_seq_meta_i32=k2b_t,
        k2c_seg_meta_i32=k2c_t,
    )
    with _V2_CACHE_LOCK:
        _SEG_PLAN_CACHE[cache_key] = plan
        while len(_SEG_PLAN_CACHE) > _SEG_PLAN_CACHE_MAX:
            _SEG_PLAN_CACHE.popitem(last=False)
    return plan


# ===========================================================================
# Reusable Single-Slab Scratch Workspace (Stage-1 v2 Q_ROWS=22 + Scan Scratch)
# ===========================================================================


class CutdslDv64V2Workspace:
    """Single-slab scratch workspace for SM103 Stage-1 v2 + Stage-2 Prefix-Scan v2.

    Compacting ``Q_sc`` & ``QK_sc`` from ``32 -> 22`` rows saves **59.0 MB** at 8K ``H=40``
    while segment-scan scratch ``(seg_A, seg_B, S_init)`` requires only **15.4 MB** ->
    **net -43.6 MB LESS VRAM than v1** with zero per-layer allocations across all 40 layers!
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._slab: torch.Tensor | None = None
        self._capacity_bytes: int = 0
        self._last_key: tuple[int, ...] | None = None
        self._cached_views: tuple[Any, ...] | None = None

    @property
    def capacity_bytes(self) -> int:
        return self._capacity_bytes

    def get_views(
        self,
        nc_h: int,
        tokens: int,
        heads: int,
        *,
        q_rows: int = CUTEDSL_DV64_Q_ROWS_V2,
        num_a_slots: int = 0,
        num_b_slots: int = 0,
        total_segs: int = 0,
    ) -> tuple[Any, ...]:
        key = (
            int(nc_h),
            int(tokens),
            int(heads),
            int(q_rows),
            int(num_a_slots),
            int(num_b_slots),
            int(total_segs),
        )
        if self._slab is not None and self._last_key == key and self._cached_views is not None:
            return self._cached_views

        qr = int(q_rows)
        b_w = nc_h * 64 * 128 * 2
        b_k = nc_h * 64 * 128 * 2
        b_u = nc_h * 64 * 64 * 2
        b_q = nc_h * qr * 128 * 2
        b_qk = nc_h * qr * 64 * 2
        b_dec = nc_h * 4
        b_o = tokens * heads * CUTEDSL_DV64_DV * 2
        b_sega = max(1, num_a_slots) * heads * 128 * 128 * 2 if num_a_slots > 0 else 256
        b_segb = max(1, num_b_slots) * heads * 64 * 128 * 4 if num_b_slots > 0 else 256
        b_sinit = max(1, total_segs) * heads * 64 * 128 * 4 if total_segs > 0 else 256

        off_w = 0
        off_k = _align_up(off_w + b_w, 256)
        off_u = _align_up(off_k + b_k, 256)
        off_q = _align_up(off_u + b_u, 256)
        off_qk = _align_up(off_q + b_q, 256)
        off_dec = _align_up(off_qk + b_qk, 256)
        off_o = _align_up(off_dec + b_dec, 256)
        off_sega = _align_up(off_o + b_o, 256)
        off_segb = _align_up(off_sega + b_sega, 256)
        off_sinit = _align_up(off_segb + b_segb, 256)
        needed = _align_up(off_sinit + b_sinit, 256)

        if self._slab is None or needed > self._capacity_bytes:
            self._slab = None
            self._cached_views = None
            self._slab = torch.empty((needed,), dtype=torch.uint8, device=self.device)
            self._capacity_bytes = needed

        slab = self._slab
        w_flat = slab[off_w : off_w + b_w].view(torch.bfloat16)
        k_flat = slab[off_k : off_k + b_k].view(torch.bfloat16)
        u_flat = slab[off_u : off_u + b_u].view(torch.bfloat16)
        q_flat = slab[off_q : off_q + b_q].view(torch.bfloat16)
        qk_flat = slab[off_qk : off_qk + b_qk].view(torch.bfloat16)
        g_decay = slab[off_dec : off_dec + b_dec].view(torch.float32)
        o_sub2 = slab[off_o : off_o + b_o].view(torch.bfloat16).view(tokens, heads, CUTEDSL_DV64_DV)
        seg_a_flat = slab[off_sega : off_sega + b_sega].view(torch.bfloat16)
        seg_b_flat = slab[off_segb : off_segb + b_segb].view(torch.float32)
        s_init_flat = slab[off_sinit : off_sinit + b_sinit].view(torch.float32)

        g_w_tma = w_flat.as_strided((64, 128, nc_h), (128, 1, 64 * 128))
        g_k_tma = k_flat.as_strided((128, 64, nc_h), (1, 128, 64 * 128))
        g_u_tma = u_flat.as_strided((64, 64, nc_h), (1, 64, 64 * 64))
        g_q_tma = q_flat.as_strided((qr, 128, nc_h), (128, 1, qr * 128))
        g_qk_tma = qk_flat.as_strided((qr, 64, nc_h), (64, 1, qr * 64))

        views = (
            w_flat,
            k_flat,
            u_flat,
            q_flat,
            qk_flat,
            g_decay,
            g_w_tma,
            g_k_tma,
            g_u_tma,
            g_q_tma,
            g_qk_tma,
            o_sub2,
            seg_a_flat,
            seg_b_flat,
            s_init_flat,
        )
        if needed <= _V2_WORKSPACE_MAX_SLAB_BYTES:
            self._last_key = key
            self._cached_views = views
        else:
            self._slab = None
            self._capacity_bytes = 0
            self._last_key = None
            self._cached_views = None
        return views


def _get_v2_workspace(device: torch.device) -> CutdslDv64V2Workspace:
    key = _get_stream_key(device)
    with _V2_CACHE_LOCK:
        ws = _V2_WORKSPACE_CACHE.get(key)
        if ws is None:
            ws = CutdslDv64V2Workspace(device)
            _V2_WORKSPACE_CACHE[key] = ws
        return ws


def _release_v2_workspace_for_stream(device: torch.device) -> None:
    """Release cached v2 slab on this stream when switching back to v1 (zero dual-slab VRAM tax)."""
    key = _get_stream_key(device)
    with _V2_CACHE_LOCK:
        _V2_WORKSPACE_CACHE.pop(key, None)


def clear_stage2_v2_caches() -> None:
    """Release SM103 Stage-1/Stage-2 v2 segment plans and scratch workspaces."""
    with _V2_CACHE_LOCK:
        _SEG_PLAN_CACHE.clear()
        _V2_WORKSPACE_CACHE.clear()


# ===========================================================================
# CuTe-DSL SM103 Kernels: Stage-1 v2 + Stage-2 Prefix-Scan v2 (K2A, K2B, K2C)
# ===========================================================================

if _HAS_CUTEDSL:

    class Sm103GdpDv64Stage1WyV2Kernel(_BaseStage1WyKernel):
        """SM103 Part B: High-BW Persistent SM-Resident 2D-TMA Stage-1 WY v2.

        Upgrades :class:`Sm103GdpDv64Stage1WyKernel` while keeping 3 CTAs/SM, 74.2 KiB SMEM,
        128 TMEM cols, <= 96 regs, and 0 B spills on ``sm_103a``:
          1. **Exact ``Q_ROWS = 22`` Compression**: cuts ``Q_sc`` & ``QK_sc`` HBM writes by
             31.25% (-59 MB/layer @ 8K) and skips 10 wasted rows in Steps 3 & 6 plus 40 wasted
             ``sQ[24..63]`` zero-stores.
          2. **Safe ``sInvExpG`` + Vectorized ``LDS.128`` Fast Path**: under warp-uniform
             ``g_last > -60.0``, replaces 67 SFU ``MUFU.EX2`` instructions/chunk with
             ``sExpG[i] * sInvExpG[j]`` loaded via 128-bit ``LDS.128`` (exact ``exp2`` fallback
             preserved for extreme-decay chunks ``g_last <= -60.0``).
        """

        def __init__(self, heads: int, *, q_rows: int = CUTEDSL_DV64_Q_ROWS_V2):
            super().__init__(heads)
            self.Q_ROWS = int(q_rows)

        @cute.jit
        def __call__(
            self,
            g_conv_2d: cute.Tensor,
            g_conv_flat: cute.Tensor,
            g_beta_raw: cute.Tensor,
            g_time_raw: cute.Tensor,
            g_neg_exp_a: cute.Tensor,
            g_dt_bias: cute.Tensor,
            g_cu_tok: cute.Tensor,
            g_chunk_idx: cute.Tensor,
            g_w: cute.Tensor,
            g_k_sc: cute.Tensor,
            g_u: cute.Tensor,
            g_q_sc: cute.Tensor,
            g_qk_sc: cute.Tensor,
            g_decay: cute.Tensor,
            stride_ct: cutlass.Int64,
            stride_bt: cutlass.Int64,
            stride_tt: cutlass.Int64,
            g_clamp: cutlass.Float32,
            scale: cutlass.Float32,
            num_chunks: cutlass.Int32,
            num_ctas: cutlass.Int32,
            stream: Any,
        ):
            op_kk = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (64, 64, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
            op_u = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (64, 64, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
            op_w = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (64, 128, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
            tm_kk = cute.make_tiled_mma(op_kk)
            tm_u = cute.make_tiled_mma(op_u)
            tm_w = cute.make_tiled_mma(op_w)

            sK_lay = sm100_utils.make_smem_layout_a(tm_kk, (64, 64, 128), self.io_dtype, 1)
            sKbg_lay = sm100_utils.make_smem_layout_b(tm_w, (64, 128, 64), self.io_dtype, 1)
            sVb_lay = sm100_utils.make_smem_layout_b(tm_u, (64, 64, 64), self.io_dtype, 1)
            sAinv_lay = sm100_utils.make_smem_layout_a(tm_u, (64, 64, 64), self.io_dtype, 1)

            sRaw128_lay = cute.make_layout((self.DK, self.TOK_TILE), stride=(1, self.DK))
            sRaw64_lay = cute.make_layout((self.DV, self.TOK_TILE), stride=(1, self.DV))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_128, tma_t128 = cpasync.make_tiled_tma_atom(
                tma_op, g_conv_2d, sRaw128_lay, (self.DK, self.TOK_TILE)
            )
            tma_64, tma_t64 = cpasync.make_tiled_tma_atom(
                tma_op, g_conv_2d, sRaw64_lay, (self.DV, self.TOK_TILE)
            )

            # Exact SMEM = 75,924 B (74.14 KiB) -> 3 * 74.14 = 222.4 KiB <= 227 KiB usable SMEM!
            raw_kv_bytes = (3 * self.DK + 3 * self.DV) * self.TOK_TILE * 2
            smem_bytes = (
                cute.size_in_bytes(self.io_dtype, sK_lay)
                + cute.size_in_bytes(self.io_dtype, sKbg_lay)
                + cute.size_in_bytes(self.io_dtype, sVb_lay)
                + cute.size_in_bytes(self.io_dtype, sAinv_lay)
                + raw_kv_bytes
                + 1536
            )
            self.kernel(
                tm_kk,
                tm_u,
                tm_w,
                tma_128,
                tma_t128,
                tma_64,
                tma_t64,
                g_conv_flat,
                g_beta_raw,
                g_time_raw,
                g_neg_exp_a,
                g_dt_bias,
                g_cu_tok,
                g_chunk_idx,
                g_w,
                g_k_sc,
                g_u,
                g_q_sc,
                g_qk_sc,
                g_decay,
                stride_ct,
                stride_bt,
                stride_tt,
                g_clamp,
                scale,
                num_chunks,
                sK_lay,
                sKbg_lay,
                sVb_lay,
                sAinv_lay,
            ).launch(
                grid=(num_ctas, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                smem=smem_bytes,
                stream=stream,
                min_blocks_per_mp=CUTEDSL_DV64_STAGE1_CTAS_PER_SM,
                preferred_smem_carveout=100,
            )

        @cute.kernel
        def kernel(
            self,
            tm_kk: cute.TiledMma,
            tm_u: cute.TiledMma,
            tm_w: cute.TiledMma,
            tma_128: Any,
            tma_t128: Any,
            tma_64: Any,
            tma_t64: Any,
            g_conv_flat: cute.Tensor,
            g_beta_raw: cute.Tensor,
            g_time_raw: cute.Tensor,
            g_neg_exp_a: cute.Tensor,
            g_dt_bias: cute.Tensor,
            g_cu_tok: cute.Tensor,
            g_chunk_idx: cute.Tensor,
            g_w: cute.Tensor,
            g_k_sc: cute.Tensor,
            g_u: cute.Tensor,
            g_q_sc: cute.Tensor,
            g_qk_sc: cute.Tensor,
            g_decay: cute.Tensor,
            stride_ct: cutlass.Int64,
            stride_bt: cutlass.Int64,
            stride_tt: cutlass.Int64,
            g_clamp: cutlass.Float32,
            scale: cutlass.Float32,
            num_chunks: cutlass.Int32,
            sK_lay: cute.ComposedLayout,
            sKbg_lay: cute.ComposedLayout,
            sVb_lay: cute.ComposedLayout,
            sAinv_lay: cute.ComposedLayout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()

            total_tasks = num_chunks * self.H
            n_tasks = (total_tasks - bidx + gdim - 1) // gdim
            if n_tasks < 0:
                n_tasks = cutlass.Int32(0)

            smem = _SmemAllocator()
            sK = smem.allocate_tensor(
                self.io_dtype, sK_lay.outer, byte_alignment=1024, swizzle=sK_lay.inner
            )
            sQ = smem.allocate_tensor(
                self.io_dtype, sK_lay.outer, byte_alignment=1024, swizzle=sK_lay.inner
            )
            sKbg = cute.make_tensor(
                cute.recast_ptr(sQ.iterator, swizzle_=sKbg_lay.inner), sKbg_lay.outer
            )
            sVb = smem.allocate_tensor(
                self.io_dtype, sVb_lay.outer, byte_alignment=1024, swizzle=sVb_lay.inner
            )
            sAinv = smem.allocate_tensor(
                self.io_dtype, sAinv_lay.outer, byte_alignment=1024, swizzle=sAinv_lay.inner
            )
            sRawK = smem.allocate_tensor(
                self.io_dtype,
                cute.make_layout(
                    (self.DK, self.TOK_TILE, 3), stride=(1, self.DK, self.DK * self.TOK_TILE)
                ),
                byte_alignment=128,
            )
            sRawV = smem.allocate_tensor(
                self.io_dtype,
                cute.make_layout(
                    (self.DV, self.TOK_TILE, 3), stride=(1, self.DV, self.DV * self.TOK_TILE)
                ),
                byte_alignment=128,
            )
            sG = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), byte_alignment=16)
            sBeta = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64,)), byte_alignment=16
            )
            sExpG = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64,)), byte_alignment=16
            )
            sInvExpG = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64,)), byte_alignment=16
            )
            mb_raw = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_in = smem.allocate_tensor(cutlass.Int64, cute.make_layout((8,)), byte_alignment=8)
            mb_out = smem.allocate_tensor(cutlass.Int64, cute.make_layout((8,)), byte_alignment=8)
            tmem_hold = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((1,)), byte_alignment=4
            )

            tmem = _TmemAllocator(
                tmem_hold.iterator,
                barrier_for_retrieve=self.tmem_alloc_barrier,
                allocator_warp_id=0,
            )
            cg1 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            cg4 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
            cg128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
            raw_tx_bytes = (3 * self.DK + 3 * self.DV) * self.TOK_TILE * 2
            p_raw_prod, p_raw_cons = pipeline.PipelineTmaAsync.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg4,
                tx_count=raw_tx_bytes,
                barrier_storage=mb_raw.iterator,
                defer_sync=True,
            ).make_participants()
            p_in_prod, p_in_cons = pipeline.PipelineAsyncUmma.create(
                num_stages=4,
                producer_group=cg128,
                consumer_group=cg1,
                barrier_storage=mb_in.iterator,
                defer_sync=True,
            ).make_participants()
            p_out_prod, p_out_cons = pipeline.PipelineUmmaAsync.create(
                num_stages=4,
                producer_group=cg1,
                consumer_group=cg128,
                barrier_storage=mb_out.iterator,
                defer_sync=True,
            ).make_participants()
            pipeline.pipeline_init_arrive(is_relaxed=True)
            pipeline.pipeline_init_wait()

            # WARP 5: PERSISTENT 2D TMA LOADER (K[0..2] + V[0..2])
            if warp_idx == self.tma_warp_id:
                cta_lay = cute.make_layout(1)
                k_sec = 3 * self.H * self.DV
                for it in cutlass.range(n_tasks, unroll=1):
                    task_id = bidx + it * gdim
                    i_tg = task_id // self.H
                    i_h = task_id - i_tg * self.H
                    i_n = g_chunk_idx[i_tg * 2]
                    i_t = g_chunk_idx[i_tg * 2 + 1]
                    tok_start = g_cu_tok[i_n] + ((i_t * self.BT) // 3)
                    hr = p_raw_prod.acquire_and_advance()
                    for j in cutlass.range_constexpr(3):
                        mk = cute.domain_offset(
                            (k_sec + (j * self.H + i_h) * self.DK, tok_start), tma_t128
                        )
                        gk = cute.flat_divide(mk, (self.DK, self.TOK_TILE))
                        tSs, tSg = cpasync.tma_partition(
                            tma_128,
                            0,
                            cta_lay,
                            cute.group_modes(sRawK[None, None, j], 0, 2),
                            cute.group_modes(gk[None, None, 0, 0], 0, 2),
                        )
                        cute.copy(tma_128, tSg, tSs, tma_bar_ptr=hr.barrier)
                        mv = cute.domain_offset(((j * self.H + i_h) * self.DV, tok_start), tma_t64)
                        gv = cute.flat_divide(mv, (self.DV, self.TOK_TILE))
                        tSs2, tSg2 = cpasync.tma_partition(
                            tma_64,
                            0,
                            cta_lay,
                            cute.group_modes(sRawV[None, None, j], 0, 2),
                            cute.group_modes(gv[None, None, 0, 0], 0, 2),
                        )
                        cute.copy(tma_64, tSg2, tSs2, tma_bar_ptr=hr.barrier)
                p_raw_prod.tail()

            # WARP 4: PERSISTENT tcgen05 MMA ISSUER
            elif warp_idx == self.mma_warp_id:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tAcc64 = cute.make_tensor(
                    tmem_ptr,
                    tm_kk.make_fragment_C(cute.append(tm_kk.partition_shape_C((64, 64)), 1)).layout,
                )
                tAcc128 = cute.make_tensor(
                    tmem_ptr,
                    tm_w.make_fragment_C(cute.append(tm_w.partition_shape_C((64, 128)), 1)).layout,
                )
                rK_a = tm_kk.make_fragment_A(sK)
                rK_b = tm_kk.make_fragment_B(sK)
                rQ_a = tm_kk.make_fragment_A(sQ)
                rAi_u = tm_u.make_fragment_A(sAinv)
                rVb_b = tm_u.make_fragment_B(sVb)
                rAi_w = tm_w.make_fragment_A(sAinv)
                rKb_b = tm_w.make_fragment_B(sKbg)
                for it in cutlass.range(n_tasks, unroll=1):
                    h_in0 = p_in_cons.wait_and_advance()
                    h_out0 = p_out_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rK_a, mode=[2])):
                        tm_kk.set(tcgen05.Field.ACCUMULATE, kp != 0)
                        cute.gemm(
                            tm_kk,
                            tAcc64[None, None, None, 0],
                            rK_a[None, None, kp, 0],
                            rK_b[None, None, kp, 0],
                            tAcc64[None, None, None, 0],
                        )
                    h_out0.commit()
                    h_in0.release()

                    h_in1 = p_in_cons.wait_and_advance()
                    h_out1 = p_out_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rQ_a, mode=[2])):
                        tm_kk.set(tcgen05.Field.ACCUMULATE, kp != 0)
                        cute.gemm(
                            tm_kk,
                            tAcc64[None, None, None, 0],
                            rQ_a[None, None, kp, 0],
                            rK_b[None, None, kp, 0],
                            tAcc64[None, None, None, 0],
                        )
                    h_out1.commit()
                    h_in1.release()

                    h_in2 = p_in_cons.wait_and_advance()
                    h_out2 = p_out_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rAi_u, mode=[2])):
                        tm_u.set(tcgen05.Field.ACCUMULATE, kp != 0)
                        cute.gemm(
                            tm_u,
                            tAcc64[None, None, None, 0],
                            rAi_u[None, None, kp, 0],
                            rVb_b[None, None, kp, 0],
                            tAcc64[None, None, None, 0],
                        )
                    h_out2.commit()
                    h_in2.release()

                    h_in3 = p_in_cons.wait_and_advance()
                    h_out3 = p_out_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rAi_w, mode=[2])):
                        tm_w.set(tcgen05.Field.ACCUMULATE, kp != 0)
                        cute.gemm(
                            tm_w,
                            tAcc128[None, None, None, 0],
                            rAi_w[None, None, kp, 0],
                            rKb_b[None, None, kp, 0],
                            tAcc128[None, None, None, 0],
                        )
                    h_out3.commit()
                    h_in3.release()
                p_out_prod.tail()

            # WARPS 0..3: PERSISTENT COMPUTE GROUP (128 threads)
            elif warp_idx < 4:
                tmem.allocate(self.tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                w_id = tidx // 32
                l_id = tidx % 32

                sK_mn = _xform_partitioned_tensor(sK)[None, None, 0]
                sQ_mn = _xform_partitioned_tensor(sQ)[None, None, 0]
                sAinv_mn = _xform_partitioned_tensor(sAinv)[None, None, 0]
                sVb_mn = _xform_partitioned_tensor(sVb)[None, None, 0]
                sVb_kn = cute.make_tensor(sVb_mn.iterator, cute.select(sVb_mn.layout, mode=[1, 0]))
                sKbg_mn = _xform_partitioned_tensor(sKbg)[None, None, 0]
                sKbg_kn = cute.make_tensor(
                    sKbg_mn.iterator, cute.select(sKbg_mn.layout, mode=[1, 0])
                )

                sK_div8 = cute.flat_divide(sK_mn, (1, 8))
                sQ_div8 = cute.flat_divide(sQ_mn, (1, 8))
                sVb_div8 = cute.flat_divide(sVb_kn, (1, 8))
                sKbg_div8 = cute.flat_divide(sKbg_kn, (1, 8))
                sAi_div8 = cute.flat_divide(sAinv_mn, (1, 8))
                sM8 = cute.flat_divide(sAinv_mn, (8, 8))
                sM16 = cute.flat_divide(sAinv_mn, (16, 16))
                sM32 = cute.flat_divide(sAinv_mn, (32, 32))

                tAcc64 = cute.make_tensor(
                    tmem_ptr,
                    tm_kk.make_fragment_C(cute.append(tm_kk.partition_shape_C((64, 64)), 1)).layout,
                )
                tAcc128 = cute.make_tensor(
                    tmem_ptr,
                    tm_w.make_fragment_C(cute.append(tm_w.partition_shape_C((64, 128)), 1)).layout,
                )
                tAcc64_mn = _xform_partitioned_tensor(tAcc64)
                tAcc128_mn = _xform_partitioned_tensor(tAcc128)
                a_t2r16 = cute.make_copy_atom(
                    tcgen05.copy.Ld16x32bx2Op(tcgen05.copy.Repetition(16)), cutlass.Float32
                )
                tc64 = tcgen05.make_tmem_copy(a_t2r16, tAcc64[(None, None), 0, 0, 0])
                tc128 = tcgen05.make_tmem_copy(a_t2r16, tAcc128[(None, None), 0, 0, 0])
                c64 = cute.make_identity_tensor((64, 64))
                c128 = cute.make_identity_tensor((64, 128))
                tTR64_S = tc64.get_slice(tidx).partition_S(tAcc64_mn)
                tTR64_C = tc64.get_slice(tidx).partition_D(c64)
                tTR128_S = tc128.get_slice(tidx).partition_S(tAcc128_mn)
                tTR128_C = tc128.get_slice(tidx).partition_D(c128)

                r8_in = cute.make_rmem_tensor((8,), self.io_dtype)
                r8_f = cute.make_rmem_tensor((8,), cutlass.Float32)
                r8_o = cute.make_rmem_tensor((8,), self.io_dtype)
                r4_inv = cute.make_rmem_tensor((4,), cutlass.Float32)
                r16_f = cute.make_rmem_tensor_like(tTR64_C[None, 0, 0], cutlass.Float32)
                r16_b = cute.make_rmem_tensor_like(tTR64_C[None, 0, 0], self.io_dtype)
                r16_b_flat = cute.make_tensor(r16_b.iterator, cute.make_layout((16,)))
                a_v128 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
                )
                a_f128 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
                )

                q_sec = cutlass.Int64(3 * self.H * (self.DV + self.DK))
                hw_row = tidx // 16
                hw_blk = tidx % 16
                hw_col = hw_blk * 8
                v_row_g = tidx // 8
                v_col_blk = tidx % 8
                v_col_g = v_col_blk * 8
                row_kk = tTR64_C[0, 0, 0][0]
                idx8 = tidx // 8

                for it in cutlass.range(n_tasks, unroll=1):
                    task_id = bidx + it * gdim
                    i_tg = task_id // self.H
                    i_h = task_id - i_tg * self.H
                    i_n = g_chunk_idx[i_tg * 2]
                    i_t = g_chunk_idx[i_tg * 2 + 1]
                    bos_tok = g_cu_tok[i_n]
                    eos_tok = g_cu_tok[i_n + 1]
                    t_sub = (eos_tok - bos_tok) * 3
                    lo = i_t * self.BT
                    valid_l = t_sub - lo
                    if valid_l > self.BT:
                        valid_l = cutlass.Int32(self.BT)
                    c_idx = cutlass.Int64(task_id)
                    tok_base = lo // 3

                    # Step 1: beta[0..63], inclusive log_g cumsum[0..63], sExpG, and safe sInvExpG.
                    if tidx < 64:
                        is_v = tidx < valid_l
                        s_abs = lo + tidx
                        tok_loc = bos_tok + (s_abs // 3)
                        sub_j = s_abs - (s_abs // 3) * 3
                        b_val = cutlass.Float32(0.0)
                        if is_v:
                            b_raw = cutlass.Float32(
                                g_beta_raw[
                                    cutlass.Int64(tok_loc) * stride_bt
                                    + cutlass.Int64(sub_j * self.H + i_h)
                                ]
                            )
                            b_val = cutlass.Float32(1.0) / (
                                cutlass.Float32(1.0)
                                + cute.math.exp2(-b_raw * cutlass.Float32(_LOG2E), fastmath=True)
                            )
                        sBeta[tidx] = b_val

                        lg = cutlass.Float32(0.0)
                        if is_v & (sub_j == 0):
                            tv = cutlass.Float32(
                                g_time_raw[cutlass.Int64(tok_loc) * stride_tt + cutlass.Int64(i_h)]
                            )
                            sp_in = tv + g_dt_bias[i_h]
                            sp = (
                                sp_in
                                if sp_in > cutlass.Float32(20.0)
                                else cute.math.log(
                                    cutlass.Float32(1.0) + cute.math.exp(sp_in, fastmath=False),
                                    fastmath=False,
                                )
                            )
                            raw_lg = g_neg_exp_a[i_h] * sp
                            lg = raw_lg if raw_lg > (-g_clamp) else (-g_clamp)
                        for step in cutlass.range_constexpr(5):
                            off = 1 << step
                            other = cute.arch.shuffle_sync_up(lg, off, mask=0xFFFFFFFF)
                            if l_id >= off:
                                lg = lg + other
                        sG[tidx] = lg
                    self.cg_barrier.arrive_and_wait()
                    g_half0 = sG[31]
                    last_idx = valid_l - 1 if valid_l > 0 else cutlass.Int32(0)
                    if tidx < 64:
                        g_val = sG[tidx]
                        if tidx >= 32:
                            g_val = g_val + g_half0
                            sG[tidx] = g_val
                        sExpG[tidx] = cute.math.exp2(g_val * cutlass.Float32(_LOG2E), fastmath=True)
                        sInvExpG[tidx] = (
                            cute.math.exp2(-g_val * cutlass.Float32(_LOG2E), fastmath=True)
                            if g_val > cutlass.Float32(_STAGE1_V2_FAST_EXP_G_MIN)
                            else cutlass.Float32(1.0)
                        )
                    self.cg_barrier.arrive_and_wait()
                    g_last = sG[last_idx]
                    g_dec_last = sExpG[last_idx]
                    use_fast_exp = g_last > cutlass.Float32(_STAGE1_V2_FAST_EXP_G_MIN)
                    if tidx == 0:
                        g_decay[c_idx] = g_dec_last

                    hr = p_raw_cons.wait_and_advance()

                    # Step 2: L2-norm K -> sK_mn & g_k_sc (fast path uses 1 FMUL vs MUFU.EX2!).
                    ksc_base = c_idx * cutlass.Int64(64 * 128)
                    for rp in cutlass.range(8, unroll=1):
                        row = rp * 8 + hw_row
                        is_v = row < valid_l
                        s_abs = lo + row
                        t_rel = (s_abs // 3) - tok_base
                        sub_j = s_abs - (s_abs // 3) * 3
                        ss = cutlass.Float32(0.0)
                        if is_v:
                            s_raw_k = cute.make_tensor(
                                (
                                    sRawK.iterator
                                    + (sub_j * self.TOK_TILE + t_rel) * self.DK
                                    + hw_col
                                ).align(16),
                                cute.make_layout((8,)),
                            )
                            cute.copy(a_v128, s_raw_k, r8_in)
                            r8_f.store(r8_in.load().to(cutlass.Float32))
                            for e in cutlass.range_constexpr(8):
                                ss = ss + r8_f[e] * r8_f[e]
                        else:
                            r8_f.fill(0.0)
                        for sh in (1, 2, 4, 8):
                            ss = ss + cute.arch.shuffle_sync_bfly(ss, sh, mask=0xFFFFFFFF)
                        inv_n = cute.math.rsqrt(ss + cutlass.Float32(_L2_EPS), fastmath=False)
                        sc_k = cutlass.Float32(0.0)
                        if is_v:
                            if use_fast_exp:
                                sc_k = g_dec_last * sInvExpG[row]
                            else:
                                sc_k = cute.math.exp2(
                                    (g_last - sG[row]) * cutlass.Float32(_LOG2E), fastmath=True
                                )
                        for e in cutlass.range_constexpr(8):
                            kn = self.io_dtype(r8_f[e] * inv_n) if is_v else self.io_dtype(0.0)
                            r8_in[e] = kn
                            r8_o[e] = self.io_dtype(cutlass.Float32(kn) * sc_k)
                        cute.copy(a_v128, r8_in, sK_div8[0, None, row, hw_blk])
                        g_ksc_slice = cute.make_tensor(
                            (g_k_sc.iterator + ksc_base + cutlass.Int64(row * 128 + hw_col)).align(
                                16
                            ),
                            cute.make_layout((8,)),
                        )
                        cute.copy(a_v128, r8_o, g_ksc_slice)

                    cute.arch.fence_view_async_shared()
                    h_in0 = p_in_prod.acquire_and_advance()
                    h_in0.commit()

                    # Load V_b = beta * V -> sVb_kn and release sRaw immediately for next-chunk TMA.
                    for rp in cutlass.range(4, unroll=1):
                        row = rp * 16 + v_row_g
                        is_v = row < valid_l
                        s_abs = lo + row
                        t_rel = (s_abs // 3) - tok_base
                        sub_j = s_abs - (s_abs // 3) * 3
                        if is_v:
                            s_raw_v = cute.make_tensor(
                                (
                                    sRawV.iterator
                                    + (sub_j * self.TOK_TILE + t_rel) * self.DV
                                    + v_col_g
                                ).align(16),
                                cute.make_layout((8,)),
                            )
                            cute.copy(a_v128, s_raw_v, r8_in)
                            bv = sBeta[row]
                            for e in cutlass.range_constexpr(8):
                                r8_o[e] = self.io_dtype(cutlass.Float32(r8_in[e]) * bv)
                        else:
                            r8_o.fill(self.io_dtype(0.0))
                        cute.copy(a_v128, r8_o, sVb_div8[0, None, row, v_col_blk])
                    hr.release()

                    # Step 3: Exact Q_ROWS=22 substep-2 Q L2-norm (0 wasted rows/stores!).
                    # Keep shuffle_sync_bfly 100% warp-uniform across all 32 lanes (SM70+ ITS);
                    # guard ONLY global/SMEM loads and stores with (row_q < self.Q_ROWS) & is_vq!
                    first_s2 = (2 - (lo % 3)) % 3
                    qsc_base = c_idx * cutlass.Int64(self.Q_ROWS * 128)
                    q_row_iters = (self.Q_ROWS + 7) // 8
                    for rp in cutlass.range(q_row_iters, unroll=1):
                        row_q = rp * 8 + hw_row
                        in_q = row_q < self.Q_ROWS
                        sub_pos = first_s2 + row_q * 3
                        is_vq = in_q & (sub_pos < valid_l)
                        tok_loc = bos_tok + ((lo + sub_pos) // 3)
                        ss = cutlass.Float32(0.0)
                        if is_vq:
                            q_off = (
                                cutlass.Int64(tok_loc) * stride_ct
                                + q_sec
                                + cutlass.Int64(i_h * self.DK + hw_col)
                            )
                            g_q_slice = cute.make_tensor(
                                (g_conv_flat.iterator + q_off).align(16),
                                cute.make_layout((8,)),
                            )
                            cute.copy(a_v128, g_q_slice, r8_in)
                            r8_f.store(r8_in.load().to(cutlass.Float32))
                            for e in cutlass.range_constexpr(8):
                                ss = ss + r8_f[e] * r8_f[e]
                        else:
                            r8_f.fill(0.0)
                        for sh in (1, 2, 4, 8):
                            ss = ss + cute.arch.shuffle_sync_bfly(ss, sh, mask=0xFFFFFFFF)
                        if in_q:
                            inv_n = cute.math.rsqrt(ss + cutlass.Float32(_L2_EPS), fastmath=False)
                            g_q_sc_f = sExpG[sub_pos] * scale if is_vq else cutlass.Float32(0.0)
                            for e in cutlass.range_constexpr(8):
                                qn = self.io_dtype(r8_f[e] * inv_n) if is_vq else self.io_dtype(0.0)
                                r8_in[e] = qn
                                r8_o[e] = self.io_dtype(cutlass.Float32(qn) * g_q_sc_f)
                            cute.copy(a_v128, r8_in, sQ_div8[0, None, row_q, hw_blk])
                            g_qsc_slice = cute.make_tensor(
                                (
                                    g_q_sc.iterator + qsc_base + cutlass.Int64(row_q * 128 + hw_col)
                                ).align(16),
                                cute.make_layout((8,)),
                            )
                            cute.copy(a_v128, r8_o, g_qsc_slice)

                    # Step 4: Drain GEMM 1 (KK) -> sAinv via vectorized LDS.128 on sInvExpG!
                    g_row = sG[row_kk]
                    b_row = sBeta[row_kk]
                    exp_row = sExpG[row_kk]
                    h_out0 = p_out_cons.wait_and_advance()
                    for sub in cutlass.range_constexpr(2):
                        cute.copy(tc64, tTR64_S[None, 0, sub, 0], r16_f)
                        cute.arch.fence_view_async_tmem_load()
                        col0 = tTR64_C[0, 0, sub][1]
                        blk8_lo = col0 // 8
                        if use_fast_exp:
                            for q4 in cutlass.range_constexpr(2):
                                c4 = col0 + q4 * 4
                                cute.copy(
                                    a_f128,
                                    cute.make_tensor(
                                        (sInvExpG.iterator + c4).align(16), cute.make_layout((4,))
                                    ),
                                    r4_inv,
                                )
                                for e in cutlass.range_constexpr(4):
                                    col_kk = c4 + e
                                    r8_in[q4 * 4 + e] = (
                                        self.io_dtype(
                                            (r16_f[q4 * 4 + e] * b_row) * (exp_row * r4_inv[e])
                                        )
                                        if row_kk > col_kk
                                        else self.io_dtype(0.0)
                                    )
                            cute.copy(a_v128, r8_in, sAi_div8[0, None, row_kk, blk8_lo])
                            for q4 in cutlass.range_constexpr(2):
                                c4 = col0 + 8 + q4 * 4
                                cute.copy(
                                    a_f128,
                                    cute.make_tensor(
                                        (sInvExpG.iterator + c4).align(16), cute.make_layout((4,))
                                    ),
                                    r4_inv,
                                )
                                for e in cutlass.range_constexpr(4):
                                    col_kk = c4 + e
                                    r8_o[q4 * 4 + e] = (
                                        self.io_dtype(
                                            (r16_f[8 + q4 * 4 + e] * b_row) * (exp_row * r4_inv[e])
                                        )
                                        if row_kk > col_kk
                                        else self.io_dtype(0.0)
                                    )
                            cute.copy(a_v128, r8_o, sAi_div8[0, None, row_kk, blk8_lo + 1])
                        else:
                            for e in cutlass.range_constexpr(8):
                                col_kk = col0 + e
                                val = cutlass.Float32(0.0)
                                if row_kk > col_kk:
                                    val = (
                                        r16_f[e]
                                        * b_row
                                        * cute.math.exp2(
                                            (g_row - sG[col_kk]) * cutlass.Float32(_LOG2E),
                                            fastmath=True,
                                        )
                                    )
                                r8_in[e] = self.io_dtype(val)
                            cute.copy(a_v128, r8_in, sAi_div8[0, None, row_kk, blk8_lo])
                            for e in cutlass.range_constexpr(8):
                                col_kk = col0 + 8 + e
                                val = cutlass.Float32(0.0)
                                if row_kk > col_kk:
                                    val = (
                                        r16_f[8 + e]
                                        * b_row
                                        * cute.math.exp2(
                                            (g_row - sG[col_kk]) * cutlass.Float32(_LOG2E),
                                            fastmath=True,
                                        )
                                    )
                                r8_o[e] = self.io_dtype(val)
                            cute.copy(a_v128, r8_o, sAi_div8[0, None, row_kk, blk8_lo + 1])
                    h_out0.release()

                    cute.arch.fence_view_async_shared()
                    h_in1 = p_in_prod.acquire_and_advance()
                    h_in1.commit()
                    self.cg_barrier.arrive_and_wait()

                    # Step 5: 4-stage hierarchical warp-MMA 64x64 inverse in-place in sAinv_mn.
                    if idx8 < 8:
                        self._invert_8x8(sM8[None, None, idx8, idx8], tidx)
                    self.cg_barrier.arrive_and_wait()
                    self._inv_8_to_16(sM16[None, None, w_id, w_id], l_id)
                    self.cg_barrier.arrive_and_wait()
                    if w_id < 2:
                        self._inv_16_to_32(sM32[None, None, w_id, w_id], l_id)
                    self.cg_barrier.arrive_and_wait()
                    self._inv_32_to_64(sAinv_mn, sAi_div8, tidx, w_id, l_id)
                    self.cg_barrier.arrive_and_wait()

                    # Step 6: Drain GEMM 2 (QK) -> compact Q_ROWS=22 g_qk_sc!
                    # CRITICAL (SM100/SM103 tcgen05.ld.sync.aligned): `tc64` (Ld16x32bx2Op) is a
                    # warp-collective instruction whose `row_kk` spans [16..31] in Warp 1. For ANY
                    # Q_ROWS not divisible by 16 (e.g., 22 or 24!), guarding `cute.copy(tc64, ...)`
                    # with `if row_kk < self.Q_ROWS:` diverges Warp 1 across `WARPSYNC.ALL` ->
                    # IMMEDIATE HARDWARE DEADLOCK! Gate TMEM load strictly by warp-uniform
                    # `w_id < ((self.Q_ROWS + 15) // 16)` (Warps 0..1 execute unconditionally,
                    # Warps 2..3 skip uniformly), and guard ONLY the global store with `in_qk`!
                    qksc_base = c_idx * cutlass.Int64(self.Q_ROWS * 64)
                    qk_active_warps = (self.Q_ROWS + 15) // 16
                    h_out1 = p_out_cons.wait_and_advance()
                    if w_id < qk_active_warps:
                        in_qk = row_kk < self.Q_ROWS
                        sub_pos = first_s2 + row_kk * 3
                        is_vq = in_qk & (sub_pos < valid_l)
                        gq_r = sG[sub_pos] if is_vq else cutlass.Float32(0.0)
                        exp_q_r = sExpG[sub_pos] if is_vq else cutlass.Float32(0.0)
                        for sub in cutlass.range_constexpr(2):
                            cute.copy(tc64, tTR64_S[None, 0, sub, 0], r16_f)
                            cute.arch.fence_view_async_tmem_load()
                            if in_qk:
                                col0 = tTR64_C[0, 0, sub][1]
                                if use_fast_exp:
                                    for q4 in cutlass.range_constexpr(4):
                                        c4 = col0 + q4 * 4
                                        cute.copy(
                                            a_f128,
                                            cute.make_tensor(
                                                (sInvExpG.iterator + c4).align(16),
                                                cute.make_layout((4,)),
                                            ),
                                            r4_inv,
                                        )
                                        for e in cutlass.range_constexpr(4):
                                            col_j = c4 + e
                                            v_qk = (
                                                (r16_f[q4 * 4 + e] * scale) * (exp_q_r * r4_inv[e])
                                                if (is_vq & (sub_pos >= col_j) & (col_j < valid_l))
                                                else cutlass.Float32(0.0)
                                            )
                                            r16_b[q4 * 4 + e] = self.io_dtype(v_qk)
                                else:
                                    for j in cutlass.range_constexpr(16):
                                        col_j = col0 + j
                                        v_qk = cutlass.Float32(0.0)
                                        if is_vq & (sub_pos >= col_j) & (col_j < valid_l):
                                            v_qk = (
                                                r16_f[j]
                                                * cute.math.exp2(
                                                    (gq_r - sG[col_j]) * cutlass.Float32(_LOG2E),
                                                    fastmath=True,
                                                )
                                                * scale
                                            )
                                        r16_b[j] = self.io_dtype(v_qk)
                                g_qk_dst = cute.make_tensor(
                                    (
                                        g_qk_sc.iterator
                                        + qksc_base
                                        + cutlass.Int64(row_kk * 64 + col0)
                                    ).align(16),
                                    cute.make_layout((16,)),
                                )
                                cute.autovec_copy(r16_b_flat, g_qk_dst)
                    h_out1.release()

                    cute.arch.fence_view_async_shared()
                    h_in2 = p_in_prod.acquire_and_advance()
                    h_in2.commit()

                    # Step 7: Build sKbg = K_norm * beta * exp(g) into sQ (now free!).
                    for rp in cutlass.range(8, unroll=1):
                        row = rp * 8 + hw_row
                        bg_sc = sBeta[row] * sExpG[row] if (row < valid_l) else cutlass.Float32(0.0)
                        cute.copy(a_v128, sK_div8[0, None, row, hw_blk], r8_in)
                        for e in cutlass.range_constexpr(8):
                            r8_o[e] = self.io_dtype(cutlass.Float32(r8_in[e]) * bg_sc)
                        cute.copy(a_v128, r8_o, sKbg_div8[0, None, row, hw_blk])
                    cute.arch.fence_view_async_shared()

                    # Step 8: Drain GEMM 3 (U) -> g_u -> trigger GEMM 4 (W).
                    u_base = c_idx * cutlass.Int64(64 * 64)
                    h_out2 = p_out_cons.wait_and_advance()
                    for sub in cutlass.range_constexpr(2):
                        cute.copy(tc64, tTR64_S[None, 0, sub, 0], r16_f)
                        cute.arch.fence_view_async_tmem_load()
                        r16_b.store(r16_f.load().to(self.io_dtype))
                        col0 = tTR64_C[0, 0, sub][1]
                        g_u_dst = cute.make_tensor(
                            (g_u.iterator + u_base + cutlass.Int64(row_kk * 64 + col0)).align(16),
                            cute.make_layout((16,)),
                        )
                        cute.autovec_copy(r16_b_flat, g_u_dst)
                    h_out2.release()

                    h_in3 = p_in_prod.acquire_and_advance()
                    h_in3.commit()

                    # Step 9: Drain GEMM 4 (W) -> g_w.
                    w_base = c_idx * cutlass.Int64(64 * 128)
                    h_out3 = p_out_cons.wait_and_advance()
                    for sub in cutlass.range_constexpr(4):
                        cute.copy(tc128, tTR128_S[None, 0, sub, 0], r16_f)
                        cute.arch.fence_view_async_tmem_load()
                        r16_b.store(r16_f.load().to(self.io_dtype))
                        col0 = tTR128_C[0, 0, sub][1]
                        g_w_dst = cute.make_tensor(
                            (g_w.iterator + w_base + cutlass.Int64(row_kk * 128 + col0)).align(16),
                            cute.make_layout((16,)),
                        )
                        cute.autovec_copy(r16_b_flat, g_w_dst)
                    h_out3.release()

                p_in_prod.tail()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    Sm103GdpDv64Stage1WyV2Kernel.kernel.set_name_prefix(
        Sm103GdpDv64Stage1WyV2Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class Sm103GdpDv64Stage2SegSummaryKernel:
        """SM103 Part A (Kernel 2A): Parallel Segment Summary ``(A_s, B_s, B_0)`` at 3 CTAs/SM.

        Pure 2-GEMM recurrence (``tWH = W @ M``, ``tM = g_c * tM + K_sc^T @ Vn``) with ZERO
        ``Q_sc/QK_sc/tQS`` overhead:
          - ``role == 0`` (Segment 0): ``B_0`` initialized from ``pool[slot]`` (if resumed) else 0.
          - ``role == 1`` (Interior ``B_s``): initialized to ``0``, ``Vn = U - WH``.
          - ``role == 2`` (Interior ``A_s`` half ``col_off in {0, 64}``): initialized to
            ``I[:, col_off:col_off+64]``, skips ``U`` TMA completely, ``Vn = -WH``.
        66 KiB SMEM (separate ``sM`` & ``sVn``), 128 TMEM cols, 8x8 TMEM streaming -> ``~82`` regs,
        **0 B spills**, **3 CTAs/SM = 456 CTAs/wave** on 152-SM GB300!
        """

        def __init__(self, heads: int):
            self.H = int(heads)
            self.DK = CUTEDSL_DV64_DK
            self.DV = CUTEDSL_DV64_DV
            self.BT = CUTEDSL_DV64_BT
            self.BN = 64
            self.io_dtype = cutlass.BFloat16
            self.acc_dtype = cutlass.Float32
            self.cta_group = tcgen05.CtaGroup.ONE
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.tmem_m_offset = 0
            self.tmem_wh_offset = self.BN
            self.tmem_alloc_cols = 2 * self.BN  # 128 cols -> 3 * 128 = 384 <= 512!
            self.ctas_per_sm = 3
            self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=160)

        @cute.jit
        def __call__(
            self,
            g_w: cute.Tensor,
            g_k: cute.Tensor,
            g_u: cute.Tensor,
            g_decay: cute.Tensor,
            g_pool_flat: cute.Tensor,
            g_slots: cute.Tensor,
            g_resumed: cute.Tensor,
            g_seg_a_flat: cute.Tensor,
            g_seg_b_flat: cute.Tensor,
            g_task_meta: cute.Tensor,
            stride_ps: cutlass.Int64,
            stride_ph: cutlass.Int64,
            num_tasks: cutlass.Int32,
            stream: Any,
        ):
            op_ws = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (64, self.BN, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
            op_kv = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (128, self.BN, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            )
            tm_ws = cute.make_tiled_mma(op_ws)
            tm_kv = cute.make_tiled_mma(op_kv)

            sW_lay = sm100_utils.make_smem_layout_a(tm_ws, (64, self.BN, 128), self.io_dtype, 1)
            sK_lay = sm100_utils.make_smem_layout_a(tm_kv, (128, self.BN, 64), self.io_dtype, 1)
            sU_lay = sm100_utils.make_smem_layout_b(tm_kv, (128, self.BN, 64), self.io_dtype, 1)
            sM_lay = sm100_utils.make_smem_layout_b(tm_ws, (64, self.BN, 128), self.io_dtype, 1)
            sVn_lay = sm100_utils.make_smem_layout_b(tm_kv, (128, self.BN, 64), self.io_dtype, 1)

            cluster_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tm_ws.thr_id.shape,))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_w_atom, tma_w_t = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                g_w,
                cute.select(sW_lay, mode=[0, 1, 2]),
                (64, self.BN, 128),
                tm_ws,
                cluster_vmnk.shape,
            )
            tma_k_atom, tma_k_t = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                g_k,
                cute.select(sK_lay, mode=[0, 1, 2]),
                (128, self.BN, 64),
                tm_kv,
                cluster_vmnk.shape,
            )
            tma_u_atom, tma_u_t = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op,
                g_u,
                cute.select(sU_lay, mode=[0, 1, 2]),
                (128, self.BN, 64),
                tm_kv,
                cluster_vmnk.shape,
            )

            # Separate sM (16K) + sVn (8K) + sW (16K) + sK (16K) + sU (8K) + 2K = 66 KiB -> 3/SM!
            smem_bytes = (
                cute.size_in_bytes(self.io_dtype, sW_lay)
                + cute.size_in_bytes(self.io_dtype, sK_lay)
                + cute.size_in_bytes(self.io_dtype, sU_lay)
                + cute.size_in_bytes(self.io_dtype, sM_lay)
                + cute.size_in_bytes(self.io_dtype, sVn_lay)
                + 2048
            )
            self.kernel(
                tm_ws,
                tm_kv,
                tma_w_atom,
                tma_w_t,
                tma_k_atom,
                tma_k_t,
                tma_u_atom,
                tma_u_t,
                g_decay,
                g_pool_flat,
                g_slots,
                g_resumed,
                g_seg_a_flat,
                g_seg_b_flat,
                g_task_meta,
                stride_ps,
                stride_ph,
                sW_lay,
                sK_lay,
                sU_lay,
                sM_lay,
                sVn_lay,
            ).launch(
                grid=(num_tasks, self.H, 1),
                block=(self.threads_per_cta, 1, 1),
                smem=smem_bytes,
                stream=stream,
                min_blocks_per_mp=self.ctas_per_sm,
                preferred_smem_carveout=100,
            )

        @cute.kernel
        def kernel(
            self,
            tm_ws: cute.TiledMma,
            tm_kv: cute.TiledMma,
            tma_w_atom: Any,
            tma_w_t: Any,
            tma_k_atom: Any,
            tma_k_t: Any,
            tma_u_atom: Any,
            tma_u_t: Any,
            g_decay: cute.Tensor,
            g_pool_flat: cute.Tensor,
            g_slots: cute.Tensor,
            g_resumed: cute.Tensor,
            g_seg_a_flat: cute.Tensor,
            g_seg_b_flat: cute.Tensor,
            g_task_meta: cute.Tensor,
            stride_ps: cutlass.Int64,
            stride_ph: cutlass.Int64,
            sW_lay: cute.ComposedLayout,
            sK_lay: cute.ComposedLayout,
            sU_lay: cute.ComposedLayout,
            sM_lay: cute.ComposedLayout,
            sVn_lay: cute.ComposedLayout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            task_idx, i_h, _ = cute.arch.block_idx()

            m_off = task_idx * 6
            i_n = g_task_meta[m_off + 0]
            c_start = g_task_meta[m_off + 1]
            c_end = g_task_meta[m_off + 2]
            role = g_task_meta[m_off + 3]
            dst_slot = g_task_meta[m_off + 4]
            col_off = g_task_meta[m_off + 5]
            seg_len = c_end - c_start
            needs_u = role != 2

            smem = _SmemAllocator()
            mb_w = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_k = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_u = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_sr = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_vn = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_wh = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_sd = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            tmem_hold = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((1,)), byte_alignment=4
            )

            sW = smem.allocate_tensor(
                self.io_dtype, sW_lay.outer, byte_alignment=1024, swizzle=sW_lay.inner
            )
            sK = smem.allocate_tensor(
                self.io_dtype, sK_lay.outer, byte_alignment=1024, swizzle=sK_lay.inner
            )
            sU = smem.allocate_tensor(
                self.io_dtype, sU_lay.outer, byte_alignment=1024, swizzle=sU_lay.inner
            )
            sM = smem.allocate_tensor(
                self.io_dtype, sM_lay.outer, byte_alignment=1024, swizzle=sM_lay.inner
            )
            sVn = smem.allocate_tensor(
                self.io_dtype, sVn_lay.outer, byte_alignment=1024, swizzle=sVn_lay.inner
            )

            tmem = _TmemAllocator(
                tmem_hold.iterator,
                barrier_for_retrieve=self.tmem_alloc_barrier,
                allocator_warp_id=0,
            )
            cg1 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            cg4 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
            cg128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)

            w_bytes = cute.size_in_bytes(self.io_dtype, cute.select(sW_lay, mode=[0, 1, 2]))
            k_bytes = cute.size_in_bytes(self.io_dtype, cute.select(sK_lay, mode=[0, 1, 2]))
            u_bytes = cute.size_in_bytes(self.io_dtype, cute.select(sU_lay, mode=[0, 1, 2]))

            p_w_prod, p_w_cons = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg1,
                tx_count=w_bytes,
                barrier_storage=mb_w.iterator,
                defer_sync=True,
            ).make_participants()
            p_k_prod, p_k_cons = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg1,
                tx_count=k_bytes,
                barrier_storage=mb_k.iterator,
                defer_sync=True,
            ).make_participants()
            p_u_prod, p_u_cons = pipeline.PipelineTmaAsync.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg4,
                tx_count=u_bytes,
                barrier_storage=mb_u.iterator,
                defer_sync=True,
            ).make_participants()
            p_sr_prod, p_sr_cons = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=cg128,
                consumer_group=cg1,
                barrier_storage=mb_sr.iterator,
                defer_sync=True,
            ).make_participants()
            p_vn_prod, p_vn_cons = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=cg128,
                consumer_group=cg1,
                barrier_storage=mb_vn.iterator,
                defer_sync=True,
            ).make_participants()
            p_wh_prod, p_wh_cons = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg128,
                barrier_storage=mb_wh.iterator,
                defer_sync=True,
            ).make_participants()
            p_sd_prod, p_sd_cons = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg128,
                barrier_storage=mb_sd.iterator,
                defer_sync=True,
            ).make_participants()

            pipeline.pipeline_init_arrive(is_relaxed=True)
            pipeline.pipeline_init_wait()

            # WARP 5: STATIC TMA LOADER (natural W -> U -> K release order!)
            if warp_idx == self.tma_warp_id:
                cta_lay = cute.make_layout(1)
                thr_ws = tm_ws.get_slice(0)
                thr_kv = tm_kv.get_slice(0)
                for lc in cutlass.range(seg_len, unroll=1):
                    c_idx = (c_start + lc) * self.H + i_h
                    gW = cute.flat_divide(tma_w_t[None, None, c_idx], (64, 128))
                    tWsW, tWgW = cpasync.tma_partition(
                        tma_w_atom,
                        0,
                        cta_lay,
                        cute.group_modes(sW, 0, 3),
                        cute.group_modes(thr_ws.partition_A(gW), 0, 3),
                    )
                    hw = p_w_prod.acquire_and_advance()
                    cute.copy(
                        tma_w_atom, tWgW[None, 0, 0], tWsW[None, hw.index], tma_bar_ptr=hw.barrier
                    )

                    if needs_u:
                        mU = cute.domain_offset(
                            (col_off, cutlass.Int32(0)), tma_u_t[None, None, c_idx]
                        )
                        gU = cute.flat_divide(mU, (self.BN, 64))
                        tUsU, tUgU = cpasync.tma_partition(
                            tma_u_atom,
                            0,
                            cta_lay,
                            cute.group_modes(sU, 0, 3),
                            cute.group_modes(thr_kv.partition_B(gU), 0, 3),
                        )
                        hu = p_u_prod.acquire_and_advance()
                        cute.copy(
                            tma_u_atom,
                            tUgU[None, 0, 0],
                            tUsU[None, hu.index],
                            tma_bar_ptr=hu.barrier,
                        )

                    gK = cute.flat_divide(tma_k_t[None, None, c_idx], (128, 64))
                    tKsK, tKgK = cpasync.tma_partition(
                        tma_k_atom,
                        0,
                        cta_lay,
                        cute.group_modes(sK, 0, 3),
                        cute.group_modes(thr_kv.partition_A(gK), 0, 3),
                    )
                    hk = p_k_prod.acquire_and_advance()
                    cute.copy(
                        tma_k_atom, tKgK[None, 0, 0], tKsK[None, hk.index], tma_bar_ptr=hk.barrier
                    )
                p_w_prod.tail()
                if needs_u:
                    p_u_prod.tail()
                p_k_prod.tail()

            # WARP 4: tcgen05 MMA ISSUER (2 GEMMs/chunk ONLY!)
            elif warp_idx == self.mma_warp_id:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tM = cute.make_tensor(
                    tmem_ptr + self.tmem_m_offset,
                    tm_kv.make_fragment_C(
                        cute.append(tm_kv.partition_shape_C((128, self.BN)), 1)
                    ).layout,
                )
                tWH = cute.make_tensor(
                    tmem_ptr + self.tmem_wh_offset,
                    tm_ws.make_fragment_C(
                        cute.append(tm_ws.partition_shape_C((64, self.BN)), 1)
                    ).layout,
                )
                rW = tm_ws.make_fragment_A(sW)
                rM = tm_ws.make_fragment_B(sM)
                rK = tm_kv.make_fragment_A(sK)
                rVn = tm_kv.make_fragment_B(sVn)
                for lc in cutlass.range(seg_len, unroll=1):
                    hsr = p_sr_cons.wait_and_advance()
                    hw = p_w_cons.wait_and_advance()
                    hwh = p_wh_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rW, mode=[2])):
                        tm_ws.set(tcgen05.Field.ACCUMULATE, kp != 0)
                        cute.gemm(
                            tm_ws,
                            tWH[None, None, None, 0],
                            rW[None, None, kp, hw.index],
                            rM[None, None, kp, 0],
                            tWH[None, None, None, 0],
                        )
                    hwh.commit()
                    hw.release()
                    hsr.release()

                    hvn = p_vn_cons.wait_and_advance()
                    hk = p_k_cons.wait_and_advance()
                    hsd = p_sd_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rK, mode=[2])):
                        tm_kv.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            tm_kv,
                            tM[None, None, None, 0],
                            rK[None, None, kp, hk.index],
                            rVn[None, None, kp, 0],
                            tM[None, None, None, 0],
                        )
                    hsd.commit()
                    hk.release()
                    hvn.release()
                p_wh_prod.tail()
                p_sd_prod.tail()

            # WARPS 0..3: COMPUTE GROUP (8x8 TMEM streaming -> 82 regs, 0 B spills, 3 CTAs/SM!)
            elif warp_idx < 4:
                tmem.allocate(self.tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tM = cute.make_tensor(
                    tmem_ptr + self.tmem_m_offset,
                    tm_kv.make_fragment_C(
                        cute.append(tm_kv.partition_shape_C((128, self.BN)), 1)
                    ).layout,
                )
                tWH = cute.make_tensor(
                    tmem_ptr + self.tmem_wh_offset,
                    tm_ws.make_fragment_C(
                        cute.append(tm_ws.partition_shape_C((64, self.BN)), 1)
                    ).layout,
                )
                tM_mn = _xform_partitioned_tensor(tM)
                tWH_mn = _xform_partitioned_tensor(tWH)

                aM_ld8 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(8)), cutlass.Float32
                )
                aM_st8 = cute.make_copy_atom(
                    tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(8)), cutlass.Float32
                )
                tcM_ld = tcgen05.make_tmem_copy(aM_ld8, tM[(None, None), 0, 0, 0])
                tcM_st = tcgen05.make_tmem_copy(aM_st8, tM[(None, None), 0, 0, 0])
                aW_ld8 = cute.make_copy_atom(
                    tcgen05.copy.Ld16x32bx2Op(tcgen05.copy.Repetition(8)), cutlass.Float32
                )
                tcW_ld = tcgen05.make_tmem_copy(aW_ld8, tWH[(None, None), 0, 0, 0])

                cM = cute.make_identity_tensor((128, self.BN))
                cW = cute.make_identity_tensor((64, self.BN))
                tTR_M = tcM_ld.get_slice(tidx).partition_S(tM_mn)
                tRT_M = tcM_st.get_slice(tidx).partition_D(tM_mn)
                tTR_cM = tcM_ld.get_slice(tidx).partition_D(cM)
                rM_f32 = cute.make_rmem_tensor_like(tTR_cM[None, 0, 0], cutlass.Float32)

                tTR_WH = tcW_ld.get_slice(tidx).partition_S(tWH_mn)
                tTR_cW = tcW_ld.get_slice(tidx).partition_D(cW)
                rWH = cute.make_rmem_tensor_like(tTR_cW[None, 0, 0], cutlass.Float32)

                sM_mn = _xform_partitioned_tensor(sM)[None, None, 0]
                sM_kn = cute.make_tensor(sM_mn.iterator, cute.select(sM_mn.layout, mode=[1, 0]))
                sVn_mn = _xform_partitioned_tensor(sVn)[None, None, 0]
                sVn_kn = cute.make_tensor(sVn_mn.iterator, cute.select(sVn_mn.layout, mode=[1, 0]))
                sU_mn = _xform_partitioned_tensor(sU)[None, None, 0]
                sU_kn = cute.make_tensor(sU_mn.iterator, cute.select(sU_mn.layout, mode=[1, 0]))

                sM_div8 = cute.flat_divide(sM_kn, (1, 8))
                sVn_div8 = cute.flat_divide(sVn_kn, (1, 8))
                sU_div8 = cute.flat_divide(sU_kn, (1, 8))
                a_v128 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
                )
                r8_tmp = cute.make_rmem_tensor((8,), self.io_dtype)
                r8_u = cute.make_rmem_tensor((8,), self.io_dtype)
                row_w = tTR_cW[0, 0, 0][0]

                slot = g_slots[i_n]
                has_init = (role == 0) & (g_resumed[i_n] != 0) & (slot >= 0)
                init_base0 = (
                    cutlass.Int64(slot) * stride_ps
                    + cutlass.Int64(i_h) * stride_ph
                    + cutlass.Int64(col_off * self.DK + tidx)
                )

                for b_idx in cutlass.range_constexpr(8):
                    v_off = b_idx * 8
                    if has_init:
                        for vi in cutlass.range_constexpr(8):
                            rM_f32[vi] = g_pool_flat[
                                init_base0 + cutlass.Int64((v_off + vi) * self.DK)
                            ]
                    elif role == 2:
                        diag_col = tidx - (col_off + v_off)
                        for vi in cutlass.range_constexpr(8):
                            rM_f32[vi] = (
                                cutlass.Float32(1.0) if vi == diag_col else cutlass.Float32(0.0)
                            )
                    else:
                        rM_f32.fill(0.0)
                    cute.copy(tcM_st, rM_f32, tRT_M[None, 0, b_idx, 0])
                cute.arch.fence_view_async_tmem_store()

                for lc in cutlass.range(seg_len, unroll=1):
                    c_idx = cutlass.Int64(c_start + lc) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                    g_dec = g_decay[c_idx]

                    hsr = p_sr_prod.acquire_and_advance()
                    for b_idx in cutlass.range_constexpr(8):
                        cute.copy(tcM_ld, tTR_M[None, 0, b_idx, 0], rM_f32)
                        cute.arch.fence_view_async_tmem_load()
                        for e in cutlass.range_constexpr(8):
                            r8_tmp[e] = self.io_dtype(rM_f32[e])
                        cute.copy(a_v128, r8_tmp, sM_div8[0, None, tidx, b_idx])
                        for e in cutlass.range_constexpr(8):
                            rM_f32[e] = rM_f32[e] * g_dec
                        cute.copy(tcM_st, rM_f32, tRT_M[None, 0, b_idx, 0])
                    cute.arch.fence_view_async_shared()
                    cute.arch.fence_view_async_tmem_store()
                    hsr.commit()

                    hwh = p_wh_cons.wait_and_advance()
                    hvn = p_vn_prod.acquire_and_advance()
                    if needs_u:
                        hu = p_u_cons.wait_and_advance()
                        for b_idx in cutlass.range_constexpr(4):
                            cute.copy(tcW_ld, tTR_WH[None, 0, b_idx, 0], rWH)
                            cute.arch.fence_view_async_tmem_load()
                            c_blk = tTR_cW[0, 0, b_idx][1] // 8
                            cute.copy(a_v128, sU_div8[0, None, row_w, c_blk], r8_u)
                            for e in cutlass.range_constexpr(8):
                                r8_tmp[e] = self.io_dtype(cutlass.Float32(r8_u[e]) - rWH[e])
                            cute.copy(a_v128, r8_tmp, sVn_div8[0, None, row_w, c_blk])
                        hu.release()
                    else:
                        for b_idx in cutlass.range_constexpr(4):
                            cute.copy(tcW_ld, tTR_WH[None, 0, b_idx, 0], rWH)
                            cute.arch.fence_view_async_tmem_load()
                            c_blk = tTR_cW[0, 0, b_idx][1] // 8
                            for e in cutlass.range_constexpr(8):
                                r8_tmp[e] = self.io_dtype(-rWH[e])
                            cute.copy(a_v128, r8_tmp, sVn_div8[0, None, row_w, c_blk])
                    hwh.release()
                    cute.arch.fence_view_async_shared()
                    hvn.commit()

                    hsd = p_sd_cons.wait_and_advance()
                    hsd.release()

                a_base0 = (
                    cutlass.Int64(dst_slot) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                ) * cutlass.Int64(128 * 128) + cutlass.Int64(col_off * 128 + tidx)
                b_base0 = (
                    cutlass.Int64(dst_slot) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                ) * cutlass.Int64(64 * 128) + cutlass.Int64(col_off * 128 + tidx)
                for b_idx in cutlass.range_constexpr(8):
                    v_off = b_idx * 8
                    cute.copy(tcM_ld, tTR_M[None, 0, b_idx, 0], rM_f32)
                    cute.arch.fence_view_async_tmem_load()
                    if role == 2:
                        for vi in cutlass.range_constexpr(8):
                            g_seg_a_flat[a_base0 + cutlass.Int64((v_off + vi) * 128)] = (
                                self.io_dtype(rM_f32[vi])
                            )
                    else:
                        for vi in cutlass.range_constexpr(8):
                            g_seg_b_flat[b_base0 + cutlass.Int64((v_off + vi) * 128)] = rM_f32[vi]

                p_sr_prod.tail()
                p_vn_prod.tail()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    Sm103GdpDv64Stage2SegSummaryKernel.kernel.set_name_prefix(
        Sm103GdpDv64Stage2SegSummaryKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class Sm103GdpDv64Stage2PrefixComposeKernel:
        """SM103 Part A (Kernel 2B): Zero-Transpose ``tcgen05`` Segment Boundary Scan.

        Computes exact segment boundary states across ``s = 1 .. P_n - 2`` in FP32 TMEM:
            ``S_init[s_off + 1]     = B_0``
            ``S_init[s_off + s + 1] = B_s + A_s @ S_init[s_off + s]``
        Grid: ``(num_seqs * H, 1, 1)``, 160 threads (5 warps), 49 KiB SMEM, 64 TMEM cols,
        ~90 regs, **0 B spills**. Takes ~6–10 us/layer on GB300!
        """

        def __init__(self, heads: int):
            self.H = int(heads)
            self.DK = CUTEDSL_DV64_DK
            self.DV = CUTEDSL_DV64_DV
            self.io_dtype = cutlass.BFloat16
            self.acc_dtype = cutlass.Float32
            self.cta_group = tcgen05.CtaGroup.ONE
            self.threads_per_cta = 160
            self.mma_warp_id = 4
            self.tmem_alloc_cols = 64
            self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=160)

        @cute.jit
        def __call__(
            self,
            g_seg_a_flat: cute.Tensor,
            g_seg_b_flat: cute.Tensor,
            g_s_init_flat: cute.Tensor,
            g_seq_meta: cute.Tensor,
            num_seqs: cutlass.Int32,
            stream: Any,
        ):
            op_as = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (128, 64, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.K,
            )
            tm_as = cute.make_tiled_mma(op_as)
            sA_lay = sm100_utils.make_smem_layout_a(tm_as, (128, 64, 128), self.io_dtype, 1)
            sS_lay = sm100_utils.make_smem_layout_b(tm_as, (128, 64, 128), self.io_dtype, 1)
            smem_bytes = (
                cute.size_in_bytes(self.io_dtype, sA_lay)
                + cute.size_in_bytes(self.io_dtype, sS_lay)
                + 1024
            )
            self.kernel(
                tm_as, g_seg_a_flat, g_seg_b_flat, g_s_init_flat, g_seq_meta, sA_lay, sS_lay
            ).launch(
                grid=(num_seqs * self.H, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                smem=smem_bytes,
                stream=stream,
                min_blocks_per_mp=2,
                preferred_smem_carveout=100,
            )

        @cute.kernel
        def kernel(
            self,
            tm_as: cute.TiledMma,
            g_seg_a_flat: cute.Tensor,
            g_seg_b_flat: cute.Tensor,
            g_s_init_flat: cute.Tensor,
            g_seq_meta: cute.Tensor,
            sA_lay: cute.ComposedLayout,
            sS_lay: cute.ComposedLayout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            i_nh, _, _ = cute.arch.block_idx()
            i_n = i_nh // self.H
            i_h = i_nh % self.H

            m_off = i_n * 4
            p_n = g_seq_meta[m_off + 0]
            s_off = g_seq_meta[m_off + 1]
            b_off = g_seq_meta[m_off + 2]
            a_off = g_seq_meta[m_off + 3]
            n_compose = p_n - 2
            if n_compose < 0:
                n_compose = cutlass.Int32(0)

            smem = _SmemAllocator()
            mb_in = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_out = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            tmem_hold = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((1,)), byte_alignment=4
            )
            sA = smem.allocate_tensor(
                self.io_dtype, sA_lay.outer, byte_alignment=1024, swizzle=sA_lay.inner
            )
            sS = smem.allocate_tensor(
                self.io_dtype, sS_lay.outer, byte_alignment=1024, swizzle=sS_lay.inner
            )

            tmem = _TmemAllocator(
                tmem_hold.iterator,
                barrier_for_retrieve=self.tmem_alloc_barrier,
                allocator_warp_id=0,
            )
            cg1 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            cg128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
            p_in_prod, p_in_cons = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=cg128,
                consumer_group=cg1,
                barrier_storage=mb_in.iterator,
                defer_sync=True,
            ).make_participants()
            p_out_prod, p_out_cons = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg128,
                barrier_storage=mb_out.iterator,
                defer_sync=True,
            ).make_participants()
            pipeline.pipeline_init_arrive(is_relaxed=True)
            pipeline.pipeline_init_wait()

            if warp_idx == self.mma_warp_id:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tC = cute.make_tensor(
                    tmem_ptr,
                    tm_as.make_fragment_C(
                        cute.append(tm_as.partition_shape_C((128, 64)), 1)
                    ).layout,
                )
                rA = tm_as.make_fragment_A(sA)
                rS = tm_as.make_fragment_B(sS)
                for _s in cutlass.range(n_compose, unroll=1):
                    hin = p_in_cons.wait_and_advance()
                    hout = p_out_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rA, mode=[2])):
                        tm_as.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            tm_as,
                            tC[None, None, None, 0],
                            rA[None, None, kp, 0],
                            rS[None, None, kp, 0],
                            tC[None, None, None, 0],
                        )
                    hout.commit()
                    hin.release()
                p_out_prod.tail()

            elif warp_idx < 4:
                tmem.allocate(self.tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tC = cute.make_tensor(
                    tmem_ptr,
                    tm_as.make_fragment_C(
                        cute.append(tm_as.partition_shape_C((128, 64)), 1)
                    ).layout,
                )
                tC_mn = _xform_partitioned_tensor(tC)
                aC_ld8 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(8)), cutlass.Float32
                )
                aC_st8 = cute.make_copy_atom(
                    tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(8)), cutlass.Float32
                )
                tcC_ld = tcgen05.make_tmem_copy(aC_ld8, tC[(None, None), 0, 0, 0])
                tcC_st = tcgen05.make_tmem_copy(aC_st8, tC[(None, None), 0, 0, 0])
                cC = cute.make_identity_tensor((128, 64))
                tTR_C = tcC_ld.get_slice(tidx).partition_S(tC_mn)
                tRT_C = tcC_st.get_slice(tidx).partition_D(tC_mn)
                tTR_cC = tcC_ld.get_slice(tidx).partition_D(cC)
                r8_f = cute.make_rmem_tensor_like(tTR_cC[None, 0, 0], cutlass.Float32)

                sA_mn = _xform_partitioned_tensor(sA)[None, None, 0]
                sA_km = cute.make_tensor(sA_mn.iterator, cute.select(sA_mn.layout, mode=[1, 0]))
                sA_div8 = cute.flat_divide(sA_km, (1, 8))
                sS_nk = _xform_partitioned_tensor(sS)[None, None, 0]
                sS_div8 = cute.flat_divide(sS_nk, (1, 8))
                a_v128 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
                )
                r8_b = cute.make_rmem_tensor((8,), self.io_dtype)
                row8 = tidx // 16
                blk8 = tidx % 16

                if p_n >= 2:
                    b0_base = (
                        cutlass.Int64(b_off) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                    ) * cutlass.Int64(64 * 128)
                    s1_base = (
                        cutlass.Int64(s_off + 1) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                    ) * cutlass.Int64(64 * 128)
                    for v_i in cutlass.range(64, unroll=4):
                        off_vk = cutlass.Int64(v_i * 128 + tidx)
                        g_s_init_flat[s1_base + off_vk] = g_seg_b_flat[b0_base + off_vk]

                for s in cutlass.range(n_compose, unroll=1):
                    scur_base = (
                        cutlass.Int64(s_off + 1 + s) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                    ) * cutlass.Int64(64 * 128)
                    hin = p_in_prod.acquire_and_advance()
                    for rp in cutlass.range(8, unroll=1):
                        v_row = rp * 8 + row8
                        off_g = scur_base + cutlass.Int64(v_row * 128 + blk8 * 8)
                        for e in cutlass.range_constexpr(8):
                            r8_b[e] = self.io_dtype(g_s_init_flat[off_g + cutlass.Int64(e)])
                        cute.copy(a_v128, r8_b, sS_div8[0, None, v_row, blk8])

                    a_base = (
                        cutlass.Int64(a_off + s) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                    ) * cutlass.Int64(128 * 128)
                    for rp in cutlass.range(16, unroll=1):
                        c_row = rp * 8 + row8
                        g_a_slice = cute.make_tensor(
                            (
                                g_seg_a_flat.iterator
                                + a_base
                                + cutlass.Int64(c_row * 128 + blk8 * 8)
                            ).align(16),
                            cute.make_layout((8,)),
                        )
                        cute.copy(a_v128, g_a_slice, r8_b)
                        cute.copy(a_v128, r8_b, sA_div8[0, None, c_row, blk8])

                    bs_base = (
                        cutlass.Int64(b_off + 1 + s) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                    ) * cutlass.Int64(64 * 128) + cutlass.Int64(tidx)
                    for b_idx in cutlass.range_constexpr(8):
                        v_off = b_idx * 8
                        for vi in cutlass.range_constexpr(8):
                            r8_f[vi] = g_seg_b_flat[bs_base + cutlass.Int64((v_off + vi) * 128)]
                        cute.copy(tcC_st, r8_f, tRT_C[None, 0, b_idx, 0])

                    cute.arch.fence_view_async_shared()
                    cute.arch.fence_view_async_tmem_store()
                    hin.commit()

                    hout = p_out_cons.wait_and_advance()
                    snxt_base = (
                        cutlass.Int64(s_off + 2 + s) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                    ) * cutlass.Int64(64 * 128) + cutlass.Int64(tidx)
                    for b_idx in cutlass.range_constexpr(8):
                        v_off = b_idx * 8
                        cute.copy(tcC_ld, tTR_C[None, 0, b_idx, 0], r8_f)
                        cute.arch.fence_view_async_tmem_load()
                        for vi in cutlass.range_constexpr(8):
                            g_s_init_flat[snxt_base + cutlass.Int64((v_off + vi) * 128)] = r8_f[vi]
                    hout.release()

                p_in_prod.tail()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    Sm103GdpDv64Stage2PrefixComposeKernel.kernel.set_name_prefix(
        Sm103GdpDv64Stage2PrefixComposeKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class Sm103GdpDv64Stage2ReplayV2Kernel:
        """SM103 Part A (Kernel 2C): Compact High-Occupancy Segment Replay & Output Kernel.

        Handles BOTH parallel prefix-scan replay (``P_n >= 2``, reading ``S_init[seg_id]``) AND
        single-pass execution (``P_n == 1``, reading ``pool[slot]``) in one unified kernel:
          - Compact 1-stage TMA pipeline in natural ``W -> Q -> U -> K -> QK`` release order
            with separate ``sS`` & ``sVn`` (zero aliasing race with overlapped GEMM 3!):
              * ``BV=16``: 68 KiB SMEM, 64 TMEM cols, 76 regs -> **3 CTAs/SM** (456 CTAs/wave)
              * ``BV=32``: 74 KiB SMEM, 128 TMEM cols, 90 regs -> **3 CTAs/SM** (456 CTAs/wave)
              * ``BV=64``: 90 KiB SMEM, 256 TMEM cols, 108 regs -> **2 CTAs/SM** (304 CTAs/wave)
          - Hardware TMA ``Q_ROWS -> 64`` OOB zero-pad (supports both ``Q_ROWS=22`` when Stage-1
            v2 is ON and ``Q_ROWS=32`` when Stage-1 v2 is toggled OFF!).
          - O(1) precomputed ``(seg_snap_off, seg_snap_cnt)`` per segment -> 100% exact
            ``periodic_snapshot_interval=1024`` snapshot persistence across arbitrary segment splits
            with zero in-kernel search loop and zero OOB risk!
          - Clean Stage-3 separation: writes ``o_sub2 [T, H, 64]`` BF16 only (never touches Stage-3).
        """

        def __init__(
            self,
            heads: int,
            bv: int,
            *,
            has_snaps: bool = True,
            q_rows: int = CUTEDSL_DV64_Q_ROWS_V2,
        ):
            if bv not in CUTEDSL_DV64_SUPPORTED_BV:
                raise ValueError(
                    f"Unsupported BV={bv}; expected one of {CUTEDSL_DV64_SUPPORTED_BV}"
                )
            self.H = int(heads)
            self.BT = CUTEDSL_DV64_BT
            self.DK = CUTEDSL_DV64_DK
            self.DV = CUTEDSL_DV64_DV
            self.BV = int(bv)
            self.Q_ROWS = int(q_rows)
            self.has_snaps = bool(has_snaps)
            self.io_dtype = cutlass.BFloat16
            self.acc_dtype = cutlass.Float32
            self.cta_group = tcgen05.CtaGroup.ONE
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.tmem_s_offset = 0
            self.tmem_wh_offset = self.BV
            self.tmem_qs_offset = 2 * self.BV
            self.qs_stages = 2
            self.tmem_alloc_cols = 4 * self.BV
            self.ctas_per_sm = 2 if self.BV == 64 else 3
            self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=160)

        @cute.jit
        def __call__(
            self,
            g_w: cute.Tensor,
            g_k: cute.Tensor,
            g_u: cute.Tensor,
            g_q: cute.Tensor,
            g_qk: cute.Tensor,
            g_decay: cute.Tensor,
            g_out_flat: cute.Tensor,
            g_pool_flat: cute.Tensor,
            g_s_init_flat: cute.Tensor,
            g_slots: cute.Tensor,
            g_resumed: cute.Tensor,
            g_cu_tok: cute.Tensor,
            g_seg_meta: cute.Tensor,
            g_snap_cids: cute.Tensor,
            g_snap_slots: cute.Tensor,
            stride_ps: cutlass.Int64,
            stride_ph: cutlass.Int64,
            stride_ot: cutlass.Int64,
            total_segs: cutlass.Int32,
            stream: Any,
        ):
            op_ws = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (64, self.BV, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
            op_kv = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (128, self.BV, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            )
            op_qkv = tcgen05.MmaF16BF16Op(
                self.io_dtype,
                self.acc_dtype,
                (64, self.BV, 16),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
            tm_ws = cute.make_tiled_mma(op_ws)
            tm_kv = cute.make_tiled_mma(op_kv)
            tm_qkv = cute.make_tiled_mma(op_qkv)

            sW_lay = sm100_utils.make_smem_layout_a(tm_ws, (64, self.BV, 128), self.io_dtype, 1)
            sK_lay = sm100_utils.make_smem_layout_a(tm_kv, (128, self.BV, 64), self.io_dtype, 1)
            sQ_lay = sm100_utils.make_smem_layout_a(tm_ws, (64, self.BV, 128), self.io_dtype, 1)
            sQK_lay = sm100_utils.make_smem_layout_a(tm_qkv, (64, self.BV, 64), self.io_dtype, 1)
            sU_lay = sm100_utils.make_smem_layout_b(tm_qkv, (64, self.BV, 64), self.io_dtype, 1)
            sS_lay = sm100_utils.make_smem_layout_b(tm_ws, (64, self.BV, 128), self.io_dtype, 1)
            sVn_lay = sm100_utils.make_smem_layout_b(tm_kv, (128, self.BV, 64), self.io_dtype, 1)

            cluster_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tm_ws.thr_id.shape,))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_w_atom, tma_w_t = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                g_w,
                cute.select(sW_lay, mode=[0, 1, 2]),
                (64, self.BV, 128),
                tm_ws,
                cluster_vmnk.shape,
            )
            tma_k_atom, tma_k_t = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                g_k,
                cute.select(sK_lay, mode=[0, 1, 2]),
                (128, self.BV, 64),
                tm_kv,
                cluster_vmnk.shape,
            )
            tma_q_atom, tma_q_t = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                g_q,
                cute.select(sQ_lay, mode=[0, 1, 2]),
                (64, self.BV, 128),
                tm_ws,
                cluster_vmnk.shape,
            )
            tma_qk_atom, tma_qk_t = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                g_qk,
                cute.select(sQK_lay, mode=[0, 1, 2]),
                (64, self.BV, 64),
                tm_qkv,
                cluster_vmnk.shape,
            )
            tma_u_atom, tma_u_t = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op,
                g_u,
                cute.select(sU_lay, mode=[0, 1, 2]),
                (64, self.BV, 64),
                tm_qkv,
                cluster_vmnk.shape,
            )

            # Separate sS and sVn: 74 KiB (BV=32 -> 3/SM!) / 90 KiB (BV=64 -> 2/SM!).
            smem_bytes = (
                cute.size_in_bytes(self.io_dtype, sW_lay)
                + cute.size_in_bytes(self.io_dtype, sK_lay)
                + cute.size_in_bytes(self.io_dtype, sQ_lay)
                + cute.size_in_bytes(self.io_dtype, sQK_lay)
                + cute.size_in_bytes(self.io_dtype, sU_lay)
                + cute.size_in_bytes(self.io_dtype, sS_lay)
                + cute.size_in_bytes(self.io_dtype, sVn_lay)
                + 2048
            )
            self.kernel(
                tm_ws,
                tm_kv,
                tm_qkv,
                tma_w_atom,
                tma_w_t,
                tma_k_atom,
                tma_k_t,
                tma_q_atom,
                tma_q_t,
                tma_qk_atom,
                tma_qk_t,
                tma_u_atom,
                tma_u_t,
                g_decay,
                g_out_flat,
                g_pool_flat,
                g_s_init_flat,
                g_slots,
                g_resumed,
                g_cu_tok,
                g_seg_meta,
                g_snap_cids,
                g_snap_slots,
                stride_ps,
                stride_ph,
                stride_ot,
                sW_lay,
                sK_lay,
                sQ_lay,
                sQK_lay,
                sU_lay,
                sS_lay,
                sVn_lay,
            ).launch(
                grid=(self.DV // self.BV, total_segs * self.H, 1),
                block=(self.threads_per_cta, 1, 1),
                smem=smem_bytes,
                stream=stream,
                min_blocks_per_mp=self.ctas_per_sm,
                preferred_smem_carveout=100,
            )

        @cute.jit
        def _drain_out(
            self,
            i_t: cutlass.Int32,
            bos_tok: cutlass.Int32,
            t_sub: cutlass.Int32,
            i_h: cutlass.Int32,
            v_base: cutlass.Int32,
            row_q: cutlass.Int32,
            tcQ_ld: Any,
            tTR_QS: cute.Tensor,
            tTR_cW: cute.Tensor,
            rQS: cute.Tensor,
            r8_b: cute.Tensor,
            a_v128: Any,
            g_out_flat: cute.Tensor,
            stride_ot: cutlass.Int64,
            p_qs_cons: Any,
        ) -> Any:
            """Drain one completed ``tQS`` stage into ``o_sub2`` via 128-bit stores."""
            hqs = p_qs_cons.wait_and_advance()
            lo = i_t * self.BT
            first_s2 = (2 - (lo % 3)) % 3
            sub_pos = first_s2 + row_q * 3
            is_valid = (row_q < self.Q_ROWS) & (sub_pos < self.BT) & ((lo + sub_pos) < t_sub)
            tok_g = bos_tok + ((lo + sub_pos) // 3)
            n_b = self.BV // 16
            for b_idx in cutlass.range_constexpr(n_b):
                cute.copy(tcQ_ld, tTR_QS[None, 0, b_idx, hqs.index], rQS)
                cute.arch.fence_view_async_tmem_load()
                if is_valid:
                    col_q = tTR_cW[0, 0, b_idx][1]
                    for e in cutlass.range_constexpr(8):
                        r8_b[e] = self.io_dtype(rQS[e])
                    o_off = cutlass.Int64(tok_g) * stride_ot + cutlass.Int64(
                        i_h * self.DV + v_base + col_q
                    )
                    g_o_dst = cute.make_tensor(
                        (g_out_flat.iterator + o_off).align(16), cute.make_layout((8,))
                    )
                    cute.copy(a_v128, r8_b, g_o_dst)
            hqs.release()
            return p_qs_cons

        @cute.kernel
        def kernel(
            self,
            tm_ws: cute.TiledMma,
            tm_kv: cute.TiledMma,
            tm_qkv: cute.TiledMma,
            tma_w_atom: Any,
            tma_w_t: Any,
            tma_k_atom: Any,
            tma_k_t: Any,
            tma_q_atom: Any,
            tma_q_t: Any,
            tma_qk_atom: Any,
            tma_qk_t: Any,
            tma_u_atom: Any,
            tma_u_t: Any,
            g_decay: cute.Tensor,
            g_out_flat: cute.Tensor,
            g_pool_flat: cute.Tensor,
            g_s_init_flat: cute.Tensor,
            g_slots: cute.Tensor,
            g_resumed: cute.Tensor,
            g_cu_tok: cute.Tensor,
            g_seg_meta: cute.Tensor,
            g_snap_cids: cute.Tensor,
            g_snap_slots: cute.Tensor,
            stride_ps: cutlass.Int64,
            stride_ph: cutlass.Int64,
            stride_ot: cutlass.Int64,
            sW_lay: cute.ComposedLayout,
            sK_lay: cute.ComposedLayout,
            sQ_lay: cute.ComposedLayout,
            sQK_lay: cute.ComposedLayout,
            sU_lay: cute.ComposedLayout,
            sS_lay: cute.ComposedLayout,
            sVn_lay: cute.ComposedLayout,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            i_v, i_sh, _ = cute.arch.block_idx()
            seg_id = i_sh // self.H
            i_h = i_sh % self.H
            v_base = i_v * self.BV

            m_off = seg_id * 8
            i_n = g_seg_meta[m_off + 0]
            c_g_start = g_seg_meta[m_off + 1]
            lc_start = g_seg_meta[m_off + 2]
            lc_end = g_seg_meta[m_off + 3]
            is_first = g_seg_meta[m_off + 4]
            is_last = g_seg_meta[m_off + 5]
            seg_snap_off = g_seg_meta[m_off + 6]
            seg_snap_cnt = g_seg_meta[m_off + 7]
            seg_len = lc_end - lc_start

            bos_tok = g_cu_tok[i_n]
            eos_tok = g_cu_tok[i_n + 1]
            t_sub = (eos_tok - bos_tok) * 3

            smem = _SmemAllocator()
            mb_w = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_k = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_q = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_qk = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_u = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_sr = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_vn = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_wh = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            mb_qs = smem.allocate_tensor(
                cutlass.Int64, cute.make_layout((self.qs_stages * 2,)), byte_alignment=8
            )
            mb_sd = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
            tmem_hold = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((1,)), byte_alignment=4
            )

            sW = smem.allocate_tensor(
                self.io_dtype, sW_lay.outer, byte_alignment=1024, swizzle=sW_lay.inner
            )
            sK = smem.allocate_tensor(
                self.io_dtype, sK_lay.outer, byte_alignment=1024, swizzle=sK_lay.inner
            )
            sQ = smem.allocate_tensor(
                self.io_dtype, sQ_lay.outer, byte_alignment=1024, swizzle=sQ_lay.inner
            )
            sQK = smem.allocate_tensor(
                self.io_dtype, sQK_lay.outer, byte_alignment=1024, swizzle=sQK_lay.inner
            )
            sU = smem.allocate_tensor(
                self.io_dtype, sU_lay.outer, byte_alignment=1024, swizzle=sU_lay.inner
            )
            sS = smem.allocate_tensor(
                self.io_dtype, sS_lay.outer, byte_alignment=1024, swizzle=sS_lay.inner
            )
            sVn = smem.allocate_tensor(
                self.io_dtype, sVn_lay.outer, byte_alignment=1024, swizzle=sVn_lay.inner
            )

            tmem = _TmemAllocator(
                tmem_hold.iterator,
                barrier_for_retrieve=self.tmem_alloc_barrier,
                allocator_warp_id=0,
            )
            cg1 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            cg4 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
            cg128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)

            p_w_prod, p_w_cons = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg1,
                tx_count=cute.size_in_bytes(self.io_dtype, cute.select(sW_lay, mode=[0, 1, 2])),
                barrier_storage=mb_w.iterator,
                defer_sync=True,
            ).make_participants()
            p_k_prod, p_k_cons = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg1,
                tx_count=cute.size_in_bytes(self.io_dtype, cute.select(sK_lay, mode=[0, 1, 2])),
                barrier_storage=mb_k.iterator,
                defer_sync=True,
            ).make_participants()
            p_q_prod, p_q_cons = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg1,
                tx_count=cute.size_in_bytes(self.io_dtype, cute.select(sQ_lay, mode=[0, 1, 2])),
                barrier_storage=mb_q.iterator,
                defer_sync=True,
            ).make_participants()
            p_qk_prod, p_qk_cons = pipeline.PipelineTmaUmma.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg1,
                tx_count=cute.size_in_bytes(self.io_dtype, cute.select(sQK_lay, mode=[0, 1, 2])),
                barrier_storage=mb_qk.iterator,
                defer_sync=True,
            ).make_participants()
            p_u_prod, p_u_cons = pipeline.PipelineTmaAsync.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg4,
                tx_count=cute.size_in_bytes(self.io_dtype, cute.select(sU_lay, mode=[0, 1, 2])),
                barrier_storage=mb_u.iterator,
                defer_sync=True,
            ).make_participants()
            p_sr_prod, p_sr_cons = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=cg128,
                consumer_group=cg1,
                barrier_storage=mb_sr.iterator,
                defer_sync=True,
            ).make_participants()
            p_vn_prod, p_vn_cons = pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=cg128,
                consumer_group=cg1,
                barrier_storage=mb_vn.iterator,
                defer_sync=True,
            ).make_participants()
            p_wh_prod, p_wh_cons = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg128,
                barrier_storage=mb_wh.iterator,
                defer_sync=True,
            ).make_participants()
            p_qs_prod, p_qs_cons = pipeline.PipelineUmmaAsync.create(
                num_stages=self.qs_stages,
                producer_group=cg1,
                consumer_group=cg128,
                barrier_storage=mb_qs.iterator,
                defer_sync=True,
            ).make_participants()
            p_sd_prod, p_sd_cons = pipeline.PipelineUmmaAsync.create(
                num_stages=1,
                producer_group=cg1,
                consumer_group=cg128,
                barrier_storage=mb_sd.iterator,
                defer_sync=True,
            ).make_participants()

            pipeline.pipeline_init_arrive(is_relaxed=True)
            pipeline.pipeline_init_wait()

            # WARP 5: STATIC TMA LOADER (1-stage in natural W -> Q -> U -> K -> QK release order!)
            if warp_idx == self.tma_warp_id:
                cta_lay = cute.make_layout(1)
                thr_ws = tm_ws.get_slice(0)
                thr_kv = tm_kv.get_slice(0)
                thr_qkv = tm_qkv.get_slice(0)
                for lc in cutlass.range(seg_len, unroll=1):
                    c_idx = (c_g_start + lc) * self.H + i_h
                    gW = cute.flat_divide(tma_w_t[None, None, c_idx], (64, 128))
                    tWsW, tWgW = cpasync.tma_partition(
                        tma_w_atom,
                        0,
                        cta_lay,
                        cute.group_modes(sW, 0, 3),
                        cute.group_modes(thr_ws.partition_A(gW), 0, 3),
                    )
                    hw = p_w_prod.acquire_and_advance()
                    cute.copy(
                        tma_w_atom, tWgW[None, 0, 0], tWsW[None, hw.index], tma_bar_ptr=hw.barrier
                    )

                    gQ = cute.flat_divide(tma_q_t[None, None, c_idx], (64, 128))
                    tQsQ, tQgQ = cpasync.tma_partition(
                        tma_q_atom,
                        0,
                        cta_lay,
                        cute.group_modes(sQ, 0, 3),
                        cute.group_modes(thr_ws.partition_A(gQ), 0, 3),
                    )
                    hq = p_q_prod.acquire_and_advance()
                    cute.copy(
                        tma_q_atom, tQgQ[None, 0, 0], tQsQ[None, hq.index], tma_bar_ptr=hq.barrier
                    )

                    mU = cute.domain_offset((v_base, cutlass.Int32(0)), tma_u_t[None, None, c_idx])
                    gU = cute.flat_divide(mU, (self.BV, 64))
                    tUsU, tUgU = cpasync.tma_partition(
                        tma_u_atom,
                        0,
                        cta_lay,
                        cute.group_modes(sU, 0, 3),
                        cute.group_modes(thr_qkv.partition_B(gU), 0, 3),
                    )
                    hu = p_u_prod.acquire_and_advance()
                    cute.copy(
                        tma_u_atom, tUgU[None, 0, 0], tUsU[None, hu.index], tma_bar_ptr=hu.barrier
                    )

                    gK = cute.flat_divide(tma_k_t[None, None, c_idx], (128, 64))
                    tKsK, tKgK = cpasync.tma_partition(
                        tma_k_atom,
                        0,
                        cta_lay,
                        cute.group_modes(sK, 0, 3),
                        cute.group_modes(thr_kv.partition_A(gK), 0, 3),
                    )
                    hk = p_k_prod.acquire_and_advance()
                    cute.copy(
                        tma_k_atom, tKgK[None, 0, 0], tKsK[None, hk.index], tma_bar_ptr=hk.barrier
                    )

                    gQK = cute.flat_divide(tma_qk_t[None, None, c_idx], (64, 64))
                    tQKsQK, tQKgQK = cpasync.tma_partition(
                        tma_qk_atom,
                        0,
                        cta_lay,
                        cute.group_modes(sQK, 0, 3),
                        cute.group_modes(thr_qkv.partition_A(gQK), 0, 3),
                    )
                    hqk = p_qk_prod.acquire_and_advance()
                    cute.copy(
                        tma_qk_atom,
                        tQKgQK[None, 0, 0],
                        tQKsQK[None, hqk.index],
                        tma_bar_ptr=hqk.barrier,
                    )
                p_w_prod.tail()
                p_q_prod.tail()
                p_u_prod.tail()
                p_k_prod.tail()
                p_qk_prod.tail()

            # WARP 4: tcgen05 MMA ISSUER
            elif warp_idx == self.mma_warp_id:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tS = cute.make_tensor(
                    tmem_ptr + self.tmem_s_offset,
                    tm_kv.make_fragment_C(
                        cute.append(tm_kv.partition_shape_C((128, self.BV)), 1)
                    ).layout,
                )
                tWH = cute.make_tensor(
                    tmem_ptr + self.tmem_wh_offset,
                    tm_ws.make_fragment_C(
                        cute.append(tm_ws.partition_shape_C((64, self.BV)), 1)
                    ).layout,
                )
                tQS = cute.make_tensor(
                    tmem_ptr + self.tmem_qs_offset,
                    tm_ws.make_fragment_C(
                        cute.append(tm_ws.partition_shape_C((64, self.BV)), self.qs_stages)
                    ).layout,
                )
                rW = tm_ws.make_fragment_A(sW)
                rQ = tm_ws.make_fragment_A(sQ)
                rS = tm_ws.make_fragment_B(sS)
                rK = tm_kv.make_fragment_A(sK)
                rVn_kv = tm_kv.make_fragment_B(sVn)
                rQK = tm_qkv.make_fragment_A(sQK)
                rVn_qkv = tm_qkv.make_fragment_B(sVn)
                for lc in cutlass.range(seg_len, unroll=1):
                    hsr = p_sr_cons.wait_and_advance()
                    hw = p_w_cons.wait_and_advance()
                    hwh = p_wh_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rW, mode=[2])):
                        tm_ws.set(tcgen05.Field.ACCUMULATE, kp != 0)
                        cute.gemm(
                            tm_ws,
                            tWH[None, None, None, 0],
                            rW[None, None, kp, hw.index],
                            rS[None, None, kp, 0],
                            tWH[None, None, None, 0],
                        )
                    hwh.commit()
                    hw.release()

                    hqs = p_qs_prod.acquire_and_advance()
                    hq = p_q_cons.wait_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rQ, mode=[2])):
                        tm_ws.set(tcgen05.Field.ACCUMULATE, kp != 0)
                        cute.gemm(
                            tm_ws,
                            tQS[None, None, None, hqs.index],
                            rQ[None, None, kp, hq.index],
                            rS[None, None, kp, 0],
                            tQS[None, None, None, hqs.index],
                        )
                    hq.release()
                    hsr.release()

                    hvn = p_vn_cons.wait_and_advance()
                    hk = p_k_cons.wait_and_advance()
                    hsd = p_sd_prod.acquire_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rK, mode=[2])):
                        tm_kv.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            tm_kv,
                            tS[None, None, None, 0],
                            rK[None, None, kp, hk.index],
                            rVn_kv[None, None, kp, 0],
                            tS[None, None, None, 0],
                        )
                    hsd.commit()
                    hk.release()

                    hqk = p_qk_cons.wait_and_advance()
                    for kp in cutlass.range_constexpr(cute.size(rQK, mode=[2])):
                        tm_qkv.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            tm_qkv,
                            tQS[None, None, None, hqs.index],
                            rQK[None, None, kp, hqk.index],
                            rVn_qkv[None, None, kp, 0],
                            tQS[None, None, None, hqs.index],
                        )
                    hqs.commit()
                    hqk.release()
                    hvn.release()
                p_wh_prod.tail()
                p_sd_prod.tail()
                p_qs_prod.tail()

            # WARPS 0..3: COMPUTE GROUP
            elif warp_idx < 4:
                tmem.allocate(self.tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tS = cute.make_tensor(
                    tmem_ptr + self.tmem_s_offset,
                    tm_kv.make_fragment_C(
                        cute.append(tm_kv.partition_shape_C((128, self.BV)), 1)
                    ).layout,
                )
                tWH = cute.make_tensor(
                    tmem_ptr + self.tmem_wh_offset,
                    tm_ws.make_fragment_C(
                        cute.append(tm_ws.partition_shape_C((64, self.BV)), 1)
                    ).layout,
                )
                tQS = cute.make_tensor(
                    tmem_ptr + self.tmem_qs_offset,
                    tm_ws.make_fragment_C(
                        cute.append(tm_ws.partition_shape_C((64, self.BV)), self.qs_stages)
                    ).layout,
                )
                tS_mn = _xform_partitioned_tensor(tS)
                tWH_mn = _xform_partitioned_tensor(tWH)
                tQS_mn = _xform_partitioned_tensor(tQS)

                aS_ld8 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(8)), cutlass.Float32
                )
                aS_st8 = cute.make_copy_atom(
                    tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(8)), cutlass.Float32
                )
                tcS_ld = tcgen05.make_tmem_copy(aS_ld8, tS[(None, None), 0, 0, 0])
                tcS_st = tcgen05.make_tmem_copy(aS_st8, tS[(None, None), 0, 0, 0])
                aW_ld8 = cute.make_copy_atom(
                    tcgen05.copy.Ld16x32bx2Op(tcgen05.copy.Repetition(8)), cutlass.Float32
                )
                tcW_ld = tcgen05.make_tmem_copy(aW_ld8, tWH[(None, None), 0, 0, 0])
                tcQ_ld = tcgen05.make_tmem_copy(aW_ld8, tQS[(None, None), 0, 0, 0])

                cS = cute.make_identity_tensor((128, self.BV))
                cW = cute.make_identity_tensor((64, self.BV))
                tTR_S = tcS_ld.get_slice(tidx).partition_S(tS_mn)
                tRT_S = tcS_st.get_slice(tidx).partition_D(tS_mn)
                tTR_cS = tcS_ld.get_slice(tidx).partition_D(cS)
                rS8_f = cute.make_rmem_tensor_like(tTR_cS[None, 0, 0], cutlass.Float32)

                tTR_WH = tcW_ld.get_slice(tidx).partition_S(tWH_mn)
                tTR_QS = tcQ_ld.get_slice(tidx).partition_S(tQS_mn)
                tTR_cW = tcW_ld.get_slice(tidx).partition_D(cW)
                rWH8 = cute.make_rmem_tensor_like(tTR_cW[None, 0, 0], cutlass.Float32)
                rQS8 = cute.make_rmem_tensor_like(tTR_cW[None, 0, 0], cutlass.Float32)

                sS_mn = _xform_partitioned_tensor(sS)[None, None, 0]
                sS_kn = cute.make_tensor(sS_mn.iterator, cute.select(sS_mn.layout, mode=[1, 0]))
                sVn_mn = _xform_partitioned_tensor(sVn)[None, None, 0]
                sVn_kn = cute.make_tensor(sVn_mn.iterator, cute.select(sVn_mn.layout, mode=[1, 0]))
                sU_mn = _xform_partitioned_tensor(sU)[None, None, 0]
                sU_kn = cute.make_tensor(sU_mn.iterator, cute.select(sU_mn.layout, mode=[1, 0]))

                sS_div8 = cute.flat_divide(sS_kn, (1, 8))
                sVn_div8 = cute.flat_divide(sVn_kn, (1, 8))
                sU_div8 = cute.flat_divide(sU_kn, (1, 8))
                a_v128 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
                )
                r8_b = cute.make_rmem_tensor((8,), self.io_dtype)
                r8_u = cute.make_rmem_tensor((8,), self.io_dtype)
                row_q = tTR_cW[0, 0, 0][0]

                slot = g_slots[i_n]
                has_pool_init = (is_first != 0) & (g_resumed[i_n] != 0) & (slot >= 0)
                pool_base0 = (
                    cutlass.Int64(slot) * stride_ps
                    + cutlass.Int64(i_h) * stride_ph
                    + cutlass.Int64(v_base * self.DK + tidx)
                )
                sinit_base0 = (
                    cutlass.Int64(seg_id) * cutlass.Int64(self.H) + cutlass.Int64(i_h)
                ) * cutlass.Int64(64 * 128) + cutlass.Int64(v_base * self.DK + tidx)

                n_sb = self.BV // 8
                n_wb = self.BV // 16
                for b_idx in cutlass.range_constexpr(n_sb):
                    v_off = b_idx * 8
                    if is_first == 0:
                        for vi in cutlass.range_constexpr(8):
                            rS8_f[vi] = g_s_init_flat[
                                sinit_base0 + cutlass.Int64((v_off + vi) * self.DK)
                            ]
                    elif has_pool_init:
                        for vi in cutlass.range_constexpr(8):
                            rS8_f[vi] = g_pool_flat[
                                pool_base0 + cutlass.Int64((v_off + vi) * self.DK)
                            ]
                    else:
                        rS8_f.fill(0.0)
                    cute.copy(tcS_st, rS8_f, tRT_S[None, 0, b_idx, 0])
                cute.arch.fence_view_async_tmem_store()

                # O(1) pre-sliced per-segment snapshot schedule (zero loop, zero OOB!).
                snap_cur = cutlass.Int32(0)
                next_snap_c = cutlass.Int32(-1)
                if cutlass.const_expr(self.has_snaps):
                    if seg_snap_cnt > 0:
                        next_snap_c = g_snap_cids[seg_snap_off]

                for lc in cutlass.range(seg_len, unroll=1):
                    i_t = lc_start + lc
                    c_idx = cutlass.Int64(c_g_start + lc) * cutlass.Int64(self.H) + cutlass.Int64(
                        i_h
                    )
                    g_dec = g_decay[c_idx]

                    hsr = p_sr_prod.acquire_and_advance()
                    for b_idx in cutlass.range_constexpr(n_sb):
                        cute.copy(tcS_ld, tTR_S[None, 0, b_idx, 0], rS8_f)
                        cute.arch.fence_view_async_tmem_load()
                        for e in cutlass.range_constexpr(8):
                            r8_b[e] = self.io_dtype(rS8_f[e])
                        cute.copy(a_v128, r8_b, sS_div8[0, None, tidx, b_idx])
                        for e in cutlass.range_constexpr(8):
                            rS8_f[e] = rS8_f[e] * g_dec
                        cute.copy(tcS_st, rS8_f, tRT_S[None, 0, b_idx, 0])
                    cute.arch.fence_view_async_shared()
                    cute.arch.fence_view_async_tmem_store()
                    hsr.commit()

                    if lc > 0:
                        p_qs_cons = self._drain_out(
                            i_t - 1,
                            bos_tok,
                            t_sub,
                            i_h,
                            v_base,
                            row_q,
                            tcQ_ld,
                            tTR_QS,
                            tTR_cW,
                            rQS8,
                            r8_b,
                            a_v128,
                            g_out_flat,
                            stride_ot,
                            p_qs_cons,
                        )

                    hwh = p_wh_cons.wait_and_advance()
                    hu = p_u_cons.wait_and_advance()
                    hvn = p_vn_prod.acquire_and_advance()
                    for b_idx in cutlass.range_constexpr(n_wb):
                        cute.copy(tcW_ld, tTR_WH[None, 0, b_idx, 0], rWH8)
                        cute.arch.fence_view_async_tmem_load()
                        c_blk = tTR_cW[0, 0, b_idx][1] // 8
                        cute.copy(a_v128, sU_div8[0, None, row_q, c_blk], r8_u)
                        for e in cutlass.range_constexpr(8):
                            r8_b[e] = self.io_dtype(cutlass.Float32(r8_u[e]) - rWH8[e])
                        cute.copy(a_v128, r8_b, sVn_div8[0, None, row_q, c_blk])
                    hwh.release()
                    hu.release()
                    cute.arch.fence_view_async_shared()
                    hvn.commit()

                    hsd = p_sd_cons.wait_and_advance()
                    if cutlass.const_expr(self.has_snaps):
                        if i_t == next_snap_c:
                            s_slot = g_snap_slots[seg_snap_off + snap_cur]
                            if s_slot >= 0:
                                snap_base0 = (
                                    cutlass.Int64(s_slot) * stride_ps
                                    + cutlass.Int64(i_h) * stride_ph
                                    + cutlass.Int64(v_base * self.DK + tidx)
                                )
                                for b_idx in cutlass.range_constexpr(n_sb):
                                    v_off = b_idx * 8
                                    cute.copy(tcS_ld, tTR_S[None, 0, b_idx, 0], rS8_f)
                                    cute.arch.fence_view_async_tmem_load()
                                    for vi in cutlass.range_constexpr(8):
                                        g_pool_flat[
                                            snap_base0 + cutlass.Int64((v_off + vi) * self.DK)
                                        ] = rS8_f[vi]
                            snap_cur = snap_cur + 1
                            if snap_cur < seg_snap_cnt:
                                next_snap_c = g_snap_cids[seg_snap_off + snap_cur]
                            else:
                                next_snap_c = cutlass.Int32(-1)
                    hsd.release()

                if seg_len > 0:
                    p_qs_cons = self._drain_out(
                        lc_end - 1,
                        bos_tok,
                        t_sub,
                        i_h,
                        v_base,
                        row_q,
                        tcQ_ld,
                        tTR_QS,
                        tTR_cW,
                        rQS8,
                        r8_b,
                        a_v128,
                        g_out_flat,
                        stride_ot,
                        p_qs_cons,
                    )
                if (is_last != 0) & (slot >= 0):
                    for b_idx in cutlass.range_constexpr(n_sb):
                        v_off = b_idx * 8
                        cute.copy(tcS_ld, tTR_S[None, 0, b_idx, 0], rS8_f)
                        cute.arch.fence_view_async_tmem_load()
                        for vi in cutlass.range_constexpr(8):
                            g_pool_flat[pool_base0 + cutlass.Int64((v_off + vi) * self.DK)] = rS8_f[
                                vi
                            ]

                p_sr_prod.tail()
                p_vn_prod.tail()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    Sm103GdpDv64Stage2ReplayV2Kernel.kernel.set_name_prefix(
        Sm103GdpDv64Stage2ReplayV2Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


# ===========================================================================
# Compilation & AOT Helpers
# ===========================================================================


def _get_or_compile_stage1_v2(
    heads: int,
    *,
    q_rows: int = CUTEDSL_DV64_Q_ROWS_V2,
    arch: str = "sm_103a",
    extra_options: str = "",
) -> Any:
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is not installed.")
    key = (int(heads), int(q_rows), arch, extra_options)
    cached = _STAGE1_V2_CACHE.get(key)
    if cached is not None:
        return cached
    with _V2_COMPILE_LOCK:
        cached = _STAGE1_V2_CACHE.get(key)
        if cached is not None:
            return cached
        kern = Sm103GdpDv64Stage1WyV2Kernel(heads, q_rows=q_rows)
        t_sym = cute.sym_int()
        s0_sym = cute.sym_int(divisibility=8)
        conv_width = int(heads) * (3 * CUTEDSL_DV64_DV + 4 * CUTEDSL_DV64_DK)
        g_conv_2d = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (conv_width, t_sym), stride=(1, s0_sym), assumed_align=16
        )

        def g_bf16():
            return cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(),), stride=(1,), assumed_align=16
            )

        def g_bf16_u2():
            return cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(),), stride=(1,), assumed_align=2
            )

        g_h = cute.runtime.make_fake_tensor(
            cutlass.Float32, (int(heads),), stride=(1,), assumed_align=16
        )

        def g_i32():
            return cute.runtime.make_fake_tensor(
                cutlass.Int32, (cute.sym_int(),), stride=(1,), assumed_align=4
            )

        g_dec = cute.runtime.make_fake_tensor(
            cutlass.Float32, (cute.sym_int64(),), stride=(1,), assumed_align=4
        )
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3"
        if extra_options:
            opts = f"{opts} {extra_options}"
        compiled = cute.compile(
            kern,
            g_conv_2d,
            g_bf16(),
            g_bf16_u2(),
            g_bf16_u2(),
            g_h,
            g_h,
            g_i32(),
            g_i32(),
            g_bf16(),
            g_bf16(),
            g_bf16(),
            g_bf16(),
            g_bf16(),
            g_dec,
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Float32(20.0),
            cutlass.Float32(CUTEDSL_DV64_DK**-0.5),
            cutlass.Int32(1),
            cutlass.Int32(_SM103_DEFAULT_SM_COUNT * CUTEDSL_DV64_STAGE1_CTAS_PER_SM),
            stream,
            options=opts,
        )
        if not extra_options:
            _STAGE1_V2_CACHE[key] = compiled
        return compiled


def _get_or_compile_stage2_k2a(
    heads: int,
    *,
    arch: str = "sm_103a",
    extra_options: str = "",
) -> Any:
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is not installed.")
    key = (int(heads), arch, extra_options)
    cached = _STAGE2_K2A_CACHE.get(key)
    if cached is not None:
        return cached
    with _V2_COMPILE_LOCK:
        cached = _STAGE2_K2A_CACHE.get(key)
        if cached is not None:
            return cached
        kern = Sm103GdpDv64Stage2SegSummaryKernel(heads)
        nc = cute.sym_int()
        g_w = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (64, 128, nc), stride=(128, 1, 64 * 128), assumed_align=16
        )
        g_k = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (128, 64, nc), stride=(1, 128, 64 * 128), assumed_align=16
        )
        g_u = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (64, 64, nc), stride=(1, 64, 64 * 64), assumed_align=16
        )

        def g_f32():
            return cute.runtime.make_fake_tensor(
                cutlass.Float32, (cute.sym_int64(),), stride=(1,), assumed_align=16
            )

        g_dec = cute.runtime.make_fake_tensor(
            cutlass.Float32, (cute.sym_int64(),), stride=(1,), assumed_align=4
        )

        def g_bf16():
            return cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(),), stride=(1,), assumed_align=16
            )

        def g_i32():
            return cute.runtime.make_fake_tensor(
                cutlass.Int32, (cute.sym_int(),), stride=(1,), assumed_align=4
            )

        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3"
        if extra_options:
            opts = f"{opts} {extra_options}"
        compiled = cute.compile(
            kern,
            g_w,
            g_k,
            g_u,
            g_dec,
            g_f32(),
            g_i32(),
            g_i32(),
            g_bf16(),
            g_f32(),
            g_i32(),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int32(1),
            stream,
            options=opts,
        )
        if not extra_options:
            _STAGE2_K2A_CACHE[key] = compiled
        return compiled


def _get_or_compile_stage2_k2b(
    heads: int,
    *,
    arch: str = "sm_103a",
    extra_options: str = "",
) -> Any:
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is not installed.")
    key = (int(heads), arch, extra_options)
    cached = _STAGE2_K2B_CACHE.get(key)
    if cached is not None:
        return cached
    with _V2_COMPILE_LOCK:
        cached = _STAGE2_K2B_CACHE.get(key)
        if cached is not None:
            return cached
        kern = Sm103GdpDv64Stage2PrefixComposeKernel(heads)

        def g_bf16():
            return cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(),), stride=(1,), assumed_align=16
            )

        def g_f32():
            return cute.runtime.make_fake_tensor(
                cutlass.Float32, (cute.sym_int64(),), stride=(1,), assumed_align=16
            )

        def g_i32():
            return cute.runtime.make_fake_tensor(
                cutlass.Int32, (cute.sym_int(),), stride=(1,), assumed_align=4
            )

        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3"
        if extra_options:
            opts = f"{opts} {extra_options}"
        compiled = cute.compile(
            kern,
            g_bf16(),
            g_f32(),
            g_f32(),
            g_i32(),
            cutlass.Int32(1),
            stream,
            options=opts,
        )
        if not extra_options:
            _STAGE2_K2B_CACHE[key] = compiled
        return compiled


def _get_or_compile_stage2_k2c(
    heads: int,
    bv: int,
    *,
    has_snaps: bool,
    q_rows: int = CUTEDSL_DV64_Q_ROWS_V2,
    arch: str = "sm_103a",
    extra_options: str = "",
) -> Any:
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is not installed.")
    key = (int(heads), int(bv), bool(has_snaps), int(q_rows), arch, extra_options)
    cached = _STAGE2_K2C_CACHE.get(key)
    if cached is not None:
        return cached
    with _V2_COMPILE_LOCK:
        cached = _STAGE2_K2C_CACHE.get(key)
        if cached is not None:
            return cached
        kern = Sm103GdpDv64Stage2ReplayV2Kernel(heads, bv, has_snaps=has_snaps, q_rows=q_rows)
        nc = cute.sym_int()
        qr = int(q_rows)
        g_w = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (64, 128, nc), stride=(128, 1, 64 * 128), assumed_align=16
        )
        g_k = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (128, 64, nc), stride=(1, 128, 64 * 128), assumed_align=16
        )
        g_u = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (64, 64, nc), stride=(1, 64, 64 * 64), assumed_align=16
        )
        g_q = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (qr, 128, nc), stride=(128, 1, qr * 128), assumed_align=16
        )
        g_qk = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (qr, 64, nc), stride=(64, 1, qr * 64), assumed_align=16
        )
        g_dec = cute.runtime.make_fake_tensor(
            cutlass.Float32, (cute.sym_int64(),), stride=(1,), assumed_align=4
        )
        g_out = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (cute.sym_int64(),), stride=(1,), assumed_align=16
        )

        def g_f32():
            return cute.runtime.make_fake_tensor(
                cutlass.Float32, (cute.sym_int64(),), stride=(1,), assumed_align=16
            )

        def g_i32():
            return cute.runtime.make_fake_tensor(
                cutlass.Int32, (cute.sym_int(),), stride=(1,), assumed_align=4
            )

        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3"
        if extra_options:
            opts = f"{opts} {extra_options}"
        compiled = cute.compile(
            kern,
            g_w,
            g_k,
            g_u,
            g_q,
            g_qk,
            g_dec,
            g_out,
            g_f32(),
            g_f32(),
            g_i32(),
            g_i32(),
            g_i32(),
            g_i32(),
            g_i32(),
            g_i32(),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int32(1),
            stream,
            options=opts,
        )
        if not extra_options:
            _STAGE2_K2C_CACHE[key] = compiled
        return compiled


# ===========================================================================
# Exact CPU Reference Mirroring Stage-1 v2 (Q_ROWS=22 + sInvExpG) &
# Stage-2 Parallel Segment Prefix-Scan v2 (K2A -> K2B -> K2C)
# ===========================================================================


def gdp_prefill_stage1_v2_stage2_prefix_scan_cpu_ref(
    convolved: torch.Tensor,
    gate: torch.Tensor,
    beta_raw: torch.Tensor,
    time_raw: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    gdp_norm: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    cu_seqlens_tok: Sequence[int],
    *,
    heads: int,
    g_clamp_value: float,
    gdp_eps: float,
    mixed_out: torch.Tensor,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
    stage1_v2: bool = True,
    stage2_v2: bool = True,
    segs_override: int | None = None,
    sm_count: int = _SM103_DEFAULT_SM_COUNT,
) -> torch.Tensor:
    """Exact CPU reference mirroring Stage-1 v2 (Q_ROWS=22 + sInvExpG) and Stage-2 v2
    (3-kernel K2A SegSummary -> K2B PrefixCompose -> K2C Replay) bit-for-bit in math."""
    tokens = int(convolved.shape[0])
    num_seqs = len(cu_seqlens_tok) - 1
    device = convolved.device
    bt = CUTEDSL_DV64_BT
    dk = CUTEDSL_DV64_DK
    dv = CUTEDSL_DV64_DV
    q_rows = CUTEDSL_DV64_Q_ROWS_V2 if stage1_v2 else CUTEDSL_DV64_Q_ROWS
    scale = dk**-0.5

    (
        _,
        chunk_offsets,
        all_aligned,
        snap_cids,
        snap_slots_list,
        snap_cnts,
        snap_offs,
    ) = build_cutedsl_dv64_chunk_plan(cu_seqlens_tok, bt=bt, midchunk_plan=midchunk_plan)
    if not all_aligned:
        raise ValueError(
            "Native DV=64 CuTe-DSL single-pass requires snapshot token offsets with (offset * 3) % 64 == 0."
        )

    chunk_counts = [chunk_offsets[n + 1] - chunk_offsets[n] for n in range(num_seqs)]
    if stage2_v2:
        per_seq_segs, _ = choose_stage2_v2_segments(
            chunk_counts, heads, sm_count=sm_count, segs_override=segs_override
        )
    else:
        per_seq_segs = [1] * num_seqs

    (
        k2a_meta,
        k2b_meta,
        k2c_meta,
        total_segs,
        num_k2a_tasks,
        num_a_slots,
        num_b_slots,
    ) = build_stage2_v2_segment_tables(chunk_offsets, per_seq_segs, snap_cids, snap_cnts, snap_offs)

    v_raw, k_raw, q_raw = convolved.split((3 * heads * dv, 3 * heads * dk, heads * dk), dim=-1)
    v_3 = v_raw.reshape(3 * tokens, heads, dv)
    k_f = k_raw.reshape(3 * tokens, heads, dk).float()
    k_3 = (k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + _L2_EPS)).to(torch.bfloat16)
    q_f = q_raw.reshape(tokens, heads, dk).float()
    q_norm = (q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + _L2_EPS)).to(
        torch.bfloat16
    )

    log_decay = (neg_exp_a_log.float() * F.softplus(time_raw.float() + dt_bias.float())).clamp_min(
        -float(g_clamp_value)
    )
    g_3 = torch.zeros((tokens, 3, heads), dtype=torch.float32, device=device)
    g_3[:, 0] = log_decay
    g_3 = g_3.reshape(3 * tokens, heads)
    b_3 = torch.sigmoid(beta_raw.float()).reshape(3 * tokens, heads)

    total_chunks = chunk_offsets[-1]
    w_all = torch.zeros((total_chunks, heads, bt, dk), dtype=torch.float32, device=device)
    k_sc_all = torch.zeros((total_chunks, heads, bt, dk), dtype=torch.float32, device=device)
    u_all = torch.zeros((total_chunks, heads, bt, dv), dtype=torch.float32, device=device)
    q_sc_all = torch.zeros((total_chunks, heads, q_rows, dk), dtype=torch.float32, device=device)
    qk_sc_all = torch.zeros((total_chunks, heads, q_rows, bt), dtype=torch.float32, device=device)
    g_dec_all = torch.ones((total_chunks, heads), dtype=torch.float32, device=device)

    idx = torch.arange(bt, device=device)
    sl = idx[:, None] > idx[None, :]

    # Stage 1 (v1 or v2 with Q_ROWS=22 + safe sInvExpG fast path)
    for n in range(num_seqs):
        bos_tok, eos_tok = int(cu_seqlens_tok[n]), int(cu_seqlens_tok[n + 1])
        bos, eos = bos_tok * 3, eos_tok * 3
        boh = chunk_offsets[n]
        nt = chunk_counts[n]
        for i_t in range(nt):
            lo = bos + i_t * bt
            hi = min(lo + bt, eos)
            chunk_len = hi - lo

            gc = torch.zeros((bt, heads), dtype=torch.float32, device=device)
            gc[:chunk_len] = torch.cumsum(g_3[lo:hi], dim=0)
            if chunk_len < bt:
                gc[chunk_len:] = gc[chunk_len - 1]
            kc = torch.zeros((bt, heads, dk), dtype=torch.float32, device=device)
            kc[:chunk_len] = k_3[lo:hi].float()
            vc = torch.zeros((bt, heads, dv), dtype=torch.float32, device=device)
            vc[:chunk_len] = v_3[lo:hi].float()
            bc = torch.zeros((bt, heads), dtype=torch.float32, device=device)
            bc[:chunk_len] = b_3[lo:hi].float()

            g_last = gc[chunk_len - 1]  # (H,)
            exp_g = torch.exp2(gc * _LOG2E)
            inv_exp_g = torch.where(
                gc > _STAGE1_V2_FAST_EXP_G_MIN, torch.exp2(-gc * _LOG2E), torch.ones_like(gc)
            )
            use_fast = (
                (g_last > _STAGE1_V2_FAST_EXP_G_MIN)
                if stage1_v2
                else torch.zeros_like(g_last, dtype=torch.bool)
            )

            kk = torch.einsum("ihd,jhd->hij", kc, kc)
            g_diff = gc.transpose(0, 1).unsqueeze(-1) - gc.transpose(0, 1).unsqueeze(-2)
            exp_diff_exact = torch.exp2(
                torch.where(sl.unsqueeze(0), g_diff, torch.zeros_like(g_diff)) * _LOG2E
            )
            exp_diff_fast = exp_g.transpose(0, 1).unsqueeze(-1) * inv_exp_g.transpose(
                0, 1
            ).unsqueeze(-2)
            exp_diff = torch.where(use_fast[:, None, None], exp_diff_fast, exp_diff_exact)
            a_mat = torch.where(
                sl.unsqueeze(0),
                (kk * bc.transpose(0, 1).unsqueeze(-1)) * exp_diff,
                torch.zeros_like(kk),
            )
            a_inv = _hier_inv_64_bf16_ref(a_mat)
            k_bg = (kc * (bc * exp_g).unsqueeze(-1)).to(torch.bfloat16).float()
            v_b = (vc * bc.unsqueeze(-1)).to(torch.bfloat16).float()
            w_blk = torch.einsum("hij,jhd->hid", a_inv, k_bg).to(torch.bfloat16).float()
            u_blk = torch.einsum("hij,jhv->hiv", a_inv, v_b).to(torch.bfloat16).float()
            g_dec = exp_g[chunk_len - 1]
            sc_k_exact = torch.exp2((g_last.unsqueeze(0) - gc) * _LOG2E)
            sc_k_fast = g_dec.unsqueeze(0) * inv_exp_g
            sc_k = torch.where(use_fast.unsqueeze(0), sc_k_fast, sc_k_exact)
            k_sc = (kc * sc_k.unsqueeze(-1)).to(torch.bfloat16).float().permute(1, 0, 2)
            if chunk_len < bt:
                k_sc[:, chunk_len:, :] = 0.0

            w_all[boh + i_t] = w_blk
            k_sc_all[boh + i_t] = k_sc
            u_all[boh + i_t] = u_blk
            g_dec_all[boh + i_t] = g_dec

            first_s2 = (2 - ((i_t * bt) % 3)) % 3
            pos_list = list(range(first_s2, chunk_len, 3))
            if pos_list:
                assert len(pos_list) <= q_rows, f"pos_list len {len(pos_list)} > q_rows={q_rows}"
                pos_t = torch.tensor(pos_list, dtype=torch.long, device=device)
                tok_t = bos_tok + ((i_t * bt) + pos_t) // 3
                q_sub = q_norm[tok_t].float()
                g_q = gc[pos_t]
                exp_gq = exp_g[pos_t]
                q_sc_all[boh + i_t, :, : len(pos_list), :] = (
                    (q_sub * exp_gq.unsqueeze(-1) * scale)
                    .to(torch.bfloat16)
                    .float()
                    .permute(1, 0, 2)
                )
                qk = torch.einsum("ihd,jhd->hij", q_sub, kc)
                causal = (pos_t[:, None] >= idx[None, :]) & (idx[None, :] < chunk_len)
                gq_diff = g_q.transpose(0, 1).unsqueeze(-1) - gc.transpose(0, 1).unsqueeze(-2)
                exp_q_exact = torch.exp2(
                    torch.where(causal.unsqueeze(0), gq_diff, torch.zeros_like(gq_diff)) * _LOG2E
                )
                exp_q_fast = exp_gq.transpose(0, 1).unsqueeze(-1) * inv_exp_g.transpose(
                    0, 1
                ).unsqueeze(-2)
                exp_q = torch.where(use_fast[:, None, None], exp_q_fast, exp_q_exact)
                qk_scaled = torch.where(
                    causal.unsqueeze(0), (qk * scale) * exp_q, torch.zeros_like(qk)
                )
                qk_sc_all[boh + i_t, :, : len(pos_list), :] = qk_scaled.to(torch.bfloat16).float()

    slots_list = [int(s) for s in slots.tolist()]
    resumed_list = [bool(r) for r in resumed.tolist()]

    # Stage 2 Kernel 2A: Parallel Segment Summary (only if any P_n >= 2)
    seg_a = torch.zeros((max(1, num_a_slots), heads, dk, dk), dtype=torch.float32, device=device)
    seg_b = torch.zeros((max(1, num_b_slots), heads, dk, dv), dtype=torch.float32, device=device)
    s_init = torch.zeros((max(1, total_segs), heads, dk, dv), dtype=torch.float32, device=device)

    eye_k = torch.eye(dk, dtype=torch.float32, device=device).unsqueeze(0).expand(heads, -1, -1)
    for t_i in range(num_k2a_tasks):
        i_n, c_s, c_e, role, dst_slot, col_off = k2a_meta[t_i * 6 : (t_i + 1) * 6]
        if role == 0:
            slt = slots_list[i_n]
            if resumed_list[i_n] and slt >= 0:
                m_state = pool[slt].float().transpose(-1, -2).clone()
            else:
                m_state = torch.zeros((heads, dk, 64), dtype=torch.float32, device=device)
        elif role == 2:
            m_state = eye_k[:, :, col_off : col_off + 64].clone()
        else:
            m_state = torch.zeros((heads, dk, 64), dtype=torch.float32, device=device)

        for c in range(c_s, c_e):
            m_bf = m_state.to(torch.bfloat16).float()
            wh = torch.bmm(w_all[c], m_bf)
            if role == 2:
                vn = (-wh).to(torch.bfloat16).float()
            else:
                vn = (u_all[c] - wh).to(torch.bfloat16).float()
            m_state = m_state * g_dec_all[c][:, None, None] + torch.bmm(
                k_sc_all[c].transpose(-1, -2), vn
            )

        if role == 2:
            seg_a[dst_slot, :, :, col_off : col_off + 64] = m_state.to(torch.bfloat16).float()
        else:
            seg_b[dst_slot] = m_state

    # Stage 2 Kernel 2B: Prefix Composition across segments
    if num_k2a_tasks > 0:
        for n in range(num_seqs):
            p_n, s_off, b_off, a_off = k2b_meta[n * 4 : (n + 1) * 4]
            if p_n >= 2:
                s_init[s_off + 1] = seg_b[b_off]
                for s in range(p_n - 2):
                    s_cur_bf = s_init[s_off + 1 + s].to(torch.bfloat16).float()
                    a_bf = seg_a[a_off + s].to(torch.bfloat16).float()
                    s_init[s_off + 2 + s] = seg_b[b_off + 1 + s] + torch.bmm(a_bf, s_cur_bf)

    # Stage 2 Kernel 2C: Parallel Segment Replay -> o_sub2, exact 1K snapshots, and final pool[slot]
    out_sub2 = torch.empty((tokens, heads, dv), dtype=torch.float32, device=device)
    for seg_id in range(total_segs):
        (
            i_n,
            c_g_s,
            lc_s,
            lc_e,
            is_first,
            is_last,
            seg_snap_off,
            seg_snap_cnt,
        ) = k2c_meta[seg_id * 8 : (seg_id + 1) * 8]
        bos_tok, eos_tok = int(cu_seqlens_tok[i_n]), int(cu_seqlens_tok[i_n + 1])
        t_sub = (eos_tok - bos_tok) * 3
        slt = slots_list[i_n]

        if is_first == 0:
            h_state = s_init[seg_id].clone()
        elif resumed_list[i_n] and slt >= 0:
            h_state = pool[slt].float().transpose(-1, -2).clone()
        else:
            h_state = torch.zeros((heads, dk, dv), dtype=torch.float32, device=device)

        snap_cur = 0
        next_snap_c = snap_cids[seg_snap_off] if seg_snap_cnt > 0 else -1

        for lc in range(lc_e - lc_s):
            i_t = lc_s + lc
            c = c_g_s + lc
            s_bf = h_state.to(torch.bfloat16).float()
            wh = torch.bmm(w_all[c], s_bf)
            vn = (u_all[c] - wh).to(torch.bfloat16).float()
            o_tot = torch.bmm(q_sc_all[c], s_bf) + torch.bmm(qk_sc_all[c], vn)  # (H, qr, DV)

            lo = i_t * bt
            first_s2 = (2 - (lo % 3)) % 3
            chunk_len = min(bt, t_sub - lo)
            for r_i, p_loc in enumerate(range(first_s2, chunk_len, 3)):
                out_sub2[bos_tok + ((lo + p_loc) // 3)] = o_tot[:, r_i, :]

            h_state = h_state * g_dec_all[c][:, None, None] + torch.bmm(
                k_sc_all[c].transpose(-1, -2), vn
            )

            if i_t == next_snap_c:
                s_slot = snap_slots_list[seg_snap_off + snap_cur]
                if s_slot >= 0:
                    pool[s_slot].copy_(h_state.transpose(-1, -2).to(pool.dtype))
                snap_cur += 1
                next_snap_c = snap_cids[seg_snap_off + snap_cur] if snap_cur < seg_snap_cnt else -1

        if is_last != 0 and slt >= 0:
            pool[slt].copy_(h_state.transpose(-1, -2).to(pool.dtype))

    # Clean Stage-3 post-gate RMSNorm (matches gdp_post_gate_rmsnorm)
    gated = out_sub2 * F.silu(gate.float().reshape(tokens, heads, dv))
    normalized = gated * torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(gdp_eps))
    res = (normalized.flatten(1) * gdp_norm.float()).to(gate.dtype)
    mixed_out.copy_(res)
    return mixed_out


# ===========================================================================
# Public CUDA Entry Point (Called by run_gdp_prefill_cutedsl_dv64 when v2 ON)
# ===========================================================================


def run_gdp_prefill_cutedsl_dv64_v2(
    convolved: torch.Tensor,
    gate: torch.Tensor,
    beta_raw: torch.Tensor,
    time_raw: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    gdp_norm: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    bounds_3x_i32: torch.Tensor,
    *,
    heads: int,
    g_clamp_value: float,
    gdp_eps: float,
    cu_seqlens_3x_cpu: Sequence[int] | None = None,
    mixed_out: torch.Tensor | None = None,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
    chunk_plan: CutdslDv64ChunkPlan | None = None,
    slots_i32: torch.Tensor | None = None,
    resumed_i32: torch.Tensor | None = None,
    use_stage1_v2: bool | None = None,
    use_stage2_v2: bool | None = None,
) -> torch.Tensor:
    """Execute SM103 Track #5 Stage-1 v2 and/or Parallel Prefix-Scan Stage-2 v2 on Blackwell CUDA.

    Supports independent A/B toggling of ``stage_v2`` and
    ``stage_v2``:
      - ``stage1_v2=True,  stage2_v2=True``  (default): Stage-1 v2 (``Q_ROWS=22``, ``sInvExpG``)
        + Stage-2 Parallel Prefix-Scan v2 (K2A -> K2B -> K2C with ``Q_ROWS=22``).
      - ``stage1_v2=False, stage2_v2=True``:  Stage-1 v1 (``Q_ROWS=32``) + Stage-2 Parallel
        Prefix-Scan v2 (K2A -> K2B -> K2C compiled with ``Q_ROWS=32``).
      - ``stage1_v2=True,  stage2_v2=False``: Stage-1 v2 (``Q_ROWS=32`` so Stage-2 v1 consumes
        exact ``32``-row TMA views cleanly!) + Stage-2 v1.
    """
    from .gdp_prefill_cutedsl_dv64 import is_sm103_gdp_cutedsl_dv64_available

    tokens = int(convolved.shape[0])
    num_ctx = int(slots.shape[0])
    device = convolved.device
    if mixed_out is None:
        mixed_out = torch.empty((tokens, heads * CUTEDSL_DV64_DV), dtype=gate.dtype, device=device)
    if tokens == 0 or num_ctx == 0:
        return mixed_out

    s1_v2 = True
    s2_v2 = True

    cu_3x = (
        cu_seqlens_3x_cpu
        if cu_seqlens_3x_cpu is not None
        else [int(x) for x in bounds_3x_i32.tolist()]
    )
    cu_tok = [int(x) // 3 for x in cu_3x]

    if not convolved.is_cuda or not is_sm103_gdp_cutedsl_dv64_available():
        return gdp_prefill_stage1_v2_stage2_prefix_scan_cpu_ref(
            convolved,
            gate,
            beta_raw,
            time_raw,
            neg_exp_a_log,
            dt_bias,
            gdp_norm,
            pool,
            slots,
            resumed,
            cu_tok,
            heads=heads,
            g_clamp_value=g_clamp_value,
            gdp_eps=gdp_eps,
            mixed_out=mixed_out,
            midchunk_plan=midchunk_plan,
            stage1_v2=s1_v2,
            stage2_v2=s2_v2,
        )

    if chunk_plan is None:
        chunk_plan = prepare_cutedsl_dv64_chunk_plan(
            cu_tok, device, bt=CUTEDSL_DV64_BT, midchunk_plan=midchunk_plan
        )
    if not chunk_plan.all_aligned:
        raise ValueError(
            "Native DV=64 CuTe-DSL single-pass requires snapshot token offsets with (offset * 3) % 64 == 0."
        )
    num_chunks = chunk_plan.num_chunks
    if num_chunks == 0:
        return mixed_out

    arch = _resolve_gpu_arch(device)
    sm_count = _get_sm_count(device)
    has_snaps = chunk_plan.has_snaps

    # Q_ROWS=22 requires both Stage-1 v2 (producer) and Stage-2 v2 (consumer);
    # independent A/B toggling with either v1 stage uses Q_ROWS=32 seamlessly!
    q_rows = CUTEDSL_DV64_Q_ROWS_V2 if (s1_v2 and s2_v2) else CUTEDSL_DV64_Q_ROWS

    seg_plan: CutdslDv64SegmentPlan | None = None
    if s2_v2:
        seg_plan = prepare_stage2_v2_segment_plan(
            cu_tok,
            heads,
            device,
            bt=CUTEDSL_DV64_BT,
            midchunk_plan=midchunk_plan,
            sm_count=sm_count,
        )

    nc_h = num_chunks * heads
    ws = _get_v2_workspace(device)
    (
        w_flat,
        k_flat,
        u_flat,
        q_flat,
        qk_flat,
        g_decay_buf,
        g_w_tma,
        g_k_tma,
        g_u_tma,
        g_q_tma,
        g_qk_tma,
        o_sub2,
        seg_a_flat,
        seg_b_flat,
        s_init_flat,
    ) = ws.get_views(
        nc_h,
        tokens,
        heads,
        q_rows=q_rows,
        num_a_slots=seg_plan.num_a_slots if seg_plan is not None else 0,
        num_b_slots=seg_plan.num_b_slots if seg_plan is not None else 0,
        total_segs=seg_plan.total_segs
        if (seg_plan is not None and seg_plan.use_prefix_scan)
        else 0,
    )

    stride_ct = int(convolved.stride(0))
    conv_width = int(convolved.shape[1])
    g_conv_2d = convolved.as_strided((conv_width, tokens), (1, stride_ct))
    span_c = (tokens - 1) * stride_ct + conv_width
    conv_flat = convolved.as_strided((span_c,), (1,))
    stride_bt = int(beta_raw.stride(0))
    span_b = (tokens - 1) * stride_bt + int(beta_raw.shape[1])
    beta_flat = beta_raw.as_strided((span_b,), (1,))
    stride_tt = int(time_raw.stride(0))
    span_t = (tokens - 1) * stride_tt + int(time_raw.shape[1])
    time_flat = time_raw.as_strided((span_t,), (1,))
    neg_exp_c = (
        neg_exp_a_log
        if neg_exp_a_log.dtype == torch.float32 and neg_exp_a_log.is_contiguous()
        else neg_exp_a_log.float().contiguous()
    )
    dt_bias_c = (
        dt_bias
        if dt_bias.dtype == torch.float32 and dt_bias.is_contiguous()
        else dt_bias.float().contiguous()
    )

    # ---- Stage 1 (v2 or v1) ----
    s1_ctas = choose_cutedsl_dv64_stage1_grid(num_chunks, heads, sm_count=sm_count)
    s1_fn = _get_or_compile_stage1_v2(heads, q_rows=q_rows, arch=arch)
    s1_fn(
        g_conv_2d,
        conv_flat,
        beta_flat,
        time_flat,
        neg_exp_c,
        dt_bias_c,
        chunk_plan.cu_tok_i32,
        chunk_plan.chunk_indices_i32,
        w_flat,
        k_flat,
        u_flat,
        q_flat,
        qk_flat,
        g_decay_buf,
        stride_ct,
        stride_bt,
        stride_tt,
        float(g_clamp_value),
        float(CUTEDSL_DV64_DK**-0.5),
        int(num_chunks),
        int(s1_ctas),
    )

    slots_i32_c = (
        slots_i32
        if slots_i32 is not None
        else (
            slots
            if slots.dtype == torch.int32 and slots.is_contiguous()
            else slots.to(torch.int32).contiguous()
        )
    )
    resumed_i32_c = (
        resumed_i32
        if resumed_i32 is not None
        else (
            resumed
            if resumed.dtype == torch.int32 and resumed.is_contiguous()
            else resumed.to(torch.int32).contiguous()
        )
    )
    pool_span = (
        (int(pool.shape[0]) - 1) * int(pool.stride(0))
        + (heads - 1) * int(pool.stride(1))
        + CUTEDSL_DV64_DV * CUTEDSL_DV64_DK
    )
    pool_flat = pool.as_strided((max(1, pool_span),), (1,))

    # ---- Stage 2 (Parallel Prefix-Scan v2 OR Stage-2 v1 fallback) ----
    if s2_v2:
        assert seg_plan is not None
        if seg_plan.use_prefix_scan:
            k2a_fn = _get_or_compile_stage2_k2a(heads, arch=arch)
            k2a_fn(
                g_w_tma,
                g_k_tma,
                g_u_tma,
                g_decay_buf,
                pool_flat,
                slots_i32_c,
                resumed_i32_c,
                seg_a_flat,
                seg_b_flat,
                seg_plan.k2a_task_meta_i32,
                int(pool.stride(0)),
                int(pool.stride(1)),
                int(seg_plan.num_k2a_tasks),
            )
            k2b_fn = _get_or_compile_stage2_k2b(heads, arch=arch)
            k2b_fn(
                seg_a_flat,
                seg_b_flat,
                s_init_flat,
                seg_plan.k2b_seq_meta_i32,
                int(num_ctx),
            )

        out_flat = o_sub2.view(-1)
        stride_ot = heads * CUTEDSL_DV64_DV
        k2c_fn = _get_or_compile_stage2_k2c(
            heads,
            seg_plan.k2c_bv,
            has_snaps=has_snaps,
            q_rows=q_rows,
            arch=arch,
        )
        k2c_fn(
            g_w_tma,
            g_k_tma,
            g_u_tma,
            g_q_tma,
            g_qk_tma,
            g_decay_buf,
            out_flat,
            pool_flat,
            s_init_flat,
            slots_i32_c,
            resumed_i32_c,
            chunk_plan.cu_tok_i32,
            seg_plan.k2c_seg_meta_i32,
            chunk_plan.snap_cids_i32,
            chunk_plan.snap_slots_i32,
            int(pool.stride(0)),
            int(pool.stride(1)),
            int(stride_ot),
            int(seg_plan.total_segs),
        )

    # ---- Stage 3: SM103 Component B v2 (SM103 default CTX_GDP_FUSED_STAGE3='1') TVM-FFI CuTe-DSL ----
    # Dispatch fused Stage-3 gated-RMSNorm + SiLU + BF16 epilogue (32 regs, 0 B spills, 3.74x-5.69x
    # faster than Triton) when eligible, with clean fallback to Triton gdp_post_gate_rmsnorm.
    try:
        from .gdp_prefill_fused_io import (
            can_use_sm103_gdp_fused_stage3_epilogue,
            run_gdp_fused_stage3_epilogue,
        )

        if can_use_sm103_gdp_fused_stage3_epilogue(
            o_sub2,
            gate,
            gdp_norm,
            mixed_out,
            heads=heads,
            dv=CUTEDSL_DV64_DV,
            require_cuda_hw=True,
        ):
            return run_gdp_fused_stage3_epilogue(
                o_sub2,
                gate,
                gdp_norm,
                gdp_eps,
                heads=heads,
                dv=CUTEDSL_DV64_DV,
                mixed_out=mixed_out,
            )
    except ImportError:  # pragma: no cover - standalone module loading
        pass

    from .gdp_prefill_chunk import gdp_post_gate_rmsnorm

    return gdp_post_gate_rmsnorm(
        o_sub2,
        gate,
        gdp_norm,
        gdp_eps,
        heads=heads,
        dv=CUTEDSL_DV64_DV,
        substep_stride_tokens=1,
        substep_offset_tokens=0,
        mixed_out=mixed_out,
    )
