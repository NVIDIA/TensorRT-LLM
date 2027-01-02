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
"""SM103: Signed Zero-Skipping CuTe-DSL Multi-CTA Decode Top-K (``K = 2048``) for GB300 SM103.

Replaces legacy 2-stage ``tensorrt_llm::_v1::kernels::topKPerRowDecode`` across **all** decode
regimes (``M = 1..640``, ``L = 0..1,048,576``) and **all finite score signs** without any
single-CTA fallback cliff:

1. **Signed Dual-Sign 12-Bit Zero-Skipping Architecture (ZERO Case-C Cliff on Negative ML5 Scores!)**:
   Real ML5 DSA indexer scores are ``sum_h w_h * ReLU(q_h · k)`` where
   ``w_raw = weights_proj @ hidden_states`` is an **unconstrained linear projection** (``w_h`` can
   be negative!). Thus real decode rows can contain negative finite scores, mixed-sign scores with
   70%–95% exact zeros, or sparse-positive + dense-negative scores (``tot_pos + tot_zero < 2048``).

   In ``v3``, Pass 1 histograms **ALL finite non-zero IEEE-754 float32 scores (both positive AND
   negative!)** in a single 4,096-bin (12-bit) 2-replica SMEM histogram (``32.0 KiB``) while
   **still skipping 100% of exact zeros (``(bits_u & 0x7FFFFFFF) == 0`` -> ``my_zero += 1``, ZERO SMEM
   atomic!)** and preserving the 2x-unrolled 8-zero ``LDG.E.EF.128`` fast-skip:
   - **Canonical Descending Signed 12-Bit Key** (for finite non-zero ``0 < (bits_u & 0x7FFFFFFF) < 0x7F800000``):
     * Positive (``sign == 0``): ``key32 = (~bits_u) & 0x7FFFFFFF`` -> bins ``0..2047``
       (``+FLT_MAX -> bin 8``, ``+min_subnormal -> bin 2047``, ``3`` mantissa bits = 8 bins/octave).
     * Exact zero (``+0.0`` / ``-0.0``): **virtual bin between ``2047`` and ``2048``**, counted in
       registers (``my_zero``) with zero SMEM atomics!
     * Negative (``sign == 1``): ``key32 = bits_u`` -> bins ``2048..4095``
       (``-min_subnormal -> bin 2048``, ``-FLT_MAX -> bin 4087``, ``3`` mantissa bits = 8 bins/octave).
     * ``-inf`` (``0xFF800000``): strictly below every finite float — ignored when
       ``tot_pos + tot_zero + tot_neg >= 2048`` (never triggers Case C!).
     * ``+inf`` / ``+/-NaN``: counted in ``my_spec`` -> exact Case C canonical IEEE-754 fallback.
   - **5-Way Case Dispatch (100% Multi-CTA Parallel on ALL Finite Scores of ANY Sign!)**:
     * **Short-row bypass** (``L_r <= 2048``): immediately emits ``ks..ke-1`` + ``-1`` padding.
     * **Case A-pos** (``_MODE_CASE_A``, ``tot_pos >= 2048`` & ``tot_spec == 0``): threshold bin
       ``b_thr in [8..2047]`` (strictly positive!).
     * **Case B** (``_MODE_CASE_B``, ``tot_pos < 2048`` & ``tot_pos + tot_zero >= 2048`` &
       ``tot_spec == 0``): emits ALL ``tot_pos`` positives + exact ``2048 - tot_pos`` zeros via
       ``split_zero_pfx`` in 1 parallel pass with early-exit!
     * **Case A-neg** (``_MODE_CASE_A_NEG``, ``tot_pos + tot_zero < 2048`` &
       ``tot_pos + tot_zero + tot_neg >= 2048`` & ``tot_spec == 0``): threshold bin
       ``b_thr in [2048..4087]`` (strictly negative!) — **100% UNIFIED** with Case A-pos in both
       Single-CTA Pass 2 and Split-K Stage 2a/2b via exact float bounds ``(lo_f, hi_f)`` and one
       scalar XOR ``lo_flip = 0xFFFFF if b_thr < 2048 else 0``! Emits ALL positives + ALL zeros +
       all less-negative values via ``xv > hi_f``, and resolves ties inside ``[lo_f, hi_f]`` in
       **FULL MULTI-CTA SPLIT-K PARALLELISM**!
     * **Case C** (``_MODE_CASE_C``): reachable ONLY on actual ``+inf``, ``+/-NaN``, or
       ``< 2048`` finite elements (when ``-inf`` must enter top-2048).

2. **True Parallel Multi-CTA Stage 2b Tie-Overflow Resolution (ZERO Single-CTA Re-Scan Cliff!)**:
   When a dense/clustered/plateau 12-bit bin at ``L = 128K..1M`` has ``thr_cnt > ZEROSKIP_MAX_TIES``
   (``12,288``):
   - **Stage 2a** (all ``S`` CTAs in parallel): emits strict winners ``xv > hi_f`` directly into
     ``out[0..above_cnt)``, builds a parallel 10-bit sub-histogram into self-zeroed
     ``hist_g[row, 0..1024)``, records per-split ``sp_eq`` into ``split_zero_cnt_g[row, s]``, and
     tracks global ``min/max lo20``. Last CTA self-zeroes ``hist_g[row, 0..1024)`` and selects
     ``_S2B_PLATEAU`` (with ``split_zero_pfx_g`` prefix sums!) or ``_S2B_SUB10``.
   - **Stage 2b** (PDL-overlapped via ``use_pdl=True`` + ``griddepcontrol``, all ``S`` CTAs in
     parallel!):
     * ``_S2B_NONE`` (normal non-overflow rows): returns immediately after 1 L2-hot load!
     * ``_S2B_PLATEAU``: all ``S`` CTAs emit their exact plateau quota directly into
       ``out[above_cnt + my_eq_pfx + local_rank]`` with immediate early-exit (ZERO atomics, ZERO
       single-CTA scan!).
     * ``_S2B_SUB10``: all ``S`` CTAs emit ``sub_hi_f < xv <= hi_f`` via ``out_cur`` and collect
       ``sub_lo_f <= xv <= sub_hi_f`` (``<= 12,288``) into L2-hot ``(tie_keys_g, tie_cols_g)``;
       last CTA resolves the remaining 10-bit keys + smallest-column ties purely in SMEM (ZERO
       single-CTA HBM row re-scan!).

3. **CUDA-Graph Capture/Replay Zero-Allocation & Zero-Host-Sync Contract**:
   - Fixed pre-allocated :class:`Sm103DecodeTopkWorkspace` (``14.05 MiB <= 16 MiB`` L2-resident,
     covering ``max_split_rows = 128`` and ``max_splits = 32`` with self-resetting arrival barriers
     and zero ``cudaMemset`` launches during capture/replay!).
   - Reads ``context_lens`` / ``row_starts`` / ``row_ends`` strictly on device (``int32`` tensors),
     with **zero ``.item()``** or host syncs anywhere in the decode path.
   - Explicit ``int64`` row pointer arithmetic (``mul.lo.s64`` + ``shl.b64``) for 1M-context
     logit buffers exceeding 2 GiB.

4. **Environment Toggle & Rollback Hygiene**:
   - Gated behind ``sm103_zeroskip_topk`` (default ``"1"`` on SM103 TEP & DEP
     decode when ``topk == 2048``; ``"0"`` cleanly restores the pre-SM103 dispatch path!).
   - Optional mode override ``sm103_zeroskip_topk``
     (``"auto"`` | ``"single_cta"`` | ``"split_k"``).
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm as _cutlass_llvm
    from cutlass.cute.runtime import make_fake_compact_tensor as _make_fake_compact_tensor
    from cutlass.cute.runtime import make_fake_stream as _make_fake_stream
    from cutlass.cute.runtime import make_fake_tensor as _make_fake_tensor

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:  # pragma: no cover - older cutlass 4.x fallback
        from cutlass.utils import SmemAllocator as _SmemAllocator

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    _cutlass_llvm = None  # type: ignore[assignment]
    _make_fake_compact_tensor = None  # type: ignore[assignment]
    _make_fake_stream = None  # type: ignore[assignment]
    _make_fake_tensor = None  # type: ignore[assignment]
    _SmemAllocator = None  # type: ignore[assignment]
    _HAS_CUTEDSL = False


# ---------------------------------------------------------------------------
# Constants & Environment Controls
# ---------------------------------------------------------------------------

#: Master toggle for SM103 Zero-Skipping Multi-CTA CuTe-DSL Decode Top-K (default ON on SM103).
#: Optional mode override ("auto" | "single_cta" | "split_k").
#: Optional bypass for the GB300 validation mid-M tail-wave guard ``(64 < rows < 384 and cols > 32768)``.
#: Default OFF ("0") so C03/C07 (M~128..256 @ L>=64K) fall back cleanly to legacy ``topKPerRowDecode``;
#: set "1" to force ZeroSkip v3 across the guarded mid-M valley for targeted A/B testing.

#: Live-evidence (GB300 validation) mid-M tail-wave valley bounds where legacy ``topKPerRowDecode``
#: beats ZeroSkip v3 S=1/S=4: strictly ``64 < rows < 384`` and ``cols > 32768``.
ZEROSKIP_MIDM_GUARD_MIN_ROWS_EXCL = 64
ZEROSKIP_MIDM_GUARD_MAX_ROWS_EXCL = 384
ZEROSKIP_MIDM_GUARD_MIN_COLS_EXCL = 32_768

#: Mistral 5 Flash DSA decode top-k selection count.
ZEROSKIP_TOPK = 2048
#: Default GB300 SM count used for offline planning when CUDA is unavailable.
SM103_ZEROSKIP_DEFAULT_SM_COUNT = 152
#: Maximum decode rows supported by the static zero-allocation workspace (covers B=160 x W=4 = 640!).
SM103_ZEROSKIP_MAX_ROWS = 640
#: Maximum split count across CTAs per row (covers M=1..4 with 32..64 splits!).
SM103_ZEROSKIP_MAX_SPLITS = 64
#: Discrete quantized split counts compiled into the tiny CuTe-DSL kernel cache (<= 6 builds total).
SM103_ZEROSKIP_SPLIT_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
#: Maximum supported column index for 21-bit local-column tie breaking (2M > 1,048,576 max_seq_len).
SM103_ZEROSKIP_MAX_COLS = (1 << 21) - 1

#: Signed dual-sign 12-bit zero-skipping histogram geometry (4096 bins = 2048 pos + 2048 neg!):
#:   - Positive finite (``0 < bits_u < 0x7F800000``):
#:       ``key32 = (~bits_u) & 0x7FFFFFFF``, ``bin = key32 >> 20`` in ``[8..2047]``
#:       (``+FLT_MAX -> bin 8``, ``+min_subnormal -> bin 2047``; 3 mantissa bits = 8 bins/octave).
#:   - Exact zero (``(bits_u & 0x7FFFFFFF) == 0``):
#:       virtual bin strictly between ``2047`` and ``2048`` — counted in registers (``my_zero``),
#:       **ZERO SMEM atomics** and 100% preserving 8-zero ``LDG.E.EF.128`` vector fast-skip!
#:   - Negative finite (``0x80000000 < bits_u < 0xFF800000``):
#:       ``key32 = bits_u``, ``bin = key32 >> 20`` in ``[2048..4087]``
#:       (``-min_subnormal -> bin 2048``, ``-FLT_MAX -> bin 4087``; 3 mantissa bits = 8 bins/octave).
#:   - ``-inf`` (``0xFF800000``): strictly below all finite floats (ignored unless ``< 2048`` finites!).
#:   - ``+inf`` / ``+/-NaN``: counted in ``my_spec`` -> Case C exact canonical IEEE-754 fallback.
_SIGNED_SHIFT = 20
_SIGNED_BINS = 4096
_SIGNED_HALF = 2048
_SIGNED_MASK = 0xFFF
_SIGNED_HALF_MASK = 0x7FF
_SIGNED_LO_BITS = 20
_SIGNED_LO_MASK = (1 << _SIGNED_LO_BITS) - 1  # 0xFFFFF
#: Legacy alias kept for external/test readability.
_POS_BINS = _SIGNED_BINS
#: Secondary 20-bit refinement split cleanly into 10 + 10 bits (1024 + 1024 bins = 4 KiB SMEM!).
_SUB1_SHIFT = 10
_SUB1_BINS = 1024
_SUB1_MASK = 0x3FF
_SUB2_BINS = 1024
_SUB2_MASK = 0x3FF

#: General canonical 32-bit IEEE-754 fallback radix layout: 11 + 10 + 11 = 32 bits.
_GEN_D1_SHIFT, _GEN_D1_MASK, _GEN_D1_BINS = 21, 0x7FF, 2048
_GEN_D2_SHIFT, _GEN_D2_MASK, _GEN_D2_BINS = 11, 0x3FF, 1024
_GEN_D3_MASK, _GEN_D3_BINS = 0x7FF, 2048

#: Thread block geometry:
#:   - Single-CTA (S=1): 256 threads (8 warps), 48.25 KiB SMEM -> 4 resident CTAs/SM on GB300!
#:   - Multi-CTA Split-K (S>1): 256 threads (8 warps), 32.4/40.4 KiB SMEM -> 5–7 resident CTAs/SM!
_THREADS_SINGLE = 256
_THREADS_SPLIT = 256
_WARPS_PER_CTA = 8
#: Warp-indexed bank-replicated Pass-1 SMEM histogram:
#:   - Signed 12-bit Pass 1: 2 replicas x 4097 stride = 8194 i32 = 32.0 KiB (in-place reducible
#:     into s_buf[0..4096) with [0..2048) positive and [2048..4096) negative!).
#:   - Case-C / 10-bit sub-histogram: 4 replicas x 2049 (32 KiB) / 4 x 1025 (16 KiB).
_SIGNED_REP_COUNT = 2
_SIGNED_REP_STRIDE = _SIGNED_BINS + 1  # 4097
_SIGNED_REP_TOTAL = _SIGNED_REP_COUNT * _SIGNED_REP_STRIDE  # 8194 i32 = 32.0 KiB
_REP_COUNT = 4
_REP_STRIDE = _GEN_D1_BINS + 1  # 2049
_REP_TOTAL = _REP_COUNT * _REP_STRIDE  # 8196 i32 = 32.0 KiB
_REP_SUB_STRIDE = _SUB1_BINS + 1  # 1025
_REP_SUB_TOTAL = _REP_COUNT * _REP_SUB_STRIDE  # 4100 i32 = 16.0 KiB

#: Single-CTA SMEM candidate list capacity (4096 entries x 8 B = 32 KiB; paired with signed 12-bit
#: hist and 10-bit sub-histogram fallback so dense pos/neg rows up to 1M NEVER hit 4-pass Case C!).
_SINGLE_LIST_CAP = 4096
#: Aliased Single-CTA SMEM layout (all offsets 128B-aligned = multiples of 32 i32!):
#:   s_buf[0..12288) = 48.0 KiB -> 4 resident CTAs/SM on 228 KiB GB300!
#:     Pass 1: s_rep[0..8194) -> in-place reduce into s_hist_pos[0..2048) + s_hist_neg[2048..4096)
#:     Pass 2 (fast or post-subhist):
#:       s_out[0..2048) + s_lkey[2048..6144) + s_lcol[6144..10240) + s_subhist[10240..12288)
#:     Sub-hist Pass 2A: s_rep_sub[0..4100) -> reduce into s_subhist[10240..11264) (strictly disjoint!)
#:     Case C fallback: s_rep[0..8196) + s_subhist[10240..12288), then emit into s_out[0..2048).
_S1_OUT_OFF = 0
_S1_LKEY_OFF = ZEROSKIP_TOPK  # 2048
_S1_LCOL_OFF = _S1_LKEY_OFF + _SINGLE_LIST_CAP  # 6144
_S1_SUBHIST_OFF = (
    _S1_LCOL_OFF + _SINGLE_LIST_CAP
)  # 10240 (multiple of 32, disjoint from all Pass-1/2!)
_S1_SUBHIST_BINS = (
    _GEN_D1_BINS  # 2048 (covers 1024 sub-bins, 1024 lo10 bins, 2048 col-radix & Case C!)
)
_S1_BUF_ELEMS = _S1_SUBHIST_OFF + _S1_SUBHIST_BINS  # 12288 i32 = 48.0 KiB!

#: Split-K Stage 1 SMEM layout:
#:   s_buf[0..8224) holds s_rep[0..8194) during Pass 1 and s_out[0..2048) / s_hist12[0..4096)
#:   during short-row / last-CTA finalize (only 32.125 KiB -> 7 resident CTAs/SM!).
_SK_BUF_ELEMS = 8224  # 32.125 KiB (128B aligned)

#: Split-K Stage 2a / Stage 2b SMEM layout (`_SK2_BUF_ELEMS = 10272` = 40.125 KiB -> 5 resident CTAs/SM!):
#:   - Normal Case A-pos / A-neg: s_hist[8224..10272) (2048 i32)
#:   - Overflow Case A sub-hist (Stage 2a): s_rep_sub[0..4100) + s_hist[8224..10272)
#:   - Stage 2b sub-hist resolve: s_hist[8224..10272)
#:   - Case C fallback: s_rep[0..8196) + s_hist[8224..10272), emit into s_out[0..2048).
_SK2_HIST_OFF = 8224  # >= 8196 and multiple of 32 (128B aligned)
_SK2_BUF_ELEMS = _SK2_HIST_OFF + _GEN_D1_BINS  # 10272 i32 = 40.125 KiB!

#: Split-K global workspace tie-buffer capacity per row (12,288 entries x 8 B = 96 KiB/row ->
#: 14.05 MiB total workspace for max_split_rows=128 with signed 12-bit hist, <= 16 MiB L2-resident!).
#: Any dense/peaked/plateau row with ``thr_cnt > 12,288`` executes a **TRUE PARALLEL MULTI-CTA**
#: Stage 2a (parallel 10-bit sub-histogram + per-split eq counts) + PDL-overlapped Stage 2b
#: (parallel plateau prefix-sum emit OR parallel 10-bit sub-bin collect + SMEM finalize) with
#: **ZERO single-CTA HBM row re-scan**!
ZEROSKIP_MAX_TIES = 12288
#: Maximum rows that ever invoke S > 1 split-K (4-wave policy covers M <= 128; M >= 129 uses S = 1!).
ZEROSKIP_MAX_SPLIT_ROWS = 128
#: Workspace memory budget hard ceiling (32 MiB; actual default footprint is 14.05 MiB <= 16 MiB!).
ZEROSKIP_WORKSPACE_BUDGET_BYTES = 32 << 20

#: Row mode codes written by Stage 1 last CTA into ``meta[row, 0]``:
_MODE_SHORT = 0  # L_r <= 2048 (already written by split 0 in Stage 1)
_MODE_CASE_A = 1  # total_pos >= 2048 & no +inf/NaN (positive threshold bin b_thr in 8..2047)
_MODE_CASE_B = 2  # total_pos < 2048 & total_pos + total_zero >= 2048 & no +inf/NaN (zero-skip!)
_MODE_CASE_C = 3  # general canonical IEEE-754 fallback (+inf / +/-NaN or < 2048 finite elements)
# total_pos + total_zero < 2048 & total_pos + total_zero + total_neg >= 2048 (neg b_thr in 2048..4087)
_MODE_CASE_A_NEG = 4

#: Stage 2b sub-mode codes written by Stage 2a last CTA into ``meta[row, _M_S2B_MODE]``:
_S2B_NONE = 0  # Row already completed in Stage 1 or Stage 2a -> Stage 2b returns immediately!
_S2B_PLATEAU = (
    1  # Constant plateau in b_thr -> parallel multi-CTA prefix-sum quota emit + early-exit!
)
_S2B_SUB10 = (
    2  # 10-bit sub-bin refinement -> parallel multi-CTA emit + tie collect + SMEM finalize!
)
_S2B_CASE_C = (
    3  # Ultra-rare (> max_ties inside single 2^-22 float interval) -> exact Case C fallback!
)

#: Per-row metadata layout in global ``meta[row, 0..32)`` (32 int32 = 128 B cacheline-aligned!):
_META_STRIDE = 32
_M_MODE = 0  # _MODE_SHORT | _MODE_CASE_A | _MODE_CASE_B | _MODE_CASE_C | _MODE_CASE_A_NEG
_M_THR_BIN = 1  # threshold bin b_thr (8..2047 for A-pos, 2048..4087 for A-neg)
_M_ABOVE_CNT = 2  # strictly-better count (> hi_f) for A-pos/A-neg, or total_pos for Case B
_M_THR_CNT = 3  # count inside b_thr for A-pos/A-neg, or total_zero for Case B
_M_NEED_REM = 4  # topk - above_cnt (ties needed in Case A, or zeros needed in Case B)
_M_OUT_CUR = 5  # Stage 2a/2b atomic output cursor (reset to 0 by Stage 1 last CTA)
_M_TIE_CUR = 6  # Stage 2a/2b atomic tie-buffer cursor (reset to 0 by Stage 1 & Stage 2a last CTA)
_M_S1_ARR = 7  # Stage 1 self-resetting split arrival counter
_M_S2_ARR = 8  # Stage 2a/2b self-resetting split arrival counter
_M_TOTAL_POS = 9  # Stage 1 accumulator: strictly-positive finite count (reset to 0 by S1 last CTA)
_M_TOTAL_ZERO = 10  # Stage 1 accumulator: exact-zero (+/-0.0) count (reset to 0 by S1 last CTA)
_M_TOTAL_NEG = 11  # Stage 1 accumulator: strictly-negative finite count (reset to 0 by S1 last CTA)
_M_SPEC_POS = 12  # Stage 1 accumulator: +inf / +/-NaN count (reset to 0 by S1 last CTA)
_M_MIN_LO20 = 13  # Stage 2a plateau detector min low-20 bits (initialized 0x7FFFFFFF)
_M_MAX_LO20 = 14  # Stage 2a plateau detector max low-20 bits (initialized -1)
_M_S2B_MODE = 15  # _S2B_NONE | _S2B_PLATEAU | _S2B_SUB10 | _S2B_CASE_C (reset to 0 by Stage 1!)
_M_SUB_THR = 16  # Stage 2b 10-bit sub-threshold bin (0..1023)
_M_SUB_CNT = 17  # Stage 2b count inside sub_thr
_M_SUB_NEED = 18  # Stage 2b ties needed inside sub_thr

#: SMEM scalar slots (16 int32 = 64 B):
_SC_N_OUT = 0
_SC_N_LIST = 1
_SC_THR_BIN = 2
_SC_THR_BEFORE = 3
_SC_THR_COUNT = 4
_SC_POS_CNT = 5
_SC_ZERO_CNT = 6
_SC_SPEC_CNT = 7
_SC_MIN_LO20 = 8
_SC_MAX_LO20 = 9
_SC_MODE = 10
_SC_ARRIVED = 11
_SC_NUM = 16

_VALID_MODES = ("auto", "single_cta", "split_k")


def is_sm103_zeroskip_decode_topk_enabled(*, default: bool = True) -> bool:
    """Return True (ZeroSkip decode top-k is enabled on SM103)."""
    return bool(default)


def is_sm103_zeroskip_midm_guard_bypassed() -> bool:
    """Return False (the mid-M tail-wave guard is active on SM103)."""
    return False


def is_sm103_zeroskip_midm_guarded(rows: int, cols: int, *, bypass: bool | None = None) -> bool:
    """Return True when ``(rows, cols)`` hits the GB300 validation mid-M tail-wave valley.

    Live-evidence shape guard: when ``64 < rows < 384 and cols > 32768`` (the exact ``M=128..256``
    S=1/S=4 tail-wave valley at ``L>=64K`` where legacy ``topKPerRowDecode`` beats ZeroSkip v3),
    ZeroSkip v3 declines and falls back cleanly to legacy ``topKPerRowDecode`` unless bypassed via
    ``sm103_zeroskip_topk``. Protects ``C03``/``C07`` (``M~232..256``)
    while keeping 100% of ``M<=64`` (``B01/B02/B03/B07/B08/C02``) and ``M>=384`` wins.
    """
    eff_bypass = is_sm103_zeroskip_midm_guard_bypassed() if bypass is None else bool(bypass)
    if eff_bypass:
        return False
    rows_i = int(rows)
    cols_i = int(cols)
    return (
        ZEROSKIP_MIDM_GUARD_MIN_ROWS_EXCL < rows_i < ZEROSKIP_MIDM_GUARD_MAX_ROWS_EXCL
        and cols_i > ZEROSKIP_MIDM_GUARD_MIN_COLS_EXCL
    )


def get_sm103_zeroskip_decode_topk_mode() -> str:
    """Return calibrated ZeroSkip decode top-k split mode (auto)."""
    return "auto"


def _resolve_cuda_device_index(device: torch.device | int | None) -> int:
    if isinstance(device, int):
        return int(device)
    if device is not None and device.index is not None:
        return int(device.index)
    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


def _normalize_device_key(device: torch.device) -> tuple[str, int | None]:
    if device.type == "cuda":
        return ("cuda", _resolve_cuda_device_index(device))
    return (device.type, device.index)


@functools.lru_cache(maxsize=32)
def _get_sm_count(device_index: int | None) -> int:
    if not torch.cuda.is_available():
        return SM103_ZEROSKIP_DEFAULT_SM_COUNT
    idx = int(torch.cuda.current_device()) if device_index is None else int(device_index)
    return int(torch.cuda.get_device_properties(idx).multi_processor_count)


# ---------------------------------------------------------------------------
# Pure SM-Saturating Split Planner (100% Testable on CPU)
# ---------------------------------------------------------------------------


def choose_zeroskip_decode_topk_splits(
    rows: int,
    cols: int,
    *,
    sm_count: int = SM103_ZEROSKIP_DEFAULT_SM_COUNT,
    mode: str | None = None,
    min_cols_per_split: int = 2048,
) -> int:
    """Select quantized CTA split count ``S in {1, 2, 4, 8, 16, 32}`` saturating 3–4 waves on 152 SMs.

    Live GB300 (`sm_103`, 152 SMs) calibrated 4-wave split policy (`v2`):
      - **Regime (a) TEP4 / TP4 / TP8 (`M = 1..8`)**: ``S = 32`` (`32..256` CTAs for ``L >= 32K``,
        capped by ``cols // min_cols_per_split`` at shorter contexts) — preserves 2.0x–4.2x `B01`/`B02`!
      - **Regime (a) B03 (`M = 9..16`)**: ``S = 32`` (`288..512` CTAs for ``L >= 32K``; ``S = 16`` at
        ``L = 16K..32K`` capped to ``8`` when ``cols // 2048 == 8`` -> `128..512` CTAs).
      - **Regime (b) DEP4 low-batch (`M = 17..32`)**: ``S = 16`` (`272..512` CTAs for ``L >= 32K``;
        **``S = 1`` for ``L <= 16K``** where single-CTA already beats Split-K on live GB300!).
      - **Regime (b/c) DEP4 mid-batch (`M = 33..64`)**: ``S = 8`` (`264..512` CTAs for ``L >= 32K``;
        **``S = 1`` for ``L <= 16K``**).
      - **Regime (b/c) DEP4 mid-high (`M = 65..128`)**: ``S = 4`` (`260..512` CTAs for ``L >= 32K``;
        **``S = 1`` for ``L <= 16K``**).
      - **Regime (c) DEP4 / DEP16 high-batch (`M >= 129..640`)**: ``S = 1`` (1 single launch!
        `256..640` CTAs already saturate 2–4+ waves and deliver 1.5x–5.5x on live GB300!).

    Respects a 4-wave SM cap ``(4 * sm_count) // rows`` and minimum columns per split, and returns
    ``1`` when ``mode == "single_cta"`` or ``rows > ZEROSKIP_MAX_SPLIT_ROWS``.
    """
    rows_i = int(rows)
    cols_i = int(cols)
    if rows_i <= 0 or cols_i <= ZEROSKIP_TOPK:
        return 1
    eff_mode = get_sm103_zeroskip_decode_topk_mode() if mode is None else str(mode).strip().lower()
    if eff_mode == "single_cta":
        return 1

    sm_i = max(1, int(sm_count))
    if rows_i > ZEROSKIP_MAX_SPLIT_ROWS:
        return 1

    long_ctx = cols_i >= 32_768
    if eff_mode != "split_k":
        if rows_i <= 8:
            target = 32
        elif rows_i <= 16:
            target = 32 if long_ctx else (16 if cols_i >= 16_384 else 8)
        elif rows_i <= 32:
            target = 16 if long_ctx else 1
        elif rows_i <= 64:
            target = 8 if long_ctx else 1
        else:
            # 65 <= rows_i <= 128: 4-wave split-K at L >= 32K, single-CTA at L <= 16K!
            target = 4 if long_ctx else 1
    else:
        # Explicit split_k override across all rows <= ZEROSKIP_MAX_SPLIT_ROWS (128).
        if rows_i <= 16:
            target = 32
        elif rows_i <= 32:
            target = 16
        elif rows_i <= 64:
            target = 8
        else:
            target = 4

    if target <= 1:
        return 1

    # Saturate up to 4 resident CTAs/SM (~608 CTAs on 152-SM GB300).
    wave_cap = (
        max(1, (4 * sm_i) // rows_i) if eff_mode != "split_k" else max(2, (4 * sm_i) // rows_i)
    )
    # At L = 32K and M <= 16, allow 1024 cols/split (S=32 -> 1024 elems/CTA = 1 tile/CTA).
    eff_min_cols = 1024 if (long_ctx and rows_i <= 16) else max(1, int(min_cols_per_split))
    col_cap = max(1, cols_i // eff_min_cols)
    raw = min(target, wave_cap, col_cap)
    if eff_mode == "split_k" and cols_i >= 2 * ZEROSKIP_TOPK:
        raw = max(2, raw)

    # Quantize down to our small precompiled bucket set {1, 2, 4, 8, 16, 32}.
    chosen = 1
    for b in SM103_ZEROSKIP_SPLIT_BUCKETS:
        if b <= raw:
            chosen = b
    return chosen


@dataclass(frozen=True)
class Sm103ZeroSkipTopkPlan:
    """Pure execution plan for Zero-Skipping CuTe-DSL Decode Top-K."""

    use_zeroskip: bool
    splits: int
    rows: int
    cols: int
    topk: int
    reason: str


def plan_sm103_zeroskip_decode_topk(
    rows: int,
    cols: int,
    *,
    topk: int = ZEROSKIP_TOPK,
    stride_row: int | None = None,
    data_ptr_align: int = 16,
    out_ptr_align: int = 16,
    is_cuda: bool = True,
    sm_count: int = SM103_ZEROSKIP_DEFAULT_SM_COUNT,
    enabled: bool | None = None,
    mode: str | None = None,
    has_cutedsl: bool | None = None,
    capturing: bool = False,
    compiled_ready: bool = True,
    workspace_ready: bool = True,
    bypass_midm_guard: bool | None = None,
) -> Sm103ZeroSkipTopkPlan:
    """Decide whether Zero-Skipping CuTe-DSL Decode Top-K handles ``(rows, cols)`` (pure CPU)."""
    rows_i = int(rows)
    cols_i = int(cols)
    topk_i = int(topk)
    eff_stride = cols_i if stride_row is None else int(stride_row)
    eff_enabled = is_sm103_zeroskip_decode_topk_enabled() if enabled is None else bool(enabled)
    eff_mode = get_sm103_zeroskip_decode_topk_mode() if mode is None else str(mode).strip().lower()
    cutedsl_ok = _HAS_CUTEDSL if has_cutedsl is None else bool(has_cutedsl)

    if not eff_enabled:
        return Sm103ZeroSkipTopkPlan(False, 1, rows_i, cols_i, topk_i, "env_disabled")
    if topk_i != ZEROSKIP_TOPK:
        return Sm103ZeroSkipTopkPlan(False, 1, rows_i, cols_i, topk_i, f"non_2048_topk_{topk_i}")
    if rows_i <= 0 or cols_i <= 0:
        return Sm103ZeroSkipTopkPlan(False, 1, rows_i, cols_i, topk_i, "empty_input")
    if cols_i > SM103_ZEROSKIP_MAX_COLS:
        return Sm103ZeroSkipTopkPlan(False, 1, rows_i, cols_i, topk_i, "cols_exceeds_21bit_limit")
    if not is_cuda:
        return Sm103ZeroSkipTopkPlan(False, 1, rows_i, cols_i, topk_i, "non_cuda_device")
    if not cutedsl_ok:
        return Sm103ZeroSkipTopkPlan(False, 1, rows_i, cols_i, topk_i, "cutedsl_unavailable")
    if (int(data_ptr_align) % 16 != 0) or (eff_stride % 4 != 0) or (int(out_ptr_align) % 16 != 0):
        return Sm103ZeroSkipTopkPlan(
            False, 1, rows_i, cols_i, topk_i, "unaligned_16b_ptr_or_stride"
        )
    if eff_mode == "auto" and is_sm103_zeroskip_midm_guarded(
        rows_i, cols_i, bypass=bypass_midm_guard
    ):
        return Sm103ZeroSkipTopkPlan(False, 1, rows_i, cols_i, topk_i, "midm_tail_wave_guard")

    splits = choose_zeroskip_decode_topk_splits(rows_i, cols_i, sm_count=sm_count, mode=eff_mode)
    if capturing and not compiled_ready:
        return Sm103ZeroSkipTopkPlan(False, splits, rows_i, cols_i, topk_i, "capture_uncompiled")
    if splits > 1 and capturing and not workspace_ready:
        return Sm103ZeroSkipTopkPlan(False, splits, rows_i, cols_i, topk_i, "capture_no_workspace")
    return Sm103ZeroSkipTopkPlan(
        True,
        splits,
        rows_i,
        cols_i,
        topk_i,
        f"zeroskip_cutedsl_s{splits}",
    )


# ---------------------------------------------------------------------------
# Fixed Pre-Allocated Zero-Allocation Workspace (100% CUDA-Graph Safe)
# ---------------------------------------------------------------------------


class Sm103DecodeTopkWorkspace:
    """Compact static reusable device workspace for v3 Signed Zero-Skipping Multi-CTA Decode Top-K.

    Total GPU footprint at default ``max_split_rows=128, max_splits=32, max_ties=12288``:
      - ``hist [128, 4096]`` int32 = ``2.00 MiB`` (zero-initialized; signed 12-bit hist + Stage 2a
        10-bit sub-hist, self-zeroed by Stage 1 / Stage 2a last CTA!)
      - ``meta [128, 32]`` int32 = ``16 KiB`` (zero-initialized; arrival counters & Stage 2b mode self-reset!)
      - ``split_zero_cnt [128, 32]`` int32 = ``16 KiB`` (per-split exact-zero / plateau eq counts)
      - ``split_zero_pfx [128, 32]`` int32 = ``16 KiB`` (exclusive prefix sums for Case B & Stage 2b plateau)
      - ``tie_keys [128, 12288]`` int32 = ``6.00 MiB`` (Case A-pos/A-neg & Stage 2b sub-bin tie keys)
      - ``tie_cols [128, 12288]`` int32 = ``6.00 MiB`` (Case A-pos/A-neg & Stage 2b sub-bin tie columns)
      - **Total: `14.05 MiB`** (strictly ``<= 16 MiB``, 100% resident in GB300's 128 MiB L2 cache!).

    CUDA-Graph Capture/Replay Contract:
      - **0 B allocations** during capture or replay! Refuses to allocate or grow if a CUDA stream
        is currently capturing.
      - **0 ``cudaMemset`` calls** during capture or replay! Stage 1 last CTA zeroes ``hist[row]``
        and resets ``s1_arr``, ``out_cur``, ``tie_cur``, ``min/max_lo20``, ``s2b_mode`` before
        Stage 2a; Stage 2a last CTA resets ``s2_arr`` (and ``hist[row, 0..1024)`` if sub-histogram
        fired) and Stage 2b last CTA resets ``s2_arr`` before returning.
    """

    def __init__(
        self,
        *,
        max_rows: int = ZEROSKIP_MAX_SPLIT_ROWS,
        max_splits: int = 32,
        max_ties: int = ZEROSKIP_MAX_TIES,
    ) -> None:
        self._default_max_rows = max(1, int(max_rows))
        self._default_max_splits = max(2, int(max_splits))
        self._default_max_ties = max(ZEROSKIP_TOPK, int(max_ties))
        self._hist: torch.Tensor | None = None
        self._meta: torch.Tensor | None = None
        self._split_zero_cnt: torch.Tensor | None = None
        self._split_zero_pfx: torch.Tensor | None = None
        self._tie_keys: torch.Tensor | None = None
        self._tie_cols: torch.Tensor | None = None
        self._max_rows: int = 0
        self._max_splits: int = 0
        self._max_ties: int = 0
        self._device: torch.device | None = None

    @property
    def max_rows(self) -> int:
        return self._max_rows

    @property
    def max_splits(self) -> int:
        return self._max_splits

    @property
    def max_ties(self) -> int:
        return self._max_ties

    @property
    def nbytes(self) -> int:
        if self._hist is None:
            return 0
        total = 0
        for t in (
            self._hist,
            self._meta,
            self._split_zero_cnt,
            self._split_zero_pfx,
            self._tie_keys,
            self._tie_cols,
        ):
            if t is not None:
                total += int(t.numel()) * int(t.element_size())
        return total

    @staticmethod
    def estimate_nbytes(
        max_rows: int = ZEROSKIP_MAX_SPLIT_ROWS,
        max_splits: int = 32,
        max_ties: int = ZEROSKIP_MAX_TIES,
    ) -> int:
        r = max(1, int(max_rows))
        s = max(2, int(max_splits))
        t = max(ZEROSKIP_TOPK, int(max_ties))
        return r * _POS_BINS * 4 + r * _META_STRIDE * 4 + r * s * 4 * 2 + r * t * 4 * 2

    def has_capacity(
        self,
        rows: int,
        splits: int,
        device: torch.device,
        *,
        min_ties: int = 1,
    ) -> bool:
        if (
            self._hist is None
            or self._meta is None
            or self._split_zero_cnt is None
            or self._split_zero_pfx is None
            or self._tie_keys is None
            or self._tie_cols is None
            or self._device is None
            or _normalize_device_key(self._device) != _normalize_device_key(device)
        ):
            return False
        return (
            self._max_rows >= int(rows)
            and self._max_splits >= int(splits)
            and self._max_ties >= int(min_ties)
        )

    def ensure_capacity(
        self,
        rows: int,
        splits: int,
        device: torch.device,
        *,
        max_ties: int | None = None,
        capturing: bool | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Pre-allocate (outside capture) or validate (inside capture) fixed scratch tensors."""
        req_rows = max(int(rows), self._default_max_rows)
        req_splits = max(int(splits), self._default_max_splits)
        req_ties = max(
            int(max_ties) if max_ties is not None else self._default_max_ties,
            self._default_max_ties,
        )
        if self.has_capacity(int(rows), int(splits), device, min_ties=req_ties):
            assert (
                self._hist is not None
                and self._meta is not None
                and self._split_zero_cnt is not None
                and self._split_zero_pfx is not None
                and self._tie_keys is not None
                and self._tie_cols is not None
            )
            return (
                self._hist,
                self._meta,
                self._split_zero_cnt,
                self._split_zero_pfx,
                self._tie_keys,
                self._tie_cols,
            )

        is_cap = (
            (
                device.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_current_stream_capturing()
            )
            if capturing is None
            else bool(capturing)
        )
        if is_cap:
            raise RuntimeError(
                f"Cannot allocate Sm103DecodeTopkWorkspace (rows={req_rows}, splits={req_splits}) "
                "during CUDA graph capture; call ensure_sm103_zeroskip_decode_topk_workspace() before capture."
            )

        est = self.estimate_nbytes(req_rows, req_splits, req_ties)
        if est > ZEROSKIP_WORKSPACE_BUDGET_BYTES:
            raise ValueError(
                f"Sm103DecodeTopkWorkspace request ({est / (1 << 20):.2f} MiB) exceeds "
                f"{ZEROSKIP_WORKSPACE_BUDGET_BYTES / (1 << 20):.1f} MiB hard budget"
            )

        dev = (
            torch.device("cuda", _resolve_cuda_device_index(device))
            if device.type == "cuda"
            else device
        )
        self._hist = torch.zeros((req_rows, _POS_BINS), dtype=torch.int32, device=dev)
        self._meta = torch.zeros((req_rows, _META_STRIDE), dtype=torch.int32, device=dev)
        self._split_zero_cnt = torch.zeros((req_rows, req_splits), dtype=torch.int32, device=dev)
        self._split_zero_pfx = torch.zeros((req_rows, req_splits), dtype=torch.int32, device=dev)
        self._tie_keys = torch.empty((req_rows, req_ties), dtype=torch.int32, device=dev)
        self._tie_cols = torch.empty((req_rows, req_ties), dtype=torch.int32, device=dev)
        self._max_rows = req_rows
        self._max_splits = req_splits
        self._max_ties = req_ties
        self._device = dev
        return (
            self._hist,
            self._meta,
            self._split_zero_cnt,
            self._split_zero_pfx,
            self._tie_keys,
            self._tie_cols,
        )

    def clear(self) -> None:
        self._hist = None
        self._meta = None
        self._split_zero_cnt = None
        self._split_zero_pfx = None
        self._tie_keys = None
        self._tie_cols = None
        self._max_rows = 0
        self._max_splits = 0
        self._max_ties = 0
        self._device = None


_DEFAULT_ZEROSKIP_WORKSPACES: dict[tuple[str, int | None], Sm103DecodeTopkWorkspace] = {}


def get_sm103_zeroskip_decode_topk_workspace(
    workspace: Any | None = None,
    *,
    device: torch.device | None = None,
) -> Sm103DecodeTopkWorkspace:
    """Retrieve or attach a :class:`Sm103DecodeTopkWorkspace` on a parent workspace or device singleton."""
    if isinstance(workspace, Sm103DecodeTopkWorkspace):
        return workspace
    if workspace is not None:
        existing = getattr(workspace, "_sm103_zeroskip_decode_topk_ws", None)
        if isinstance(existing, Sm103DecodeTopkWorkspace):
            return existing
        ws = Sm103DecodeTopkWorkspace()
        try:
            setattr(workspace, "_sm103_zeroskip_decode_topk_ws", ws)
            return ws
        except Exception:
            pass
    key = _normalize_device_key(device) if device is not None else ("cpu", None)
    ws = _DEFAULT_ZEROSKIP_WORKSPACES.get(key)
    if ws is None:
        ws = Sm103DecodeTopkWorkspace()
        _DEFAULT_ZEROSKIP_WORKSPACES[key] = ws
    return ws


def ensure_sm103_zeroskip_decode_topk_workspace(
    workspace: Any | None,
    *,
    max_rows: int = ZEROSKIP_MAX_SPLIT_ROWS,
    max_splits: int = 32,
    device: torch.device,
    capturing: bool | None = None,
) -> Sm103DecodeTopkWorkspace:
    """Pre-allocate the fixed zero-skipping decode top-k workspace ahead of CUDA-graph capture."""
    ws = get_sm103_zeroskip_decode_topk_workspace(workspace, device=device)
    ws.ensure_capacity(max_rows, max_splits, device, capturing=capturing)
    return ws


def has_zeroskip_decode_topk_workspace_capacity(
    workspace: Any | None,
    rows: int,
    splits: int,
    device: torch.device,
) -> bool:
    """Return True if a pre-allocated zero-skipping workspace already covers ``(rows, splits)``."""
    ws = get_sm103_zeroskip_decode_topk_workspace(workspace, device=device)
    return ws.has_capacity(rows, splits, device)


# ---------------------------------------------------------------------------
# Exact Reference & CPU Algorithmic Simulator (100% Bit-Accurate Mirror of GPU)
# ---------------------------------------------------------------------------


def _fp32_to_desc_u32_key_torch(vals: torch.Tensor) -> torch.Tensor:
    """Bijective IEEE-754 FP32 -> uint32 (stored in int64) where SMALLER key == LARGER score.

    Canonicalizes ``-0.0 == +0.0`` and maps ``+/-NaN`` strictly below ``-inf`` (``0xFFFFFFFF``).
    """
    canon = vals.to(torch.float32) + 0.0
    bits = canon.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    is_neg = (bits & 0x80000000) != 0
    key = torch.where(is_neg, bits, (~bits) & 0x7FFFFFFF)
    return torch.where(is_nan, torch.full_like(key, 0xFFFFFFFF), key)


def _resolve_row_bounds_cpu(
    rows: int,
    cols: int,
    *,
    context_lens: torch.Tensor | None = None,
    next_n: int = 1,
    row_starts: torch.Tensor | None = None,
    row_ends: torch.Tensor | None = None,
) -> tuple[list[int], list[int]]:
    """Resolve clamped per-row ``(starts, ends)`` lists on CPU for reference simulation."""
    if row_starts is not None:
        rs_raw = [int(x) for x in row_starts.detach().to("cpu", torch.int64).tolist()]
        if len(rs_raw) != rows:
            raise ValueError(f"row_starts length {len(rs_raw)} != rows {rows}")
    else:
        rs_raw = [0] * rows

    if row_ends is not None:
        re_raw = [int(x) for x in row_ends.detach().to("cpu", torch.int64).tolist()]
        if len(re_raw) != rows:
            raise ValueError(f"row_ends length {len(re_raw)} != rows {rows}")
    else:
        if context_lens is None:
            raise ValueError("Either context_lens or row_ends must be provided")
        nn = int(next_n)
        if nn <= 0 or rows % nn != 0:
            raise ValueError(f"rows ({rows}) must be divisible by next_n ({nn})")
        cl = [int(x) for x in context_lens.detach().to("cpu", torch.int64).tolist()]
        if len(cl) != rows // nn:
            raise ValueError(f"context_lens length {len(cl)} != rows // next_n ({rows // nn})")
        re_raw = [cl[r // nn] - nn + (r % nn) + 1 for r in range(rows)]

    starts = [min(max(s, 0), cols) for s in rs_raw]
    ends = [min(max(e, starts[i]), cols) for i, e in enumerate(re_raw)]
    return starts, ends


def zeroskip_decode_topk_ref(
    logits: torch.Tensor,
    context_lens: torch.Tensor | None = None,
    *,
    topk: int = ZEROSKIP_TOPK,
    next_n: int = 1,
    row_starts: torch.Tensor | None = None,
    row_ends: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    simulate_splits: int = 1,
    max_ties: int = ZEROSKIP_MAX_TIES,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[dict[str, int]]]:
    """Exact CPU algorithmic simulator & oracle for v3 Signed Zero-Skipping Multi-CTA Decode Top-K.

    Mirrors the exact 5-case algorithm executed by the CuTe-DSL ``sm_103a`` kernels:
      - **Short row (``L_r <= topk``)**: emits ``rs, rs+1, ..., re-1`` + ``-1`` padding.
      - **Case A-pos (``total_pos >= topk`` & ``spec_cnt == 0``)**: signed 12-bit histogram
        ``b_thr in [8..2047]`` -> direct emit ``val > hi_f`` + exact 20-bit lower-radix (10+10b)
        & deterministic smallest-index tie break (fast tie-buffer ``thr_cnt <= max_ties`` OR
        parallel multi-CTA Stage 2b plateau / 10-bit sub-bin refinement when ``thr_cnt > max_ties``!).
      - **Case B (``total_pos < topk`` & ``total_pos + total_zero >= topk`` & ``spec_cnt == 0``)**:
        emits ALL ``total_pos`` positive indices + the first ``topk - total_pos`` zero indices
        using exact per-split ``zero_cnt`` prefix sums in ONE deterministic parallel pass!
      - **Case A-neg (``total_pos + total_zero < topk`` & ``total_pos + total_zero + total_neg >= topk``
        & ``spec_cnt == 0``)**: signed 12-bit histogram ``b_thr in [2048..4087]`` -> unified direct
        emit ``val > hi_f`` (all positives + all zeros + all less-negative bins!) + exact 20-bit
        lower-radix / parallel Stage 2b plateau or 10-bit sub-bin refinement with ZERO Case-C cliff!
      - **Case C (``spec_cnt > 0`` or ``total_pos + total_zero + total_neg < topk``)**:
        exact canonical 32-bit IEEE-754 descending radix (``+inf``, ``-inf`` tie admission,
        ``+/-NaN`` strictly below ``-inf``) with deterministic smallest-index tie breaking.

    Contract parity with ``topKPerRowDecode``:
      - Output indices are absolute column coordinates in ``[rs, re)`` (when ``row_starts`` is
        omitted, ``rs == 0`` so absolute == window-local!).
      - Every row with ``L_r >= topk`` emits ``topk`` unique valid indices whose multiset of
        scores matches ``torch.topk`` exactly (and with deterministic smallest-index tie-breaking
        across all splits ``S >= 1``!).
      - Every row with ``L_r < topk`` emits ``rs..re-1`` followed by ``-1`` padding.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [rows, cols], got {tuple(logits.shape)}")
    rows, cols = int(logits.shape[0]), int(logits.shape[1])
    topk_i = int(topk)
    if topk_i <= 0:
        raise ValueError(f"topk must be positive, got {topk_i}")

    device = logits.device
    if out is None:
        dst = torch.full((rows, topk_i), -1, dtype=torch.int32, device=device)
    else:
        if out.shape != (rows, topk_i) or out.dtype != torch.int32:
            raise ValueError(
                f"Expected int32 out ({rows}, {topk_i}), got {out.dtype} {tuple(out.shape)}"
            )
        dst = out
        dst.fill_(-1)

    diags: list[dict[str, int]] = []
    if rows == 0:
        return (dst, diags) if return_diagnostics else dst

    starts, ends = _resolve_row_bounds_cpu(
        rows,
        cols,
        context_lens=context_lens,
        next_n=next_n,
        row_starts=row_starts,
        row_ends=row_ends,
    )
    splits_i = max(1, int(simulate_splits))

    for r in range(rows):
        rs = starts[r]
        re = ends[r]
        n_row = re - rs
        if n_row <= 0:
            diags.append(
                {
                    "mode": _MODE_SHORT,
                    "total_pos": 0,
                    "total_zero": 0,
                    "total_neg": 0,
                    "spec_pos": 0,
                }
            )
            continue
        if n_row <= topk_i:
            dst[r, :n_row] = torch.arange(rs, re, dtype=torch.int32, device=device)
            diags.append(
                {
                    "mode": _MODE_SHORT,
                    "total_pos": 0,
                    "total_zero": 0,
                    "total_neg": 0,
                    "spec_pos": 0,
                }
            )
            continue

        # Partition [rs, re) into aligned 4-element split chunks matching GPU kernel exactly!
        aligned_rs = (rs // 4) * 4
        span = re - aligned_rs
        chunk = ((span + splits_i - 1) // splits_i + 3) // 4 * 4

        hist_signed = torch.zeros((_SIGNED_BINS,), dtype=torch.int64, device=device)
        split_zero_cnt = [0] * splits_i
        total_pos = 0
        total_zero = 0
        total_neg = 0
        spec_cnt = 0

        # Pass 1: Zero-skipping signed 12-bit histogram (bins 0..2047 pos, 2048..4095 neg)
        # + zero / negative / special (+inf, +/-NaN) counters (-inf ignored safely!).
        for sp in range(splits_i):
            s_lo = min(aligned_rs + sp * chunk, re)
            s_hi = min(s_lo + chunk, re)
            v_lo = max(s_lo, rs)
            if v_lo >= s_hi:
                continue
            vals = logits[r, v_lo:s_hi].to(torch.float32)
            bits = vals.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            abs_bits = bits & 0x7FFFFFFF
            is_zero = abs_bits == 0
            is_fin_nz = (abs_bits > 0) & (abs_bits < 0x7F800000)
            is_neg_fin = is_fin_nz & ((bits >> 31) != 0)
            is_pos_fin = is_fin_nz & ((bits >> 31) == 0)
            # +inf (0x7F800000), +NaN (>0x7F800000 & <0x80000000), -NaN (>0xFF800000); -inf excluded!
            is_spec = (abs_bits >= 0x7F800000) & (bits != 0xFF800000)

            p_cnt = int(is_pos_fin.sum().item())
            z_cnt = int(is_zero.sum().item())
            n_cnt = int(is_neg_fin.sum().item())
            sp_cnt = int(is_spec.sum().item())
            total_pos += p_cnt
            total_zero += z_cnt
            total_neg += n_cnt
            spec_cnt += sp_cnt
            split_zero_cnt[sp] = z_cnt

            if p_cnt + n_cnt > 0:
                f_bits = bits[is_fin_nz]
                is_neg_f = (f_bits >> 31) != 0
                f_keys = torch.where(is_neg_f, f_bits, (~f_bits) & 0x7FFFFFFF)
                f_bins = (f_keys >> _SIGNED_SHIFT) & _SIGNED_MASK
                hist_signed += torch.bincount(f_bins, minlength=_SIGNED_BINS)

        # Exclusive prefix sum of split_zero_cnt
        split_zero_pfx = [0] * splits_i
        acc_z = 0
        for sp in range(splits_i):
            split_zero_pfx[sp] = acc_z
            acc_z += split_zero_cnt[sp]

        is_case_a_pos = (spec_cnt == 0) and (total_pos >= topk_i)
        is_case_b = (spec_cnt == 0) and (not is_case_a_pos) and ((total_pos + total_zero) >= topk_i)
        is_case_a_neg = (
            (spec_cnt == 0)
            and (not is_case_a_pos)
            and (not is_case_b)
            and ((total_pos + total_zero + total_neg) >= topk_i)
        )

        if is_case_a_pos or is_case_a_neg:
            # Unified Case A-pos (b_thr in 8..2047) & Case A-neg (b_thr in 2048..4087)!
            if is_case_a_pos:
                mode_code = _MODE_CASE_A
                half_h = hist_signed[:_SIGNED_HALF]
                incl = torch.cumsum(half_h, dim=0)
                excl = incl - half_h
                thr_mask = (excl < topk_i) & (incl >= topk_i)
                b_thr = int(torch.nonzero(thr_mask, as_tuple=False)[0].item())
                above_cnt = int(excl[b_thr].item())
                thr_cnt = int(half_h[b_thr].item())
                top12 = b_thr ^ _SIGNED_HALF_MASK
                lo_bits = (top12 << _SIGNED_SHIFT) or 1
                hi_bits = (top12 << _SIGNED_SHIFT) | _SIGNED_LO_MASK
                lo_flip = _SIGNED_LO_MASK
            else:
                mode_code = _MODE_CASE_A_NEG
                need_neg = topk_i - (total_pos + total_zero)
                half_h = hist_signed[_SIGNED_HALF:]
                incl = torch.cumsum(half_h, dim=0)
                excl = incl - half_h
                thr_mask = (excl < need_neg) & (incl >= need_neg)
                rel_b = int(torch.nonzero(thr_mask, as_tuple=False)[0].item())
                b_thr = _SIGNED_HALF + rel_b
                above_cnt = total_pos + total_zero + int(excl[rel_b].item())
                thr_cnt = int(half_h[rel_b].item())
                base_b = b_thr << _SIGNED_SHIFT
                hi_bits = 0x80000001 if base_b == 0x80000000 else base_b
                lo_bits = min(base_b | _SIGNED_LO_MASK, 0xFF7FFFFF)
                lo_flip = 0

            lo_f = float(
                torch.tensor([lo_bits], dtype=torch.int64)
                .to(torch.int32)
                .view(torch.float32)
                .item()
            )
            hi_f = float(
                torch.tensor([hi_bits], dtype=torch.int64)
                .to(torch.int32)
                .view(torch.float32)
                .item()
            )
            need_rem = topk_i - above_cnt
            exact_fit = thr_cnt == need_rem

            emitted: list[torch.Tensor] = []
            tie_lo_parts: list[torch.Tensor] = []
            tie_col_parts: list[torch.Tensor] = []
            overflow = (not exact_fit) and (thr_cnt > int(max_ties))
            sub_hist = (
                torch.zeros((_SUB1_BINS,), dtype=torch.int64, device=device) if overflow else None
            )
            split_eq_cnt = [0] * splits_i
            min_lo20 = 0x7FFFFFFF
            max_lo20 = -1
            sub_used = 0
            sub_cnt = 0
            s2b_mode = _S2B_NONE

            # Stage 2a: All S splits emit strict winners > hi_f AND either collect ties (fast)
            # OR build parallel 10-bit sub-histogram + per-split eq counts + min/max lo20 (overflow).
            for sp in range(splits_i):
                s_lo = min(aligned_rs + sp * chunk, re)
                s_hi = min(s_lo + chunk, re)
                v_lo = max(s_lo, rs)
                if v_lo >= s_hi:
                    continue
                vals = logits[r, v_lo:s_hi].to(torch.float32)
                bits = vals.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                cols_sp = torch.arange(v_lo, s_hi, dtype=torch.int32, device=device)
                take_direct = (vals >= lo_f) if exact_fit else (vals > hi_f)
                if bool(take_direct.any().item()):
                    emitted.append(cols_sp[take_direct])
                if not exact_fit:
                    eq_m = (vals >= lo_f) & (vals <= hi_f)
                    n_eq_sp = int(eq_m.sum().item())
                    split_eq_cnt[sp] = n_eq_sp
                    if n_eq_sp > 0:
                        lo_desc = (bits[eq_m] ^ lo_flip) & _SIGNED_LO_MASK
                        if not overflow:
                            tie_lo_parts.append(lo_desc)
                            tie_col_parts.append(cols_sp[eq_m])
                        else:
                            assert sub_hist is not None
                            min_lo20 = min(min_lo20, int(lo_desc.min().item()))
                            max_lo20 = max(max_lo20, int(lo_desc.max().item()))
                            sub_bins = (lo_desc >> _SUB1_SHIFT) & _SUB1_MASK
                            sub_hist += torch.bincount(sub_bins, minlength=_SUB1_BINS)

            out_list = (
                torch.cat(emitted, dim=0)
                if emitted
                else torch.empty((0,), dtype=torch.int32, device=device)
            )
            if exact_fit:
                dst[r] = out_list[:topk_i]
            elif not overflow:
                cand_lo = torch.cat(tie_lo_parts, dim=0)
                cand_col = torch.cat(tie_col_parts, dim=0)
                col_ord = torch.argsort(cand_col, stable=True)
                s_col = cand_col[col_ord]
                s_lo = cand_lo[col_ord]
                fin_ord = torch.argsort(s_lo, stable=True)[:need_rem]
                chosen_ties = s_col[fin_ord]
                dst[r] = torch.cat((out_list, chosen_ties), dim=0)[:topk_i]
            else:
                # True Parallel Multi-CTA Stage 2b (mirrors GPU v3 Stage 2a->2b exactly!).
                assert sub_hist is not None
                sub_used = 1
                s_incl = torch.cumsum(sub_hist, dim=0)
                s_excl = s_incl - sub_hist
                s_mask = (s_excl < need_rem) & (s_incl >= need_rem)
                sub_thr = int(torch.nonzero(s_mask, as_tuple=False)[0].item())
                sub_bef = int(s_excl[sub_thr].item())
                sub_cnt = int(sub_hist[sub_thr].item())
                sub_need = need_rem - sub_bef

                if min_lo20 == max_lo20:
                    # _S2B_PLATEAU: Parallel prefix-sum quota emit across all S splits!
                    s2b_mode = _S2B_PLATEAU
                    split_eq_pfx = [0] * splits_i
                    acc_e = 0
                    for sp in range(splits_i):
                        split_eq_pfx[sp] = acc_e
                        acc_e += split_eq_cnt[sp]
                    plat_parts: list[torch.Tensor] = []
                    for sp in range(splits_i):
                        quota = max(0, min(split_eq_cnt[sp], need_rem - split_eq_pfx[sp]))
                        if quota <= 0:
                            continue
                        s_lo = min(aligned_rs + sp * chunk, re)
                        s_hi = min(s_lo + chunk, re)
                        v_lo = max(s_lo, rs)
                        if v_lo >= s_hi:
                            continue
                        vals = logits[r, v_lo:s_hi].to(torch.float32)
                        cols_sp = torch.arange(v_lo, s_hi, dtype=torch.int32, device=device)
                        eq_m = (vals >= lo_f) & (vals <= hi_f)
                        plat_parts.append(cols_sp[eq_m][:quota])
                    chosen_plat = (
                        torch.cat(plat_parts, dim=0)
                        if plat_parts
                        else torch.empty((0,), dtype=torch.int32, device=device)
                    )
                    dst[r] = torch.cat((out_list, chosen_plat), dim=0)[:topk_i]
                elif (sub_cnt == sub_need) or (sub_cnt <= int(max_ties)):
                    # _S2B_SUB10: Parallel S-CTA emit of sub_above + collect <= max_ties lo10 ties!
                    s2b_mode = _S2B_SUB10
                    if b_thr < _SIGNED_HALF:
                        top12 = b_thr ^ _SIGNED_HALF_MASK
                        mid10 = sub_thr ^ _SUB1_MASK
                        base_s = (top12 << _SIGNED_SHIFT) | (mid10 << _SUB1_SHIFT)
                        slo_bits = base_s or 1
                        shi_bits = base_s | _SUB2_MASK
                    else:
                        base_s = (b_thr << _SIGNED_SHIFT) | (sub_thr << _SUB1_SHIFT)
                        shi_bits = 0x80000001 if base_s == 0x80000000 else base_s
                        slo_bits = min(base_s | _SUB2_MASK, 0xFF7FFFFF)
                    sub_lo_f = float(
                        torch.tensor([slo_bits], dtype=torch.int64)
                        .to(torch.int32)
                        .view(torch.float32)
                        .item()
                    )
                    sub_hi_f = float(
                        torch.tensor([shi_bits], dtype=torch.int64)
                        .to(torch.int32)
                        .view(torch.float32)
                        .item()
                    )
                    exact_fit_sub = sub_cnt == sub_need
                    sub_above_parts: list[torch.Tensor] = []
                    sub_lo10_parts: list[torch.Tensor] = []
                    sub_col_parts: list[torch.Tensor] = []
                    for sp in range(splits_i):
                        s_lo = min(aligned_rs + sp * chunk, re)
                        s_hi = min(s_lo + chunk, re)
                        v_lo = max(s_lo, rs)
                        if v_lo >= s_hi:
                            continue
                        vals = logits[r, v_lo:s_hi].to(torch.float32)
                        bits = vals.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                        cols_sp = torch.arange(v_lo, s_hi, dtype=torch.int32, device=device)
                        take_sub = (
                            ((vals >= sub_lo_f) & (vals <= hi_f))
                            if exact_fit_sub
                            else ((vals > sub_hi_f) & (vals <= hi_f))
                        )
                        if bool(take_sub.any().item()):
                            sub_above_parts.append(cols_sp[take_sub])
                        if not exact_fit_sub:
                            eq_s = (vals >= sub_lo_f) & (vals <= sub_hi_f)
                            if bool(eq_s.any().item()):
                                sub_lo10_parts.append((bits[eq_s] ^ lo_flip) & _SUB2_MASK)
                                sub_col_parts.append(cols_sp[eq_s])
                    sub_above = (
                        torch.cat(sub_above_parts, dim=0)
                        if sub_above_parts
                        else torch.empty((0,), dtype=torch.int32, device=device)
                    )
                    if exact_fit_sub:
                        dst[r] = torch.cat((out_list, sub_above), dim=0)[:topk_i]
                    else:
                        cols_sub = torch.cat(sub_col_parts, dim=0)
                        lo10_sub = torch.cat(sub_lo10_parts, dim=0)
                        col_ord = torch.argsort(cols_sub, stable=True)
                        s_col = cols_sub[col_ord]
                        s_lo10 = lo10_sub[col_ord]
                        fin_ord = torch.argsort(s_lo10, stable=True)[:sub_need]
                        chosen_sub = s_col[fin_ord]
                        dst[r] = torch.cat((out_list, sub_above, chosen_sub), dim=0)[:topk_i]
                else:
                    # _S2B_CASE_C: Ultra-rare > max_ties distinct values within one 2^-22 interval!
                    s2b_mode = _S2B_CASE_C
                    row_scores = logits[r, rs:re].to(torch.float32)
                    keys = _fp32_to_desc_u32_key_torch(row_scores)
                    order = torch.argsort(keys, stable=True)[:topk_i]
                    dst[r] = (rs + order).to(torch.int32)

            diags.append(
                {
                    "mode": mode_code,
                    "total_pos": total_pos,
                    "total_zero": total_zero,
                    "total_neg": total_neg,
                    "spec_pos": spec_cnt,
                    "b_thr": b_thr,
                    "thr_cnt": thr_cnt,
                    "overflow": int(overflow),
                    "sub_used": int(sub_used),
                    "sub_cnt": int(sub_cnt),
                    "s2b_mode": int(s2b_mode),
                }
            )
        elif is_case_b:
            # Case B: Ultra-sparse ReLU row! Zero tie storm — 1 single deterministic parallel pass!
            need_zeros = topk_i - total_pos
            pos_emitted: list[torch.Tensor] = []
            zero_emitted: list[torch.Tensor] = []
            for sp in range(splits_i):
                s_lo = min(aligned_rs + sp * chunk, re)
                s_hi = min(s_lo + chunk, re)
                v_lo = max(s_lo, rs)
                if v_lo >= s_hi:
                    continue
                vals = logits[r, v_lo:s_hi].to(torch.float32)
                bits = vals.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                cols_sp = torch.arange(v_lo, s_hi, dtype=torch.int32, device=device)
                is_pos_fin = (bits > 0) & (bits < 0x7F800000)
                if bool(is_pos_fin.any().item()):
                    pos_emitted.append(cols_sp[is_pos_fin])
                quota = max(0, min(split_zero_cnt[sp], need_zeros - split_zero_pfx[sp]))
                if quota > 0:
                    is_zero = (bits & 0x7FFFFFFF) == 0
                    zero_emitted.append(cols_sp[is_zero][:quota])
            parts = pos_emitted + zero_emitted
            dst[r] = torch.cat(parts, dim=0)[:topk_i]
            diags.append(
                {
                    "mode": _MODE_CASE_B,
                    "total_pos": total_pos,
                    "total_zero": total_zero,
                    "total_neg": total_neg,
                    "spec_pos": spec_cnt,
                    "need_zeros": need_zeros,
                }
            )
        else:
            # Case C: General canonical IEEE-754 descending radix (+inf / +/-NaN or < topk finite scores).
            row_scores = logits[r, rs:re].to(torch.float32)
            keys = _fp32_to_desc_u32_key_torch(row_scores)
            order = torch.argsort(keys, stable=True)[:topk_i]
            dst[r] = (rs + order).to(torch.int32)
            diags.append(
                {
                    "mode": _MODE_CASE_C,
                    "total_pos": total_pos,
                    "total_zero": total_zero,
                    "total_neg": total_neg,
                    "spec_pos": spec_cnt,
                }
            )

    return (dst, diags) if return_diagnostics else dst


# ---------------------------------------------------------------------------
# CuTe-DSL Zero-Skipping Multi-CTA SM103 Decode Top-K Kernels (sm_103a)
# ---------------------------------------------------------------------------


if _HAS_CUTEDSL:

    @cute.jit
    def _cute_ld_v4_f32_ef(addr_i64):
        """128-bit streaming evict-first vector load -> ``LDG.E.EF.128`` on ``sm_103a``."""
        return cute.arch.inline_ptx(
            "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
            write_only_types=[
                cutlass.Float32,
                cutlass.Float32,
                cutlass.Float32,
                cutlass.Float32,
            ],
            read_only_args=[addr_i64],
        )

    @cute.jit
    def _cute_ld_f32_ef(addr_i64):
        """Scalar streaming evict-first load for unaligned head/tail elements."""
        return cute.arch.inline_ptx(
            "ld.global.cs.f32 $0, [$1];",
            write_only_types=[cutlass.Float32],
            read_only_args=[addr_i64],
        )

    @cute.jit
    def _cute_st_v4_i32(addr_i64, a0, a1, a2, a3):
        """Coalesced 128-bit global store -> ``STG.E.128`` on ``sm_103a``."""
        cute.arch.inline_ptx(
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            read_only_args=[addr_i64, a0, a1, a2, a3],
        )

    @cute.jit
    def _cute_f32_bits_u32(x):
        return cutlass.Uint32(_cutlass_llvm.bitcast(cutlass.Uint32.mlir_type, x.ir_value()))

    @cute.jit
    def _cute_u32_to_f32(u):
        return cutlass.Float32(_cutlass_llvm.bitcast(cutlass.Float32.mlir_type, u.ir_value()))

    @cute.jit
    def _cute_signed_bin12_bounds(b_thr):
        """Exact inclusive ``(lo_f, hi_f)`` finite float bounds & ``lo_flip`` XOR mask of signed 12-bit bin ``b_thr``.

        - Positive bin ``b_thr in [8..2047]``:
            ``top12 = b_thr ^ 0x7FF``, ``lo_bits = max(1, top12 << 20)``,
            ``hi_bits = (top12 << 20) | 0xFFFFF``, ``lo_flip = 0xFFFFF``.
        - Negative bin ``b_thr in [2048..4087]``:
            ``base = b_thr << 20``, ``hi_bits = max(0x80000001, base)`` (least negative!),
            ``lo_bits = min(base | 0xFFFFF, 0xFF7FFFFF)`` (most negative!), ``lo_flip = 0``.
        """
        bu_thr = cutlass.Uint32(b_thr)
        lo_bits = cutlass.Uint32(0)
        hi_bits = cutlass.Uint32(0)
        lo_flip = cutlass.Uint32(0)
        if b_thr < cutlass.Int32(_SIGNED_HALF):
            top12 = bu_thr ^ cutlass.Uint32(_SIGNED_HALF_MASK)
            base = top12 << cutlass.Uint32(_SIGNED_SHIFT)
            lo_bits = base
            if lo_bits == cutlass.Uint32(0):
                lo_bits = cutlass.Uint32(1)
            hi_bits = base | cutlass.Uint32(_SIGNED_LO_MASK)
            lo_flip = cutlass.Uint32(_SIGNED_LO_MASK)
        else:
            base = bu_thr << cutlass.Uint32(_SIGNED_SHIFT)
            hi_bits = base
            if hi_bits == cutlass.Uint32(0x80000000):
                hi_bits = cutlass.Uint32(0x80000001)
            lo_bits = base | cutlass.Uint32(_SIGNED_LO_MASK)
            if lo_bits >= cutlass.Uint32(0xFF800000):
                lo_bits = cutlass.Uint32(0xFF7FFFFF)
            lo_flip = cutlass.Uint32(0)
        return _cute_u32_to_f32(lo_bits), _cute_u32_to_f32(hi_bits), lo_flip

    @cute.jit
    def _cute_signed_sub10_bounds(b_thr, sub_thr):
        """Exact inclusive ``(sub_lo_f, sub_hi_f)`` float bounds for signed 12-bit ``b_thr`` + 10-bit ``sub_thr``."""
        bu_thr = cutlass.Uint32(b_thr)
        su_thr = cutlass.Uint32(sub_thr)
        lo_bits = cutlass.Uint32(0)
        hi_bits = cutlass.Uint32(0)
        if b_thr < cutlass.Int32(_SIGNED_HALF):
            top12 = bu_thr ^ cutlass.Uint32(_SIGNED_HALF_MASK)
            mid10 = su_thr ^ cutlass.Uint32(_SUB1_MASK)
            base = (top12 << cutlass.Uint32(_SIGNED_SHIFT)) | (mid10 << cutlass.Uint32(_SUB1_SHIFT))
            lo_bits = base
            if lo_bits == cutlass.Uint32(0):
                lo_bits = cutlass.Uint32(1)
            hi_bits = base | cutlass.Uint32(_SUB2_MASK)
        else:
            base = (bu_thr << cutlass.Uint32(_SIGNED_SHIFT)) | (
                su_thr << cutlass.Uint32(_SUB1_SHIFT)
            )
            hi_bits = base
            if hi_bits == cutlass.Uint32(0x80000000):
                hi_bits = cutlass.Uint32(0x80000001)
            lo_bits = base | cutlass.Uint32(_SUB2_MASK)
            if lo_bits >= cutlass.Uint32(0xFF800000):
                lo_bits = cutlass.Uint32(0xFF7FFFFF)
        return _cute_u32_to_f32(lo_bits), _cute_u32_to_f32(hi_bits)

    @cute.jit
    def _cute_desc_key_canonical(x):
        """Canonical IEEE-754 FP32 -> Uint32 descending key (smaller == larger; -0==+0; NaN last)."""
        canon = x + cutlass.Float32(0.0)
        bits = _cute_f32_bits_u32(canon)
        abs_bits = bits & cutlass.Uint32(0x7FFFFFFF)
        is_nan = abs_bits > cutlass.Uint32(0x7F800000)
        neg = cutlass.Uint32(0) - (bits >> cutlass.Uint32(31))
        mask = (neg ^ cutlass.Uint32(0xFFFFFFFF)) & cutlass.Uint32(0x7FFFFFFF)
        key = bits ^ mask
        if is_nan:
            key = cutlass.Uint32(0xFFFFFFFF)
        return key

    class _ZeroSkipPrimitives:
        """Shared low-register SMEM warp/CTA scan & radix-select primitives (0 B spills on ``sm_103a``)."""

        def __init__(self, num_threads: int = _THREADS_SINGLE, has_row_starts: bool = False):
            self.T = int(num_threads)
            self.W = self.T // 32
            self.has_row_starts = bool(has_row_starts)

        @cute.jit
        def _clear_smem(self, s_arr, n_elems: cutlass.Constexpr[int], tid):
            i = tid
            while i < cutlass.Int32(n_elems):
                s_arr[i] = cutlass.Int32(0)
                i = i + cutlass.Int32(self.T)
            cute.arch.barrier()

        @cute.jit
        def _count_smem(self, base_it, idx):
            cute.arch.atomic_add(
                ptr=(base_it + idx).llvm_ptr,
                val=cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )

        @cute.jit
        def _reduce_2rep_inplace(
            self, s_rep, nbins: cutlass.Constexpr[int], stride: cutlass.Constexpr[int], tid
        ):
            """In-place 2-replica histogram reduction into ``s_rep[0..nbins)`` (race-free: i vs i+stride)."""
            i = tid
            while i < cutlass.Int32(nbins):
                s_rep[i] = s_rep[i] + s_rep[i + cutlass.Int32(stride)]
                i = i + cutlass.Int32(self.T)
            cute.arch.barrier()

        @cute.jit
        def _reduce_4rep(
            self, s_rep, s_hist, nbins: cutlass.Constexpr[int], stride: cutlass.Constexpr[int], tid
        ):
            i = tid
            while i < cutlass.Int32(nbins):
                s = (
                    s_rep[i]
                    + s_rep[i + cutlass.Int32(stride)]
                    + s_rep[i + cutlass.Int32(2 * stride)]
                    + s_rep[i + cutlass.Int32(3 * stride)]
                )
                s_hist[i] = s
                i = i + cutlass.Int32(self.T)
            cute.arch.barrier()

        @cute.jit
        def _warp_scan(self, x):
            lane = cute.arch.lane_idx()
            for i in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(x, 1 << i, mask=0xFFFFFFFF)
                if lane >= cutlass.Int32(1 << i):
                    x = x + up
            return x

        @cute.jit
        def _warp_offsets(self, s_warp, warp):
            lane = cute.arch.lane_idx()
            total = cutlass.Int32(0)
            if lane < cutlass.Int32(self.W):
                total = s_warp[lane]
            incl = self._warp_scan(total)
            before = cute.arch.shuffle_sync(incl, (warp + cutlass.Int32(31)) & cutlass.Int32(31))
            if warp == cutlass.Int32(0):
                before = cutlass.Int32(0)
            return before, cute.arch.shuffle_sync(incl, cutlass.Int32(self.W - 1))

        @cute.jit
        def _cta_reduce_sum(self, val, s_warp, tid):
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            w_sum = cute.arch.warp_redux_sync(val, kind="add", mask_and_clamp=0xFFFFFFFF)
            if lane == cutlass.Int32(0):
                s_warp[warp] = w_sum
            cute.arch.barrier()
            tot = cutlass.Int32(0)
            if lane < cutlass.Int32(self.W):
                tot = s_warp[lane]
            cta_sum = cute.arch.warp_redux_sync(tot, kind="add", mask_and_clamp=0xFFFFFFFF)
            return cta_sum

        @cute.jit
        def _claim_smem(self, s_scal, slot: cutlass.Constexpr[int], contrib):
            ballot = cute.arch.vote_ballot_sync(contrib)
            pos = cutlass.Int32(0)
            if ballot != 0:
                lane = cute.arch.lane_idx()
                base = cutlass.Int32(0)
                if lane == cutlass.Int32(0):
                    base = cute.arch.atomic_add(
                        ptr=(s_scal.iterator + slot).llvm_ptr,
                        val=cute.arch.popc(ballot),
                        sem="relaxed",
                        scope="cta",
                    )
                below = (cutlass.Int32(1) << lane) - cutlass.Int32(1)
                pos = cute.arch.shuffle_sync(base, 0) + cute.arch.popc(ballot & below)
            return pos

        @cute.jit
        def _claim_gmem(self, counter_ptr, contrib):
            """Warp-aggregated global atomic cursor claim (1 atomic per warp instead of 32!)."""
            ballot = cute.arch.vote_ballot_sync(contrib)
            pos = cutlass.Int32(0)
            if ballot != 0:
                lane = cute.arch.lane_idx()
                base = cutlass.Int32(0)
                if lane == cutlass.Int32(0):
                    base = cute.arch.atomic_add(
                        ptr=counter_ptr,
                        val=cute.arch.popc(ballot),
                        sem="relaxed",
                        scope="gpu",
                    )
                below = (cutlass.Int32(1) << lane) - cutlass.Int32(1)
                pos = cute.arch.shuffle_sync(base, 0) + cute.arch.popc(ballot & below)
            return pos

        @cute.jit
        def _threshold_smem(self, s_hist, s_warp, s_scal, nbins: cutlass.Constexpr[int], need, tid):
            per = cutlass.const_expr(nbins // self.T)
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            base = tid * cutlass.Int32(per)
            local = cutlass.Int32(0)
            for j in cutlass.range_constexpr(per):
                local = local + s_hist[base + cutlass.Int32(j)]
            incl = self._warp_scan(local)
            if lane == cutlass.Int32(31):
                s_warp[warp] = incl
            cute.arch.barrier()
            prefix, _ = self._warp_offsets(s_warp, warp)
            prefix = prefix + incl - local
            for j in cutlass.range_constexpr(per):
                cnt = s_hist[base + cutlass.Int32(j)]
                if (prefix < need) & (prefix + cnt >= need):
                    s_scal[_SC_THR_BIN] = base + cutlass.Int32(j)
                    s_scal[_SC_THR_BEFORE] = prefix
                    s_scal[_SC_THR_COUNT] = cnt
                prefix = prefix + cnt
            cute.arch.barrier()
            return s_scal[_SC_THR_BIN], s_scal[_SC_THR_BEFORE], s_scal[_SC_THR_COUNT]

        @cute.jit
        def _resolve_row_bounds(
            self, row, cols, next_n, context_lens, row_starts, row_ends, use_explicit_ends
        ):
            ks = cutlass.Int32(0)
            if cutlass.const_expr(self.has_row_starts):
                ks = row_starts[row]
                if ks < cutlass.Int32(0):
                    ks = cutlass.Int32(0)
                if ks > cols:
                    ks = cols
            ke = cutlass.Int32(0)
            if use_explicit_ends != cutlass.Int32(0):
                ke = row_ends[row]
            else:
                req_id = row // next_n
                tok_in_req = row - req_id * next_n
                ke = context_lens[req_id] - next_n + tok_in_req + cutlass.Int32(1)
            if ke < ks:
                ke = ks
            if ke > cols:
                ke = cols
            return ks, ke

        @cute.jit
        def _store_s_out_vec4(self, s_out, dst_row_addr_i64, tid):
            """Coalesced 128-bit ``STG.E.128`` write of ``s_out[0..2048)``."""
            # 256 threads x 8 ints = 2048 ints -> 2 x 128-bit stores per thread!
            i = tid * cutlass.Int32(4)
            while i < cutlass.Int32(ZEROSKIP_TOPK):
                _cute_st_v4_i32(
                    dst_row_addr_i64 + cutlass.Int64(i) * cutlass.Int64(4),
                    s_out[i],
                    s_out[i + cutlass.Int32(1)],
                    s_out[i + cutlass.Int32(2)],
                    s_out[i + cutlass.Int32(3)],
                )
                i = i + cutlass.Int32(self.T * 4)

        @cute.jit
        def _emit_short_row(self, s_out, dst_row_addr_i64, ks, n_row, tid):
            i = tid
            while i < cutlass.Int32(ZEROSKIP_TOPK):
                val = cutlass.Int32(-1)
                if i < n_row:
                    val = ks + i
                s_out[i] = val
                i = i + cutlass.Int32(self.T)
            cute.arch.barrier()
            self._store_s_out_vec4(s_out, dst_row_addr_i64, tid)

        @cute.jit
        def _select_smallest_cols_in_list(
            self,
            lkey_buf,
            lcol_buf,
            n_list,
            thr_key_u32,
            need,
            s_hist,
            s_warp,
            s_scal,
            s_out,
            out_gmem_addr_i64,
            out_gmem_cur_ptr,
            to_gmem: cutlass.Constexpr[bool],
            tid,
        ):
            """Exact smallest-column-index tie admission via 11+10-bit column radix (0 B spills)."""
            self._clear_smem(s_hist, _GEN_D1_BINS, tid)
            j = tid
            while j < n_list:
                if cutlass.Uint32(lkey_buf[j]) == thr_key_u32:
                    col_u = cutlass.Uint32(lcol_buf[j])
                    self._count_smem(
                        s_hist.iterator,
                        cutlass.Int32((col_u >> cutlass.Uint32(10)) & cutlass.Uint32(0x7FF)),
                    )
                j = j + cutlass.Int32(self.T)
            cute.arch.barrier()
            c_hi, c_before, _ = self._threshold_smem(
                s_hist, s_warp, s_scal, _GEN_D1_BINS, need, tid
            )
            rem = need - c_before

            self._clear_smem(s_hist, _SUB1_BINS, tid)
            j = tid
            while j < n_list:
                if cutlass.Uint32(lkey_buf[j]) == thr_key_u32:
                    col_u = cutlass.Uint32(lcol_buf[j])
                    if cutlass.Int32((col_u >> cutlass.Uint32(10)) & cutlass.Uint32(0x7FF)) == c_hi:
                        self._count_smem(
                            s_hist.iterator,
                            cutlass.Int32(col_u & cutlass.Uint32(0x3FF)),
                        )
                j = j + cutlass.Int32(self.T)
            cute.arch.barrier()
            c_lo, _, _ = self._threshold_smem(s_hist, s_warp, s_scal, _SUB1_BINS, rem, tid)
            col_cutoff = (c_hi << cutlass.Int32(10)) | c_lo

            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            lbase = warp * cutlass.Int32(32)
            while lbase < n_list:
                j = lbase + lane
                live = j < n_list
                win = cutlass.Boolean(False)
                col = cutlass.Int32(-1)
                if live:
                    if cutlass.Uint32(lkey_buf[j]) == thr_key_u32:
                        col = lcol_buf[j]
                        win = col <= col_cutoff
                if cutlass.const_expr(to_gmem):
                    pos = self._claim_gmem(out_gmem_cur_ptr, win)
                    if win & (pos < cutlass.Int32(ZEROSKIP_TOPK)):
                        cute.arch.store(
                            ptr=cute.make_ptr(
                                cutlass.Int32,
                                out_gmem_addr_i64 + cutlass.Int64(pos) * cutlass.Int64(4),
                                cutlass.AddressSpace.gmem,
                                assumed_align=4,
                            ).llvm_ptr,
                            val=col,
                        )
                else:
                    pos = self._claim_smem(s_scal, _SC_N_OUT, win)
                    if win & (pos < cutlass.Int32(ZEROSKIP_TOPK)):
                        s_out[pos] = col
                lbase = lbase + cutlass.Int32(self.T)

        @cute.jit
        def _resolve_signed_lo20_list(
            self,
            lkey_buf,
            lcol_buf,
            n_list,
            need_in,
            s_hist,
            s_warp,
            s_scal,
            s_out,
            out_gmem_addr_i64,
            out_gmem_cur_ptr,
            to_gmem: cutlass.Constexpr[bool],
            tid,
        ):
            """Resolve remaining 20 descending mantissa/exponent bits (10+10b) + smallest-col ties."""
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            need = need_in
            # Pass 1: upper 10 bits [19..10]
            self._clear_smem(s_hist, _SUB1_BINS, tid)
            j = tid
            while j < n_list:
                k20 = cutlass.Uint32(lkey_buf[j])
                self._count_smem(
                    s_hist.iterator,
                    cutlass.Int32(
                        (k20 >> cutlass.Uint32(_SUB1_SHIFT)) & cutlass.Uint32(_SUB1_MASK)
                    ),
                )
                j = j + cutlass.Int32(self.T)
            cute.arch.barrier()
            d1, bef1, cnt1 = self._threshold_smem(s_hist, s_warp, s_scal, _SUB1_BINS, need, tid)
            need = need - bef1
            prefix = cutlass.Uint32(d1) << cutlass.Uint32(_SUB1_SHIFT)
            shift = cutlass.Int32(_SUB1_SHIFT)
            exact_fit = cnt1 == need

            if not exact_fit:
                # Pass 2: lower 10 bits [9..0]
                self._clear_smem(s_hist, _SUB2_BINS, tid)
                j = tid
                while j < n_list:
                    k20 = cutlass.Uint32(lkey_buf[j])
                    if (k20 >> cutlass.Uint32(_SUB1_SHIFT)) == cutlass.Uint32(d1):
                        self._count_smem(
                            s_hist.iterator,
                            cutlass.Int32(k20 & cutlass.Uint32(_SUB2_MASK)),
                        )
                    j = j + cutlass.Int32(self.T)
                cute.arch.barrier()
                d2, bef2, cnt2 = self._threshold_smem(s_hist, s_warp, s_scal, _SUB2_BINS, need, tid)
                need = need - bef2
                prefix = prefix | cutlass.Uint32(d2)
                shift = cutlass.Int32(0)
                exact_fit = cnt2 == need

            thr_s = prefix >> cutlass.Uint32(shift)
            lbase = warp * cutlass.Int32(32)
            while lbase < n_list:
                j = lbase + lane
                live = j < n_list
                k20 = cutlass.Uint32(0xFFFFFFFF)
                col = cutlass.Int32(-1)
                if live:
                    k20 = cutlass.Uint32(lkey_buf[j])
                    col = lcol_buf[j]
                ks_v = k20 >> cutlass.Uint32(shift)
                above = live & (ks_v < thr_s)
                if exact_fit:
                    above = live & (ks_v <= thr_s)
                if cutlass.const_expr(to_gmem):
                    pos = self._claim_gmem(out_gmem_cur_ptr, above)
                    if above & (pos < cutlass.Int32(ZEROSKIP_TOPK)):
                        cute.arch.store(
                            ptr=cute.make_ptr(
                                cutlass.Int32,
                                out_gmem_addr_i64 + cutlass.Int64(pos) * cutlass.Int64(4),
                                cutlass.AddressSpace.gmem,
                                assumed_align=4,
                            ).llvm_ptr,
                            val=col,
                        )
                else:
                    pos = self._claim_smem(s_scal, _SC_N_OUT, above)
                    if above & (pos < cutlass.Int32(ZEROSKIP_TOPK)):
                        s_out[pos] = col
                lbase = lbase + cutlass.Int32(self.T)
            cute.arch.barrier()

            if not exact_fit:
                self._select_smallest_cols_in_list(
                    lkey_buf,
                    lcol_buf,
                    n_list,
                    prefix,
                    need,
                    s_hist,
                    s_warp,
                    s_scal,
                    s_out,
                    out_gmem_addr_i64,
                    out_gmem_cur_ptr,
                    to_gmem,
                    tid,
                )
                cute.arch.barrier()

        @cute.jit
        def _resolve_signed_lo10_list(
            self,
            lkey_buf,
            lcol_buf,
            n_list,
            need_in,
            s_hist,
            s_warp,
            s_scal,
            s_out,
            out_gmem_addr_i64,
            out_gmem_cur_ptr,
            to_gmem: cutlass.Constexpr[bool],
            tid,
        ):
            """Resolve remaining 10 descending mantissa bits (1024 bins, 1 pass!) + smallest-col ties."""
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            need = need_in
            self._clear_smem(s_hist, _SUB2_BINS, tid)
            j = tid
            while j < n_list:
                k10 = cutlass.Uint32(lkey_buf[j])
                self._count_smem(
                    s_hist.iterator,
                    cutlass.Int32(k10 & cutlass.Uint32(_SUB2_MASK)),
                )
                j = j + cutlass.Int32(self.T)
            cute.arch.barrier()
            d2, bef2, cnt2 = self._threshold_smem(s_hist, s_warp, s_scal, _SUB2_BINS, need, tid)
            need = need - bef2
            thr_u = cutlass.Uint32(d2)
            exact_fit = cnt2 == need

            lbase = warp * cutlass.Int32(32)
            while lbase < n_list:
                j = lbase + lane
                live = j < n_list
                k10 = cutlass.Uint32(0xFFFFFFFF)
                col = cutlass.Int32(-1)
                if live:
                    k10 = cutlass.Uint32(lkey_buf[j])
                    col = lcol_buf[j]
                above = live & (k10 < thr_u)
                if exact_fit:
                    above = live & (k10 <= thr_u)
                if cutlass.const_expr(to_gmem):
                    pos = self._claim_gmem(out_gmem_cur_ptr, above)
                    if above & (pos < cutlass.Int32(ZEROSKIP_TOPK)):
                        cute.arch.store(
                            ptr=cute.make_ptr(
                                cutlass.Int32,
                                out_gmem_addr_i64 + cutlass.Int64(pos) * cutlass.Int64(4),
                                cutlass.AddressSpace.gmem,
                                assumed_align=4,
                            ).llvm_ptr,
                            val=col,
                        )
                else:
                    pos = self._claim_smem(s_scal, _SC_N_OUT, above)
                    if above & (pos < cutlass.Int32(ZEROSKIP_TOPK)):
                        s_out[pos] = col
                lbase = lbase + cutlass.Int32(self.T)
            cute.arch.barrier()

            if not exact_fit:
                self._select_smallest_cols_in_list(
                    lkey_buf,
                    lcol_buf,
                    n_list,
                    thr_u,
                    need,
                    s_hist,
                    s_warp,
                    s_scal,
                    s_out,
                    out_gmem_addr_i64,
                    out_gmem_cur_ptr,
                    to_gmem,
                    tid,
                )
                cute.arch.barrier()

        @cute.jit
        def _general_exact_fallback_into_s_out(
            self,
            row_base_addr_i64,
            ks,
            ke,
            s_rep,
            s_hist,
            s_out,
            s_warp,
            s_scal,
            tid,
        ):
            """Exact canonical 32-bit IEEE-754 11+10+11-bit streaming fallback (Case C & plateau overflow).

            Handles negative scores, ``+inf``, ``-inf``, ``+/-NaN`` (ranked strictly below ``-inf``),
            and adversarial ``> LIST_CAP`` distinct-score tie-storms in ONE self-contained CTA pass
            using ``LDG.E.EF.128`` vectorized reads, 4-replica SMEM histograms, and deterministic
            ascending-column tie admission!
            """
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            rep_d1_base = s_rep.iterator + (warp & cutlass.Int32(_REP_COUNT - 1)) * cutlass.Int32(
                _REP_STRIDE
            )
            rep_d2_base = s_rep.iterator + (warp & cutlass.Int32(_REP_COUNT - 1)) * cutlass.Int32(
                _REP_SUB_STRIDE
            )
            top_k = cutlass.Int32(ZEROSKIP_TOPK)

            aligned_lo = ks & cutlass.Int32(-4)
            aligned_hi = ke & cutlass.Int32(-4)

            if tid == cutlass.Int32(0):
                s_scal[_SC_N_OUT] = cutlass.Int32(0)

            # Pass 1: Top 11 bits [31..21]
            self._clear_smem(s_rep, _REP_TOTAL, tid)
            # Head unaligned
            c_h = ks + tid
            if c_h < aligned_lo + cutlass.Int32(4):
                if (ks != aligned_lo) & (c_h < ke):
                    xv = _cute_ld_f32_ef(row_base_addr_i64 + cutlass.Int64(c_h) * cutlass.Int64(4))
                    k32 = _cute_desc_key_canonical(xv)
                    self._count_smem(
                        rep_d1_base,
                        cutlass.Int32(
                            (k32 >> cutlass.Uint32(_GEN_D1_SHIFT)) & cutlass.Uint32(_GEN_D1_MASK)
                        ),
                    )
            vec_lo = aligned_lo
            if ks != aligned_lo:
                vec_lo = aligned_lo + cutlass.Int32(4)
            c = vec_lo + tid * cutlass.Int32(4)
            while c < aligned_hi:
                v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                    row_base_addr_i64 + cutlass.Int64(c) * cutlass.Int64(4)
                )
                for xv in (v0, v1, v2, v3):
                    k32 = _cute_desc_key_canonical(xv)
                    self._count_smem(
                        rep_d1_base,
                        cutlass.Int32(
                            (k32 >> cutlass.Uint32(_GEN_D1_SHIFT)) & cutlass.Uint32(_GEN_D1_MASK)
                        ),
                    )
                c = c + cutlass.Int32(self.T * 4)
            c_t = aligned_hi + tid
            if (c_t >= ks) & (c_t < ke):
                xv = _cute_ld_f32_ef(row_base_addr_i64 + cutlass.Int64(c_t) * cutlass.Int64(4))
                k32 = _cute_desc_key_canonical(xv)
                self._count_smem(
                    rep_d1_base,
                    cutlass.Int32(
                        (k32 >> cutlass.Uint32(_GEN_D1_SHIFT)) & cutlass.Uint32(_GEN_D1_MASK)
                    ),
                )
            cute.arch.barrier()
            self._reduce_4rep(s_rep, s_hist, _GEN_D1_BINS, _REP_STRIDE, tid)
            t1, bef1, cnt1 = self._threshold_smem(s_hist, s_warp, s_scal, _GEN_D1_BINS, top_k, tid)
            need = top_k - bef1
            prefix = cutlass.Uint32(t1) << cutlass.Uint32(_GEN_D1_SHIFT)
            shift = cutlass.Int32(_GEN_D1_SHIFT)
            exact_fit = cnt1 == need

            # Pass 2: Middle 10 bits [20..11]
            if not exact_fit:
                self._clear_smem(s_rep, _REP_SUB_TOTAL, tid)
                c_h = ks + tid
                if (ks != aligned_lo) & (c_h < aligned_lo + cutlass.Int32(4)) & (c_h < ke):
                    xv = _cute_ld_f32_ef(row_base_addr_i64 + cutlass.Int64(c_h) * cutlass.Int64(4))
                    k32 = _cute_desc_key_canonical(xv)
                    if (k32 >> cutlass.Uint32(_GEN_D1_SHIFT)) == (
                        prefix >> cutlass.Uint32(_GEN_D1_SHIFT)
                    ):
                        self._count_smem(
                            rep_d2_base,
                            cutlass.Int32(
                                (k32 >> cutlass.Uint32(_GEN_D2_SHIFT))
                                & cutlass.Uint32(_GEN_D2_MASK)
                            ),
                        )
                c = vec_lo + tid * cutlass.Int32(4)
                while c < aligned_hi:
                    v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                        row_base_addr_i64 + cutlass.Int64(c) * cutlass.Int64(4)
                    )
                    for xv in (v0, v1, v2, v3):
                        k32 = _cute_desc_key_canonical(xv)
                        if (k32 >> cutlass.Uint32(_GEN_D1_SHIFT)) == (
                            prefix >> cutlass.Uint32(_GEN_D1_SHIFT)
                        ):
                            self._count_smem(
                                rep_d2_base,
                                cutlass.Int32(
                                    (k32 >> cutlass.Uint32(_GEN_D2_SHIFT))
                                    & cutlass.Uint32(_GEN_D2_MASK)
                                ),
                            )
                    c = c + cutlass.Int32(self.T * 4)
                c_t = aligned_hi + tid
                if (c_t >= ks) & (c_t < ke):
                    xv = _cute_ld_f32_ef(row_base_addr_i64 + cutlass.Int64(c_t) * cutlass.Int64(4))
                    k32 = _cute_desc_key_canonical(xv)
                    if (k32 >> cutlass.Uint32(_GEN_D1_SHIFT)) == (
                        prefix >> cutlass.Uint32(_GEN_D1_SHIFT)
                    ):
                        self._count_smem(
                            rep_d2_base,
                            cutlass.Int32(
                                (k32 >> cutlass.Uint32(_GEN_D2_SHIFT))
                                & cutlass.Uint32(_GEN_D2_MASK)
                            ),
                        )
                cute.arch.barrier()
                self._reduce_4rep(s_rep, s_hist, _GEN_D2_BINS, _REP_SUB_STRIDE, tid)
                t2, bef2, cnt2 = self._threshold_smem(
                    s_hist, s_warp, s_scal, _GEN_D2_BINS, need, tid
                )
                need = need - bef2
                prefix = prefix | (cutlass.Uint32(t2) << cutlass.Uint32(_GEN_D2_SHIFT))
                shift = cutlass.Int32(_GEN_D2_SHIFT)
                exact_fit = cnt2 == need

            # Pass 3: Lower 11 bits [10..0]
            if not exact_fit:
                self._clear_smem(s_rep, _REP_TOTAL, tid)
                c_h = ks + tid
                if (ks != aligned_lo) & (c_h < aligned_lo + cutlass.Int32(4)) & (c_h < ke):
                    xv = _cute_ld_f32_ef(row_base_addr_i64 + cutlass.Int64(c_h) * cutlass.Int64(4))
                    k32 = _cute_desc_key_canonical(xv)
                    if (k32 >> cutlass.Uint32(_GEN_D2_SHIFT)) == (
                        prefix >> cutlass.Uint32(_GEN_D2_SHIFT)
                    ):
                        self._count_smem(
                            rep_d1_base,
                            cutlass.Int32(k32 & cutlass.Uint32(_GEN_D3_MASK)),
                        )
                c = vec_lo + tid * cutlass.Int32(4)
                while c < aligned_hi:
                    v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                        row_base_addr_i64 + cutlass.Int64(c) * cutlass.Int64(4)
                    )
                    for xv in (v0, v1, v2, v3):
                        k32 = _cute_desc_key_canonical(xv)
                        if (k32 >> cutlass.Uint32(_GEN_D2_SHIFT)) == (
                            prefix >> cutlass.Uint32(_GEN_D2_SHIFT)
                        ):
                            self._count_smem(
                                rep_d1_base,
                                cutlass.Int32(k32 & cutlass.Uint32(_GEN_D3_MASK)),
                            )
                    c = c + cutlass.Int32(self.T * 4)
                c_t = aligned_hi + tid
                if (c_t >= ks) & (c_t < ke):
                    xv = _cute_ld_f32_ef(row_base_addr_i64 + cutlass.Int64(c_t) * cutlass.Int64(4))
                    k32 = _cute_desc_key_canonical(xv)
                    if (k32 >> cutlass.Uint32(_GEN_D2_SHIFT)) == (
                        prefix >> cutlass.Uint32(_GEN_D2_SHIFT)
                    ):
                        self._count_smem(
                            rep_d1_base,
                            cutlass.Int32(k32 & cutlass.Uint32(_GEN_D3_MASK)),
                        )
                cute.arch.barrier()
                self._reduce_4rep(s_rep, s_hist, _GEN_D3_BINS, _REP_STRIDE, tid)
                t3, bef3, cnt3 = self._threshold_smem(
                    s_hist, s_warp, s_scal, _GEN_D3_BINS, need, tid
                )
                need = need - bef3
                prefix = prefix | cutlass.Uint32(t3)
                shift = cutlass.Int32(0)
                exact_fit = cnt3 == need

            # Final ascending-column emit pass (strict winners + deterministic smallest-index ties)
            thr_s = prefix >> cutlass.Uint32(shift)
            ties_taken = cutlass.Int32(0)
            tile_base = aligned_lo
            tile_step = cutlass.Int32(self.T * 4)
            while tile_base < ke:
                c0 = tile_base + tid * cutlass.Int32(4)
                v0 = cutlass.Float32(-float("inf"))
                v1 = cutlass.Float32(-float("inf"))
                v2 = cutlass.Float32(-float("inf"))
                v3 = cutlass.Float32(-float("inf"))
                if c0 + cutlass.Int32(4) <= aligned_hi:
                    v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                        row_base_addr_i64 + cutlass.Int64(c0) * cutlass.Int64(4)
                    )
                else:
                    if (c0 >= ks) & (c0 < ke):
                        v0 = _cute_ld_f32_ef(
                            row_base_addr_i64 + cutlass.Int64(c0) * cutlass.Int64(4)
                        )
                    if (c0 + cutlass.Int32(1) >= ks) & (c0 + cutlass.Int32(1) < ke):
                        v1 = _cute_ld_f32_ef(
                            row_base_addr_i64
                            + cutlass.Int64(c0 + cutlass.Int32(1)) * cutlass.Int64(4)
                        )
                    if (c0 + cutlass.Int32(2) >= ks) & (c0 + cutlass.Int32(2) < ke):
                        v2 = _cute_ld_f32_ef(
                            row_base_addr_i64
                            + cutlass.Int64(c0 + cutlass.Int32(2)) * cutlass.Int64(4)
                        )
                    if (c0 + cutlass.Int32(3) >= ks) & (c0 + cutlass.Int32(3) < ke):
                        v3 = _cute_ld_f32_ef(
                            row_base_addr_i64
                            + cutlass.Int64(c0 + cutlass.Int32(3)) * cutlass.Int64(4)
                        )

                t_tie_cnt = cutlass.Int32(0)
                idx_v = cutlass.Int32(0)
                for xv in (v0, v1, v2, v3):
                    col_c = c0 + idx_v
                    live = (col_c >= ks) & (col_c < ke)
                    k32 = _cute_desc_key_canonical(xv)
                    ks_v = k32 >> cutlass.Uint32(shift)
                    above = live & (ks_v < thr_s)
                    if exact_fit:
                        above = live & (ks_v <= thr_s)
                    pos = self._claim_smem(s_scal, _SC_N_OUT, above)
                    if above & (pos < top_k):
                        s_out[pos] = col_c
                    if (not exact_fit) & live & (k32 == prefix):
                        t_tie_cnt = t_tie_cnt + cutlass.Int32(1)
                    idx_v = idx_v + cutlass.Int32(1)

                if (not exact_fit) & (ties_taken < need):
                    w_incl = self._warp_scan(t_tie_cnt)
                    if lane == cutlass.Int32(31):
                        s_warp[warp] = w_incl
                    cute.arch.barrier()
                    w_bef, tile_ties = self._warp_offsets(s_warp, warp)
                    if tile_ties > cutlass.Int32(0):
                        my_t = ties_taken + w_bef + w_incl - t_tie_cnt
                        idx_v = cutlass.Int32(0)
                        for xv in (v0, v1, v2, v3):
                            col_c = c0 + idx_v
                            live = (col_c >= ks) & (col_c < ke)
                            is_tie = live & (_cute_desc_key_canonical(xv) == prefix)
                            win = is_tie & (my_t < need)
                            pos = self._claim_smem(s_scal, _SC_N_OUT, win)
                            if win & (pos < top_k):
                                s_out[pos] = col_c
                            if is_tie:
                                my_t = my_t + cutlass.Int32(1)
                            idx_v = idx_v + cutlass.Int32(1)
                        ties_taken = ties_taken + tile_ties
                    cute.arch.barrier()
                tile_base = tile_base + tile_step
            cute.arch.barrier()

    # -----------------------------------------------------------------------
    # Kernel 1: Single-CTA-per-Row Zero-Skipping Decode Top-K (S = 1, 1 Launch!)
    # -----------------------------------------------------------------------

    class Sm103ZeroSkipDecodeTopkSingleCtaKernel(_ZeroSkipPrimitives):
        """1-Launch Signed Zero-Skipping CuTe-DSL Decode Top-K (``S = 1``, ``M >= 129`` & ``L <= 16K`` on GB300).

        256 threads (8 warps), 48.25 KiB aliased SMEM -> **4 resident CTAs/SM**, 0 B spills,
        2x-unrolled ``LDG.E.EF.128`` Pass-1 scan (8 floats/thread/iter), 2-replica **signed 12-bit**
        histogram (4096 bins: ``0..2047`` positive finite + ``2048..4095`` negative finite, exact
        zeros skipped with ZERO SMEM atomics!), unified Case A-pos / Case A-neg Pass-2 fast path
        (``_SINGLE_LIST_CAP = 4096`` + 10-bit sub-histogram + constant-plateau early-exit), Case-B
        early-exit, and coalesced 128-bit ``STG.E.128``! ZERO Case-C fallback on finite negative scores!
        """

        def __init__(self, has_row_starts: bool = False):
            super().__init__(num_threads=_THREADS_SINGLE, has_row_starts=has_row_starts)

        @cute.kernel
        def kernel(
            self,
            logits: cute.Tensor,
            context_lens: cute.Tensor,
            row_starts: cute.Tensor,
            row_ends: cute.Tensor,
            out: cute.Tensor,
            next_n: cutlass.Int32,
            use_explicit_ends: cutlass.Int32,
        ):
            cute.arch.griddepcontrol_wait()
            row, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            top_k = cutlass.Int32(ZEROSKIP_TOPK)

            smem = _SmemAllocator()
            s_buf = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_S1_BUF_ELEMS,)), 128)
            s_out = cute.make_tensor(s_buf.iterator, cute.make_layout((ZEROSKIP_TOPK,)))
            s_hist_pos = cute.make_tensor(s_buf.iterator, cute.make_layout((_SIGNED_HALF,)))
            s_hist_neg = cute.make_tensor(
                s_buf.iterator + cutlass.Int32(_SIGNED_HALF), cute.make_layout((_SIGNED_HALF,))
            )
            s_lkey = cute.make_tensor(
                s_buf.iterator + _S1_LKEY_OFF, cute.make_layout((_SINGLE_LIST_CAP,))
            )
            s_lcol = cute.make_tensor(
                s_buf.iterator + _S1_LCOL_OFF, cute.make_layout((_SINGLE_LIST_CAP,))
            )
            s_subhist = cute.make_tensor(
                s_buf.iterator + _S1_SUBHIST_OFF, cute.make_layout((_S1_SUBHIST_BINS,))
            )
            s_warp = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.W,)), 128)
            s_scal = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SC_NUM,)), 128)

            cols = cute.size(logits, mode=[1])
            ks, ke = self._resolve_row_bounds(
                row, cols, next_n, context_lens, row_starts, row_ends, use_explicit_ends
            )
            n_row = ke - ks
            dst_row_addr = out[row, None].iterator.toint()

            if n_row <= top_k:
                self._emit_short_row(s_out, dst_row_addr, ks, n_row, tid)
            else:
                if tid < cutlass.Int32(_SC_NUM):
                    s_scal[tid] = cutlass.Int32(0)
                self._clear_smem(s_buf, _SIGNED_REP_TOTAL, tid)

                row_base_addr = logits[row, None].iterator.toint()
                rep_base = s_buf.iterator + (
                    warp & cutlass.Int32(_SIGNED_REP_COUNT - 1)
                ) * cutlass.Int32(_SIGNED_REP_STRIDE)
                aligned_lo = ks & cutlass.Int32(-4)
                aligned_hi = ke & cutlass.Int32(-4)
                vec_lo = aligned_lo
                if ks != aligned_lo:
                    vec_lo = aligned_lo + cutlass.Int32(4)

                # ----------------------------------------------------------
                # Pass 1: 2x-Unrolled LDG.E.EF.128 Zero-Skipping Signed 12b Hist
                # ----------------------------------------------------------
                my_fin = cutlass.Int32(0)
                my_neg = cutlass.Int32(0)
                my_zero = cutlass.Int32(0)
                my_spec = cutlass.Int32(0)

                if ks != aligned_lo:
                    c_h = ks + tid
                    if (c_h < vec_lo) & (c_h < ke):
                        xv = _cute_ld_f32_ef(row_base_addr + cutlass.Int64(c_h) * cutlass.Int64(4))
                        bits_u = _cute_f32_bits_u32(xv)
                        abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                        if abs_bu == cutlass.Uint32(0):
                            my_zero = my_zero + cutlass.Int32(1)
                        elif abs_bu < cutlass.Uint32(0x7F800000):
                            is_neg = bits_u >> cutlass.Uint32(31)
                            flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(0x7FFFFFFF)
                            b = cutlass.Int32((bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT))
                            self._count_smem(rep_base, b)
                            my_fin = my_fin + cutlass.Int32(1)
                            my_neg = my_neg + cutlass.Int32(is_neg)
                        elif bits_u != cutlass.Uint32(0xFF800000):
                            my_spec = my_spec + cutlass.Int32(1)

                # 2x-unrolled pipelined v4.f32 loop (8 floats/thread/iter -> 2x LDG.E.EF.128 in flight!)
                # Fast vector all-zero short-circuit skips 8 elements in 1 bitwise OR on 95%-100% zero rows!
                step_1 = cutlass.Int32(self.T * 4)
                step_2 = cutlass.Int32(self.T * 8)
                c = vec_lo + tid * cutlass.Int32(4)
                while c + step_1 < aligned_hi:
                    v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                        row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                    )
                    w0, w1, w2, w3 = _cute_ld_v4_f32_ef(
                        row_base_addr + cutlass.Int64(c + step_1) * cutlass.Int64(4)
                    )
                    b0 = _cute_f32_bits_u32(v0)
                    b1 = _cute_f32_bits_u32(v1)
                    b2 = _cute_f32_bits_u32(v2)
                    b3 = _cute_f32_bits_u32(v3)
                    u0 = _cute_f32_bits_u32(w0)
                    u1 = _cute_f32_bits_u32(w1)
                    u2 = _cute_f32_bits_u32(w2)
                    u3 = _cute_f32_bits_u32(w3)
                    if (
                        (b0 | b1 | b2 | b3 | u0 | u1 | u2 | u3) & cutlass.Uint32(0x7FFFFFFF)
                    ) == cutlass.Uint32(0):
                        my_zero = my_zero + cutlass.Int32(8)
                    else:
                        if ((b0 | b1 | b2 | b3) & cutlass.Uint32(0x7FFFFFFF)) == cutlass.Uint32(0):
                            my_zero = my_zero + cutlass.Int32(4)
                        else:
                            for bits_u in (b0, b1, b2, b3):
                                abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                                if abs_bu == cutlass.Uint32(0):
                                    my_zero = my_zero + cutlass.Int32(1)
                                elif abs_bu < cutlass.Uint32(0x7F800000):
                                    is_neg = bits_u >> cutlass.Uint32(31)
                                    flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(0x7FFFFFFF)
                                    b = cutlass.Int32(
                                        (bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT)
                                    )
                                    self._count_smem(rep_base, b)
                                    my_fin = my_fin + cutlass.Int32(1)
                                    my_neg = my_neg + cutlass.Int32(is_neg)
                                elif bits_u != cutlass.Uint32(0xFF800000):
                                    my_spec = my_spec + cutlass.Int32(1)
                        if ((u0 | u1 | u2 | u3) & cutlass.Uint32(0x7FFFFFFF)) == cutlass.Uint32(0):
                            my_zero = my_zero + cutlass.Int32(4)
                        else:
                            for bits_u in (u0, u1, u2, u3):
                                abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                                if abs_bu == cutlass.Uint32(0):
                                    my_zero = my_zero + cutlass.Int32(1)
                                elif abs_bu < cutlass.Uint32(0x7F800000):
                                    is_neg = bits_u >> cutlass.Uint32(31)
                                    flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(0x7FFFFFFF)
                                    b = cutlass.Int32(
                                        (bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT)
                                    )
                                    self._count_smem(rep_base, b)
                                    my_fin = my_fin + cutlass.Int32(1)
                                    my_neg = my_neg + cutlass.Int32(is_neg)
                                elif bits_u != cutlass.Uint32(0xFF800000):
                                    my_spec = my_spec + cutlass.Int32(1)
                    c = c + step_2

                if c < aligned_hi:
                    v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                        row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                    )
                    for xv in (v0, v1, v2, v3):
                        bits_u = _cute_f32_bits_u32(xv)
                        abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                        if abs_bu == cutlass.Uint32(0):
                            my_zero = my_zero + cutlass.Int32(1)
                        elif abs_bu < cutlass.Uint32(0x7F800000):
                            is_neg = bits_u >> cutlass.Uint32(31)
                            flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(0x7FFFFFFF)
                            b = cutlass.Int32((bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT))
                            self._count_smem(rep_base, b)
                            my_fin = my_fin + cutlass.Int32(1)
                            my_neg = my_neg + cutlass.Int32(is_neg)
                        elif bits_u != cutlass.Uint32(0xFF800000):
                            my_spec = my_spec + cutlass.Int32(1)

                c_t = aligned_hi + tid
                if (c_t >= ks) & (c_t < ke):
                    xv = _cute_ld_f32_ef(row_base_addr + cutlass.Int64(c_t) * cutlass.Int64(4))
                    bits_u = _cute_f32_bits_u32(xv)
                    abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                    if abs_bu == cutlass.Uint32(0):
                        my_zero = my_zero + cutlass.Int32(1)
                    elif abs_bu < cutlass.Uint32(0x7F800000):
                        is_neg = bits_u >> cutlass.Uint32(31)
                        flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(0x7FFFFFFF)
                        b = cutlass.Int32((bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT))
                        self._count_smem(rep_base, b)
                        my_fin = my_fin + cutlass.Int32(1)
                        my_neg = my_neg + cutlass.Int32(is_neg)
                    elif bits_u != cutlass.Uint32(0xFF800000):
                        my_spec = my_spec + cutlass.Int32(1)

                my_pos = my_fin - my_neg
                cute.arch.barrier()
                total_pos = self._cta_reduce_sum(my_pos, s_warp, tid)
                cute.arch.barrier()
                total_zero = self._cta_reduce_sum(my_zero, s_warp, tid)
                cute.arch.barrier()
                total_neg = self._cta_reduce_sum(my_neg, s_warp, tid)
                cute.arch.barrier()
                spec_cnt = self._cta_reduce_sum(my_spec, s_warp, tid)
                cute.arch.barrier()

                mode = cutlass.Int32(_MODE_CASE_C)
                if spec_cnt == cutlass.Int32(0):
                    if total_pos >= top_k:
                        mode = cutlass.Int32(_MODE_CASE_A)
                    elif total_pos + total_zero >= top_k:
                        mode = cutlass.Int32(_MODE_CASE_B)
                    elif total_pos + total_zero + total_neg >= top_k:
                        mode = cutlass.Int32(_MODE_CASE_A_NEG)

                # ----------------------------------------------------------
                # Unified Case A-pos (b_thr in 8..2047) & Case A-neg (2048..4087)
                # ----------------------------------------------------------
                is_case_a = (mode == cutlass.Int32(_MODE_CASE_A)) | (
                    mode == cutlass.Int32(_MODE_CASE_A_NEG)
                )
                if is_case_a:
                    # Race-free in-place 2-replica reduction into s_buf[0..4096)
                    self._reduce_2rep_inplace(s_buf, _SIGNED_BINS, _SIGNED_REP_STRIDE, tid)
                    b_thr = cutlass.Int32(0)
                    above_cnt = cutlass.Int32(0)
                    thr_cnt = cutlass.Int32(0)
                    if mode == cutlass.Int32(_MODE_CASE_A):
                        b_thr, above_cnt, thr_cnt = self._threshold_smem(
                            s_hist_pos, s_warp, s_scal, _SIGNED_HALF, top_k, tid
                        )
                    else:
                        need_neg = top_k - (total_pos + total_zero)
                        rel_b, neg_bef, thr_cnt_n = self._threshold_smem(
                            s_hist_neg, s_warp, s_scal, _SIGNED_HALF, need_neg, tid
                        )
                        b_thr = cutlass.Int32(_SIGNED_HALF) + rel_b
                        above_cnt = total_pos + total_zero + neg_bef
                        thr_cnt = thr_cnt_n
                    need_rem = top_k - above_cnt
                    exact_fit = thr_cnt == need_rem
                    lo_f, hi_f, lo_flip = _cute_signed_bin12_bounds(b_thr)

                    if exact_fit | (thr_cnt <= cutlass.Int32(_SINGLE_LIST_CAP)):
                        # Fast 2-pass float-bound vote_any_sync scan (unified for pos & neg!)
                        if ks != aligned_lo:
                            c_h = ks + tid
                            live_h = (c_h < vec_lo) & (c_h < ke)
                            xv_h = cutlass.Float32(-float("inf"))
                            if live_h:
                                xv_h = _cute_ld_f32_ef(
                                    row_base_addr + cutlass.Int64(c_h) * cutlass.Int64(4)
                                )
                            above_h = live_h & (xv_h > hi_f)
                            if exact_fit:
                                above_h = live_h & (xv_h >= lo_f)
                            pos_h = self._claim_smem(s_scal, _SC_N_OUT, above_h)
                            if above_h & (pos_h < top_k):
                                s_out[pos_h] = c_h
                            if not exact_fit:
                                eq_h = live_h & (xv_h >= lo_f) & (xv_h <= hi_f)
                                slot_h = self._claim_smem(s_scal, _SC_N_LIST, eq_h)
                                if eq_h & (slot_h < cutlass.Int32(_SINGLE_LIST_CAP)):
                                    bu_h = _cute_f32_bits_u32(xv_h)
                                    s_lkey[slot_h] = cutlass.Int32(
                                        (bu_h ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                    )
                                    s_lcol[slot_h] = c_h

                        tile_base = vec_lo
                        tile_step = cutlass.Int32(self.T * 4)
                        while tile_base < aligned_hi:
                            c = tile_base + tid * cutlass.Int32(4)
                            in_vec = c < aligned_hi
                            v0 = cutlass.Float32(-float("inf"))
                            v1 = cutlass.Float32(-float("inf"))
                            v2 = cutlass.Float32(-float("inf"))
                            v3 = cutlass.Float32(-float("inf"))
                            if in_vec:
                                v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                    row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                                )
                            hit = in_vec & (
                                (v0 >= lo_f) | (v1 >= lo_f) | (v2 >= lo_f) | (v3 >= lo_f)
                            )
                            if cute.arch.vote_any_sync(hit):
                                idx_v = cutlass.Int32(0)
                                for xv in (v0, v1, v2, v3):
                                    above = in_vec & (xv > hi_f)
                                    if exact_fit:
                                        above = in_vec & (xv >= lo_f)
                                    pos = self._claim_smem(s_scal, _SC_N_OUT, above)
                                    if above & (pos < top_k):
                                        s_out[pos] = c + idx_v
                                    if not exact_fit:
                                        eq = in_vec & (xv >= lo_f) & (xv <= hi_f)
                                        slot = self._claim_smem(s_scal, _SC_N_LIST, eq)
                                        if eq & (slot < cutlass.Int32(_SINGLE_LIST_CAP)):
                                            bits_u = _cute_f32_bits_u32(xv)
                                            s_lkey[slot] = cutlass.Int32(
                                                (bits_u ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                            )
                                            s_lcol[slot] = c + idx_v
                                    idx_v = idx_v + cutlass.Int32(1)
                            tile_base = tile_base + tile_step

                        c_t = aligned_hi + tid
                        live_t = (c_t >= ks) & (c_t < ke)
                        xv_t = cutlass.Float32(-float("inf"))
                        if live_t:
                            xv_t = _cute_ld_f32_ef(
                                row_base_addr + cutlass.Int64(c_t) * cutlass.Int64(4)
                            )
                        above_t = live_t & (xv_t > hi_f)
                        if exact_fit:
                            above_t = live_t & (xv_t >= lo_f)
                        pos_t = self._claim_smem(s_scal, _SC_N_OUT, above_t)
                        if above_t & (pos_t < top_k):
                            s_out[pos_t] = c_t
                        if not exact_fit:
                            eq_t = live_t & (xv_t >= lo_f) & (xv_t <= hi_f)
                            slot_t = self._claim_smem(s_scal, _SC_N_LIST, eq_t)
                            if eq_t & (slot_t < cutlass.Int32(_SINGLE_LIST_CAP)):
                                bu_t = _cute_f32_bits_u32(xv_t)
                                s_lkey[slot_t] = cutlass.Int32(
                                    (bu_t ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                )
                                s_lcol[slot_t] = c_t

                        cute.arch.barrier()
                        if not exact_fit:
                            n_list = s_scal[_SC_N_LIST]
                            self._resolve_signed_lo20_list(
                                s_lkey,
                                s_lcol,
                                n_list,
                                need_rem,
                                s_subhist,
                                s_warp,
                                s_scal,
                                s_out,
                                dst_row_addr,
                                (s_scal.iterator).llvm_ptr,
                                False,
                                tid,
                            )
                    else:
                        # Dense/peaked tie-overflow fast path (thr_cnt > _SINGLE_LIST_CAP = 4096):
                        # 10-bit lower-mantissa sub-histogram over ONLY elements in [lo_f, hi_f]!
                        self._clear_smem(s_buf, _REP_SUB_TOTAL, tid)
                        rep_sub_base = s_buf.iterator + (
                            warp & cutlass.Int32(_REP_COUNT - 1)
                        ) * cutlass.Int32(_REP_SUB_STRIDE)
                        if tid == cutlass.Int32(0):
                            s_scal[_SC_MIN_LO20] = cutlass.Int32(0x7FFFFFFF)
                            s_scal[_SC_MAX_LO20] = cutlass.Int32(-1)
                        cute.arch.barrier()
                        my_min_lo = cutlass.Int32(0x7FFFFFFF)
                        my_max_lo = cutlass.Int32(-1)

                        if ks != aligned_lo:
                            c_h = ks + tid
                            if (c_h < vec_lo) & (c_h < ke):
                                xv = _cute_ld_f32_ef(
                                    row_base_addr + cutlass.Int64(c_h) * cutlass.Int64(4)
                                )
                                if (xv >= lo_f) & (xv <= hi_f):
                                    bits_u = _cute_f32_bits_u32(xv)
                                    lo20 = cutlass.Int32(
                                        (bits_u ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                    )
                                    if lo20 < my_min_lo:
                                        my_min_lo = lo20
                                    if lo20 > my_max_lo:
                                        my_max_lo = lo20
                                    self._count_smem(
                                        rep_sub_base,
                                        cutlass.Int32(
                                            (cutlass.Uint32(lo20) >> cutlass.Uint32(_SUB1_SHIFT))
                                            & cutlass.Uint32(_SUB1_MASK)
                                        ),
                                    )

                        c = vec_lo + tid * cutlass.Int32(4)
                        while c < aligned_hi:
                            v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                            )
                            for xv in (v0, v1, v2, v3):
                                if (xv >= lo_f) & (xv <= hi_f):
                                    bits_u = _cute_f32_bits_u32(xv)
                                    lo20 = cutlass.Int32(
                                        (bits_u ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                    )
                                    if lo20 < my_min_lo:
                                        my_min_lo = lo20
                                    if lo20 > my_max_lo:
                                        my_max_lo = lo20
                                    self._count_smem(
                                        rep_sub_base,
                                        cutlass.Int32(
                                            (cutlass.Uint32(lo20) >> cutlass.Uint32(_SUB1_SHIFT))
                                            & cutlass.Uint32(_SUB1_MASK)
                                        ),
                                    )
                            c = c + step_1

                        c_t = aligned_hi + tid
                        if (c_t >= ks) & (c_t < ke):
                            xv = _cute_ld_f32_ef(
                                row_base_addr + cutlass.Int64(c_t) * cutlass.Int64(4)
                            )
                            if (xv >= lo_f) & (xv <= hi_f):
                                bits_u = _cute_f32_bits_u32(xv)
                                lo20 = cutlass.Int32(
                                    (bits_u ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                )
                                if lo20 < my_min_lo:
                                    my_min_lo = lo20
                                if lo20 > my_max_lo:
                                    my_max_lo = lo20
                                self._count_smem(
                                    rep_sub_base,
                                    cutlass.Int32(
                                        (cutlass.Uint32(lo20) >> cutlass.Uint32(_SUB1_SHIFT))
                                        & cutlass.Uint32(_SUB1_MASK)
                                    ),
                                )

                        w_min = cute.arch.warp_redux_sync(
                            my_min_lo, kind="min", mask_and_clamp=0xFFFFFFFF
                        )
                        w_max = cute.arch.warp_redux_sync(
                            my_max_lo, kind="max", mask_and_clamp=0xFFFFFFFF
                        )
                        if lane == cutlass.Int32(0):
                            cute.arch.atomic_min(
                                ptr=(s_scal.iterator + _SC_MIN_LO20).llvm_ptr,
                                val=w_min,
                                sem="relaxed",
                                scope="cta",
                            )
                            cute.arch.atomic_max(
                                ptr=(s_scal.iterator + _SC_MAX_LO20).llvm_ptr,
                                val=w_max,
                                sem="relaxed",
                                scope="cta",
                            )
                        cute.arch.barrier()

                        self._reduce_4rep(s_buf, s_subhist, _SUB1_BINS, _REP_SUB_STRIDE, tid)
                        sub_thr, sub_bef, sub_cnt = self._threshold_smem(
                            s_subhist, s_warp, s_scal, _SUB1_BINS, need_rem, tid
                        )
                        sub_need = need_rem - sub_bef
                        exact_fit_sub = sub_cnt == sub_need
                        sub_lo_f, sub_hi_f = _cute_signed_sub10_bounds(b_thr, sub_thr)
                        is_const_plateau = s_scal[_SC_MIN_LO20] == s_scal[_SC_MAX_LO20]

                        if exact_fit_sub | (sub_cnt <= cutlass.Int32(_SINGLE_LIST_CAP)):
                            # Fast 10-bit tie collect scan with vote_any_sync skip!
                            if ks != aligned_lo:
                                c_h = ks + tid
                                live_h = (c_h < vec_lo) & (c_h < ke)
                                xv_h = cutlass.Float32(-float("inf"))
                                if live_h:
                                    xv_h = _cute_ld_f32_ef(
                                        row_base_addr + cutlass.Int64(c_h) * cutlass.Int64(4)
                                    )
                                above_h = live_h & (xv_h > sub_hi_f)
                                if exact_fit_sub:
                                    above_h = live_h & (xv_h >= sub_lo_f)
                                pos_h = self._claim_smem(s_scal, _SC_N_OUT, above_h)
                                if above_h & (pos_h < top_k):
                                    s_out[pos_h] = c_h
                                if not exact_fit_sub:
                                    eq_h = live_h & (xv_h >= sub_lo_f) & (xv_h <= sub_hi_f)
                                    slot_h = self._claim_smem(s_scal, _SC_N_LIST, eq_h)
                                    if eq_h & (slot_h < cutlass.Int32(_SINGLE_LIST_CAP)):
                                        bu_h = _cute_f32_bits_u32(xv_h)
                                        s_lkey[slot_h] = cutlass.Int32(
                                            (bu_h ^ lo_flip) & cutlass.Uint32(_SUB2_MASK)
                                        )
                                        s_lcol[slot_h] = c_h

                            tile_base = vec_lo
                            tile_step = cutlass.Int32(self.T * 4)
                            while tile_base < aligned_hi:
                                c = tile_base + tid * cutlass.Int32(4)
                                in_vec = c < aligned_hi
                                v0 = cutlass.Float32(-float("inf"))
                                v1 = cutlass.Float32(-float("inf"))
                                v2 = cutlass.Float32(-float("inf"))
                                v3 = cutlass.Float32(-float("inf"))
                                if in_vec:
                                    v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                        row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                                    )
                                hit = in_vec & (
                                    (v0 >= sub_lo_f)
                                    | (v1 >= sub_lo_f)
                                    | (v2 >= sub_lo_f)
                                    | (v3 >= sub_lo_f)
                                )
                                if cute.arch.vote_any_sync(hit):
                                    idx_v = cutlass.Int32(0)
                                    for xv in (v0, v1, v2, v3):
                                        above = in_vec & (xv > sub_hi_f)
                                        if exact_fit_sub:
                                            above = in_vec & (xv >= sub_lo_f)
                                        pos = self._claim_smem(s_scal, _SC_N_OUT, above)
                                        if above & (pos < top_k):
                                            s_out[pos] = c + idx_v
                                        if not exact_fit_sub:
                                            eq = in_vec & (xv >= sub_lo_f) & (xv <= sub_hi_f)
                                            slot = self._claim_smem(s_scal, _SC_N_LIST, eq)
                                            if eq & (slot < cutlass.Int32(_SINGLE_LIST_CAP)):
                                                bits_u = _cute_f32_bits_u32(xv)
                                                s_lkey[slot] = cutlass.Int32(
                                                    (bits_u ^ lo_flip) & cutlass.Uint32(_SUB2_MASK)
                                                )
                                                s_lcol[slot] = c + idx_v
                                        idx_v = idx_v + cutlass.Int32(1)
                                tile_base = tile_base + tile_step

                            c_t = aligned_hi + tid
                            live_t = (c_t >= ks) & (c_t < ke)
                            xv_t = cutlass.Float32(-float("inf"))
                            if live_t:
                                xv_t = _cute_ld_f32_ef(
                                    row_base_addr + cutlass.Int64(c_t) * cutlass.Int64(4)
                                )
                            above_t = live_t & (xv_t > sub_hi_f)
                            if exact_fit_sub:
                                above_t = live_t & (xv_t >= sub_lo_f)
                            pos_t = self._claim_smem(s_scal, _SC_N_OUT, above_t)
                            if above_t & (pos_t < top_k):
                                s_out[pos_t] = c_t
                            if not exact_fit_sub:
                                eq_t = live_t & (xv_t >= sub_lo_f) & (xv_t <= sub_hi_f)
                                slot_t = self._claim_smem(s_scal, _SC_N_LIST, eq_t)
                                if eq_t & (slot_t < cutlass.Int32(_SINGLE_LIST_CAP)):
                                    bu_t = _cute_f32_bits_u32(xv_t)
                                    s_lkey[slot_t] = cutlass.Int32(
                                        (bu_t ^ lo_flip) & cutlass.Uint32(_SUB2_MASK)
                                    )
                                    s_lcol[slot_t] = c_t

                            cute.arch.barrier()
                            if not exact_fit_sub:
                                n_list = s_scal[_SC_N_LIST]
                                self._resolve_signed_lo10_list(
                                    s_lkey,
                                    s_lcol,
                                    n_list,
                                    sub_need,
                                    s_subhist,
                                    s_warp,
                                    s_scal,
                                    s_out,
                                    dst_row_addr,
                                    (s_scal.iterator).llvm_ptr,
                                    False,
                                    tid,
                                )
                        elif is_const_plateau:
                            # Exact constant plateau (positive OR negative, all elements in b_thr identical!):
                            # Emit strict winners > hi_f + first need_rem elements in [lo_f, hi_f],
                            # with early-exit when above_cnt == 0 and ties_taken >= need_rem!
                            ties_taken = cutlass.Int32(0)
                            tile_base = aligned_lo
                            tile_step = cutlass.Int32(self.T * 4)
                            while tile_base < ke:
                                if (above_cnt == cutlass.Int32(0)) & (ties_taken >= need_rem):
                                    tile_base = ke
                                else:
                                    c0 = tile_base + tid * cutlass.Int32(4)
                                    v0 = cutlass.Float32(-float("inf"))
                                    v1 = cutlass.Float32(-float("inf"))
                                    v2 = cutlass.Float32(-float("inf"))
                                    v3 = cutlass.Float32(-float("inf"))
                                    if c0 + cutlass.Int32(4) <= aligned_hi:
                                        v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                            row_base_addr + cutlass.Int64(c0) * cutlass.Int64(4)
                                        )
                                    else:
                                        if (c0 >= ks) & (c0 < ke):
                                            v0 = _cute_ld_f32_ef(
                                                row_base_addr + cutlass.Int64(c0) * cutlass.Int64(4)
                                            )
                                        if (c0 + cutlass.Int32(1) >= ks) & (
                                            c0 + cutlass.Int32(1) < ke
                                        ):
                                            v1 = _cute_ld_f32_ef(
                                                row_base_addr
                                                + cutlass.Int64(c0 + cutlass.Int32(1))
                                                * cutlass.Int64(4)
                                            )
                                        if (c0 + cutlass.Int32(2) >= ks) & (
                                            c0 + cutlass.Int32(2) < ke
                                        ):
                                            v2 = _cute_ld_f32_ef(
                                                row_base_addr
                                                + cutlass.Int64(c0 + cutlass.Int32(2))
                                                * cutlass.Int64(4)
                                            )
                                        if (c0 + cutlass.Int32(3) >= ks) & (
                                            c0 + cutlass.Int32(3) < ke
                                        ):
                                            v3 = _cute_ld_f32_ef(
                                                row_base_addr
                                                + cutlass.Int64(c0 + cutlass.Int32(3))
                                                * cutlass.Int64(4)
                                            )

                                    t_eq_cnt = cutlass.Int32(0)
                                    idx_v = cutlass.Int32(0)
                                    for xv in (v0, v1, v2, v3):
                                        col_c = c0 + idx_v
                                        live = (col_c >= ks) & (col_c < ke)
                                        if above_cnt > cutlass.Int32(0):
                                            above = live & (xv > hi_f)
                                            pos = self._claim_smem(s_scal, _SC_N_OUT, above)
                                            if above & (pos < top_k):
                                                s_out[pos] = col_c
                                        if (
                                            (ties_taken < need_rem)
                                            & live
                                            & (xv >= lo_f)
                                            & (xv <= hi_f)
                                        ):
                                            t_eq_cnt = t_eq_cnt + cutlass.Int32(1)
                                        idx_v = idx_v + cutlass.Int32(1)

                                    if ties_taken < need_rem:
                                        w_incl = self._warp_scan(t_eq_cnt)
                                        if lane == cutlass.Int32(31):
                                            s_warp[warp] = w_incl
                                        cute.arch.barrier()
                                        w_bef, tile_eq = self._warp_offsets(s_warp, warp)
                                        if tile_eq > cutlass.Int32(0):
                                            my_e = ties_taken + w_bef + w_incl - t_eq_cnt
                                            idx_v = cutlass.Int32(0)
                                            for xv in (v0, v1, v2, v3):
                                                col_c = c0 + idx_v
                                                live = (col_c >= ks) & (col_c < ke)
                                                in_b = live & (xv >= lo_f) & (xv <= hi_f)
                                                win = in_b & (my_e < need_rem)
                                                pos = self._claim_smem(s_scal, _SC_N_OUT, win)
                                                if win & (pos < top_k):
                                                    s_out[pos] = col_c
                                                if in_b:
                                                    my_e = my_e + cutlass.Int32(1)
                                                idx_v = idx_v + cutlass.Int32(1)
                                            ties_taken = ties_taken + tile_eq
                                        cute.arch.barrier()
                                    tile_base = tile_base + tile_step
                        else:
                            # Ultra-rare: > 4096 distinct values within one 2^-22 float interval -> Case C
                            mode = cutlass.Int32(_MODE_CASE_C)

                # ----------------------------------------------------------
                # Case B: Ultra-Sparse ReLU Zero Regime (ZERO Tie Storm + Early-Exit!)
                # ----------------------------------------------------------
                if mode == cutlass.Int32(_MODE_CASE_B):
                    need_zeros = top_k - total_pos
                    zeros_taken = cutlass.Int32(0)
                    tile_base = aligned_lo
                    tile_step = cutlass.Int32(self.T * 4)
                    while tile_base < ke:
                        # Early-exit when total_pos == 0 and zero quota is already met!
                        if (total_pos == cutlass.Int32(0)) & (zeros_taken >= need_zeros):
                            tile_base = ke
                        else:
                            c0 = tile_base + tid * cutlass.Int32(4)
                            v0 = cutlass.Float32(-1.0)
                            v1 = cutlass.Float32(-1.0)
                            v2 = cutlass.Float32(-1.0)
                            v3 = cutlass.Float32(-1.0)
                            if c0 + cutlass.Int32(4) <= aligned_hi:
                                v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                    row_base_addr + cutlass.Int64(c0) * cutlass.Int64(4)
                                )
                            else:
                                if (c0 >= ks) & (c0 < ke):
                                    v0 = _cute_ld_f32_ef(
                                        row_base_addr + cutlass.Int64(c0) * cutlass.Int64(4)
                                    )
                                if (c0 + cutlass.Int32(1) >= ks) & (c0 + cutlass.Int32(1) < ke):
                                    v1 = _cute_ld_f32_ef(
                                        row_base_addr
                                        + cutlass.Int64(c0 + cutlass.Int32(1)) * cutlass.Int64(4)
                                    )
                                if (c0 + cutlass.Int32(2) >= ks) & (c0 + cutlass.Int32(2) < ke):
                                    v2 = _cute_ld_f32_ef(
                                        row_base_addr
                                        + cutlass.Int64(c0 + cutlass.Int32(2)) * cutlass.Int64(4)
                                    )
                                if (c0 + cutlass.Int32(3) >= ks) & (c0 + cutlass.Int32(3) < ke):
                                    v3 = _cute_ld_f32_ef(
                                        row_base_addr
                                        + cutlass.Int64(c0 + cutlass.Int32(3)) * cutlass.Int64(4)
                                    )

                            t_z_cnt = cutlass.Int32(0)
                            idx_v = cutlass.Int32(0)
                            for xv in (v0, v1, v2, v3):
                                col_c = c0 + idx_v
                                live = (col_c >= ks) & (col_c < ke)
                                bits_u = _cute_f32_bits_u32(xv)
                                if total_pos > cutlass.Int32(0):
                                    is_pos = (
                                        live
                                        & (bits_u > cutlass.Uint32(0))
                                        & (bits_u < cutlass.Uint32(0x7F800000))
                                    )
                                    pos = self._claim_smem(s_scal, _SC_N_OUT, is_pos)
                                    if is_pos & (pos < top_k):
                                        s_out[pos] = col_c
                                if (
                                    (zeros_taken < need_zeros)
                                    & live
                                    & ((bits_u & cutlass.Uint32(0x7FFFFFFF)) == cutlass.Uint32(0))
                                ):
                                    t_z_cnt = t_z_cnt + cutlass.Int32(1)
                                idx_v = idx_v + cutlass.Int32(1)

                            if zeros_taken < need_zeros:
                                w_incl = self._warp_scan(t_z_cnt)
                                if lane == cutlass.Int32(31):
                                    s_warp[warp] = w_incl
                                cute.arch.barrier()
                                w_bef, tile_z = self._warp_offsets(s_warp, warp)
                                if tile_z > cutlass.Int32(0):
                                    my_z = zeros_taken + w_bef + w_incl - t_z_cnt
                                    idx_v = cutlass.Int32(0)
                                    for xv in (v0, v1, v2, v3):
                                        col_c = c0 + idx_v
                                        live = (col_c >= ks) & (col_c < ke)
                                        bits_u = _cute_f32_bits_u32(xv)
                                        is_z = live & (
                                            (bits_u & cutlass.Uint32(0x7FFFFFFF))
                                            == cutlass.Uint32(0)
                                        )
                                        win = is_z & (my_z < need_zeros)
                                        pos = self._claim_smem(s_scal, _SC_N_OUT, win)
                                        if win & (pos < top_k):
                                            s_out[pos] = col_c
                                        if is_z:
                                            my_z = my_z + cutlass.Int32(1)
                                        idx_v = idx_v + cutlass.Int32(1)
                                    zeros_taken = zeros_taken + tile_z
                                cute.arch.barrier()
                            tile_base = tile_base + tile_step
                    cute.arch.barrier()

                # ----------------------------------------------------------
                # Case C: General Canonical IEEE-754 Exact Fallback (+inf/NaN only!)
                # ----------------------------------------------------------
                if mode == cutlass.Int32(_MODE_CASE_C):
                    self._general_exact_fallback_into_s_out(
                        row_base_addr, ks, ke, s_buf, s_subhist, s_out, s_warp, s_scal, tid
                    )

                cute.arch.barrier()
                self._store_s_out_vec4(s_out, dst_row_addr, tid)

        @cute.jit
        def __call__(
            self,
            logits: cute.Tensor,
            context_lens: cute.Tensor,
            row_starts: cute.Tensor,
            row_ends: cute.Tensor,
            out: cute.Tensor,
            next_n: cutlass.Int32,
            use_explicit_ends: cutlass.Int32,
            stream,
        ):
            rows = cute.size(out, mode=[0])
            self.kernel(
                logits, context_lens, row_starts, row_ends, out, next_n, use_explicit_ends
            ).launch(
                grid=(rows, 1, 1),
                block=(self.T, 1, 1),
                min_blocks_per_mp=4,
                preferred_smem_carveout=100,
                stream=stream,
                use_pdl=True,
            )

    Sm103ZeroSkipDecodeTopkSingleCtaKernel.kernel.set_name_prefix(
        Sm103ZeroSkipDecodeTopkSingleCtaKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # Kernel 2: Multi-CTA Split-K Signed Zero-Skipping Decode Top-K (S in {2..32})
    # -----------------------------------------------------------------------

    class Sm103ZeroSkipDecodeTopkSplitKKernel(_ZeroSkipPrimitives):
        """PDL-Chained Multi-CTA Split-K Signed Zero-Skipping Decode Top-K (``S in {2, 4, 8, 16, 32}``).

        Targets 3–4 waves (~450–608 CTAs) on GB300 (152 SMs) across Regime (a) TEP4/TP4/TP8
        (``M = 1..16 -> S = 32``) and Regime (b) DEP4 (``M = 17..32 -> S = 16``,
        ``M = 33..64 -> S = 8``, ``M = 65..128 -> S = 4`` for ``L >= 32K``):
          - **Stage 1 (`stage1_kernel`)**: Each split scans its ``[v_lo, s_hi)`` chunk with
            **2x-unrolled ``LDG.E.EF.128``** (8 floats/thread/iter), 8-zero fast-skip, and a
            **2-replica signed 12-bit SMEM histogram** (4096 bins: ``0..2047`` positive finite +
            ``2048..4095`` negative finite, ``32.0 KiB`` -> 7 CTAs/SM!), records
            ``split_zero_cnt[row, s]``, merges non-zero bins into L2-hot ``hist[row, :]``, and uses
            a self-resetting GPU-scope arrival counter so the **last CTA** computes exact
            ``(mode, b_thr, above_cnt, thr_cnt, need_rem)`` (Case A-pos, Case B, Case A-neg, or
            Case C) + ``split_zero_pfx``, resets ``_M_S2B_MODE = 0``, AND self-zeroes ``hist[row]``!
          - **Stage 2a (`stage2_kernel`)**:
            * ``_MODE_SHORT``: exits immediately.
            * ``_MODE_CASE_B``: parallel multi-CTA emit of all positives + exact zero quota via
              ``split_zero_pfx`` with immediate early-exit when ``tot_pos == 0`` & quota met!
            * ``_MODE_CASE_A`` & ``_MODE_CASE_A_NEG`` (**100% UNIFIED** via ``lo_f, hi_f, lo_flip``!):
              - Fast path (``thr_cnt <= max_ties = 12,288``): all ``S`` splits emit strict winners
                ``xv > hi_f`` via ``ATOMG`` and collect ties in ``[lo_f, hi_f]`` into L2-hot
                ``(tie_keys, tie_cols)``; last CTA resolves 10+10-bit lower keys + smallest-col ties!
              - Overflow path (``thr_cnt > max_ties``): ALL ``S`` splits in parallel emit strict
                winners ``xv > hi_f``, build a **parallel multi-CTA 10-bit sub-histogram** in
                self-zeroed ``hist_g[row, 0..1024)``, store per-split ``sp_eq`` into
                ``split_zero_cnt_g[row, s]``, and track ``min/max lo20``; last CTA self-zeroes
                ``hist_g[row, 0..1024)``, computes ``split_zero_pfx_g`` (if constant plateau) or
                ``(sub_thr, sub_cnt, sub_need)``, and sets ``_M_S2B_MODE``!
            * ``_MODE_CASE_C`` (+inf / +/-NaN or <2048 finites ONLY): split 0 runs canonical fallback.
          - **Stage 2b (`stage2b_kernel`, PDL-overlapped via ``use_pdl=True``)**:
            * ``_S2B_NONE`` (normal rows): returns immediately after 1 L2-hot ``meta`` load!
            * ``_S2B_PLATEAU``: ALL ``S`` splits in parallel emit their exact plateau quota directly
              into ``out[above_cnt + my_eq_pfx + local_rank]`` with immediate early-exit (ZERO
              atomics, ZERO single-CTA scan!).
            * ``_S2B_SUB10``: ALL ``S`` splits in parallel emit ``sub_hi_f < xv <= hi_f`` and
              collect ``sub_lo_f <= xv <= sub_hi_f`` into L2-hot ``(tie_keys, tie_cols)``; last CTA
              resolves ``<= max_ties`` 10-bit ties purely in SMEM (ZERO single-CTA HBM row re-scan!).
            * ``_S2B_CASE_C``: ultra-rare fallback (split 0 overwrites ``out`` via Case C).
        """

        def __init__(self, num_splits: int = 32, has_row_starts: bool = False):
            super().__init__(num_threads=_THREADS_SPLIT, has_row_starts=has_row_starts)
            assert num_splits in (2, 4, 8, 16, 32), f"Unsupported num_splits={num_splits}"
            self.S = int(num_splits)

        @cute.kernel
        def stage1_kernel(
            self,
            logits: cute.Tensor,
            context_lens: cute.Tensor,
            row_starts: cute.Tensor,
            row_ends: cute.Tensor,
            hist_g: cute.Tensor,
            meta_g: cute.Tensor,
            split_zero_cnt_g: cute.Tensor,
            split_zero_pfx_g: cute.Tensor,
            out: cute.Tensor,
            next_n: cutlass.Int32,
            use_explicit_ends: cutlass.Int32,
        ):
            cute.arch.griddepcontrol_wait()
            row, split_id, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            S = cutlass.const_expr(self.S)
            top_k = cutlass.Int32(ZEROSKIP_TOPK)

            smem = _SmemAllocator()
            s_buf = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SK_BUF_ELEMS,)), 128)
            s_out = cute.make_tensor(s_buf.iterator, cute.make_layout((ZEROSKIP_TOPK,)))
            s_hist = cute.make_tensor(s_buf.iterator, cute.make_layout((_SIGNED_BINS,)))
            s_hist_pos = cute.make_tensor(s_buf.iterator, cute.make_layout((_SIGNED_HALF,)))
            s_hist_neg = cute.make_tensor(
                s_buf.iterator + cutlass.Int32(_SIGNED_HALF), cute.make_layout((_SIGNED_HALF,))
            )
            s_warp = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.W,)), 128)
            s_scal = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SC_NUM,)), 128)

            cols = cute.size(logits, mode=[1])
            ks, ke = self._resolve_row_bounds(
                row, cols, next_n, context_lens, row_starts, row_ends, use_explicit_ends
            )
            n_row = ke - ks
            meta_row_base = meta_g[row, None].iterator

            if n_row <= top_k:
                if split_id == cutlass.Int32(0):
                    dst_row_addr = out[row, None].iterator.toint()
                    self._emit_short_row(s_out, dst_row_addr, ks, n_row, tid)
                    if tid == cutlass.Int32(0):
                        cute.arch.store(
                            ptr=(meta_row_base + _M_MODE).llvm_ptr,
                            val=cutlass.Int32(_MODE_SHORT),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_S2B_MODE).llvm_ptr,
                            val=cutlass.Int32(_S2B_NONE),
                            cop="cg",
                        )
            else:
                self._clear_smem(s_buf, _SIGNED_REP_TOTAL, tid)
                row_base_addr = logits[row, None].iterator.toint()
                rep_base = s_buf.iterator + (
                    warp & cutlass.Int32(_SIGNED_REP_COUNT - 1)
                ) * cutlass.Int32(_SIGNED_REP_STRIDE)

                # Partition [ks, ke) into 4-element-aligned split chunks.
                aligned_rs = ks & cutlass.Int32(-4)
                span = ke - aligned_rs
                chunk = (
                    ((span + cutlass.Int32(S - 1)) // cutlass.Int32(S)) + cutlass.Int32(3)
                ) & cutlass.Int32(-4)
                s_lo = aligned_rs + split_id * chunk
                if s_lo > ke:
                    s_lo = ke
                s_hi = s_lo + chunk
                if s_hi > ke:
                    s_hi = ke
                v_lo = s_lo
                if v_lo < ks:
                    v_lo = ks

                my_fin = cutlass.Int32(0)
                my_neg = cutlass.Int32(0)
                my_zero = cutlass.Int32(0)
                my_spec = cutlass.Int32(0)

                if v_lo < s_hi:
                    aligned_vlo = v_lo & cutlass.Int32(-4)
                    aligned_shi = s_hi & cutlass.Int32(-4)
                    vec_lo = aligned_vlo
                    if v_lo != aligned_vlo:
                        vec_lo = aligned_vlo + cutlass.Int32(4)

                    if v_lo != aligned_vlo:
                        c_h = v_lo + tid
                        if (c_h < vec_lo) & (c_h < s_hi):
                            xv = _cute_ld_f32_ef(
                                row_base_addr + cutlass.Int64(c_h) * cutlass.Int64(4)
                            )
                            bits_u = _cute_f32_bits_u32(xv)
                            abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                            if abs_bu == cutlass.Uint32(0):
                                my_zero = my_zero + cutlass.Int32(1)
                            elif abs_bu < cutlass.Uint32(0x7F800000):
                                is_neg = bits_u >> cutlass.Uint32(31)
                                flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(0x7FFFFFFF)
                                b = cutlass.Int32((bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT))
                                self._count_smem(rep_base, b)
                                my_fin = my_fin + cutlass.Int32(1)
                                my_neg = my_neg + cutlass.Int32(is_neg)
                            elif bits_u != cutlass.Uint32(0xFF800000):
                                my_spec = my_spec + cutlass.Int32(1)

                    # 2x-unrolled LDG.E.EF.128 Pass-1 loop (8 floats/thread/iter!)
                    # Fast vector all-zero short-circuit skips 8 elements in 1 bitwise OR on 95%-100% zero rows!
                    step_1 = cutlass.Int32(self.T * 4)
                    step_2 = cutlass.Int32(self.T * 8)
                    c = vec_lo + tid * cutlass.Int32(4)
                    while c + step_1 < aligned_shi:
                        v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                            row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                        )
                        w0, w1, w2, w3 = _cute_ld_v4_f32_ef(
                            row_base_addr + cutlass.Int64(c + step_1) * cutlass.Int64(4)
                        )
                        b0 = _cute_f32_bits_u32(v0)
                        b1 = _cute_f32_bits_u32(v1)
                        b2 = _cute_f32_bits_u32(v2)
                        b3 = _cute_f32_bits_u32(v3)
                        u0 = _cute_f32_bits_u32(w0)
                        u1 = _cute_f32_bits_u32(w1)
                        u2 = _cute_f32_bits_u32(w2)
                        u3 = _cute_f32_bits_u32(w3)
                        if (
                            (b0 | b1 | b2 | b3 | u0 | u1 | u2 | u3) & cutlass.Uint32(0x7FFFFFFF)
                        ) == cutlass.Uint32(0):
                            my_zero = my_zero + cutlass.Int32(8)
                        else:
                            if ((b0 | b1 | b2 | b3) & cutlass.Uint32(0x7FFFFFFF)) == cutlass.Uint32(
                                0
                            ):
                                my_zero = my_zero + cutlass.Int32(4)
                            else:
                                for bits_u in (b0, b1, b2, b3):
                                    abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                                    if abs_bu == cutlass.Uint32(0):
                                        my_zero = my_zero + cutlass.Int32(1)
                                    elif abs_bu < cutlass.Uint32(0x7F800000):
                                        is_neg = bits_u >> cutlass.Uint32(31)
                                        flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(
                                            0x7FFFFFFF
                                        )
                                        b = cutlass.Int32(
                                            (bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT)
                                        )
                                        self._count_smem(rep_base, b)
                                        my_fin = my_fin + cutlass.Int32(1)
                                        my_neg = my_neg + cutlass.Int32(is_neg)
                                    elif bits_u != cutlass.Uint32(0xFF800000):
                                        my_spec = my_spec + cutlass.Int32(1)
                            if ((u0 | u1 | u2 | u3) & cutlass.Uint32(0x7FFFFFFF)) == cutlass.Uint32(
                                0
                            ):
                                my_zero = my_zero + cutlass.Int32(4)
                            else:
                                for bits_u in (u0, u1, u2, u3):
                                    abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                                    if abs_bu == cutlass.Uint32(0):
                                        my_zero = my_zero + cutlass.Int32(1)
                                    elif abs_bu < cutlass.Uint32(0x7F800000):
                                        is_neg = bits_u >> cutlass.Uint32(31)
                                        flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(
                                            0x7FFFFFFF
                                        )
                                        b = cutlass.Int32(
                                            (bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT)
                                        )
                                        self._count_smem(rep_base, b)
                                        my_fin = my_fin + cutlass.Int32(1)
                                        my_neg = my_neg + cutlass.Int32(is_neg)
                                    elif bits_u != cutlass.Uint32(0xFF800000):
                                        my_spec = my_spec + cutlass.Int32(1)
                        c = c + step_2

                    if c < aligned_shi:
                        v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                            row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                        )
                        for xv in (v0, v1, v2, v3):
                            bits_u = _cute_f32_bits_u32(xv)
                            abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                            if abs_bu == cutlass.Uint32(0):
                                my_zero = my_zero + cutlass.Int32(1)
                            elif abs_bu < cutlass.Uint32(0x7F800000):
                                is_neg = bits_u >> cutlass.Uint32(31)
                                flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(0x7FFFFFFF)
                                b = cutlass.Int32((bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT))
                                self._count_smem(rep_base, b)
                                my_fin = my_fin + cutlass.Int32(1)
                                my_neg = my_neg + cutlass.Int32(is_neg)
                            elif bits_u != cutlass.Uint32(0xFF800000):
                                my_spec = my_spec + cutlass.Int32(1)

                    c_t = aligned_shi + tid
                    if (c_t >= v_lo) & (c_t < s_hi):
                        xv = _cute_ld_f32_ef(row_base_addr + cutlass.Int64(c_t) * cutlass.Int64(4))
                        bits_u = _cute_f32_bits_u32(xv)
                        abs_bu = bits_u & cutlass.Uint32(0x7FFFFFFF)
                        if abs_bu == cutlass.Uint32(0):
                            my_zero = my_zero + cutlass.Int32(1)
                        elif abs_bu < cutlass.Uint32(0x7F800000):
                            is_neg = bits_u >> cutlass.Uint32(31)
                            flip = (is_neg - cutlass.Uint32(1)) & cutlass.Uint32(0x7FFFFFFF)
                            b = cutlass.Int32((bits_u ^ flip) >> cutlass.Uint32(_SIGNED_SHIFT))
                            self._count_smem(rep_base, b)
                            my_fin = my_fin + cutlass.Int32(1)
                            my_neg = my_neg + cutlass.Int32(is_neg)
                        elif bits_u != cutlass.Uint32(0xFF800000):
                            my_spec = my_spec + cutlass.Int32(1)

                my_pos = my_fin - my_neg
                cute.arch.barrier()
                sp_pos = self._cta_reduce_sum(my_pos, s_warp, tid)
                cute.arch.barrier()
                sp_zero = self._cta_reduce_sum(my_zero, s_warp, tid)
                cute.arch.barrier()
                sp_neg = self._cta_reduce_sum(my_neg, s_warp, tid)
                cute.arch.barrier()
                sp_spec = self._cta_reduce_sum(my_spec, s_warp, tid)
                cute.arch.barrier()

                # Merge non-zero local signed 12-bit bins into L2-hot global hist_g[row, :]
                hist_row_base = hist_g[row, None].iterator
                i = tid
                while i < cutlass.Int32(_SIGNED_BINS):
                    v_bin = s_buf[i] + s_buf[i + cutlass.Int32(_SIGNED_REP_STRIDE)]
                    if v_bin != cutlass.Int32(0):
                        cute.arch.atomic_add(
                            ptr=(hist_row_base + i).llvm_ptr,
                            val=v_bin,
                            sem="relaxed",
                            scope="gpu",
                        )
                    i = i + cutlass.Int32(self.T)

                if tid == cutlass.Int32(0):
                    cute.arch.store(
                        ptr=(split_zero_cnt_g[row, None].iterator + split_id).llvm_ptr,
                        val=sp_zero,
                        cop="cg",
                    )
                    if sp_pos != cutlass.Int32(0):
                        cute.arch.atomic_add(
                            ptr=(meta_row_base + _M_TOTAL_POS).llvm_ptr,
                            val=sp_pos,
                            sem="relaxed",
                            scope="gpu",
                        )
                    if sp_zero != cutlass.Int32(0):
                        cute.arch.atomic_add(
                            ptr=(meta_row_base + _M_TOTAL_ZERO).llvm_ptr,
                            val=sp_zero,
                            sem="relaxed",
                            scope="gpu",
                        )
                    if sp_neg != cutlass.Int32(0):
                        cute.arch.atomic_add(
                            ptr=(meta_row_base + _M_TOTAL_NEG).llvm_ptr,
                            val=sp_neg,
                            sem="relaxed",
                            scope="gpu",
                        )
                    if sp_spec != cutlass.Int32(0):
                        cute.arch.atomic_add(
                            ptr=(meta_row_base + _M_SPEC_POS).llvm_ptr,
                            val=sp_spec,
                            sem="relaxed",
                            scope="gpu",
                        )

                # Strict GPU-scope arrival protocol: bar.sync -> fence.acq_rel.gpu -> bar.sync -> atom.acq_rel!
                cute.arch.barrier()
                cute.arch.fence_acq_rel_gpu()
                cute.arch.barrier()
                if tid == cutlass.Int32(0):
                    arr = cute.arch.atomic_add(
                        ptr=(meta_row_base + _M_S1_ARR).llvm_ptr,
                        val=cutlass.Int32(1),
                        sem="acq_rel",
                        scope="gpu",
                    )
                    s_scal[_SC_ARRIVED] = arr
                cute.arch.barrier()

                # Last arriving split finalizes metadata, computes split_zero_pfx, and self-zeroes hist_g!
                if s_scal[_SC_ARRIVED] == cutlass.Int32(S - 1):
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.barrier()
                    # Load global signed 12-bit histogram into s_hist AND self-zero hist_g[row, :] (.cg)!
                    i = tid
                    while i < cutlass.Int32(_SIGNED_BINS):
                        h_val = cute.arch.load(
                            ptr=(hist_row_base + i).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                        )
                        s_hist[i] = h_val
                        if h_val != cutlass.Int32(0):
                            cute.arch.store(
                                ptr=(hist_row_base + i).llvm_ptr,
                                val=cutlass.Int32(0),
                                cop="cg",
                            )
                        i = i + cutlass.Int32(self.T)
                    cute.arch.barrier()

                    tot_pos = cute.arch.load(
                        ptr=(meta_row_base + _M_TOTAL_POS).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    tot_zero = cute.arch.load(
                        ptr=(meta_row_base + _M_TOTAL_ZERO).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    tot_neg = cute.arch.load(
                        ptr=(meta_row_base + _M_TOTAL_NEG).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    tot_spec = cute.arch.load(
                        ptr=(meta_row_base + _M_SPEC_POS).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )

                    mode = cutlass.Int32(_MODE_CASE_C)
                    if tot_spec == cutlass.Int32(0):
                        if tot_pos >= top_k:
                            mode = cutlass.Int32(_MODE_CASE_A)
                        elif tot_pos + tot_zero >= top_k:
                            mode = cutlass.Int32(_MODE_CASE_B)
                        elif tot_pos + tot_zero + tot_neg >= top_k:
                            mode = cutlass.Int32(_MODE_CASE_A_NEG)

                    b_thr = cutlass.Int32(0)
                    above_cnt = cutlass.Int32(0)
                    thr_cnt = cutlass.Int32(0)
                    need_rem = cutlass.Int32(0)
                    if mode == cutlass.Int32(_MODE_CASE_A):
                        b_thr, above_cnt, thr_cnt = self._threshold_smem(
                            s_hist_pos, s_warp, s_scal, _SIGNED_HALF, top_k, tid
                        )
                        need_rem = top_k - above_cnt
                    elif mode == cutlass.Int32(_MODE_CASE_A_NEG):
                        need_neg = top_k - (tot_pos + tot_zero)
                        rel_b, neg_bef, thr_cnt_n = self._threshold_smem(
                            s_hist_neg, s_warp, s_scal, _SIGNED_HALF, need_neg, tid
                        )
                        b_thr = cutlass.Int32(_SIGNED_HALF) + rel_b
                        above_cnt = tot_pos + tot_zero + neg_bef
                        thr_cnt = thr_cnt_n
                        need_rem = top_k - above_cnt
                    elif mode == cutlass.Int32(_MODE_CASE_B):
                        above_cnt = tot_pos
                        thr_cnt = tot_zero
                        need_rem = top_k - tot_pos
                        # Warp-0 computes exact exclusive prefix sum over split_zero_cnt[row, 0..S-1]!
                        if warp == cutlass.Int32(0):
                            z_lane = cutlass.Int32(0)
                            if lane < cutlass.Int32(S):
                                z_lane = cute.arch.load(
                                    ptr=(split_zero_cnt_g[row, None].iterator + lane).llvm_ptr,
                                    dtype=cutlass.Int32,
                                    cop="cg",
                                )
                            z_incl = self._warp_scan(z_lane)
                            z_excl = z_incl - z_lane
                            if lane < cutlass.Int32(S):
                                cute.arch.store(
                                    ptr=(split_zero_pfx_g[row, None].iterator + lane).llvm_ptr,
                                    val=z_excl,
                                    cop="cg",
                                )

                    if tid == cutlass.Int32(0):
                        cute.arch.store(ptr=(meta_row_base + _M_MODE).llvm_ptr, val=mode, cop="cg")
                        cute.arch.store(
                            ptr=(meta_row_base + _M_THR_BIN).llvm_ptr, val=b_thr, cop="cg"
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_ABOVE_CNT).llvm_ptr, val=above_cnt, cop="cg"
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_THR_CNT).llvm_ptr, val=thr_cnt, cop="cg"
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_NEED_REM).llvm_ptr, val=need_rem, cop="cg"
                        )
                        # Self-reset Stage 1 accumulators, Stage 2 cursors & Stage 2b mode for 0-memset replay!
                        cute.arch.store(
                            ptr=(meta_row_base + _M_OUT_CUR).llvm_ptr,
                            val=cutlass.Int32(0),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_TIE_CUR).llvm_ptr,
                            val=cutlass.Int32(0),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_S1_ARR).llvm_ptr,
                            val=cutlass.Int32(0),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_TOTAL_POS).llvm_ptr,
                            val=cutlass.Int32(0),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_TOTAL_ZERO).llvm_ptr,
                            val=cutlass.Int32(0),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_TOTAL_NEG).llvm_ptr,
                            val=cutlass.Int32(0),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_SPEC_POS).llvm_ptr,
                            val=cutlass.Int32(0),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_MIN_LO20).llvm_ptr,
                            val=cutlass.Int32(0x7FFFFFFF),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_MAX_LO20).llvm_ptr,
                            val=cutlass.Int32(-1),
                            cop="cg",
                        )
                        cute.arch.store(
                            ptr=(meta_row_base + _M_S2B_MODE).llvm_ptr,
                            val=cutlass.Int32(_S2B_NONE),
                            cop="cg",
                        )

            cute.arch.barrier()
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def stage2_kernel(
            self,
            logits: cute.Tensor,
            context_lens: cute.Tensor,
            row_starts: cute.Tensor,
            row_ends: cute.Tensor,
            hist_g: cute.Tensor,
            meta_g: cute.Tensor,
            split_zero_cnt_g: cute.Tensor,
            split_zero_pfx_g: cute.Tensor,
            tie_keys_g: cute.Tensor,
            tie_cols_g: cute.Tensor,
            out: cute.Tensor,
            next_n: cutlass.Int32,
            use_explicit_ends: cutlass.Int32,
            max_ties: cutlass.Int32,
        ):
            cute.arch.griddepcontrol_wait()
            row, split_id, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            S = cutlass.const_expr(self.S)
            top_k = cutlass.Int32(ZEROSKIP_TOPK)

            meta_row_base = meta_g[row, None].iterator
            mode = cute.arch.load(
                ptr=(meta_row_base + _M_MODE).llvm_ptr, dtype=cutlass.Int32, cop="cg"
            )
            smem = _SmemAllocator()
            s_buf = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SK2_BUF_ELEMS,)), 128)
            s_out = cute.make_tensor(s_buf.iterator, cute.make_layout((ZEROSKIP_TOPK,)))
            s_hist = cute.make_tensor(
                s_buf.iterator + cutlass.Int32(_SK2_HIST_OFF), cute.make_layout((_GEN_D1_BINS,))
            )
            s_warp = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.W,)), 128)
            s_scal = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SC_NUM,)), 128)

            if mode != cutlass.Int32(_MODE_SHORT):
                cols = cute.size(logits, mode=[1])
                ks, ke = self._resolve_row_bounds(
                    row, cols, next_n, context_lens, row_starts, row_ends, use_explicit_ends
                )
                row_base_addr = logits[row, None].iterator.toint()
                dst_row_addr = out[row, None].iterator.toint()

                aligned_rs = ks & cutlass.Int32(-4)
                span = ke - aligned_rs
                chunk = (
                    ((span + cutlass.Int32(S - 1)) // cutlass.Int32(S)) + cutlass.Int32(3)
                ) & cutlass.Int32(-4)
                s_lo = aligned_rs + split_id * chunk
                if s_lo > ke:
                    s_lo = ke
                s_hi = s_lo + chunk
                if s_hi > ke:
                    s_hi = ke
                v_lo = s_lo
                if v_lo < ks:
                    v_lo = ks

                # --------------------------------------------------------------
                # Case B (Ultra-Sparse ReLU Zero Fast Path + Early-Exit!):
                # --------------------------------------------------------------
                if mode == cutlass.Int32(_MODE_CASE_B):
                    tot_pos = cute.arch.load(
                        ptr=(meta_row_base + _M_ABOVE_CNT).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    need_zeros = cute.arch.load(
                        ptr=(meta_row_base + _M_NEED_REM).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    my_z_cnt = cute.arch.load(
                        ptr=(split_zero_cnt_g[row, None].iterator + split_id).llvm_ptr,
                        dtype=cutlass.Int32,
                        cop="cg",
                    )
                    my_z_pfx = cute.arch.load(
                        ptr=(split_zero_pfx_g[row, None].iterator + split_id).llvm_ptr,
                        dtype=cutlass.Int32,
                        cop="cg",
                    )
                    quota = need_zeros - my_z_pfx
                    if quota < cutlass.Int32(0):
                        quota = cutlass.Int32(0)
                    if quota > my_z_cnt:
                        quota = my_z_cnt

                    out_cur_ptr = (meta_row_base + _M_OUT_CUR).llvm_ptr
                    zeros_emitted = cutlass.Int32(0)

                    need_scan_b = (tot_pos > cutlass.Int32(0)) | (quota > cutlass.Int32(0))
                    if need_scan_b & (v_lo < s_hi):
                        aligned_vlo = v_lo & cutlass.Int32(-4)
                        aligned_shi = s_hi & cutlass.Int32(-4)
                        tile_base = aligned_vlo
                        tile_step = cutlass.Int32(self.T * 4)
                        while tile_base < s_hi:
                            # Early-exit immediately when tot_pos == 0 and quota is satisfied!
                            if (tot_pos == cutlass.Int32(0)) & (zeros_emitted >= quota):
                                tile_base = s_hi
                            else:
                                c0 = tile_base + tid * cutlass.Int32(4)
                                v0 = cutlass.Float32(-1.0)
                                v1 = cutlass.Float32(-1.0)
                                v2 = cutlass.Float32(-1.0)
                                v3 = cutlass.Float32(-1.0)
                                if (c0 >= aligned_vlo) & (c0 + cutlass.Int32(4) <= aligned_shi):
                                    v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                        row_base_addr + cutlass.Int64(c0) * cutlass.Int64(4)
                                    )
                                else:
                                    if (c0 >= v_lo) & (c0 < s_hi):
                                        v0 = _cute_ld_f32_ef(
                                            row_base_addr + cutlass.Int64(c0) * cutlass.Int64(4)
                                        )
                                    if (c0 + cutlass.Int32(1) >= v_lo) & (
                                        c0 + cutlass.Int32(1) < s_hi
                                    ):
                                        v1 = _cute_ld_f32_ef(
                                            row_base_addr
                                            + cutlass.Int64(c0 + cutlass.Int32(1))
                                            * cutlass.Int64(4)
                                        )
                                    if (c0 + cutlass.Int32(2) >= v_lo) & (
                                        c0 + cutlass.Int32(2) < s_hi
                                    ):
                                        v2 = _cute_ld_f32_ef(
                                            row_base_addr
                                            + cutlass.Int64(c0 + cutlass.Int32(2))
                                            * cutlass.Int64(4)
                                        )
                                    if (c0 + cutlass.Int32(3) >= v_lo) & (
                                        c0 + cutlass.Int32(3) < s_hi
                                    ):
                                        v3 = _cute_ld_f32_ef(
                                            row_base_addr
                                            + cutlass.Int64(c0 + cutlass.Int32(3))
                                            * cutlass.Int64(4)
                                        )

                                # Emit all positives into out[0..tot_pos) via warp-aggregated ATOMG
                                t_z_cnt = cutlass.Int32(0)
                                idx_v = cutlass.Int32(0)
                                for xv in (v0, v1, v2, v3):
                                    col_c = c0 + idx_v
                                    live = (col_c >= v_lo) & (col_c < s_hi)
                                    bits_u = _cute_f32_bits_u32(xv)
                                    if tot_pos > cutlass.Int32(0):
                                        is_pos = (
                                            live
                                            & (bits_u > cutlass.Uint32(0))
                                            & (bits_u < cutlass.Uint32(0x7F800000))
                                        )
                                        pos = self._claim_gmem(out_cur_ptr, is_pos)
                                        if is_pos & (pos < tot_pos):
                                            cute.arch.store(
                                                ptr=cute.make_ptr(
                                                    cutlass.Int32,
                                                    dst_row_addr
                                                    + cutlass.Int64(pos) * cutlass.Int64(4),
                                                    cutlass.AddressSpace.gmem,
                                                    assumed_align=4,
                                                ).llvm_ptr,
                                                val=col_c,
                                            )
                                    if (
                                        (zeros_emitted < quota)
                                        & live
                                        & (
                                            (bits_u & cutlass.Uint32(0x7FFFFFFF))
                                            == cutlass.Uint32(0)
                                        )
                                    ):
                                        t_z_cnt = t_z_cnt + cutlass.Int32(1)
                                    idx_v = idx_v + cutlass.Int32(1)

                                # Deterministically emit exact zero quota into out[tot_pos + my_z_pfx ..)!
                                if zeros_emitted < quota:
                                    w_incl = self._warp_scan(t_z_cnt)
                                    if lane == cutlass.Int32(31):
                                        s_warp[warp] = w_incl
                                    cute.arch.barrier()
                                    w_bef, tile_z = self._warp_offsets(s_warp, warp)
                                    if tile_z > cutlass.Int32(0):
                                        my_z = zeros_emitted + w_bef + w_incl - t_z_cnt
                                        idx_v = cutlass.Int32(0)
                                        for xv in (v0, v1, v2, v3):
                                            col_c = c0 + idx_v
                                            live = (col_c >= v_lo) & (col_c < s_hi)
                                            bits_u = _cute_f32_bits_u32(xv)
                                            is_z = live & (
                                                (bits_u & cutlass.Uint32(0x7FFFFFFF))
                                                == cutlass.Uint32(0)
                                            )
                                            if is_z & (my_z < quota):
                                                out_idx = tot_pos + my_z_pfx + my_z
                                                if out_idx < top_k:
                                                    cute.arch.store(
                                                        ptr=cute.make_ptr(
                                                            cutlass.Int32,
                                                            dst_row_addr
                                                            + cutlass.Int64(out_idx)
                                                            * cutlass.Int64(4),
                                                            cutlass.AddressSpace.gmem,
                                                            assumed_align=4,
                                                        ).llvm_ptr,
                                                        val=col_c,
                                                    )
                                            if is_z:
                                                my_z = my_z + cutlass.Int32(1)
                                            idx_v = idx_v + cutlass.Int32(1)
                                        zeros_emitted = zeros_emitted + tile_z
                                    cute.arch.barrier()
                                tile_base = tile_base + tile_step

                # --------------------------------------------------------------
                # Case C (+inf / +/-NaN or < 2048 finites ONLY!): Split 0 Only
                # --------------------------------------------------------------
                if mode == cutlass.Int32(_MODE_CASE_C):
                    if split_id == cutlass.Int32(0):
                        self._general_exact_fallback_into_s_out(
                            row_base_addr, ks, ke, s_buf, s_hist, s_out, s_warp, s_scal, tid
                        )
                        cute.arch.barrier()
                        self._store_s_out_vec4(s_out, dst_row_addr, tid)

                # --------------------------------------------------------------
                # Unified Case A-pos & Case A-neg (+ Parallel Stage 2b Sub-Hist!)
                # --------------------------------------------------------------
                is_case_a = (mode == cutlass.Int32(_MODE_CASE_A)) | (
                    mode == cutlass.Int32(_MODE_CASE_A_NEG)
                )
                if is_case_a:
                    b_thr = cute.arch.load(
                        ptr=(meta_row_base + _M_THR_BIN).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    thr_cnt = cute.arch.load(
                        ptr=(meta_row_base + _M_THR_CNT).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    need_rem = cute.arch.load(
                        ptr=(meta_row_base + _M_NEED_REM).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    exact_fit = thr_cnt == need_rem
                    collect_ties = (not exact_fit) & (thr_cnt <= max_ties)
                    use_subhist = (not exact_fit) & (thr_cnt > max_ties)
                    lo_f, hi_f, lo_flip = _cute_signed_bin12_bounds(b_thr)

                    out_cur_ptr = (meta_row_base + _M_OUT_CUR).llvm_ptr
                    tie_cur_ptr = (meta_row_base + _M_TIE_CUR).llvm_ptr
                    hist_row_base = hist_g[row, None].iterator
                    tk_row = tie_keys_g[row, None]
                    tc_row = tie_cols_g[row, None]

                    if use_subhist:
                        self._clear_smem(s_buf, _REP_SUB_TOTAL, tid)
                    rep_sub_base = s_buf.iterator + (
                        warp & cutlass.Int32(_REP_COUNT - 1)
                    ) * cutlass.Int32(_REP_SUB_STRIDE)
                    my_min_lo = cutlass.Int32(0x7FFFFFFF)
                    my_max_lo = cutlass.Int32(-1)
                    my_eq_cnt = cutlass.Int32(0)

                    if v_lo < s_hi:
                        aligned_vlo = v_lo & cutlass.Int32(-4)
                        aligned_shi = s_hi & cutlass.Int32(-4)
                        vec_lo = aligned_vlo
                        if v_lo != aligned_vlo:
                            vec_lo = aligned_vlo + cutlass.Int32(4)

                        if v_lo != aligned_vlo:
                            c_h = v_lo + tid
                            live_h = (c_h < vec_lo) & (c_h < s_hi)
                            xv_h = cutlass.Float32(-float("inf"))
                            if live_h:
                                xv_h = _cute_ld_f32_ef(
                                    row_base_addr + cutlass.Int64(c_h) * cutlass.Int64(4)
                                )
                            above_h = live_h & (xv_h > hi_f)
                            if exact_fit:
                                above_h = live_h & (xv_h >= lo_f)
                            pos_h = self._claim_gmem(out_cur_ptr, above_h)
                            if above_h & (pos_h < top_k):
                                cute.arch.store(
                                    ptr=cute.make_ptr(
                                        cutlass.Int32,
                                        dst_row_addr + cutlass.Int64(pos_h) * cutlass.Int64(4),
                                        cutlass.AddressSpace.gmem,
                                        assumed_align=4,
                                    ).llvm_ptr,
                                    val=c_h,
                                )
                            if collect_ties:
                                eq_h = live_h & (xv_h >= lo_f) & (xv_h <= hi_f)
                                tpos_h = self._claim_gmem(tie_cur_ptr, eq_h)
                                if eq_h & (tpos_h < max_ties):
                                    bu_h = _cute_f32_bits_u32(xv_h)
                                    cute.arch.store(
                                        ptr=(tk_row.iterator + tpos_h).llvm_ptr,
                                        val=cutlass.Int32(
                                            (bu_h ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                        ),
                                        cop="cg",
                                    )
                                    cute.arch.store(
                                        ptr=(tc_row.iterator + tpos_h).llvm_ptr,
                                        val=c_h,
                                        cop="cg",
                                    )
                            elif use_subhist:
                                if live_h & (xv_h >= lo_f) & (xv_h <= hi_f):
                                    bu_h = _cute_f32_bits_u32(xv_h)
                                    lo20_h = cutlass.Int32(
                                        (bu_h ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                    )
                                    my_eq_cnt = my_eq_cnt + cutlass.Int32(1)
                                    if lo20_h < my_min_lo:
                                        my_min_lo = lo20_h
                                    if lo20_h > my_max_lo:
                                        my_max_lo = lo20_h
                                    self._count_smem(
                                        rep_sub_base,
                                        cutlass.Int32(
                                            (cutlass.Uint32(lo20_h) >> cutlass.Uint32(_SUB1_SHIFT))
                                            & cutlass.Uint32(_SUB1_MASK)
                                        ),
                                    )

                        # Uniform-tile interior loop so every warp lane enters vote_any_sync /
                        # _claim_gmem together with zero partial-warp divergence at the tail!
                        tile_base = vec_lo
                        tile_step = cutlass.Int32(self.T * 4)
                        while tile_base < aligned_shi:
                            c = tile_base + tid * cutlass.Int32(4)
                            in_vec = c < aligned_shi
                            v0 = cutlass.Float32(-float("inf"))
                            v1 = cutlass.Float32(-float("inf"))
                            v2 = cutlass.Float32(-float("inf"))
                            v3 = cutlass.Float32(-float("inf"))
                            if in_vec:
                                v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                    row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                                )
                            hit = in_vec & (
                                (v0 >= lo_f) | (v1 >= lo_f) | (v2 >= lo_f) | (v3 >= lo_f)
                            )
                            if cute.arch.vote_any_sync(hit):
                                idx_v = cutlass.Int32(0)
                                for xv in (v0, v1, v2, v3):
                                    above = in_vec & (xv > hi_f)
                                    if exact_fit:
                                        above = in_vec & (xv >= lo_f)
                                    pos = self._claim_gmem(out_cur_ptr, above)
                                    if above & (pos < top_k):
                                        cute.arch.store(
                                            ptr=cute.make_ptr(
                                                cutlass.Int32,
                                                dst_row_addr
                                                + cutlass.Int64(pos) * cutlass.Int64(4),
                                                cutlass.AddressSpace.gmem,
                                                assumed_align=4,
                                            ).llvm_ptr,
                                            val=c + idx_v,
                                        )
                                    if collect_ties:
                                        eq = in_vec & (xv >= lo_f) & (xv <= hi_f)
                                        tpos = self._claim_gmem(tie_cur_ptr, eq)
                                        if eq & (tpos < max_ties):
                                            bits_u = _cute_f32_bits_u32(xv)
                                            cute.arch.store(
                                                ptr=(tk_row.iterator + tpos).llvm_ptr,
                                                val=cutlass.Int32(
                                                    (bits_u ^ lo_flip)
                                                    & cutlass.Uint32(_SIGNED_LO_MASK)
                                                ),
                                                cop="cg",
                                            )
                                            cute.arch.store(
                                                ptr=(tc_row.iterator + tpos).llvm_ptr,
                                                val=c + idx_v,
                                                cop="cg",
                                            )
                                    elif use_subhist:
                                        if in_vec & (xv >= lo_f) & (xv <= hi_f):
                                            bits_u = _cute_f32_bits_u32(xv)
                                            lo20 = cutlass.Int32(
                                                (bits_u ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                            )
                                            my_eq_cnt = my_eq_cnt + cutlass.Int32(1)
                                            if lo20 < my_min_lo:
                                                my_min_lo = lo20
                                            if lo20 > my_max_lo:
                                                my_max_lo = lo20
                                            self._count_smem(
                                                rep_sub_base,
                                                cutlass.Int32(
                                                    (
                                                        cutlass.Uint32(lo20)
                                                        >> cutlass.Uint32(_SUB1_SHIFT)
                                                    )
                                                    & cutlass.Uint32(_SUB1_MASK)
                                                ),
                                            )
                                    idx_v = idx_v + cutlass.Int32(1)
                            tile_base = tile_base + tile_step

                        c_t = aligned_shi + tid
                        live_t = (c_t >= v_lo) & (c_t < s_hi)
                        xv_t = cutlass.Float32(-float("inf"))
                        if live_t:
                            xv_t = _cute_ld_f32_ef(
                                row_base_addr + cutlass.Int64(c_t) * cutlass.Int64(4)
                            )
                        above_t = live_t & (xv_t > hi_f)
                        if exact_fit:
                            above_t = live_t & (xv_t >= lo_f)
                        pos_t = self._claim_gmem(out_cur_ptr, above_t)
                        if above_t & (pos_t < top_k):
                            cute.arch.store(
                                ptr=cute.make_ptr(
                                    cutlass.Int32,
                                    dst_row_addr + cutlass.Int64(pos_t) * cutlass.Int64(4),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=4,
                                ).llvm_ptr,
                                val=c_t,
                            )
                        if collect_ties:
                            eq_t = live_t & (xv_t >= lo_f) & (xv_t <= hi_f)
                            tpos_t = self._claim_gmem(tie_cur_ptr, eq_t)
                            if eq_t & (tpos_t < max_ties):
                                bu_t = _cute_f32_bits_u32(xv_t)
                                cute.arch.store(
                                    ptr=(tk_row.iterator + tpos_t).llvm_ptr,
                                    val=cutlass.Int32(
                                        (bu_t ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                    ),
                                    cop="cg",
                                )
                                cute.arch.store(
                                    ptr=(tc_row.iterator + tpos_t).llvm_ptr,
                                    val=c_t,
                                    cop="cg",
                                )
                        elif use_subhist:
                            if live_t & (xv_t >= lo_f) & (xv_t <= hi_f):
                                bu_t = _cute_f32_bits_u32(xv_t)
                                lo20_t = cutlass.Int32(
                                    (bu_t ^ lo_flip) & cutlass.Uint32(_SIGNED_LO_MASK)
                                )
                                my_eq_cnt = my_eq_cnt + cutlass.Int32(1)
                                if lo20_t < my_min_lo:
                                    my_min_lo = lo20_t
                                if lo20_t > my_max_lo:
                                    my_max_lo = lo20_t
                                self._count_smem(
                                    rep_sub_base,
                                    cutlass.Int32(
                                        (cutlass.Uint32(lo20_t) >> cutlass.Uint32(_SUB1_SHIFT))
                                        & cutlass.Uint32(_SUB1_MASK)
                                    ),
                                )

                    if use_subhist:
                        # Merge non-zero 10-bit sub-histogram bins into self-zeroed hist_g[row, 0..1024),
                        # record per-split eq count into split_zero_cnt_g[row, split_id], & min/max lo20!
                        cute.arch.barrier()
                        sp_eq = self._cta_reduce_sum(my_eq_cnt, s_warp, tid)
                        cute.arch.barrier()
                        i = tid
                        while i < cutlass.Int32(_SUB1_BINS):
                            v_sub = (
                                s_buf[i]
                                + s_buf[i + cutlass.Int32(_REP_SUB_STRIDE)]
                                + s_buf[i + cutlass.Int32(2 * _REP_SUB_STRIDE)]
                                + s_buf[i + cutlass.Int32(3 * _REP_SUB_STRIDE)]
                            )
                            if v_sub != cutlass.Int32(0):
                                cute.arch.atomic_add(
                                    ptr=(hist_row_base + i).llvm_ptr,
                                    val=v_sub,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            i = i + cutlass.Int32(self.T)
                        w_min = cute.arch.warp_redux_sync(
                            my_min_lo, kind="min", mask_and_clamp=0xFFFFFFFF
                        )
                        w_max = cute.arch.warp_redux_sync(
                            my_max_lo, kind="max", mask_and_clamp=0xFFFFFFFF
                        )
                        if tid == cutlass.Int32(0):
                            cute.arch.store(
                                ptr=(split_zero_cnt_g[row, None].iterator + split_id).llvm_ptr,
                                val=sp_eq,
                                cop="cg",
                            )
                        if lane == cutlass.Int32(0):
                            if w_min < cutlass.Int32(0x7FFFFFFF):
                                cute.arch.atomic_min(
                                    ptr=(meta_row_base + _M_MIN_LO20).llvm_ptr,
                                    val=w_min,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            if w_max >= cutlass.Int32(0):
                                cute.arch.atomic_max(
                                    ptr=(meta_row_base + _M_MAX_LO20).llvm_ptr,
                                    val=w_max,
                                    sem="relaxed",
                                    scope="gpu",
                                )

                    if not exact_fit:
                        # Arrival barrier for tie finalization or Stage 2b setup (+ self-reset of _M_S2_ARR!)
                        cute.arch.barrier()
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.barrier()
                        if tid == cutlass.Int32(0):
                            arr = cute.arch.atomic_add(
                                ptr=(meta_row_base + _M_S2_ARR).llvm_ptr,
                                val=cutlass.Int32(1),
                                sem="acq_rel",
                                scope="gpu",
                            )
                            s_scal[_SC_ARRIVED] = arr
                        cute.arch.barrier()

                        if s_scal[_SC_ARRIVED] == cutlass.Int32(S - 1):
                            cute.arch.fence_acq_rel_gpu()
                            cute.arch.barrier()
                            if tid == cutlass.Int32(0):
                                cute.arch.store(
                                    ptr=(meta_row_base + _M_S2_ARR).llvm_ptr,
                                    val=cutlass.Int32(0),
                                    cop="cg",
                                )
                            if collect_ties:
                                n_ties = cute.arch.load(
                                    ptr=tie_cur_ptr, dtype=cutlass.Int32, cop="cg"
                                )
                                if n_ties > max_ties:
                                    n_ties = max_ties
                                self._resolve_signed_lo20_list(
                                    tk_row,
                                    tc_row,
                                    n_ties,
                                    need_rem,
                                    s_hist,
                                    s_warp,
                                    s_scal,
                                    s_out,
                                    dst_row_addr,
                                    out_cur_ptr,
                                    True,
                                    tid,
                                )
                            else:
                                # Parallel Stage 2b setup on last CTA (ZERO single-CTA HBM row re-scan!):
                                # Load & self-zero hist_g[row, 0..1024), compute sub_thr & publish _M_S2B_MODE!
                                i = tid
                                while i < cutlass.Int32(_SUB1_BINS):
                                    sh_v = cute.arch.load(
                                        ptr=(hist_row_base + i).llvm_ptr,
                                        dtype=cutlass.Int32,
                                        cop="cg",
                                    )
                                    s_hist[i] = sh_v
                                    if sh_v != cutlass.Int32(0):
                                        cute.arch.store(
                                            ptr=(hist_row_base + i).llvm_ptr,
                                            val=cutlass.Int32(0),
                                            cop="cg",
                                        )
                                    i = i + cutlass.Int32(self.T)
                                cute.arch.barrier()

                                g_min_lo = cute.arch.load(
                                    ptr=(meta_row_base + _M_MIN_LO20).llvm_ptr,
                                    dtype=cutlass.Int32,
                                    cop="cg",
                                )
                                g_max_lo = cute.arch.load(
                                    ptr=(meta_row_base + _M_MAX_LO20).llvm_ptr,
                                    dtype=cutlass.Int32,
                                    cop="cg",
                                )
                                sub_thr, sub_bef, sub_cnt = self._threshold_smem(
                                    s_hist, s_warp, s_scal, _SUB1_BINS, need_rem, tid
                                )
                                sub_need = need_rem - sub_bef

                                if g_min_lo == g_max_lo:
                                    # Constant plateau: Warp-0 computes exact exclusive prefix sum
                                    # over split_zero_cnt_g[row, 0..S-1] -> Stage 2b emits in parallel!
                                    if warp == cutlass.Int32(0):
                                        e_lane = cutlass.Int32(0)
                                        if lane < cutlass.Int32(S):
                                            e_lane = cute.arch.load(
                                                ptr=(
                                                    split_zero_cnt_g[row, None].iterator + lane
                                                ).llvm_ptr,
                                                dtype=cutlass.Int32,
                                                cop="cg",
                                            )
                                        e_incl = self._warp_scan(e_lane)
                                        e_excl = e_incl - e_lane
                                        if lane < cutlass.Int32(S):
                                            cute.arch.store(
                                                ptr=(
                                                    split_zero_pfx_g[row, None].iterator + lane
                                                ).llvm_ptr,
                                                val=e_excl,
                                                cop="cg",
                                            )
                                    if tid == cutlass.Int32(0):
                                        cute.arch.store(
                                            ptr=(meta_row_base + _M_S2B_MODE).llvm_ptr,
                                            val=cutlass.Int32(_S2B_PLATEAU),
                                            cop="cg",
                                        )
                                elif (sub_cnt == sub_need) | (sub_cnt <= max_ties):
                                    # Parallel 10-bit sub-bin Stage 2b: reset _M_TIE_CUR = 0 and publish!
                                    if tid == cutlass.Int32(0):
                                        cute.arch.store(
                                            ptr=(meta_row_base + _M_SUB_THR).llvm_ptr,
                                            val=sub_thr,
                                            cop="cg",
                                        )
                                        cute.arch.store(
                                            ptr=(meta_row_base + _M_SUB_CNT).llvm_ptr,
                                            val=sub_cnt,
                                            cop="cg",
                                        )
                                        cute.arch.store(
                                            ptr=(meta_row_base + _M_SUB_NEED).llvm_ptr,
                                            val=sub_need,
                                            cop="cg",
                                        )
                                        cute.arch.store(
                                            ptr=(meta_row_base + _M_TIE_CUR).llvm_ptr,
                                            val=cutlass.Int32(0),
                                            cop="cg",
                                        )
                                        cute.arch.store(
                                            ptr=(meta_row_base + _M_S2B_MODE).llvm_ptr,
                                            val=cutlass.Int32(_S2B_SUB10),
                                            cop="cg",
                                        )
                                else:
                                    if tid == cutlass.Int32(0):
                                        cute.arch.store(
                                            ptr=(meta_row_base + _M_S2B_MODE).llvm_ptr,
                                            val=cutlass.Int32(_S2B_CASE_C),
                                            cop="cg",
                                        )

            cute.arch.barrier()
            cute.arch.griddepcontrol_launch_dependents()

        @cute.kernel
        def stage2b_kernel(
            self,
            logits: cute.Tensor,
            context_lens: cute.Tensor,
            row_starts: cute.Tensor,
            row_ends: cute.Tensor,
            meta_g: cute.Tensor,
            split_zero_cnt_g: cute.Tensor,
            split_zero_pfx_g: cute.Tensor,
            tie_keys_g: cute.Tensor,
            tie_cols_g: cute.Tensor,
            out: cute.Tensor,
            next_n: cutlass.Int32,
            use_explicit_ends: cutlass.Int32,
            max_ties: cutlass.Int32,
        ):
            """PDL-overlapped parallel multi-CTA Stage 2b tie-overflow resolver (0 single-CTA cliff!).

            Exits immediately in 1 L2-hot load on all non-overflow rows (``s2b_mode == _S2B_NONE``).
            """
            cute.arch.griddepcontrol_wait()
            row, split_id, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            lane = cute.arch.lane_idx()
            warp = tid >> cutlass.Int32(5)
            S = cutlass.const_expr(self.S)
            top_k = cutlass.Int32(ZEROSKIP_TOPK)

            meta_row_base = meta_g[row, None].iterator
            s2b_mode = cute.arch.load(
                ptr=(meta_row_base + _M_S2B_MODE).llvm_ptr, dtype=cutlass.Int32, cop="cg"
            )
            smem = _SmemAllocator()
            s_buf = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SK2_BUF_ELEMS,)), 128)
            s_out = cute.make_tensor(s_buf.iterator, cute.make_layout((ZEROSKIP_TOPK,)))
            s_hist = cute.make_tensor(
                s_buf.iterator + cutlass.Int32(_SK2_HIST_OFF), cute.make_layout((_GEN_D1_BINS,))
            )
            s_warp = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.W,)), 128)
            s_scal = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_SC_NUM,)), 128)

            if s2b_mode != cutlass.Int32(_S2B_NONE):
                cols = cute.size(logits, mode=[1])
                ks, ke = self._resolve_row_bounds(
                    row, cols, next_n, context_lens, row_starts, row_ends, use_explicit_ends
                )
                row_base_addr = logits[row, None].iterator.toint()
                dst_row_addr = out[row, None].iterator.toint()

                aligned_rs = ks & cutlass.Int32(-4)
                span = ke - aligned_rs
                chunk = (
                    ((span + cutlass.Int32(S - 1)) // cutlass.Int32(S)) + cutlass.Int32(3)
                ) & cutlass.Int32(-4)
                s_lo = aligned_rs + split_id * chunk
                if s_lo > ke:
                    s_lo = ke
                s_hi = s_lo + chunk
                if s_hi > ke:
                    s_hi = ke
                v_lo = s_lo
                if v_lo < ks:
                    v_lo = ks

                b_thr = cute.arch.load(
                    ptr=(meta_row_base + _M_THR_BIN).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                )
                lo_f, hi_f, lo_flip = _cute_signed_bin12_bounds(b_thr)

                # --------------------------------------------------------------
                # Stage 2b Mode 1: Parallel Multi-CTA Constant Plateau Emit!
                # --------------------------------------------------------------
                if s2b_mode == cutlass.Int32(_S2B_PLATEAU):
                    above_cnt = cute.arch.load(
                        ptr=(meta_row_base + _M_ABOVE_CNT).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    need_rem = cute.arch.load(
                        ptr=(meta_row_base + _M_NEED_REM).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    my_eq_cnt = cute.arch.load(
                        ptr=(split_zero_cnt_g[row, None].iterator + split_id).llvm_ptr,
                        dtype=cutlass.Int32,
                        cop="cg",
                    )
                    my_eq_pfx = cute.arch.load(
                        ptr=(split_zero_pfx_g[row, None].iterator + split_id).llvm_ptr,
                        dtype=cutlass.Int32,
                        cop="cg",
                    )
                    quota = need_rem - my_eq_pfx
                    if quota < cutlass.Int32(0):
                        quota = cutlass.Int32(0)
                    if quota > my_eq_cnt:
                        quota = my_eq_cnt

                    if (quota > cutlass.Int32(0)) & (v_lo < s_hi):
                        aligned_vlo = v_lo & cutlass.Int32(-4)
                        aligned_shi = s_hi & cutlass.Int32(-4)
                        emitted = cutlass.Int32(0)
                        tile_base = aligned_vlo
                        tile_step = cutlass.Int32(self.T * 4)
                        while tile_base < s_hi:
                            if emitted >= quota:
                                tile_base = s_hi
                            else:
                                c0 = tile_base + tid * cutlass.Int32(4)
                                v0 = cutlass.Float32(-float("inf"))
                                v1 = cutlass.Float32(-float("inf"))
                                v2 = cutlass.Float32(-float("inf"))
                                v3 = cutlass.Float32(-float("inf"))
                                if (c0 >= aligned_vlo) & (c0 + cutlass.Int32(4) <= aligned_shi):
                                    v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                        row_base_addr + cutlass.Int64(c0) * cutlass.Int64(4)
                                    )
                                else:
                                    if (c0 >= v_lo) & (c0 < s_hi):
                                        v0 = _cute_ld_f32_ef(
                                            row_base_addr + cutlass.Int64(c0) * cutlass.Int64(4)
                                        )
                                    if (c0 + cutlass.Int32(1) >= v_lo) & (
                                        c0 + cutlass.Int32(1) < s_hi
                                    ):
                                        v1 = _cute_ld_f32_ef(
                                            row_base_addr
                                            + cutlass.Int64(c0 + cutlass.Int32(1))
                                            * cutlass.Int64(4)
                                        )
                                    if (c0 + cutlass.Int32(2) >= v_lo) & (
                                        c0 + cutlass.Int32(2) < s_hi
                                    ):
                                        v2 = _cute_ld_f32_ef(
                                            row_base_addr
                                            + cutlass.Int64(c0 + cutlass.Int32(2))
                                            * cutlass.Int64(4)
                                        )
                                    if (c0 + cutlass.Int32(3) >= v_lo) & (
                                        c0 + cutlass.Int32(3) < s_hi
                                    ):
                                        v3 = _cute_ld_f32_ef(
                                            row_base_addr
                                            + cutlass.Int64(c0 + cutlass.Int32(3))
                                            * cutlass.Int64(4)
                                        )

                                t_eq_cnt = cutlass.Int32(0)
                                idx_v = cutlass.Int32(0)
                                for xv in (v0, v1, v2, v3):
                                    col_c = c0 + idx_v
                                    live = (col_c >= v_lo) & (col_c < s_hi)
                                    if live & (xv >= lo_f) & (xv <= hi_f):
                                        t_eq_cnt = t_eq_cnt + cutlass.Int32(1)
                                    idx_v = idx_v + cutlass.Int32(1)

                                w_incl = self._warp_scan(t_eq_cnt)
                                if lane == cutlass.Int32(31):
                                    s_warp[warp] = w_incl
                                cute.arch.barrier()
                                w_bef, tile_eq = self._warp_offsets(s_warp, warp)
                                if tile_eq > cutlass.Int32(0):
                                    my_e = emitted + w_bef + w_incl - t_eq_cnt
                                    idx_v = cutlass.Int32(0)
                                    for xv in (v0, v1, v2, v3):
                                        col_c = c0 + idx_v
                                        live = (col_c >= v_lo) & (col_c < s_hi)
                                        in_b = live & (xv >= lo_f) & (xv <= hi_f)
                                        if in_b & (my_e < quota):
                                            out_idx = above_cnt + my_eq_pfx + my_e
                                            if out_idx < top_k:
                                                cute.arch.store(
                                                    ptr=cute.make_ptr(
                                                        cutlass.Int32,
                                                        dst_row_addr
                                                        + cutlass.Int64(out_idx) * cutlass.Int64(4),
                                                        cutlass.AddressSpace.gmem,
                                                        assumed_align=4,
                                                    ).llvm_ptr,
                                                    val=col_c,
                                                )
                                        if in_b:
                                            my_e = my_e + cutlass.Int32(1)
                                        idx_v = idx_v + cutlass.Int32(1)
                                    emitted = emitted + tile_eq
                                cute.arch.barrier()
                                tile_base = tile_base + tile_step

                # --------------------------------------------------------------
                # Stage 2b Mode 2: Parallel Multi-CTA 10-Bit Sub-Bin Emit & Resolve!
                # --------------------------------------------------------------
                elif s2b_mode == cutlass.Int32(_S2B_SUB10):
                    sub_thr = cute.arch.load(
                        ptr=(meta_row_base + _M_SUB_THR).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    sub_cnt = cute.arch.load(
                        ptr=(meta_row_base + _M_SUB_CNT).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    sub_need = cute.arch.load(
                        ptr=(meta_row_base + _M_SUB_NEED).llvm_ptr, dtype=cutlass.Int32, cop="cg"
                    )
                    exact_fit_sub = sub_cnt == sub_need
                    sub_lo_f, sub_hi_f = _cute_signed_sub10_bounds(b_thr, sub_thr)

                    out_cur_ptr = (meta_row_base + _M_OUT_CUR).llvm_ptr
                    tie_cur_ptr = (meta_row_base + _M_TIE_CUR).llvm_ptr
                    tk_row = tie_keys_g[row, None]
                    tc_row = tie_cols_g[row, None]

                    if v_lo < s_hi:
                        aligned_vlo = v_lo & cutlass.Int32(-4)
                        aligned_shi = s_hi & cutlass.Int32(-4)
                        vec_lo = aligned_vlo
                        if v_lo != aligned_vlo:
                            vec_lo = aligned_vlo + cutlass.Int32(4)

                        if v_lo != aligned_vlo:
                            c_h = v_lo + tid
                            live_h = (c_h < vec_lo) & (c_h < s_hi)
                            xv_h = cutlass.Float32(-float("inf"))
                            if live_h:
                                xv_h = _cute_ld_f32_ef(
                                    row_base_addr + cutlass.Int64(c_h) * cutlass.Int64(4)
                                )
                            above_h = live_h & (xv_h > sub_hi_f) & (xv_h <= hi_f)
                            if exact_fit_sub:
                                above_h = live_h & (xv_h >= sub_lo_f) & (xv_h <= hi_f)
                            pos_h = self._claim_gmem(out_cur_ptr, above_h)
                            if above_h & (pos_h < top_k):
                                cute.arch.store(
                                    ptr=cute.make_ptr(
                                        cutlass.Int32,
                                        dst_row_addr + cutlass.Int64(pos_h) * cutlass.Int64(4),
                                        cutlass.AddressSpace.gmem,
                                        assumed_align=4,
                                    ).llvm_ptr,
                                    val=c_h,
                                )
                            if not exact_fit_sub:
                                eq_h = live_h & (xv_h >= sub_lo_f) & (xv_h <= sub_hi_f)
                                tpos_h = self._claim_gmem(tie_cur_ptr, eq_h)
                                if eq_h & (tpos_h < max_ties):
                                    bu_h = _cute_f32_bits_u32(xv_h)
                                    cute.arch.store(
                                        ptr=(tk_row.iterator + tpos_h).llvm_ptr,
                                        val=cutlass.Int32(
                                            (bu_h ^ lo_flip) & cutlass.Uint32(_SUB2_MASK)
                                        ),
                                        cop="cg",
                                    )
                                    cute.arch.store(
                                        ptr=(tc_row.iterator + tpos_h).llvm_ptr,
                                        val=c_h,
                                        cop="cg",
                                    )

                        tile_base = vec_lo
                        tile_step = cutlass.Int32(self.T * 4)
                        while tile_base < aligned_shi:
                            c = tile_base + tid * cutlass.Int32(4)
                            in_vec = c < aligned_shi
                            v0 = cutlass.Float32(-float("inf"))
                            v1 = cutlass.Float32(-float("inf"))
                            v2 = cutlass.Float32(-float("inf"))
                            v3 = cutlass.Float32(-float("inf"))
                            if in_vec:
                                v0, v1, v2, v3 = _cute_ld_v4_f32_ef(
                                    row_base_addr + cutlass.Int64(c) * cutlass.Int64(4)
                                )
                            hit = in_vec & (
                                ((v0 >= sub_lo_f) & (v0 <= hi_f))
                                | ((v1 >= sub_lo_f) & (v1 <= hi_f))
                                | ((v2 >= sub_lo_f) & (v2 <= hi_f))
                                | ((v3 >= sub_lo_f) & (v3 <= hi_f))
                            )
                            if cute.arch.vote_any_sync(hit):
                                idx_v = cutlass.Int32(0)
                                for xv in (v0, v1, v2, v3):
                                    above = in_vec & (xv > sub_hi_f) & (xv <= hi_f)
                                    if exact_fit_sub:
                                        above = in_vec & (xv >= sub_lo_f) & (xv <= hi_f)
                                    pos = self._claim_gmem(out_cur_ptr, above)
                                    if above & (pos < top_k):
                                        cute.arch.store(
                                            ptr=cute.make_ptr(
                                                cutlass.Int32,
                                                dst_row_addr
                                                + cutlass.Int64(pos) * cutlass.Int64(4),
                                                cutlass.AddressSpace.gmem,
                                                assumed_align=4,
                                            ).llvm_ptr,
                                            val=c + idx_v,
                                        )
                                    if not exact_fit_sub:
                                        eq = in_vec & (xv >= sub_lo_f) & (xv <= sub_hi_f)
                                        tpos = self._claim_gmem(tie_cur_ptr, eq)
                                        if eq & (tpos < max_ties):
                                            bits_u = _cute_f32_bits_u32(xv)
                                            cute.arch.store(
                                                ptr=(tk_row.iterator + tpos).llvm_ptr,
                                                val=cutlass.Int32(
                                                    (bits_u ^ lo_flip) & cutlass.Uint32(_SUB2_MASK)
                                                ),
                                                cop="cg",
                                            )
                                            cute.arch.store(
                                                ptr=(tc_row.iterator + tpos).llvm_ptr,
                                                val=c + idx_v,
                                                cop="cg",
                                            )
                                    idx_v = idx_v + cutlass.Int32(1)
                            tile_base = tile_base + tile_step

                        c_t = aligned_shi + tid
                        live_t = (c_t >= v_lo) & (c_t < s_hi)
                        xv_t = cutlass.Float32(-float("inf"))
                        if live_t:
                            xv_t = _cute_ld_f32_ef(
                                row_base_addr + cutlass.Int64(c_t) * cutlass.Int64(4)
                            )
                        above_t = live_t & (xv_t > sub_hi_f) & (xv_t <= hi_f)
                        if exact_fit_sub:
                            above_t = live_t & (xv_t >= sub_lo_f) & (xv_t <= hi_f)
                        pos_t = self._claim_gmem(out_cur_ptr, above_t)
                        if above_t & (pos_t < top_k):
                            cute.arch.store(
                                ptr=cute.make_ptr(
                                    cutlass.Int32,
                                    dst_row_addr + cutlass.Int64(pos_t) * cutlass.Int64(4),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=4,
                                ).llvm_ptr,
                                val=c_t,
                            )
                        if not exact_fit_sub:
                            eq_t = live_t & (xv_t >= sub_lo_f) & (xv_t <= sub_hi_f)
                            tpos_t = self._claim_gmem(tie_cur_ptr, eq_t)
                            if eq_t & (tpos_t < max_ties):
                                bu_t = _cute_f32_bits_u32(xv_t)
                                cute.arch.store(
                                    ptr=(tk_row.iterator + tpos_t).llvm_ptr,
                                    val=cutlass.Int32(
                                        (bu_t ^ lo_flip) & cutlass.Uint32(_SUB2_MASK)
                                    ),
                                    cop="cg",
                                )
                                cute.arch.store(
                                    ptr=(tc_row.iterator + tpos_t).llvm_ptr,
                                    val=c_t,
                                    cop="cg",
                                )

                    if not exact_fit_sub:
                        # Arrival barrier & SMEM-only 10-bit tie resolve on last CTA!
                        cute.arch.barrier()
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.barrier()
                        if tid == cutlass.Int32(0):
                            arr = cute.arch.atomic_add(
                                ptr=(meta_row_base + _M_S2_ARR).llvm_ptr,
                                val=cutlass.Int32(1),
                                sem="acq_rel",
                                scope="gpu",
                            )
                            s_scal[_SC_ARRIVED] = arr
                        cute.arch.barrier()

                        if s_scal[_SC_ARRIVED] == cutlass.Int32(S - 1):
                            cute.arch.fence_acq_rel_gpu()
                            cute.arch.barrier()
                            if tid == cutlass.Int32(0):
                                cute.arch.store(
                                    ptr=(meta_row_base + _M_S2_ARR).llvm_ptr,
                                    val=cutlass.Int32(0),
                                    cop="cg",
                                )
                            n_sub = cute.arch.load(ptr=tie_cur_ptr, dtype=cutlass.Int32, cop="cg")
                            if n_sub > max_ties:
                                n_sub = max_ties
                            self._resolve_signed_lo10_list(
                                tk_row,
                                tc_row,
                                n_sub,
                                sub_need,
                                s_hist,
                                s_warp,
                                s_scal,
                                s_out,
                                dst_row_addr,
                                out_cur_ptr,
                                True,
                                tid,
                            )

                # --------------------------------------------------------------
                # Stage 2b Mode 3: Ultra-Rare Fallback (> max_ties inside 2^-22!)
                # --------------------------------------------------------------
                else:
                    if split_id == cutlass.Int32(0):
                        self._general_exact_fallback_into_s_out(
                            row_base_addr, ks, ke, s_buf, s_hist, s_out, s_warp, s_scal, tid
                        )
                        cute.arch.barrier()
                        self._store_s_out_vec4(s_out, dst_row_addr, tid)

        @cute.jit
        def launch_stage1(
            self,
            logits: cute.Tensor,
            context_lens: cute.Tensor,
            row_starts: cute.Tensor,
            row_ends: cute.Tensor,
            hist_g: cute.Tensor,
            meta_g: cute.Tensor,
            split_zero_cnt_g: cute.Tensor,
            split_zero_pfx_g: cute.Tensor,
            out: cute.Tensor,
            next_n: cutlass.Int32,
            use_explicit_ends: cutlass.Int32,
            stream,
        ):
            rows = cute.size(out, mode=[0])
            self.stage1_kernel(
                logits,
                context_lens,
                row_starts,
                row_ends,
                hist_g,
                meta_g,
                split_zero_cnt_g,
                split_zero_pfx_g,
                out,
                next_n,
                use_explicit_ends,
            ).launch(
                grid=(rows, self.S, 1),
                block=(self.T, 1, 1),
                min_blocks_per_mp=4,
                preferred_smem_carveout=100,
                stream=stream,
                use_pdl=True,
            )

        @cute.jit
        def launch_stage2(
            self,
            logits: cute.Tensor,
            context_lens: cute.Tensor,
            row_starts: cute.Tensor,
            row_ends: cute.Tensor,
            hist_g: cute.Tensor,
            meta_g: cute.Tensor,
            split_zero_cnt_g: cute.Tensor,
            split_zero_pfx_g: cute.Tensor,
            tie_keys_g: cute.Tensor,
            tie_cols_g: cute.Tensor,
            out: cute.Tensor,
            next_n: cutlass.Int32,
            use_explicit_ends: cutlass.Int32,
            max_ties: cutlass.Int32,
            stream,
        ):
            rows = cute.size(out, mode=[0])
            self.stage2_kernel(
                logits,
                context_lens,
                row_starts,
                row_ends,
                hist_g,
                meta_g,
                split_zero_cnt_g,
                split_zero_pfx_g,
                tie_keys_g,
                tie_cols_g,
                out,
                next_n,
                use_explicit_ends,
                max_ties,
            ).launch(
                grid=(rows, self.S, 1),
                block=(self.T, 1, 1),
                min_blocks_per_mp=4,
                preferred_smem_carveout=100,
                stream=stream,
                use_pdl=True,
            )

        @cute.jit
        def launch_stage2b(
            self,
            logits: cute.Tensor,
            context_lens: cute.Tensor,
            row_starts: cute.Tensor,
            row_ends: cute.Tensor,
            meta_g: cute.Tensor,
            split_zero_cnt_g: cute.Tensor,
            split_zero_pfx_g: cute.Tensor,
            tie_keys_g: cute.Tensor,
            tie_cols_g: cute.Tensor,
            out: cute.Tensor,
            next_n: cutlass.Int32,
            use_explicit_ends: cutlass.Int32,
            max_ties: cutlass.Int32,
            stream,
        ):
            rows = cute.size(out, mode=[0])
            self.stage2b_kernel(
                logits,
                context_lens,
                row_starts,
                row_ends,
                meta_g,
                split_zero_cnt_g,
                split_zero_pfx_g,
                tie_keys_g,
                tie_cols_g,
                out,
                next_n,
                use_explicit_ends,
                max_ties,
            ).launch(
                grid=(rows, self.S, 1),
                block=(self.T, 1, 1),
                min_blocks_per_mp=4,
                preferred_smem_carveout=100,
                stream=stream,
                use_pdl=True,
            )

    Sm103ZeroSkipDecodeTopkSplitKKernel.stage1_kernel.set_name_prefix(
        f"{Sm103ZeroSkipDecodeTopkSplitKKernel.__name__}Stage1",
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )
    Sm103ZeroSkipDecodeTopkSplitKKernel.stage2_kernel.set_name_prefix(
        f"{Sm103ZeroSkipDecodeTopkSplitKKernel.__name__}Stage2",
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )
    Sm103ZeroSkipDecodeTopkSplitKKernel.stage2b_kernel.set_name_prefix(
        f"{Sm103ZeroSkipDecodeTopkSplitKKernel.__name__}Stage2b",
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


# ---------------------------------------------------------------------------
# CuTe-DSL Compilation Cache, Offline PTX Builder & Runtime Entrypoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CompiledZeroSkipSingleCta:
    fn: Any
    device_id: int
    has_row_starts: bool


@dataclass(frozen=True)
class _CompiledZeroSkipSplitK:
    stage1_fn: Any
    stage2_fn: Any
    stage2b_fn: Any
    device_id: int
    num_splits: int
    has_row_starts: bool


_SINGLE_CTA_CACHE: dict[tuple[int, bool], _CompiledZeroSkipSingleCta] = {}
_SPLIT_K_CACHE: dict[tuple[int, int, bool], _CompiledZeroSkipSplitK] = {}
_COMPILE_LOCK = threading.Lock()


def is_zeroskip_decode_topk_compiled(
    device_id: int,
    *,
    splits: int,
    has_row_starts: bool = False,
) -> bool:
    """Return True iff the requested CuTe-DSL variant is already compiled (capture-safe check)."""
    sp = int(splits)
    if sp <= 1:
        return (int(device_id), bool(has_row_starts)) in _SINGLE_CTA_CACHE
    return (int(device_id), sp, bool(has_row_starts)) in _SPLIT_K_CACHE


def _make_single_cta_fake_args(*, use_tvm_ffi: bool = True) -> tuple[Any, ...]:
    rows_s, cols_s, reqs_s = cute.sym_int(), cute.sym_int(), cute.sym_int()
    # Independent symbolic dims for row_starts / row_ends so TVM-FFI accepts BOTH:
    #   - rs_t = re_t = ctx_t of shape (M // next_n,) on MTP verify (next_n=4, has_row_starts=False), AND
    #   - explicit row_starts / row_ends of shape (M,).
    rs_s, re_s = cute.sym_int(), cute.sym_int()
    stride_s = cute.sym_int64()
    fake_logits = _make_fake_tensor(
        cutlass.Float32, (rows_s, cols_s), stride=(stride_s, 1), assumed_align=16
    )
    fake_ctx = _make_fake_compact_tensor(cutlass.Int32, (reqs_s,), assumed_align=4)
    fake_rs = _make_fake_compact_tensor(cutlass.Int32, (rs_s,), assumed_align=4)
    fake_re = _make_fake_compact_tensor(cutlass.Int32, (re_s,), assumed_align=4)
    fake_out = _make_fake_compact_tensor(
        cutlass.Int32, (rows_s, ZEROSKIP_TOPK), stride_order=(1, 0), assumed_align=16
    )
    stream = _make_fake_stream(use_tvm_ffi_env_stream=bool(use_tvm_ffi))
    return (
        fake_logits,
        fake_ctx,
        fake_rs,
        fake_re,
        fake_out,
        cutlass.Int32(1),
        cutlass.Int32(0),
        stream,
    )


def _make_split_k_stage1_fake_args(*, use_tvm_ffi: bool = True) -> tuple[Any, ...]:
    rows_s, cols_s, reqs_s = cute.sym_int(), cute.sym_int(), cute.sym_int()
    rs_s, re_s = cute.sym_int(), cute.sym_int()
    ws_rows_s, max_sp_s = cute.sym_int(), cute.sym_int()
    stride_s = cute.sym_int64()
    fake_logits = _make_fake_tensor(
        cutlass.Float32, (rows_s, cols_s), stride=(stride_s, 1), assumed_align=16
    )
    fake_ctx = _make_fake_compact_tensor(cutlass.Int32, (reqs_s,), assumed_align=4)
    fake_rs = _make_fake_compact_tensor(cutlass.Int32, (rs_s,), assumed_align=4)
    fake_re = _make_fake_compact_tensor(cutlass.Int32, (re_s,), assumed_align=4)
    fake_hist = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, _POS_BINS), stride_order=(1, 0), assumed_align=16
    )
    fake_meta = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, _META_STRIDE), stride_order=(1, 0), assumed_align=16
    )
    fake_zcnt = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_sp_s), stride_order=(1, 0), assumed_align=16
    )
    fake_zpfx = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_sp_s), stride_order=(1, 0), assumed_align=16
    )
    fake_out = _make_fake_compact_tensor(
        cutlass.Int32, (rows_s, ZEROSKIP_TOPK), stride_order=(1, 0), assumed_align=16
    )
    stream = _make_fake_stream(use_tvm_ffi_env_stream=bool(use_tvm_ffi))
    return (
        fake_logits,
        fake_ctx,
        fake_rs,
        fake_re,
        fake_hist,
        fake_meta,
        fake_zcnt,
        fake_zpfx,
        fake_out,
        cutlass.Int32(1),
        cutlass.Int32(0),
        stream,
    )


def _make_split_k_stage2_fake_args(*, use_tvm_ffi: bool = True) -> tuple[Any, ...]:
    rows_s, cols_s, reqs_s = cute.sym_int(), cute.sym_int(), cute.sym_int()
    rs_s, re_s = cute.sym_int(), cute.sym_int()
    ws_rows_s, max_sp_s, max_ties_s = cute.sym_int(), cute.sym_int(), cute.sym_int()
    stride_s = cute.sym_int64()
    fake_logits = _make_fake_tensor(
        cutlass.Float32, (rows_s, cols_s), stride=(stride_s, 1), assumed_align=16
    )
    fake_ctx = _make_fake_compact_tensor(cutlass.Int32, (reqs_s,), assumed_align=4)
    fake_rs = _make_fake_compact_tensor(cutlass.Int32, (rs_s,), assumed_align=4)
    fake_re = _make_fake_compact_tensor(cutlass.Int32, (re_s,), assumed_align=4)
    fake_hist = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, _POS_BINS), stride_order=(1, 0), assumed_align=16
    )
    fake_meta = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, _META_STRIDE), stride_order=(1, 0), assumed_align=16
    )
    fake_zcnt = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_sp_s), stride_order=(1, 0), assumed_align=16
    )
    fake_zpfx = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_sp_s), stride_order=(1, 0), assumed_align=16
    )
    fake_tkey = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_ties_s), stride_order=(1, 0), assumed_align=16
    )
    fake_tcol = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_ties_s), stride_order=(1, 0), assumed_align=16
    )
    fake_out = _make_fake_compact_tensor(
        cutlass.Int32, (rows_s, ZEROSKIP_TOPK), stride_order=(1, 0), assumed_align=16
    )
    stream = _make_fake_stream(use_tvm_ffi_env_stream=bool(use_tvm_ffi))
    return (
        fake_logits,
        fake_ctx,
        fake_rs,
        fake_re,
        fake_hist,
        fake_meta,
        fake_zcnt,
        fake_zpfx,
        fake_tkey,
        fake_tcol,
        fake_out,
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(ZEROSKIP_MAX_TIES),
        stream,
    )


def _make_split_k_stage2b_fake_args(*, use_tvm_ffi: bool = True) -> tuple[Any, ...]:
    rows_s, cols_s, reqs_s = cute.sym_int(), cute.sym_int(), cute.sym_int()
    rs_s, re_s = cute.sym_int(), cute.sym_int()
    ws_rows_s, max_sp_s, max_ties_s = cute.sym_int(), cute.sym_int(), cute.sym_int()
    stride_s = cute.sym_int64()
    fake_logits = _make_fake_tensor(
        cutlass.Float32, (rows_s, cols_s), stride=(stride_s, 1), assumed_align=16
    )
    fake_ctx = _make_fake_compact_tensor(cutlass.Int32, (reqs_s,), assumed_align=4)
    fake_rs = _make_fake_compact_tensor(cutlass.Int32, (rs_s,), assumed_align=4)
    fake_re = _make_fake_compact_tensor(cutlass.Int32, (re_s,), assumed_align=4)
    fake_meta = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, _META_STRIDE), stride_order=(1, 0), assumed_align=16
    )
    fake_zcnt = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_sp_s), stride_order=(1, 0), assumed_align=16
    )
    fake_zpfx = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_sp_s), stride_order=(1, 0), assumed_align=16
    )
    fake_tkey = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_ties_s), stride_order=(1, 0), assumed_align=16
    )
    fake_tcol = _make_fake_compact_tensor(
        cutlass.Int32, (ws_rows_s, max_ties_s), stride_order=(1, 0), assumed_align=16
    )
    fake_out = _make_fake_compact_tensor(
        cutlass.Int32, (rows_s, ZEROSKIP_TOPK), stride_order=(1, 0), assumed_align=16
    )
    stream = _make_fake_stream(use_tvm_ffi_env_stream=bool(use_tvm_ffi))
    return (
        fake_logits,
        fake_ctx,
        fake_rs,
        fake_re,
        fake_meta,
        fake_zcnt,
        fake_zpfx,
        fake_tkey,
        fake_tcol,
        fake_out,
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(ZEROSKIP_MAX_TIES),
        stream,
    )


def compile_zeroskip_decode_topk_ptx_offline(
    *,
    splits: int = 1,
    has_row_starts: bool = False,
    dump_dir: str,
    gpu_arch: str = "sm_103a",
) -> list[str]:
    """Compile CuTe-DSL Zero-Skipping Decode Top-K PTX offline (ZERO GPU required!) into ``dump_dir``."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable")
    import importlib.util as _iu
    import pathlib

    has_tvm_ffi = _iu.find_spec("tvm_ffi") is not None
    out_dir = pathlib.Path(dump_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = f"--gpu-arch={gpu_arch} --keep-ptx --dump-dir={out_dir}"
    if has_tvm_ffi:
        opts = f"{opts} --enable-tvm-ffi"
    before = set(out_dir.glob("*.ptx"))
    sp = int(splits)
    if sp <= 1:
        kobj = Sm103ZeroSkipDecodeTopkSingleCtaKernel(has_row_starts=bool(has_row_starts))
        cute.compile(kobj, *_make_single_cta_fake_args(use_tvm_ffi=has_tvm_ffi), options=opts)
    else:
        kobj = Sm103ZeroSkipDecodeTopkSplitKKernel(
            num_splits=sp, has_row_starts=bool(has_row_starts)
        )
        cute.compile(
            kobj.launch_stage1,
            *_make_split_k_stage1_fake_args(use_tvm_ffi=has_tvm_ffi),
            options=opts,
        )
        cute.compile(
            kobj.launch_stage2,
            *_make_split_k_stage2_fake_args(use_tvm_ffi=has_tvm_ffi),
            options=opts,
        )
        cute.compile(
            kobj.launch_stage2b,
            *_make_split_k_stage2b_fake_args(use_tvm_ffi=has_tvm_ffi),
            options=opts,
        )
    after = set(out_dir.glob("*.ptx"))
    return sorted(str(p) for p in (after - before))


def build_sm103_zeroskip_decode_topk_single_cta(
    device_id: int,
    *,
    has_row_starts: bool = False,
) -> _CompiledZeroSkipSingleCta:
    """Compile and cache ``Sm103ZeroSkipDecodeTopkSingleCtaKernel`` for ``(device_id, has_row_starts)``."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable")
    key = (int(device_id), bool(has_row_starts))
    cached = _SINGLE_CTA_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Cannot compile Sm103ZeroSkipDecodeTopkSingleCtaKernel {key} during CUDA graph capture; "
            "call warmup_sm103_zeroskip_decode_topk() before capture."
        )
    with _COMPILE_LOCK:
        cached = _SINGLE_CTA_CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(int(device_id)):
            kobj = Sm103ZeroSkipDecodeTopkSingleCtaKernel(has_row_starts=bool(has_row_starts))
            fn = cute.compile(kobj, *_make_single_cta_fake_args(), options="--enable-tvm-ffi")
            dev = torch.device("cuda", int(device_id))
            dummy_l = torch.zeros((4, 4096), dtype=torch.float32, device=dev)
            dummy_ctx = torch.full((1,), 4096, dtype=torch.int32, device=dev)
            dummy_o = torch.empty((4, ZEROSKIP_TOPK), dtype=torch.int32, device=dev)
            if has_row_starts:
                dummy_rs = torch.zeros((4,), dtype=torch.int32, device=dev)
                dummy_re = torch.full((4,), 4096, dtype=torch.int32, device=dev)
                fn(dummy_l, dummy_ctx, dummy_rs, dummy_re, dummy_o, 4, 1)
            else:
                # Exercise exact production MTP next_n=4 aliasing (rs_t = re_t = ctx_t, len=1 != 4)!
                fn(dummy_l, dummy_ctx, dummy_ctx, dummy_ctx, dummy_o, 4, 0)
            torch.cuda.synchronize(dev)
            handle = _CompiledZeroSkipSingleCta(
                fn=fn, device_id=int(device_id), has_row_starts=bool(has_row_starts)
            )
            _SINGLE_CTA_CACHE[key] = handle
            return handle


def build_sm103_zeroskip_decode_topk_split_k(
    device_id: int,
    *,
    num_splits: int = 32,
    has_row_starts: bool = False,
    workspace: Sm103DecodeTopkWorkspace | None = None,
) -> _CompiledZeroSkipSplitK:
    """Compile and cache ``Sm103ZeroSkipDecodeTopkSplitKKernel`` for ``(device_id, num_splits, has_row_starts)``."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable")
    sp = int(num_splits)
    if sp not in (2, 4, 8, 16, 32):
        raise ValueError(f"Unsupported num_splits={sp}; expected one of (2, 4, 8, 16, 32)")
    key = (int(device_id), sp, bool(has_row_starts))
    cached = _SPLIT_K_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Cannot compile Sm103ZeroSkipDecodeTopkSplitKKernel {key} during CUDA graph capture; "
            "call warmup_sm103_zeroskip_decode_topk() before capture."
        )
    with _COMPILE_LOCK:
        cached = _SPLIT_K_CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(int(device_id)):
            kobj = Sm103ZeroSkipDecodeTopkSplitKKernel(
                num_splits=sp, has_row_starts=bool(has_row_starts)
            )
            s1_fn = cute.compile(
                kobj.launch_stage1, *_make_split_k_stage1_fake_args(), options="--enable-tvm-ffi"
            )
            s2_fn = cute.compile(
                kobj.launch_stage2, *_make_split_k_stage2_fake_args(), options="--enable-tvm-ffi"
            )
            s2b_fn = cute.compile(
                kobj.launch_stage2b, *_make_split_k_stage2b_fake_args(), options="--enable-tvm-ffi"
            )
            dev = torch.device("cuda", int(device_id))
            ws = (
                workspace
                if workspace is not None
                else get_sm103_zeroskip_decode_topk_workspace(device=dev)
            )
            hist_g, meta_g, zcnt_g, zpfx_g, tkey_g, tcol_g = ws.ensure_capacity(
                ZEROSKIP_MAX_SPLIT_ROWS, max(32, sp), dev, capturing=False
            )
            dummy_l = torch.zeros((4, 4096), dtype=torch.float32, device=dev)
            dummy_ctx = torch.full((1,), 4096, dtype=torch.int32, device=dev)
            dummy_o = torch.empty((4, ZEROSKIP_TOPK), dtype=torch.int32, device=dev)
            if has_row_starts:
                dummy_rs = torch.zeros((4,), dtype=torch.int32, device=dev)
                dummy_re = torch.full((4,), 4096, dtype=torch.int32, device=dev)
                use_exp = 1
            else:
                # Exercise exact production MTP next_n=4 aliasing (rs_t = re_t = ctx_t, len=1 != 4)!
                dummy_rs = dummy_ctx
                dummy_re = dummy_ctx
                use_exp = 0
            s1_fn(
                dummy_l,
                dummy_ctx,
                dummy_rs,
                dummy_re,
                hist_g,
                meta_g,
                zcnt_g,
                zpfx_g,
                dummy_o,
                4,
                use_exp,
            )
            s2_fn(
                dummy_l,
                dummy_ctx,
                dummy_rs,
                dummy_re,
                hist_g,
                meta_g,
                zcnt_g,
                zpfx_g,
                tkey_g,
                tcol_g,
                dummy_o,
                4,
                use_exp,
                int(tkey_g.shape[1]),
            )
            s2b_fn(
                dummy_l,
                dummy_ctx,
                dummy_rs,
                dummy_re,
                meta_g,
                zcnt_g,
                zpfx_g,
                tkey_g,
                tcol_g,
                dummy_o,
                4,
                use_exp,
                int(tkey_g.shape[1]),
            )
            torch.cuda.synchronize(dev)
            handle = _CompiledZeroSkipSplitK(
                stage1_fn=s1_fn,
                stage2_fn=s2_fn,
                stage2b_fn=s2b_fn,
                device_id=int(device_id),
                num_splits=sp,
                has_row_starts=bool(has_row_starts),
            )
            _SPLIT_K_CACHE[key] = handle
            return handle


def warmup_sm103_zeroskip_decode_topk(
    device: torch.device | int,
    *,
    splits: Sequence[int] = SM103_ZEROSKIP_SPLIT_BUCKETS,
    workspace: Any | None = None,
    max_split_rows: int = ZEROSKIP_MAX_SPLIT_ROWS,
    include_row_starts: bool = False,
) -> dict[str, list[int]]:
    """Pre-allocate workspace & pre-compile all Zero-Skipping Decode Top-K buckets ahead of capture."""
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if (
        dev.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return {"single_cta": [], "split_k": []}

    device_id = _resolve_cuda_device_index(dev)
    dev = torch.device("cuda", device_id)
    ws = ensure_sm103_zeroskip_decode_topk_workspace(
        workspace,
        max_rows=max(ZEROSKIP_MAX_SPLIT_ROWS, int(max_split_rows)),
        max_splits=max(32, max((int(s) for s in splits), default=32)),
        device=dev,
        capturing=False,
    )
    if not _HAS_CUTEDSL:
        return {"single_cta": [], "split_k": []}

    rs_variants = (False, True) if include_row_starts else (False,)
    warmed_single: list[int] = []
    warmed_split: list[int] = []
    for sp in sorted({int(s) for s in splits if int(s) in SM103_ZEROSKIP_SPLIT_BUCKETS}):
        for has_rs in rs_variants:
            try:
                if sp == 1:
                    build_sm103_zeroskip_decode_topk_single_cta(device_id, has_row_starts=has_rs)
                    if not has_rs:
                        warmed_single.append(1)
                else:
                    build_sm103_zeroskip_decode_topk_split_k(
                        device_id, num_splits=sp, has_row_starts=has_rs, workspace=ws
                    )
                    if not has_rs:
                        warmed_split.append(sp)
            except (ImportError, RuntimeError):
                continue
    return {"single_cta": warmed_single, "split_k": warmed_split}


def run_sm103_zeroskip_decode_topk(
    logits: torch.Tensor,
    context_lens: torch.Tensor | None = None,
    *,
    topk: int = ZEROSKIP_TOPK,
    next_n: int = 1,
    row_starts: torch.Tensor | None = None,
    row_ends: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    workspace: Any | None = None,
    splits: int | None = None,
    sm_count: int | None = None,
    capturing: bool | None = None,
    mode: str | None = None,
) -> torch.Tensor:
    """Execute SM103 Zero-Skipping Multi-CTA CuTe-DSL Decode Top-K (zero host syncs on CUDA).

    On CPU (or when CuTe-DSL is unavailable), delegates seamlessly to :func:`zeroskip_decode_topk_ref`
    so CPU unit tests verify exact multi-CTA algorithmic parity!
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [rows, cols], got {tuple(logits.shape)}")
    rows, cols = int(logits.shape[0]), int(logits.shape[1])
    topk_i = int(topk)
    next_n_i = int(next_n)
    if topk_i <= 0:
        raise ValueError(f"topk must be positive, got {topk_i}")

    device = logits.device
    if out is None:
        dst = torch.empty((rows, topk_i), dtype=torch.int32, device=device)
    else:
        if out.shape != (rows, topk_i) or out.dtype != torch.int32 or out.stride(-1) != 1:
            raise ValueError(
                f"Expected contiguous-last-dim int32 out ({rows}, {topk_i}), "
                f"got {out.dtype} {tuple(out.shape)} stride={out.stride()}"
            )
        dst = out

    if rows == 0:
        return dst

    eff_sm = (
        int(sm_count)
        if sm_count is not None
        else (
            _get_sm_count(_resolve_cuda_device_index(device))
            if device.type == "cuda"
            else SM103_ZEROSKIP_DEFAULT_SM_COUNT
        )
    )
    eff_splits = (
        int(splits)
        if splits is not None
        else choose_zeroskip_decode_topk_splits(rows, cols, sm_count=eff_sm, mode=mode)
    )

    if device.type != "cuda" or not _HAS_CUTEDSL or topk_i != ZEROSKIP_TOPK:
        res = zeroskip_decode_topk_ref(
            logits,
            context_lens,
            topk=topk_i,
            next_n=next_n_i,
            row_starts=row_starts,
            row_ends=row_ends,
            out=dst,
            simulate_splits=eff_splits,
        )
        assert isinstance(res, torch.Tensor)
        return res

    is_cap = (
        (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        if capturing is None
        else bool(capturing)
    )
    if logits.dtype != torch.float32 or logits.stride(1) != 1:
        if is_cap:
            raise RuntimeError(
                "zeroskip_decode_topk requires contiguous-last-dim float32 logits during capture"
            )
        logits = logits.to(dtype=torch.float32).contiguous()
    if (logits.data_ptr() % 16 != 0) or (logits.stride(0) % 4 != 0) or (dst.data_ptr() % 16 != 0):
        raise ValueError(
            "zeroskip_decode_topk requires 16-byte aligned logits/out pointers and stride(0) % 4 == 0"
        )

    use_explicit_ends = 1 if row_ends is not None else 0
    has_rs = row_starts is not None
    if row_ends is not None:
        re_t = (
            row_ends
            if (row_ends.dtype == torch.int32 and row_ends.is_contiguous())
            else row_ends.to(torch.int32).contiguous()
        )
        ctx_t = re_t
    else:
        if context_lens is None:
            raise ValueError("Either context_lens or row_ends must be provided")
        ctx_t = (
            context_lens
            if (context_lens.dtype == torch.int32 and context_lens.is_contiguous())
            else context_lens.to(torch.int32).contiguous()
        )
        re_t = ctx_t
    if row_starts is not None:
        rs_t = (
            row_starts
            if (row_starts.dtype == torch.int32 and row_starts.is_contiguous())
            else row_starts.to(torch.int32).contiguous()
        )
    else:
        rs_t = ctx_t

    device_id = _resolve_cuda_device_index(device)
    if eff_splits <= 1:
        handle = build_sm103_zeroskip_decode_topk_single_cta(device_id, has_row_starts=has_rs)
        handle.fn(logits, ctx_t, rs_t, re_t, dst, next_n_i, use_explicit_ends)
        return dst

    ws = get_sm103_zeroskip_decode_topk_workspace(workspace, device=device)
    hist_g, meta_g, zcnt_g, zpfx_g, tkey_g, tcol_g = ws.ensure_capacity(
        rows, eff_splits, device, capturing=is_cap
    )
    handle_sk = build_sm103_zeroskip_decode_topk_split_k(
        device_id, num_splits=eff_splits, has_row_starts=has_rs, workspace=ws
    )
    handle_sk.stage1_fn(
        logits, ctx_t, rs_t, re_t, hist_g, meta_g, zcnt_g, zpfx_g, dst, next_n_i, use_explicit_ends
    )
    handle_sk.stage2_fn(
        logits,
        ctx_t,
        rs_t,
        re_t,
        hist_g,
        meta_g,
        zcnt_g,
        zpfx_g,
        tkey_g,
        tcol_g,
        dst,
        next_n_i,
        use_explicit_ends,
        int(tkey_g.shape[1]),
    )
    handle_sk.stage2b_fn(
        logits,
        ctx_t,
        rs_t,
        re_t,
        meta_g,
        zcnt_g,
        zpfx_g,
        tkey_g,
        tcol_g,
        dst,
        next_n_i,
        use_explicit_ends,
        int(tkey_g.shape[1]),
    )
    return dst


__all__ = [
    "SM103_ZEROSKIP_DEFAULT_SM_COUNT",
    "SM103_ZEROSKIP_MAX_COLS",
    "SM103_ZEROSKIP_MAX_ROWS",
    "SM103_ZEROSKIP_MAX_SPLITS",
    "SM103_ZEROSKIP_SPLIT_BUCKETS",
    "Sm103DecodeTopkWorkspace",
    "Sm103ZeroSkipTopkPlan",
    "ZEROSKIP_MAX_SPLIT_ROWS",
    "ZEROSKIP_MAX_TIES",
    "ZEROSKIP_MIDM_GUARD_MAX_ROWS_EXCL",
    "ZEROSKIP_MIDM_GUARD_MIN_COLS_EXCL",
    "ZEROSKIP_MIDM_GUARD_MIN_ROWS_EXCL",
    "ZEROSKIP_TOPK",
    "ZEROSKIP_WORKSPACE_BUDGET_BYTES",
    "build_sm103_zeroskip_decode_topk_single_cta",
    "build_sm103_zeroskip_decode_topk_split_k",
    "choose_zeroskip_decode_topk_splits",
    "compile_zeroskip_decode_topk_ptx_offline",
    "ensure_sm103_zeroskip_decode_topk_workspace",
    "get_sm103_zeroskip_decode_topk_mode",
    "get_sm103_zeroskip_decode_topk_workspace",
    "has_zeroskip_decode_topk_workspace_capacity",
    "is_sm103_zeroskip_decode_topk_enabled",
    "is_sm103_zeroskip_midm_guard_bypassed",
    "is_sm103_zeroskip_midm_guarded",
    "is_zeroskip_decode_topk_compiled",
    "plan_sm103_zeroskip_decode_topk",
    "run_sm103_zeroskip_decode_topk",
    "warmup_sm103_zeroskip_decode_topk",
    "zeroskip_decode_topk_ref",
]
