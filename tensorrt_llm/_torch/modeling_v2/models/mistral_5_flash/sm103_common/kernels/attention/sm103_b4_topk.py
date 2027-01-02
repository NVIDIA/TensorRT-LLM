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
"""SM103 Track 3 — SM103 DSA Top-K optimizations for Mistral 5 Flash (SM103 top-k).

Self-contained module strictly inside ``mistral_5_flash/sm103_common/`` with zero cross-family
imports, addressing the three residual post-B3 DSA Top-K bottlenecks identified in
``phase_b4_spec.md`` §2.2:

1. **Lifted Split-Radix Decode Top-K (``rows <= 256``)**:
   Baseline ``fp8_dsa_indexer.py`` caps CuTe-DSL split-radix dispatch at
   ``SPLIT_RADIX_MAX_ROWS = 64`` with fixed ``partitions = 10``. On DEP4/DEP8/DEP16 decode
   (``B = 20..64/rank -> rows = 80..256`` at ``next_n = 4``), ``rows > 64`` silently fell off
   split-radix onto legacy ``indexer_topk_decode``. Here we lift the cap to
   ``SM103_SPLIT_RADIX_MAX_ROWS = 256`` and compute dynamic 152-SM partition scaling:

       ``partitions = max(1, min(max_parts, sm_count // rows))``

   When ``partitions == 1`` we dispatch directly to a single-CTA per-row selector (CuTe-DSL
   single-CTA radix for ``cols <= 65536`` or our dynamic-length multi-pass radix Triton decode
   top-k); when ``partitions >= 2`` we compile/cache ``SplitRadixTopkDecodeKernel`` with
   arbitrary ``partitions`` (or reuse the native 10-partition handle when ``partitions == 10``),
   with CUDA-graph capture safety (never compiling or reallocating workspace inside capture!) and
   clean fallback to legacy ``indexer_topk_decode`` when ``rows > 256`` or
   ``sm103_b4_topk``.

2. **Dynamic-Length Exact Multi-Pass Radix Decode Top-K (Self-Contained Triton 3.9+)**:
   Inside 1M-context CUDA graphs, ``logits`` has padded width ``max_ctx`` (up to ``1,048,576``)
   even when active requests sit at ``context_lens[b] = 4K..128K``. Scanning padded columns
   past ``end = context_lens[b] - next_n + t + 1`` wastes HBM bandwidth. Our Triton 3.9+
   exact multi-pass (up to 4 MSB 8-bit radix histogram passes with exact-fit early exit + 1
   streaming emit pass) dynamic-length decode top-k (:func:`gvr_topk_decode_dynamic`, retaining
   the ``gvr_*`` symbol names for caller compatibility) reads **strictly** ``0 .. end`` per row
   (zero reads past ``end``), handles ``end <= k`` in O(k) without reading logits, masks
   ``>= end`` as ``-inf`` logically, breaks ties deterministically by **smallest key index**,
   uses explicit ``int64`` row offsets for 1M contexts, and achieves exact set/tie parity with
   ``torch.topk`` / ``_deterministic_topk_ref``. Note: unlike a single-pass sampling-ladder GVR
   kernel, at long active contexts (``end >= 256K``) this exact kernel performs 2–5 HBM passes
   over ``[0, end)`` per row (1 CTA/row); it shines when ``end << max_ctx`` (skipping padded
   1M tails) or ``end <= 64K`` at ``rows = 80..256`` (``partitions == 1``), and can be extended
   with a 10/11-bit SMEM candidate-list fast path if GB300 microbenchmarks show ``> 30 us`` at
   ``end >= 256K``.

3. **Opt-In MTP Draft Indexer Reuse Helper (``sm103_b4_topk``, default OFF)**:
   Composes cleanly with ``eagle3.py``'s :class:`MTPIndexShareMetadata` protocol
   (``set_in_mtp_draft_loop`` / ``set_mtp_num_accepted`` / ``set_skip_topk``). On draft
   step 0, captures each request's last-accepted ``top_k = 2048`` selection and visible
   context length (``kv_lens_after_accept``); on draft steps ``i > 0`` (when ``skip_topk=True``
   and opt-in env is enabled), reuses the captured ``top_k`` indices while appending the
   ``1..draft_step`` newly drafted token positions (displacing the first ``overflow`` captured
   slots only when a row is already full at ``k`` — oldest entries when sorted, or arbitrary
   entries when fed unsorted split/single-radix output), avoiding full indexer scoring + top-k
   on draft steps 1 & 2. Default OFF until live Natural-AL checks confirm
   ``AL >= 2.60 (Agg) / 2.40 (Disagg)``. Integration note for ``SM103 default``: ``eagle3.py:972``
   checks ``isinstance(attn_metadata, MTPIndexShareMetadata)`` directly on ``attn_metadata``,
   so wiring into ``SM103 default`` should either attach a mixin/wrapper on SM103's
   ``TrtllmAttentionMetadata`` that delegates the 3 protocol methods to this helper, or drive
   the helper directly from ``Sm103MTPEagleWorker``.

Triton 3.9+ compliance:
  - Zero non-constexpr module-global references inside any ``@triton.jit`` function.
  - Zero ``.to(tl.int64)`` calls on scalar integer stride/offset/length parameters inside
    ``@triton.jit`` (uses ``tl.zeros((), dtype=tl.int64) + param`` / ``tl.cast`` everywhere).
  - Strict typed ``tl.tensor`` assignments across every runtime ``if`` branch (no Python
    ``int`` / ``constexpr`` mixed with ``tl.tensor`` PHI nodes).
  - Power-of-two ``tl.arange`` extents only.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


try:
    from .zeroskip_decode_topk import (
        SM103_ZEROSKIP_MAX_COLS,
        SM103_ZEROSKIP_MAX_ROWS,
        ZEROSKIP_MAX_SPLIT_ROWS,
        Sm103DecodeTopkWorkspace,
        choose_zeroskip_decode_topk_splits,
        ensure_sm103_zeroskip_decode_topk_workspace,
        has_zeroskip_decode_topk_workspace_capacity,
        is_sm103_zeroskip_decode_topk_enabled,
        is_sm103_zeroskip_midm_guard_bypassed,
        is_sm103_zeroskip_midm_guarded,
        is_zeroskip_decode_topk_compiled,
        plan_sm103_zeroskip_decode_topk,
        run_sm103_zeroskip_decode_topk,
        warmup_sm103_zeroskip_decode_topk,
    )
except ImportError:  # pragma: no cover - standalone file-load fallback in CPU unit tests
    import importlib.util as _importlib_util_zs
    import sys as _sys_zs
    from pathlib import Path as _PathZs

    _zs_path = _PathZs(__file__).resolve().parent / "zeroskip_decode_topk.py"
    _zs_name = "_sm103_zeroskip_decode_topk_local"
    _zs_mod = _sys_zs.modules.get(_zs_name)
    if _zs_mod is None:
        _zs_spec = _importlib_util_zs.spec_from_file_location(_zs_name, _zs_path)
        assert _zs_spec is not None and _zs_spec.loader is not None
        _zs_mod = _importlib_util_zs.module_from_spec(_zs_spec)
        _sys_zs.modules[_zs_name] = _zs_mod
        _zs_spec.loader.exec_module(_zs_mod)
    SM103_ZEROSKIP_MAX_COLS = _zs_mod.SM103_ZEROSKIP_MAX_COLS
    SM103_ZEROSKIP_MAX_ROWS = _zs_mod.SM103_ZEROSKIP_MAX_ROWS
    ZEROSKIP_MAX_SPLIT_ROWS = _zs_mod.ZEROSKIP_MAX_SPLIT_ROWS
    Sm103DecodeTopkWorkspace = _zs_mod.Sm103DecodeTopkWorkspace
    choose_zeroskip_decode_topk_splits = _zs_mod.choose_zeroskip_decode_topk_splits
    ensure_sm103_zeroskip_decode_topk_workspace = (
        _zs_mod.ensure_sm103_zeroskip_decode_topk_workspace
    )
    has_zeroskip_decode_topk_workspace_capacity = (
        _zs_mod.has_zeroskip_decode_topk_workspace_capacity
    )
    is_sm103_zeroskip_decode_topk_enabled = _zs_mod.is_sm103_zeroskip_decode_topk_enabled
    is_sm103_zeroskip_midm_guard_bypassed = _zs_mod.is_sm103_zeroskip_midm_guard_bypassed
    is_sm103_zeroskip_midm_guarded = _zs_mod.is_sm103_zeroskip_midm_guarded
    is_zeroskip_decode_topk_compiled = _zs_mod.is_zeroskip_decode_topk_compiled
    plan_sm103_zeroskip_decode_topk = _zs_mod.plan_sm103_zeroskip_decode_topk
    run_sm103_zeroskip_decode_topk = _zs_mod.run_sm103_zeroskip_decode_topk
    warmup_sm103_zeroskip_decode_topk = _zs_mod.warmup_sm103_zeroskip_decode_topk


# ---------------------------------------------------------------------------
# Constants & Environment Toggles
# ---------------------------------------------------------------------------

#: Master toggle for SM103 top-k lifted split-radix + dynamic-length decode top-k (default ON).
#: Opt-in toggle for MTP draft steps 1..N-1 indexer top-k reuse (default OFF until AL gate).
#: Optional backend override ("auto" | "lowm_topk" | "singlepass_11b" | "split_radix" | "dynamic_gvr" | "baseline").
#: SM103 opt-in toggle for High-M (``rows=128..512``) Long-Context (``cols >= 128K``)
#: Single-Pass 11-bit SMEM Radix Top-K (default OFF per live GB300 Run ``710c2072``: Triton
#: ``tl.histogram(..., 2048)`` inside a streaming loop was 1.89x-6.15x slower than legacy
#: ``topKPerRowDecode``; set ``'1'`` to opt in for testing/benchmarking).

#: Target GB300 (sm_103) SM count for host-side partition scaling when GPU is not queried.
SM103_DEFAULT_SM_COUNT = 152
#: Lifted split-radix / single-radix row cap (8x baseline SPLIT_RADIX_MAX_ROWS=64; covers
#: high-concurrency DEP4 c=384..512 [128 reqs/rank * W=4 = 512 rows] and DEP16 c=928..2048!).
SM103_SPLIT_RADIX_MAX_ROWS = 512
#: Default maximum partitions per row for split-radix.
SM103_SPLIT_RADIX_MAX_PARTITIONS = 10
#: Minimum / maximum columns served by lifted split-radix.
SM103_SPLIT_RADIX_MIN_COLUMNS = 4096
SM103_SPLIT_RADIX_MAX_COLUMNS = 1_048_584
#: Single-CTA radix max columns (matching ops/attention/fp8_dsa_indexer.py).
SM103_RADIX_TOPK_MIN_COLUMNS = 4096
SM103_RADIX_TOPK_MAX_COLUMNS = 65536
#: Live GB300 (GB300 validation) calibrated auto-dispatch row windows:
#: - ``single_radix`` beats legacy ``topKPerRowDecode`` for ``cols <= 65536`` at ``rows >= 32``
#:   (e.g. M=64: 52.4 vs 67.1 us; M=128: 51.2 vs 65.9 us; while legacy wins at M=4/16).
#: - ``lifted_split_radix`` beats legacy ``topKPerRowDecode`` for ``cols > 65536`` in
#:   ``32 <= rows <= 64`` (e.g. M=64 @ 1M: 64.5 vs 86.2 us; while legacy wins at M<32 and M>64).
#: - ``singlepass_11b`` (SM103): targets high-M DEP4/8/16 GEN ``128 <= rows <= 512`` at
#:   long context ``cols >= 131072`` (1 CTA/row already saturates 128..512 CTAs across 152 SMs;
#:   uses an 11-bit SMEM histogram + pre-allocated candidate buffer to avoid 5-pass HBM scans!).
#: - ``dynamic_gvr`` is strictly opt-in via ``sm103_b4_topk``
#:   (2.5x-3.0x slower than legacy on live GB300: 148-174 us vs 49-124 us).
SM103_AUTO_SINGLE_RADIX_MIN_ROWS = 32
SM103_AUTO_SPLIT_RADIX_MIN_ROWS = 32
SM103_AUTO_SPLIT_RADIX_MAX_ROWS = 64
#: SM103 Single-Pass 11-bit SMEM Radix Top-K auto-dispatch thresholds (high-M long-ctx DEP GEN).
SM103_SINGLEPASS_11B_MIN_ROWS = 128
SM103_SINGLEPASS_11B_MAX_ROWS = 512
SM103_SINGLEPASS_11B_MIN_COLS = 131_072
#: Single-Pass 11-bit histogram + 3x7-bit refinement constants (strictly powers of two).
_SP11B_HIST_BITS = 11
_SP11B_HIST_BINS = 1 << _SP11B_HIST_BITS  # 2048 bins (8 KB SMEM)
_SP11B_HIST_SHIFT = 32 - _SP11B_HIST_BITS  # 21
_SP11B_SUB_BITS = 7
_SP11B_SUB_BINS = 1 << _SP11B_SUB_BITS  # 128 bins (3 * 7 = 21 bits exactly)
_SP11B_TILE_N = 1024
#: Per-row candidate buffer capacity inside existing pre-allocated workspace aux buffers
#: (``>= 640 rows * 10 * 2048 = 13.1M`` int32 entries -> ``8192`` candidates/row fits in 5.24M <= 13.1M!).
_SP11B_CAND_CAP = 8192
#: Default Mistral 5 Flash DSA top-k selection count.
ML5_INDEX_TOPK = 2048
#: Minimum row floor pre-allocated for fallback decode top-k aux buffers ahead of CUDA-graph capture
#: (640 rows * 10 parts * 2048 * 8 B = 100 MiB total — covers every TP4/TP8/DEP4/DEP8 CUDA-graph
#: batch size up to B=160, width=4 -> 640 rows [incl. B11 c=160 / 6P2D c=320] regardless of tiny
#: num_seqs=1 initial warmup!).
SM103_TOPK_AUX_MIN_ROWS = 640

#: Dynamic-length Triton top-k kernel tiling constants (strictly powers of two).
_GVR_HIST_BINS_PASS1 = 256  # top 8 bits of ordered fp32 key
_GVR_HIST_BINS_PASS2 = 256  # next 8 bits (bits 23..16)
_GVR_HIST_BINS_PASS3 = 256  # next 8 bits (bits 15..8)
_GVR_HIST_BINS_PASS4 = 256  # low 8 bits (bits 7..0)
_GVR_TILE_N = 1024  # columns processed per streaming tile (power of 2)


def is_sm103_b4_topk_enabled(*, default: bool = True) -> bool:
    """Return True (SM103 decode top-k is enabled)."""
    return bool(default)


def get_sm103_b4_topk_mode() -> str:
    """Return calibrated decode top-k dispatch mode (auto)."""
    return "auto"


def _resolve_cuda_device_index(device: torch.device | int | None) -> int:
    """Resolve CUDA device index consistently (never hardcoding 0 for bare ``torch.device('cuda')``)."""
    if isinstance(device, int):
        return int(device)
    if device is not None and device.index is not None:
        return int(device.index)
    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


@functools.lru_cache(maxsize=32)
def _get_sm_count(device_index: int | None) -> int:
    if not torch.cuda.is_available():
        return SM103_DEFAULT_SM_COUNT
    idx = int(torch.cuda.current_device()) if device_index is None else int(device_index)
    return int(torch.cuda.get_device_properties(idx).multi_processor_count)


# ---------------------------------------------------------------------------
# 1. Dynamic 152-SM Partition Scaling & Dispatch Plan (Pure Functions)
# ---------------------------------------------------------------------------


def compute_split_radix_partitions(
    rows: int,
    *,
    sm_count: int = SM103_DEFAULT_SM_COUNT,
    max_parts: int = SM103_SPLIT_RADIX_MAX_PARTITIONS,
    cols: int | None = None,
    min_cols_per_part: int = 2048,
) -> int:
    """Compute dynamic SM-aware partition count for lifted split-radix top-k.

    Formula (per SM103 §2.2):
        ``partitions = max(1, min(max_parts, sm_count // rows))``

    When ``cols`` is provided, additionally bounds ``partitions`` by
    ``max(1, cols // min_cols_per_part)`` so tiny rows never split into sub-``top_k``
    shards unnecessarily.
    """
    rows_i = int(rows)
    sm_i = max(1, int(sm_count))
    cap_i = max(1, int(max_parts))
    if rows_i <= 0:
        return 1
    parts = max(1, min(cap_i, sm_i // rows_i))
    if cols is not None and min_cols_per_part > 0:
        col_cap = max(1, int(cols) // int(min_cols_per_part))
        parts = max(1, min(parts, col_cap))
    return parts


@dataclass(frozen=True)
class Sm103TopkDispatchDecision:
    """Pure dispatch decision describing which decode top-k backend handles a batch."""

    backend: str  # "lowm_topk" | "single_radix" | "lifted_split_radix" | "dynamic_gvr" | "fallback"
    partitions: int
    reason: str
    rows: int
    cols: int
    topk: int


def select_sm103_decode_topk_backend(
    rows: int,
    cols: int,
    *,
    topk: int = ML5_INDEX_TOPK,
    next_n: int = 1,
    sm_count: int = SM103_DEFAULT_SM_COUNT,
    max_parts: int = SM103_SPLIT_RADIX_MAX_PARTITIONS,
    cols_aligned: bool = True,
    capturing: bool = False,
    b4_enabled: bool | None = None,
    lowm_enabled: bool | None = None,
    lowm_ready: bool = True,
    singlepass_11b_enabled: bool | None = None,
    singlepass_11b_ready: bool = True,
    mode: str | None = None,
    single_radix_ready: bool = True,
    split_radix_ready: bool = True,
    max_active_ctx: int | None = None,
) -> Sm103TopkDispatchDecision:
    """Decide decode top-k backend deterministically (pure, testable on CPU).

    Live GB300 calibrated policy (Run ``482c18a3`` + Run ``8346656f`` + SM103):
      - If ``sm103_b4_topk`` or ``mode == "baseline"`` -> ``"fallback"``
        (delegates to legacy ``topKPerRowDecode`` / ``indexer_topk_decode``).
      - If ``mode == "dynamic_gvr"`` -> ``"dynamic_gvr"`` (strictly opt-in; 148–174 us on GB300,
        2.5–3.0x slower than legacy ``topKPerRowDecode`` at 49–124 us, so NEVER selected in
        ``auto`` mode for ``topk == 2048``!).
      - If ``mode == "lowm_topk"`` -> ``"lowm_topk"`` when ``lowm_ready`` else ``"fallback"``.
      - If ``mode == "singlepass_11b"`` -> ``"singlepass_11b"`` when ``singlepass_11b_ready`` else
        ``"fallback"``.
      - If ``topk != 2048`` -> ``"dynamic_gvr"`` (supports arbitrary ``k >= 1``).
      - In ``auto`` mode (``topk == 2048``):
        * **Regime (a) Max-X90 low-M multi-CTA** (``1 <= rows <= 4`` and ``cols > 2048`` and
          ``sm103_b4_topk != 0`` and ``lowm_ready``) -> ``"lowm_topk"`` with
          ``partitions = compute_lowm_topk_splits(rows, sm_count=sm_count)``.
        * **Regime (c) High-M Long-Context Single-Pass 11-bit SMEM Radix**
          (``128 <= rows <= 512`` and ``cols >= 131072`` and
          ``sm103_b4_topk != 0`` and ``singlepass_11b_ready``) ->
          ``"singlepass_11b"`` (1 CTA/row saturates 128..512 CTAs across 152 SMs; 11-bit SMEM
          histogram + candidate-buffer refinement avoids multi-pass HBM scans; instant `'0'` rollback!).
        * ``cols in [4096, 65536]`` and ``rows >= 32`` and ``cols_aligned`` and
          ``single_radix_ready`` -> ``"single_radix"``.
        * ``cols in (65536, 1_048_584]`` and ``32 <= rows <= 64`` and ``cols_aligned`` and
          ``next_n in (1, 4)`` and ``partitions >= 2`` and ``split_radix_ready`` ->
          ``"lifted_split_radix"``.
        * All other shapes -> ``"fallback"`` (legacy ``topKPerRowDecode``).
    """
    del (
        capturing,
        max_active_ctx,
    )  # Reserved for caller compatibility; auto never routes to dynamic_gvr.
    enabled = is_sm103_b4_topk_enabled() if b4_enabled is None else bool(b4_enabled)
    eff_sp11b = False
    eff_mode = get_sm103_b4_topk_mode() if mode is None else mode

    if not enabled or eff_mode == "baseline":
        return Sm103TopkDispatchDecision(
            backend="fallback",
            partitions=1,
            reason="b4_topk_disabled_or_baseline_mode",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    if rows <= 0 or cols <= 0:
        return Sm103TopkDispatchDecision(
            backend="dynamic_gvr",
            partitions=1,
            reason="empty_input",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    if eff_mode == "dynamic_gvr":
        return Sm103TopkDispatchDecision(
            backend="dynamic_gvr",
            partitions=1,
            reason="explicit_dynamic_gvr_mode",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    if eff_mode == "singlepass_11b":
        if singlepass_11b_ready:
            return Sm103TopkDispatchDecision(
                backend="singlepass_11b",
                partitions=1,
                reason="explicit_singlepass_11b",
                rows=rows,
                cols=cols,
                topk=topk,
            )
        return Sm103TopkDispatchDecision(
            backend="fallback",
            partitions=1,
            reason="explicit_singlepass_11b_unready",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    # SM103 High-M Long-Context Single-Pass 11-bit SMEM Radix Top-K (rows=128..512, L>=128K):
    # Placed BEFORE the SM103_SPLIT_RADIX_MAX_ROWS=256 cap so DEP4/8/16 GEN batches up to rows=512
    # (B=128 @ W=4) route here cleanly when sm103_b4_topk!
    if (
        eff_mode == "auto"
        and topk == ML5_INDEX_TOPK
        and eff_sp11b
        and singlepass_11b_ready
        and SM103_SINGLEPASS_11B_MIN_ROWS <= rows <= SM103_SINGLEPASS_11B_MAX_ROWS
        and cols >= SM103_SINGLEPASS_11B_MIN_COLS
    ):
        return Sm103TopkDispatchDecision(
            backend="singlepass_11b",
            partitions=1,
            reason="singlepass_11b_highm_longctx",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    if rows > SM103_SPLIT_RADIX_MAX_ROWS:
        return Sm103TopkDispatchDecision(
            backend="fallback",
            partitions=1,
            reason=f"rows_{rows}_exceeds_max_{SM103_SPLIT_RADIX_MAX_ROWS}",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    partitions = compute_split_radix_partitions(
        rows,
        sm_count=sm_count,
        max_parts=max_parts,
        cols=cols,
    )

    if topk != ML5_INDEX_TOPK:
        return Sm103TopkDispatchDecision(
            backend="dynamic_gvr",
            partitions=1,
            reason=f"non_2048_topk_{topk}",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    # High-occupancy multi-CTA dynamic-length low-M top-k for Regime (a) Max-X90:
    # Live GB300 GB300 validation calibrated auto ceiling: 1 <= rows <= 4 (SM103_LOWM_TOPK_AUTO_MAX_ROWS)
    # where lowm_topk beats legacy topKPerRowDecode by up to 5.1x (+22.5..33.9 us at rows=1;
    # +4.1..32.8 us at rows=4 across 2K..330K), while legacy wins at rows=8..16 @ 131K..330K!
    # (Explicit mode="lowm_topk" still allows up to SM103_LOWM_TOPK_MAX_ROWS = 16.)
    # Controlled by sm103_b4_topk (default '1'; =0 cleanly falls back to legacy).
    # Single-CTA CuTe-DSL radix for cols in [4096, 65536] at rows >= 32 (live GB300 GB300 validation:
    # beats legacy topKPerRowDecode at M=64 & M=128 by ~22%, whereas legacy wins at M=4 & M=16).
    if (
        eff_mode == "auto"
        and SM103_RADIX_TOPK_MIN_COLUMNS <= cols <= SM103_RADIX_TOPK_MAX_COLUMNS
        and rows >= SM103_AUTO_SINGLE_RADIX_MIN_ROWS
        and cols_aligned
        and single_radix_ready
    ):
        return Sm103TopkDispatchDecision(
            backend="single_radix",
            partitions=1,
            reason="single_cta_radix_gb300_ge32",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    # Lifted split-radix:
    # - In auto mode: ONLY for cols > 65536 and 32 <= rows <= 64 (live GB300 GB300 validation:
    #   beats legacy at M=64 @ 1M by 25%, whereas legacy wins for M < 32 and M > 64).
    # - In explicit mode="split_radix": all eligible rows <= 256 with partitions >= 2.
    in_split_window = (
        (
            cols > SM103_RADIX_TOPK_MAX_COLUMNS
            and cols <= SM103_SPLIT_RADIX_MAX_COLUMNS
            and SM103_AUTO_SPLIT_RADIX_MIN_ROWS <= rows <= SM103_AUTO_SPLIT_RADIX_MAX_ROWS
        )
        if eff_mode == "auto"
        else (SM103_SPLIT_RADIX_MIN_COLUMNS <= cols <= SM103_SPLIT_RADIX_MAX_COLUMNS)
    )
    if (
        in_split_window
        and cols_aligned
        and next_n in (1, 4)
        and partitions >= 2
        and split_radix_ready
    ):
        return Sm103TopkDispatchDecision(
            backend="lifted_split_radix",
            partitions=partitions,
            reason=f"lifted_split_radix_p{partitions}",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    # All remaining shapes fall back cleanly to legacy topKPerRowDecode (never dynamic_gvr in auto!).
    return Sm103TopkDispatchDecision(
        backend="fallback",
        partitions=partitions,
        reason=(
            "gb300_legacy_faster_lt32"
            if rows < SM103_AUTO_SPLIT_RADIX_MIN_ROWS
            else (
                "gb300_legacy_faster_gt64"
                if (cols > SM103_RADIX_TOPK_MAX_COLUMNS and rows > SM103_AUTO_SPLIT_RADIX_MAX_ROWS)
                else "split_or_single_radix_unready_or_unaligned"
            )
        ),
        rows=rows,
        cols=cols,
        topk=topk,
    )


# ---------------------------------------------------------------------------
# 2. Lifted CuTe-DSL Split-Radix Compiler Cache (arbitrary partitions >= 2, rows <= 256)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledSm103SplitRadix:
    """Precompiled two-launch CuTe-DSL split-radix handle for arbitrary ``partitions >= 2``."""

    stage1: Any
    stage2: Any
    device_id: int
    next_n: int
    partitions: int
    use_pdl: bool
    sm_count: int


_SM103_SPLIT_COMPILED: dict[tuple[int, int, int, bool], CompiledSm103SplitRadix] = {}


def is_lifted_split_radix_compiled(
    device_id: int,
    *,
    next_n: int,
    partitions: int,
    use_pdl: bool,
) -> bool:
    """Return True if the lifted split-radix handle is already compiled (capture-safe check)."""
    key = (int(device_id), int(next_n), int(partitions), bool(use_pdl))
    return key in _SM103_SPLIT_COMPILED


def build_lifted_split_radix(
    device_id: int,
    *,
    next_n: int = 4,
    partitions: int = 10,
    use_pdl: bool = True,
) -> CompiledSm103SplitRadix:
    """Compile and cache ``SplitRadixTopkDecodeKernel`` for ``next_n in (1, 4)`` and ``partitions >= 2``.

    Unlike baseline ``cute_dsl_radix_topk_decode.build_split`` (which hard-requires
    ``partitions == 10`` and ``rows <= 64``), ``SplitRadixTopkDecodeKernel`` itself has no
    hard 64-row limit and works for any ``partitions >= 2`` (up to ``SM103_SPLIT_RADIX_MAX_PARTITIONS``).
    Calling this ahead of CUDA graph capture populates ``_SM103_SPLIT_COMPILED`` so graph capture
    dispatches without compiling.
    """
    if next_n not in (1, 4):
        raise ValueError(f"Lifted split-radix requires next_n in (1, 4), got {next_n}")
    if not (2 <= int(partitions) <= SM103_SPLIT_RADIX_MAX_PARTITIONS):
        raise ValueError(
            f"Lifted split-radix requires partitions in [2, {SM103_SPLIT_RADIX_MAX_PARTITIONS}], "
            f"got {partitions}"
        )
    key = (int(device_id), int(next_n), int(partitions), bool(use_pdl))
    if key in _SM103_SPLIT_COMPILED:
        return _SM103_SPLIT_COMPILED[key]

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Cannot compile lifted split-radix {key} during CUDA graph capture; "
            "call warmup_sm103_b4_topk() before capture."
        )

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.kernels import (
        _radix_topk_decode as _radix_kernel,
    )

    with torch.cuda.device(device_id):
        rows_s, cols_s, batch_s, size_s = (cute.sym_int() for _ in range(4))
        stride_s = cute.sym_int64()
        fake_logits = make_fake_tensor(
            cutlass.Float32, (rows_s, cols_s), stride=(stride_s, 1), assumed_align=4
        )
        fake_lens = make_fake_compact_tensor(cutlass.Int32, (batch_s,), assumed_align=4)
        fake_aux_i = make_fake_compact_tensor(cutlass.Int32, (size_s,), assumed_align=4)
        fake_aux_l = make_fake_compact_tensor(cutlass.Float32, (size_s,), assumed_align=4)
        fake_out = make_fake_compact_tensor(
            cutlass.Int32, (rows_s, ML5_INDEX_TOPK), stride_order=(1, 0), assumed_align=4
        )
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        kernel = _radix_kernel.SplitRadixTopkDecodeKernel(
            int(next_n), int(partitions), bool(use_pdl)
        )
        stage1 = cute.compile(
            kernel.split,
            fake_logits,
            fake_lens,
            fake_aux_i,
            fake_aux_l,
            stream,
            options="--enable-tvm-ffi",
        )
        stage2 = cute.compile(
            kernel.merge,
            fake_aux_i,
            fake_aux_l,
            fake_out,
            stream,
            options="--enable-tvm-ffi",
        )
        sm_count = int(torch.cuda.get_device_properties(device_id).multi_processor_count)
        handle = CompiledSm103SplitRadix(
            stage1=stage1,
            stage2=stage2,
            device_id=int(device_id),
            next_n=int(next_n),
            partitions=int(partitions),
            use_pdl=bool(use_pdl),
            sm_count=sm_count,
        )
        # Warm once outside capture so cubins are loaded on device.
        logits = torch.zeros((next_n, 4096), dtype=torch.float32, device="cuda")
        lens = torch.full((1,), 4096, dtype=torch.int32, device="cuda")
        out = torch.empty((next_n, ML5_INDEX_TOPK), dtype=torch.int32, device="cuda")
        aux_i = torch.empty(
            next_n * int(partitions) * ML5_INDEX_TOPK, dtype=torch.int32, device="cuda"
        )
        aux_l = torch.empty_like(aux_i, dtype=torch.float32)
        stage1(logits, lens, aux_i, aux_l)
        stage2(aux_i, aux_l, out)
        torch.cuda.synchronize()

    _SM103_SPLIT_COMPILED[key] = handle
    return handle


def _normalize_device_for_compare(device: torch.device) -> tuple[str, int | None]:
    """Normalize CUDA device index so ``torch.device('cuda')`` matches ``torch.device('cuda', 0)``."""
    if device.type == "cuda":
        idx = (
            int(device.index)
            if device.index is not None
            else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
        )
        return ("cuda", idx)
    return (device.type, device.index)


def _workspace_has_aux_capacity(
    workspace: Any | None,
    needed: int,
    device: torch.device,
) -> bool:
    """Return True if ``workspace`` already holds pre-allocated aux buffers >= ``needed`` on ``device``.

    Used to guard CUDA-graph capture against lazy ``workspace.get_aux(...)`` reallocation, which
    would mutate ``workspace._aux_indices``/``_aux_logits`` to graph-private pool memory and cause
    cross-graph aliasing / use-after-free across subsequent graph captures.
    """
    if workspace is None or not hasattr(workspace, "get_aux"):
        return False
    aux_i = getattr(workspace, "_aux_indices", None)
    aux_l = getattr(workspace, "_aux_logits", None)
    if aux_i is None or aux_l is None:
        return False
    target_dev = _normalize_device_for_compare(device)
    return (
        _normalize_device_for_compare(aux_i.device) == target_dev
        and _normalize_device_for_compare(aux_l.device) == target_dev
        and int(aux_i.numel()) >= int(needed)
        and int(aux_l.numel()) >= int(needed)
    )


def ensure_sm103_topk_aux_capacity(
    workspace: Any,
    *,
    max_rows: int = SM103_SPLIT_RADIX_MAX_ROWS,
    sm_count: int | None = None,
    max_parts: int = SM103_SPLIT_RADIX_MAX_PARTITIONS,
    topk: int = ML5_INDEX_TOPK,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate ``workspace`` aux scratch ahead of CUDA-graph capture for all lifted shapes.

    Computes the peak ``rows * partitions * topk`` over ``rows in [1, max_rows]`` under dynamic
    SM-aware partition scaling (and also covers ``rows <= max_rows`` at ``partitions = 2``, e.g.,
    ``rows = 256`` if ``max_parts``/SM count yields ``p >= 2``) so ``workspace.get_aux(...)`` never
    reallocates inside CUDA-graph capture.
    """
    dev = (
        device
        if device is not None
        else (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
    )
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", _resolve_cuda_device_index(dev))
    if (
        dev.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            "Cannot resize top-k aux workspace during CUDA graph capture; "
            "call ensure_sm103_topk_aux_capacity() before capture."
        )
    eff_sm = (
        int(sm_count)
        if sm_count is not None
        else (_get_sm_count(dev.index) if dev.type == "cuda" else SM103_DEFAULT_SM_COUNT)
    )
    cap_rows = max(1, min(int(max_rows), SM103_SPLIT_RADIX_MAX_ROWS))
    peak_row_parts = max(
        r * compute_split_radix_partitions(r, sm_count=eff_sm, max_parts=max_parts)
        for r in range(1, cap_rows + 1)
    )
    # P0 capture-safety fix (GB300 validation): always reserve at least SM103_TOPK_AUX_MIN_ROWS (512)
    # rows * max(10, max_parts) * topk (~80 MB total) so fallback topKPerRowDecode NEVER hits
    # undersized aux buffers during CUDA-graph capture even after a tiny num_seqs=1 eager warmup!
    aux_rows = max(SM103_TOPK_AUX_MIN_ROWS, int(max_rows))
    peak_row_parts = max(peak_row_parts, aux_rows * max(10, int(max_parts)))
    # Also pre-allocate the low-M multi-CTA workspace (~1.15 MB) ahead of capture.
    # SM103: pre-allocate the compact (~9.04 MiB) static zero-skipping decode top-k
    # workspace ahead of CUDA-graph capture so capture/replay performs 0 B allocations!
    if is_sm103_zeroskip_decode_topk_enabled():
        ensure_sm103_zeroskip_decode_topk_workspace(
            workspace,
            max_rows=ZEROSKIP_MAX_SPLIT_ROWS,
            max_splits=32,
            device=dev,
            capturing=False,
        )
    return workspace.get_aux(peak_row_parts, 1, int(topk), device=dev)


def run_lifted_split_radix_topk_decode(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    aux_indices: torch.Tensor,
    aux_logits: torch.Tensor,
    *,
    compiled: CompiledSm103SplitRadix,
) -> torch.Tensor:
    """Execute lifted CuTe-DSL split-radix top-k for ``rows <= 256`` with dynamic partitions.

    Validates device parity (``logits.device.index == compiled.device_id``), shapes, alignment
    (32-byte row alignment, width multiple of 8), and scratch capacity
    ``rows * compiled.partitions * 2048``, slices ``aux_indices``/``aux_logits`` strictly to
    ``[:needed]``, and executes ``stage1`` + ``stage2`` with zero host synchronizations
    (CUDA-graph capture & replay safe).

    Caller precondition (inherited from ``SplitRadixTopkDecodeKernel``): every request's causal
    length ``end = seq_lens[b] - next_n + t + 1`` must lie within ``[0, width]``; lengths
    ``> width`` or ``< 0`` cause ``SplitRadixTopkDecodeKernel`` to clamp ``end = 0`` (emitting
    ``-1``). Eager callers can check via ``validate_split_radix_topk_lengths``.
    """
    if logits.ndim != 2 or logits.dtype != torch.float32 or not logits.is_cuda:
        raise ValueError("logits must be a 2D CUDA float32 tensor")
    logits_dev_idx = _resolve_cuda_device_index(logits.device)
    if logits_dev_idx != int(compiled.device_id):
        raise ValueError(
            f"compiled selector (cuda:{compiled.device_id}) and logits ({logits.device}) "
            "must be on the same CUDA device"
        )
    rows, width = int(logits.shape[0]), int(logits.shape[1])
    if not (SM103_SPLIT_RADIX_MIN_COLUMNS <= width <= SM103_SPLIT_RADIX_MAX_COLUMNS):
        raise ValueError(
            f"Lifted split-radix requires width in "
            f"[{SM103_SPLIT_RADIX_MIN_COLUMNS}, {SM103_SPLIT_RADIX_MAX_COLUMNS}], got {width}"
        )
    if rows > SM103_SPLIT_RADIX_MAX_ROWS:
        raise ValueError(
            f"Lifted split-radix requires rows <= {SM103_SPLIT_RADIX_MAX_ROWS}, got {rows}"
        )
    if logits.stride(1) != 1 or logits.stride(0) < width:
        raise ValueError("logits must have unit column stride and non-overlapping rows")
    if logits.data_ptr() % 32 != 0 or logits.stride(0) % 8 != 0 or width % 8 != 0:
        raise ValueError(
            "logits rows must be 32-byte aligned with stride(0) and width multiples of 8"
        )
    if rows % compiled.next_n != 0 or seq_lens.shape != (rows // compiled.next_n,):
        raise ValueError(
            f"seq_lens shape {tuple(seq_lens.shape)} incompatible with rows={rows}, "
            f"next_n={compiled.next_n}"
        )
    if indices.shape != (rows, ML5_INDEX_TOPK):
        raise ValueError(
            f"indices must have shape ({rows}, {ML5_INDEX_TOPK}), got {tuple(indices.shape)}"
        )

    needed = rows * compiled.partitions * ML5_INDEX_TOPK
    for name, tensor, dtype in (
        ("seq_lens", seq_lens, torch.int32),
        ("indices", indices, torch.int32),
        ("aux_indices", aux_indices, torch.int32),
        ("aux_logits", aux_logits, torch.float32),
    ):
        if tensor.dtype != dtype or tensor.device != logits.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous {dtype} on {logits.device}")
    if aux_indices.numel() < needed or aux_logits.numel() < needed:
        raise ValueError(f"scratch must hold at least {needed} elements")

    if rows > 0:
        flat_i = aux_indices.reshape(-1)[:needed]
        flat_l = aux_logits.reshape(-1)[:needed]
        compiled.stage1(logits, seq_lens, flat_i, flat_l)
        compiled.stage2(flat_i, flat_l, indices)
    return indices


def _compute_warmup_partition_set(
    *,
    sm_count: int = SM103_DEFAULT_SM_COUNT,
    max_parts: int = SM103_SPLIT_RADIX_MAX_PARTITIONS,
    row_buckets: Sequence[int] | None = None,
    partitions: Sequence[int] | None = None,
) -> list[int]:
    """Return sorted discrete split-radix partition counts ``>= 2`` to pre-compile before capture.

    When ``partitions`` is explicitly provided, uses those valid counts in ``[2, max_parts]``.
    When ``row_buckets`` is None (default), returns ALL reachable partition counts in
    ``range(2, min(max_parts, sm_count) + 1)`` — e.g. ``[2, 3, 4, 5, 6, 7, 8, 9, 10]`` on 152-SM
    GB300 — guaranteeing zero capture misses for every TRT-LLM CUDA-graph batch bucket including
    ``rows = 19..50`` (``partitions in {3, 5, 6, 7, 8}``)!
    """
    cap = max(1, min(int(max_parts), int(sm_count)))
    if partitions is not None:
        return sorted({int(p) for p in partitions if 2 <= int(p) <= cap})
    if row_buckets is None:
        return list(range(2, cap + 1))
    part_set = {
        compute_split_radix_partitions(r, sm_count=sm_count, max_parts=cap)
        for r in row_buckets
        if 1 <= int(r) <= SM103_SPLIT_RADIX_MAX_ROWS
    }
    return sorted(p for p in part_set if 2 <= p <= cap)


_RAW_TRTLLM_ENABLE_PDL = os.environ.get("TRTLLM_ENABLE_PDL")
_TRTLLM_ENABLE_PDL_OVERRIDE: bool | None = (
    None
    if _RAW_TRTLLM_ENABLE_PDL is None or not _RAW_TRTLLM_ENABLE_PDL.strip()
    else _RAW_TRTLLM_ENABLE_PDL.strip().lower() not in ("0", "false", "no", "off")
)


def _resolve_warmup_pdl(dev: torch.device, use_pdl: bool | None) -> bool:
    if use_pdl is not None:
        return bool(use_pdl)
    if _TRTLLM_ENABLE_PDL_OVERRIDE is not None:
        return _TRTLLM_ENABLE_PDL_OVERRIDE
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 9


def warmup_sm103_b4_topk(
    device: torch.device | int,
    *,
    next_n_values: Sequence[int] = (1, 4),
    row_buckets: Sequence[int] | None = None,
    partitions: Sequence[int] | None = None,
    use_pdl: bool | None = None,
    workspace: Any | None = None,
    max_rows: int = SM103_TOPK_AUX_MIN_ROWS,
) -> dict[str, list[tuple[int, int]]]:
    """Pre-compile lifted split-radix partition counts (default: ALL ``2..10``) ahead of capture.

    By default (``row_buckets=None`` and ``partitions=None``), compiles every discrete partition
    count ``p in range(2, SM103_SPLIT_RADIX_MAX_PARTITIONS + 1)`` (only 9 values: ``2..10``),
    covering every reachable ``rows in 1..256`` including ``rows = 19..50`` (``p in {3, 5, 6, 7, 8}``)
    so CUDA-graph capture never misses lifted split-radix. If ``workspace`` is passed, also
    pre-sizes its aux scratch via :func:`ensure_sm103_topk_aux_capacity` up to ``max_rows``.
    When ``use_pdl is None`` (Challenger [M2]), resolves ``_use_split_radix_pdl(dev)`` so warmup
    and runtime cache keys always match even when ``TRTLLM_ENABLE_PDL=0``.
    """
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if (
        dev.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return {"lifted_split_radix": []}

    device_id = _resolve_cuda_device_index(dev)
    dev = torch.device("cuda", device_id)
    eff_pdl = _resolve_warmup_pdl(dev, use_pdl)
    sm_count = _get_sm_count(device_id)
    part_list = _compute_warmup_partition_set(
        sm_count=sm_count,
        row_buckets=row_buckets,
        partitions=partitions,
    )

    if workspace is not None and hasattr(workspace, "get_aux"):
        ensure_sm103_topk_aux_capacity(
            workspace,
            max_rows=max_rows,
            sm_count=sm_count,
            device=dev,
        )

    # SM103: Pre-allocate compact (~9.04 MiB) static workspace and pre-compile all
    # Zero-Skipping CuTe-DSL decode top-k split buckets (S in {1, 2, 4, 8, 16, 32}) ahead
    # of CUDA-graph capture so capture/replay has 0 allocations and 0 JIT compilation!
    if is_sm103_zeroskip_decode_topk_enabled():
        warmup_sm103_zeroskip_decode_topk(
            dev,
            workspace=workspace,
            max_split_rows=ZEROSKIP_MAX_SPLIT_ROWS,
        )

    warmed: list[tuple[int, int]] = []
    for nn in sorted({int(n) for n in next_n_values if int(n) in (1, 4)}):
        for p in part_list:
            try:
                build_lifted_split_radix(device_id, next_n=nn, partitions=p, use_pdl=eff_pdl)
                warmed.append((nn, p))
            except (ImportError, RuntimeError):
                # Graceful degradation when CuTe-DSL/cutlass is unavailable in this environment.
                continue
    return {"lifted_split_radix": warmed}


# ---------------------------------------------------------------------------
# 3. Dynamic-Length Exact Multi-Pass Radix Decode Top-K (Self-Contained Triton)
# ---------------------------------------------------------------------------


def _compute_row_causal_ends(
    context_lens: torch.Tensor,
    *,
    rows: int,
    cols: int,
    next_n: int,
) -> torch.Tensor:
    """Compute per-row causal valid length ``end[r]`` clamped to ``[0, cols]`` on device."""
    req_count = int(context_lens.shape[0])
    if req_count * next_n != rows:
        raise ValueError(f"context_lens length ({req_count}) * next_n ({next_n}) != rows ({rows})")
    if next_n == 1:
        ends = context_lens.to(torch.int32)
    else:
        offsets = torch.arange(
            1 - next_n, 1, dtype=torch.int32, device=context_lens.device
        ).unsqueeze(0)
        ends = (context_lens.to(torch.int32).unsqueeze(1) + offsets).reshape(rows)
    return ends.clamp(min=0, max=int(cols))


def gvr_topk_decode_ref(
    logits: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    topk: int = ML5_INDEX_TOPK,
    next_n: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU/GPU PyTorch reference for dynamic-length decode top-k.

    Contract:
      - Row ``r = b * next_n + t`` considers strictly columns ``0 .. end - 1`` where
        ``end = clamp(context_lens[b] - next_n + t + 1, 0, cols)``.
      - Columns ``>= end`` are masked as ``-inf`` (never read or selected).
      - When ``end <= topk``, writes ``0, 1, ..., end - 1`` followed by ``-1`` padding.
      - When ``end > topk``, selects the ``topk`` highest finite/non-NaN FP32 scores using
        deterministic **smallest-index** tie-breaking (identical to
        ``torch.argsort(..., descending=True, stable=True)[:, :topk]`` and ``torch.topk``).
      - NaN scores are treated as lowest priority (below ``-inf``) so corrupted padding never
        displaces valid finite scores; any valid finite/``-inf`` key within ``[0, end)`` is
        ranked in IEEE-754 order with exact tie-break by smaller column index.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [rows, cols], got {tuple(logits.shape)}")
    rows, cols = int(logits.shape[0]), int(logits.shape[1])
    topk_i = int(topk)
    if topk_i <= 0:
        raise ValueError(f"topk must be positive, got {topk_i}")
    if next_n <= 0:
        raise ValueError(f"next_n must be positive, got {next_n}")

    device = logits.device
    dst = (
        out if out is not None else torch.full((rows, topk_i), -1, dtype=torch.int32, device=device)
    )
    if dst.shape != (rows, topk_i) or dst.dtype != torch.int32:
        raise ValueError(
            f"Expected int32 out of shape ({rows}, {topk_i}), got {dst.dtype} {tuple(dst.shape)}"
        )
    if rows == 0:
        return dst

    ends = _compute_row_causal_ends(context_lens, rows=rows, cols=cols, next_n=next_n)
    dst.fill_(-1)
    if cols == 0:
        return dst

    # Operate row-by-row strictly on [0, end) to avoid ever allocating [rows, cols] masks on 1M rows.
    for r in range(rows):
        end = int(ends[r].item())
        if end <= 0:
            continue
        if end <= topk_i:
            dst[r, :end] = torch.arange(end, dtype=torch.int32, device=device)
            continue
        row_scores = logits[r, :end].to(torch.float32)
        # Push NaN below -inf so NaNs never steal top-k slots from finite scores.
        has_nan = bool(torch.isnan(row_scores).any().item())
        if has_nan:
            # Map non-NaN to ordered uint32 key (ascending key = descending score), NaN to max.
            # Canonicalize -0.0 to +0.0 so -0.0 and +0.0 tie-break identically to torch.topk.
            canon = row_scores + 0.0
            bits = canon.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            is_neg = (bits & 0x80000000) != 0
            # Descending score -> ascending unsigned key:
            # positive floats: (~bits) & 0x7FFFFFFF; negative floats: bits as-is.
            key = torch.where(is_neg, bits, (~bits) & 0x7FFFFFFF)
            key = torch.where(torch.isnan(row_scores), torch.full_like(key, 0x1_0000_0000), key)
            order = torch.argsort(key, stable=True)
            dst[r] = order[:topk_i].to(torch.int32)
        else:
            order = torch.argsort(row_scores, descending=True, stable=True)
            dst[r] = order[:topk_i].to(torch.int32)
    return dst


if _HAS_TRITON:

    @triton.jit
    def _fp32_to_desc_u32_key(vals):
        """Map FP32 values to uint32 keys where SMALLER key == LARGER FP32 value.

        IEEE-754 order-preserving bijective map (with NaNs mapped to ``0xFFFFFFFF`` so they
        always rank strictly worst, and ``+0.0`` mapped identically to ``-0.0`` so ``+0.0``
        and ``-0.0`` compare equal and tie-break strictly by smallest column index just like
        ``torch.topk`` / ``torch.argsort``):
          - Canonicalize ``-0.0`` (``0x80000000``) -> ``+0.0`` (``0x00000000``).
          - Positive / zero (sign bit 0): ``(~bits) & 0x7FFFFFFF`` (``+inf`` -> ``0x007FFFFF``,
            ``+0.0`` -> ``0x7FFFFFFF``).
          - Negative (sign bit 1): ``bits`` (``-min_subnormal`` -> ``0x80000001``,
            ``-inf`` -> ``0xFF800000``).
          - NaN (``vals != vals``): ``0xFFFFFFFF`` (worst possible).
        """
        is_nan = vals != vals
        # Canonicalize -0.0 to +0.0 via vals + 0.0 so -0.0 and +0.0 have the exact same key.
        canon = vals + 0.0
        bits = canon.to(tl.uint32, bitcast=True)
        is_neg = (bits & tl.full((), 0x80000000, dtype=tl.uint32)) != 0
        pos_key = (~bits) & tl.full((), 0x7FFFFFFF, dtype=tl.uint32)
        key = tl.where(is_neg, bits, pos_key)
        return tl.where(is_nan, tl.full((), 0xFFFFFFFF, dtype=tl.uint32), key)

    @triton.jit(
        do_not_specialize=["rows", "cols", "topk", "next_n", "stride_logits_row", "stride_out_row"],
        do_not_specialize_on_alignment=["logits_ptr", "context_lens_ptr", "out_ptr"],
    )
    def _sm103_dynamic_radix_topk_decode_kernel(
        logits_ptr,
        context_lens_ptr,
        out_ptr,
        rows,
        cols,
        topk,
        next_n,
        stride_logits_row,
        stride_out_row,
        TILE_N: tl.constexpr,
        RADIX_BITS: tl.constexpr,
        NUM_BINS: tl.constexpr,
    ):
        """Dynamic-length exact decode top-k kernel (1 CTA/row, reads strictly ``0..end``).

        Algorithm (zero wasted padded-tail reads inside 1M-context CUDA graphs):
          1. Computes ``end = clamp(context_lens[row // next_n] - next_n + (row % next_n) + 1, 0, cols)``.
          2. Fast short-row path (``end <= topk``): emits ``0..end-1`` and ``-1`` padding
             without reading a single byte of ``logits``.
          3. Long-row path (``end > topk``): performs 4 exact 8-bit MSB radix threshold
             narrowing passes (32 bits total, ``NUM_BINS = 256``, power-of-two ``tl.arange``
             everywhere) strictly over ``[0, end)`` to pinpoint the exact 32-bit threshold
             key ``thr_key`` and exact number of ties ``ties_needed`` to admit.
          4. Single streaming emit pass over ``[0, end)`` in strictly ascending column order:
             - Emits every column with ``key < thr_key``;
             - Emits the **first** ``ties_needed`` columns with ``key == thr_key``,
               guaranteeing deterministic smallest-index tie-breaking matching ``torch.topk``!

        Triton 3.9+ safe: zero module globals, zero ``.to(tl.int64)`` on scalar args,
        explicit ``int64`` row offsets for 1M-context buffers exceeding 2 GiB.
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        rows_i64 = zero_i64 + rows
        if row >= rows_i64:
            return

        next_n_i64 = zero_i64 + next_n
        req_id = row // next_n_i64
        tok_in_req = row % next_n_i64
        ctx_len = tl.load(context_lens_ptr + req_id).to(tl.int32)
        raw_end = ctx_len - next_n + tok_in_req.to(tl.int32) + 1
        end = tl.minimum(tl.maximum(raw_end, 0), cols)

        stride_logits_i64 = zero_i64 + stride_logits_row
        stride_out_i64 = zero_i64 + stride_out_row
        row_out_base = out_ptr + row * stride_out_i64

        # Fast path: end <= topk -> emit 0..end-1 then -1 without touching logits HBM!
        if end <= topk:
            for start in range(0, topk, TILE_N):
                offs = start + tl.arange(0, TILE_N)
                in_k = offs < topk
                val = tl.where(offs < end, offs.to(tl.int32), -1)
                tl.store(row_out_base + offs.to(tl.int64), val, mask=in_k)
            return

        row_logits_base = logits_ptr + row * stride_logits_i64
        bins_arange = tl.arange(0, NUM_BINS)
        tile_arange = tl.arange(0, TILE_N)
        bin_mask_u32 = tl.full((), NUM_BINS - 1, dtype=tl.uint32)

        # 4-pass MSB 8-bit exact radix threshold finder over strictly [0, end) with early
        # exit once the threshold bin fits exactly (`thr_count == remaining`, e.g. thr_count == 1
        # on continuous scores — cutting HBM scans from 5 passes down to 2-3!).
        # All variables mutated inside runtime `if` branches keep identical Triton tensor dtypes
        # on both branches (Triton 3.9 MLIR PHI type-unification safety).
        prefix = tl.zeros((), dtype=tl.uint32)
        remaining = tl.zeros((), dtype=tl.int32) + topk  # elements still needed at/below prefix
        active_shift = tl.full((), 24, dtype=tl.uint32)  # resolved bit shift in {24, 16, 8, 0}
        exact_single = tl.full((), 0, dtype=tl.int32)

        for p in tl.static_range(4):
            shift = 24 - p * RADIX_BITS
            prefix_shift = shift + RADIX_BITS
            if exact_single == 0:
                hist = tl.zeros([NUM_BINS], dtype=tl.int32)

                for start in range(0, end, TILE_N):
                    cols_idx = start + tile_arange
                    valid = cols_idx < end
                    vals = tl.load(
                        row_logits_base + cols_idx.to(tl.int64),
                        mask=valid,
                        other=-float("inf"),
                    ).to(tl.float32)
                    keys = _fp32_to_desc_u32_key(vals)
                    if p == 0:
                        in_prefix = valid
                    else:
                        in_prefix = valid & ((keys >> prefix_shift) == (prefix >> prefix_shift))
                    digits = ((keys >> shift) & bin_mask_u32).to(tl.int32)
                    # Count occurrences per bin in [0, NUM_BINS) via tl.histogram when valid.
                    # Map out-of-prefix lanes to bin 0 then subtract their count from bin 0.
                    safe_digits = tl.where(in_prefix, digits, 0)
                    tile_hist = tl.histogram(safe_digits, NUM_BINS)
                    excluded = tl.sum(tl.where(in_prefix, 0, 1), axis=0)
                    tile_hist = tile_hist - tl.where(bins_arange == 0, excluded, 0)
                    hist = hist + tile_hist

                # Prefix sum over 256 bins to find the unique threshold bin t where:
                # excl_prefix[t] < remaining <= incl_prefix[t].
                incl = tl.cumsum(hist, axis=0)
                excl = incl - hist
                is_thr = (excl < remaining) & (incl >= remaining)
                thr_bin = tl.sum(tl.where(is_thr, bins_arange, 0), axis=0)
                before_thr = tl.sum(tl.where(is_thr, excl, 0), axis=0)
                thr_count = tl.sum(tl.where(is_thr, hist, 0), axis=0)

                prefix = prefix | (thr_bin.to(tl.uint32) << shift)
                remaining = remaining - before_thr
                active_shift = tl.full((), shift, dtype=tl.uint32)
                # If the threshold bin holds exactly `remaining` items (e.g. thr_count == 1
                # and remaining == 1, or entire bin fits cleanly into top-k), ALL elements
                # in that bin are admitted — no finer radix passes needed!
                if thr_count == remaining:
                    exact_single = tl.full((), 1, dtype=tl.int32)

        # Final streaming emit pass strictly over [0, end) in ascending column order.
        # Guarantees exact deterministic smallest-index tie-breaking!
        # When early-exited at active_shift > 0, `keys >> active_shift <= prefix >> active_shift`
        # admits every element above and inside the exact-fit threshold bin with zero ties!
        out_cursor = tl.zeros((), dtype=tl.int32)
        ties_taken = tl.zeros((), dtype=tl.int32)
        ties_needed = remaining
        thr_shifted = prefix >> active_shift

        for start in range(0, end, TILE_N):
            cols_idx = start + tile_arange
            valid = cols_idx < end
            vals = tl.load(
                row_logits_base + cols_idx.to(tl.int64),
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            keys = _fp32_to_desc_u32_key(vals)
            keys_shifted = keys >> active_shift

            if exact_single != 0:
                take = valid & (keys_shifted <= thr_shifted)
            else:
                is_strict = valid & (keys < prefix)
                is_tie = valid & (keys == prefix)
                tie_i32 = tl.where(is_tie, 1, 0)
                tie_rank_in_tile = tl.cumsum(tie_i32, axis=0) - 1
                tie_global_rank = ties_taken + tie_rank_in_tile
                take_tie = is_tie & (tie_global_rank < ties_needed)
                ties_taken = ties_taken + tl.sum(tie_i32, axis=0)
                take = is_strict | take_tie

            take_i32 = tl.where(take, 1, 0)
            local_pos = tl.cumsum(take_i32, axis=0) - 1
            global_pos = out_cursor + local_pos
            store_mask = take & (global_pos < topk)
            tl.store(
                row_out_base + global_pos.to(tl.int64),
                cols_idx.to(tl.int32),
                mask=store_mask,
            )
            out_cursor = out_cursor + tl.sum(take_i32, axis=0)


def gvr_topk_decode_dynamic(
    logits: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    topk: int = ML5_INDEX_TOPK,
    next_n: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamic-length decode top-k scanning strictly ``0..context_lens[b]`` per row.

    On CUDA with Triton available, dispatches to ``_sm103_dynamic_radix_topk_decode_kernel``
    (zero host sync, CUDA-graph capture safe, explicit ``int64`` row offsets for 1M context,
    zero reads past ``end``, deterministic smallest-index tie-breaking matching ``torch.topk``).
    On CPU (or when Triton is unavailable), runs :func:`gvr_topk_decode_ref`.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [rows, cols], got {tuple(logits.shape)}")
    rows, cols = int(logits.shape[0]), int(logits.shape[1])
    topk_i = int(topk)
    next_n_i = int(next_n)
    if topk_i <= 0:
        raise ValueError(f"topk must be positive, got {topk_i}")
    if next_n_i <= 0:
        raise ValueError(f"next_n must be positive, got {next_n_i}")
    if (
        rows % next_n_i != 0
        or context_lens.ndim != 1
        or int(context_lens.shape[0]) != rows // next_n_i
    ):
        raise ValueError(
            f"context_lens must be 1D of length rows // next_n ({rows // next_n_i}), "
            f"got {tuple(context_lens.shape)}"
        )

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

    if not logits.is_cuda or not _HAS_TRITON:
        return gvr_topk_decode_ref(logits, context_lens, topk=topk_i, next_n=next_n_i, out=dst)

    if logits.stride(1) != 1:
        logits = logits.contiguous()
    if context_lens.dtype != torch.int32 or not context_lens.is_contiguous():
        context_lens = context_lens.to(dtype=torch.int32).contiguous()

    _sm103_dynamic_radix_topk_decode_kernel[(rows,)](
        logits,
        context_lens,
        dst,
        rows,
        cols,
        topk_i,
        next_n_i,
        logits.stride(0),
        dst.stride(0),
        TILE_N=_GVR_TILE_N,
        RADIX_BITS=8,
        NUM_BINS=_GVR_HIST_BINS_PASS1,
        num_warps=8,
    )
    return dst


# ---------------------------------------------------------------------------
# 4. Unified SM103 top-k Decode Entrypoint (Drop-In Replacement for _run_decode_topk)
# ---------------------------------------------------------------------------


def run_sm103_b4_decode_topk(
    logits: torch.Tensor,
    kv_lens_t: torch.Tensor,
    out_gen: torch.Tensor,
    *,
    next_n: int = 1,
    topk: int = ML5_INDEX_TOPK,
    capturing: bool | None = None,
    workspace: Any | None = None,
    decode_topk_ops: Any | None = None,
    use_pdl: bool = True,
    max_active_ctx: int | None = None,
    mode: str | None = None,
    b4_enabled: bool | None = None,
) -> tuple[torch.Tensor, Sm103TopkDispatchDecision]:
    """Unified SM103 top-k decode dispatcher returning ``(out_gen, decision)``.

    Integrates:
      1. Single-CTA CuTe-DSL radix (``cols <= 65536``) when available and ready;
      2. Lifted CuTe-DSL split-radix up to ``rows <= 256`` with dynamic 152-SM partition
         scaling (``partitions = max(1, min(10, sm_count // rows))``), strictly guarding
         CUDA-graph capture against lazy ``workspace.get_aux(...)`` reallocation;
      3. Dynamic-length exact multi-pass Triton radix decode top-k
         (:func:`gvr_topk_decode_dynamic`) scanning strictly ``0..context_lens[b]`` with
         deterministic smallest-index ties and zero aux scratch;
      4. Clean fallback to baseline ``indexer_topk_decode`` / ``_deterministic_topk_ref``
         when ``rows > 256`` or ``sm103_b4_topk``.
    """
    device = logits.device
    rows, cols = int(logits.shape[0]), int(logits.shape[1])
    is_capturing = (
        (
            device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        if capturing is None
        else bool(capturing)
    )
    device_id = _resolve_cuda_device_index(device) if device.type == "cuda" else 0
    sm_count = _get_sm_count(device_id) if device.type == "cuda" else SM103_DEFAULT_SM_COUNT
    cols_aligned = (
        cols % 8 == 0
        and logits.stride(0) % 8 == 0
        and logits.data_ptr() % 32 == 0
        and logits.stride(1) == 1
    )

    eff_mode = get_sm103_b4_topk_mode() if mode is None else mode
    eff_b4 = is_sm103_b4_topk_enabled() if b4_enabled is None else bool(b4_enabled)

    # SM103: Zero-Skipping CuTe-DSL Multi-CTA Decode Top-K (universal all-regime replacement
    # for legacy topKPerRowDecode across TEP4/TP4/TP8 M=1..16 and DEP4/DEP16 M=16..640!).
    # Gated by sm103_b4_topk (default '1' on sm_103; ='0' cleanly restores
    # the exact pre-SM103 dispatch / topKPerRowDecode path!).
    # Live-evidence mid-M shape guard (GB300 validation): when (64 < rows < 384 and cols > 32768) in
    # auto mode (unless sm103_b4_topk), fall back cleanly to
    # legacy topKPerRowDecode protecting C03/C07 (M~232..256) while keeping 100% of M<=64 & M>=384.
    zeroskip_midm_fallback = False
    if (
        eff_b4
        and eff_mode in ("auto", "zeroskip")
        and topk == ML5_INDEX_TOPK
        and rows > 0
        and cols > 0
        and device.type == "cuda"
        and is_sm103_zeroskip_decode_topk_enabled()
    ):
        zs_splits = choose_zeroskip_decode_topk_splits(rows, cols, sm_count=sm_count)
        zs_compiled_ok = (not is_capturing) or is_zeroskip_decode_topk_compiled(
            device_id, splits=zs_splits, has_row_starts=False
        )
        zs_ws_ok = (
            zs_splits <= 1
            or (not is_capturing)
            or has_zeroskip_decode_topk_workspace_capacity(workspace, rows, zs_splits, device)
        )
        zs_plan = plan_sm103_zeroskip_decode_topk(
            rows,
            cols,
            topk=topk,
            stride_row=int(logits.stride(0)),
            data_ptr_align=int(logits.data_ptr()) % 32 or 32,
            out_ptr_align=int(out_gen.data_ptr()) % 16 or 16,
            is_cuda=True,
            sm_count=sm_count,
            enabled=True,
            capturing=is_capturing,
            compiled_ready=zs_compiled_ok,
            workspace_ready=zs_ws_ok,
            bypass_midm_guard=(True if eff_mode == "zeroskip" else None),
        )
        if zs_plan.use_zeroskip:
            run_sm103_zeroskip_decode_topk(
                logits,
                kv_lens_t,
                topk=topk,
                next_n=next_n,
                out=out_gen,
                workspace=workspace,
                splits=zs_plan.splits,
                sm_count=sm_count,
                capturing=is_capturing,
            )
            return out_gen, Sm103TopkDispatchDecision(
                backend="zeroskip_cutedsl",
                partitions=zs_plan.splits,
                reason=zs_plan.reason,
                rows=rows,
                cols=cols,
                topk=topk,
            )
        if zs_plan.reason == "midm_tail_wave_guard":
            zeroskip_midm_fallback = True

    radix_mod = None
    fallback_decode_topk = None
    if decode_topk_ops is not None:
        radix_mod, fallback_decode_topk = decode_topk_ops

    single_radix_ready = False
    if radix_mod is not None and device.type == "cuda":
        compiled_dict = getattr(radix_mod, "_COMPILED", {})
        single_radix_ready = (not is_capturing) or ((device_id, int(next_n)) in compiled_dict)

    planned_parts = compute_split_radix_partitions(rows, sm_count=sm_count, cols=cols)
    split_radix_ready = False
    if device.type == "cuda" and next_n in (1, 4) and planned_parts >= 2:
        if not is_capturing:
            split_radix_ready = True
        else:
            needed_aux = rows * planned_parts * int(topk)
            split_radix_ready = is_lifted_split_radix_compiled(
                device_id, next_n=next_n, partitions=planned_parts, use_pdl=use_pdl
            ) and _workspace_has_aux_capacity(workspace, needed_aux, device)

    lowm_ready = False
    singlepass_11b_ready = False

    if zeroskip_midm_fallback:
        decision = Sm103TopkDispatchDecision(
            backend="fallback",
            partitions=1,
            reason="zeroskip_midm_tail_wave_guard_legacy",
            rows=rows,
            cols=cols,
            topk=topk,
        )
    else:
        decision = select_sm103_decode_topk_backend(
            rows,
            cols,
            topk=topk,
            next_n=next_n,
            sm_count=sm_count,
            cols_aligned=cols_aligned,
            capturing=is_capturing,
            b4_enabled=b4_enabled,
            lowm_ready=lowm_ready,
            singlepass_11b_ready=singlepass_11b_ready,
            mode=mode,
            single_radix_ready=single_radix_ready,
            split_radix_ready=split_radix_ready,
            max_active_ctx=max_active_ctx,
        )

    if decision.backend == "single_radix" and radix_mod is not None and device.type == "cuda":
        compiled = radix_mod.build(device_id, next_n=next_n)
        if radix_mod.blocks_per_row(rows, cols, compiled.sm_count) >= 2:
            radix_mod.cute_dsl_radix_topk_decode(
                logits, kv_lens_t, out_gen, next_n=next_n, compiled=compiled
            )
            return out_gen, decision
        # If single_radix blocks_per_row < 2 (e.g. cols=65536 at rows=128 -> bpr=1), fall through
        # cleanly to legacy topKPerRowDecode rather than slower dynamic_gvr.
        decision = Sm103TopkDispatchDecision(
            backend="fallback",
            partitions=1,
            reason="single_radix_bpr_lt_2_rerouted_fallback",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    if decision.backend == "lifted_split_radix" and device.type == "cuda":
        needed_aux = rows * decision.partitions * int(topk)
        # Never reallocate workspace._aux_* inside CUDA-graph capture (would alias graph pool).
        if is_capturing and not _workspace_has_aux_capacity(workspace, needed_aux, device):
            gvr_topk_decode_dynamic(logits, kv_lens_t, topk=topk, next_n=next_n, out=out_gen)
            return out_gen, Sm103TopkDispatchDecision(
                backend="dynamic_gvr",
                partitions=1,
                reason="capture_aux_unreserved_rerouted_dynamic_gvr",
                rows=rows,
                cols=cols,
                topk=topk,
            )

        # Narrow compilation fallback ONLY outside capture for unavailable CuTe-DSL/cutlass.
        # Launch, device, shape, or capture errors MUST surface rather than being silently masked!
        if is_capturing:
            split_handle = build_lifted_split_radix(
                device_id,
                next_n=next_n,
                partitions=decision.partitions,
                use_pdl=use_pdl,
            )
        else:
            try:
                split_handle = build_lifted_split_radix(
                    device_id,
                    next_n=next_n,
                    partitions=decision.partitions,
                    use_pdl=use_pdl,
                )
            except (ImportError, RuntimeError):
                split_handle = None

        if split_handle is not None:
            if workspace is not None and hasattr(workspace, "get_aux"):
                aux_idx, aux_val = workspace.get_aux(rows, decision.partitions, topk, device=device)
            else:
                aux_idx = torch.empty(
                    (rows, decision.partitions, topk), dtype=torch.int32, device=device
                )
                aux_val = torch.empty(
                    (rows, decision.partitions, topk), dtype=torch.float32, device=device
                )
            run_lifted_split_radix_topk_decode(
                logits, kv_lens_t, out_gen, aux_idx, aux_val, compiled=split_handle
            )
            return out_gen, decision
        decision = Sm103TopkDispatchDecision(
            backend="fallback",
            partitions=1,
            reason="lifted_split_radix_compile_unavailable_rerouted_fallback",
            rows=rows,
            cols=cols,
            topk=topk,
        )

    if decision.backend == "dynamic_gvr":
        gvr_topk_decode_dynamic(logits, kv_lens_t, topk=topk, next_n=next_n, out=out_gen)
        return out_gen, decision

    # Legacy topKPerRowDecode path (auto fallback for M<32, M>64 at cols>64K, or rollback =0).
    if fallback_decode_topk is not None and device.type == "cuda" and topk == ML5_INDEX_TOPK:
        aux_idx = None
        aux_val = None
        if cols >= SM103_RADIX_TOPK_MIN_COLUMNS:
            parts = (
                max(1, radix_mod.blocks_per_row(rows, cols, sm_count))
                if radix_mod is not None
                else max(1, compute_split_radix_partitions(rows, sm_count=sm_count, cols=cols))
            )
            needed_aux = rows * parts * int(topk)
            if is_capturing and not _workspace_has_aux_capacity(workspace, needed_aux, device):
                raise RuntimeError(
                    f"Fallback decode top-k requires {needed_aux} pre-allocated aux elements "
                    "during CUDA graph capture; call ensure_sm103_topk_aux_capacity() before capture."
                )
            if workspace is not None and hasattr(workspace, "get_aux"):
                aux_idx, aux_val = workspace.get_aux(rows, parts, topk, device=device)
            else:
                aux_idx = torch.empty((rows, parts, topk), dtype=torch.int32, device=device)
                aux_val = torch.empty((rows, parts, topk), dtype=torch.float32, device=device)
        fallback_decode_topk(logits, kv_lens_t, out_gen, next_n, topk, 1, aux_idx, aux_val)
        return out_gen, decision

    gvr_topk_decode_ref(logits, kv_lens_t, topk=topk, next_n=next_n, out=out_gen)
    return out_gen, decision


# ---------------------------------------------------------------------------
# 5. Opt-In MTP Draft Indexer Reuse Helper (MTPIndexShareMetadata Compatible)
# ---------------------------------------------------------------------------


def append_fresh_draft_tokens_to_topk_ref(
    captured_indices: torch.Tensor,
    captured_kv_lens: torch.Tensor,
    current_kv_lens: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU/GPU reference for reusing draft step-0 top-k indices on draft steps ``i > 0``.

    For each request ``b``:
      - ``captured_indices[b]`` has shape ``[K]`` (``int32``), prefix-packed valid token
        positions in ``[0, captured_kv_lens[b])`` followed by ``-1`` padding.
      - ``fresh = clamp(current_kv_lens[b] - captured_kv_lens[b], 0, K)`` newly drafted token
        positions ``[captured_kv_lens[b], captured_kv_lens[b] + fresh)`` have been appended to
        KV cache since step 0.
      - Let ``filled`` be the number of non-negative entries in ``captured_indices[b]``.
      - If ``filled + fresh <= K``: keep all ``filled`` captured positions and append the
        ``fresh`` new positions immediately at ``filled .. filled + fresh - 1`` (remaining
        slots stay ``-1``).
      - If ``filled + fresh > K``: keep ``K - fresh`` captured positions (dropping the first
        ``filled + fresh - K`` slots from the front of the captured row — i.e., the oldest/
        smallest positions when the upstream selector emits ascending order such as
        ``gvr_topk_decode_dynamic``, or arbitrary top-k slots when fed unsorted winners from
        ``single_radix`` / ``lifted_split_radix``) and append the ``fresh`` new positions at
        the tail ``K - fresh .. K - 1``.
      - Guarantees every newly drafted token position ``[captured_kv_lens[b], current_kv_lens[b])``
        is always attended to, zero duplicate positions (precondition: ``captured_kv_lens[b]`` is
        the exact post-accept causal KV length ``kv_lens_after_accept[b]`` of the captured row so
        every captured index is strictly ``< captured_kv_lens[b]``), and zero out-of-bounds
        indices.

    Caller contract:
      - ``captured_kv_lens`` MUST be ``kv_lens_after_accept`` (the exact causal KV length of each
        captured row after ``on_update_kv_lens()``), NOT an unadjusted pre-correction verify-end
        length! Passing an unadjusted verify-end length could skip or duplicate drafted tokens.
    """
    if captured_indices.ndim != 2:
        raise ValueError(
            f"Expected 2D captured_indices [B, K], got {tuple(captured_indices.shape)}"
        )
    batch_size, k = int(captured_indices.shape[0]), int(captured_indices.shape[1])
    if captured_kv_lens.shape != (batch_size,) or current_kv_lens.shape != (batch_size,):
        raise ValueError(
            f"Expected 1D kv_lens of shape ({batch_size},), got "
            f"{tuple(captured_kv_lens.shape)} and {tuple(current_kv_lens.shape)}"
        )

    device = captured_indices.device
    dst = (
        out
        if out is not None
        else torch.full((batch_size, k), -1, dtype=torch.int32, device=device)
    )
    if dst.shape != (batch_size, k) or dst.dtype != torch.int32:
        raise ValueError(
            f"Expected int32 out of shape ({batch_size}, {k}), got {dst.dtype} {tuple(dst.shape)}"
        )
    if batch_size == 0 or k == 0:
        return dst

    # Fully vectorized, zero host sync (CUDA-graph safe even on the PyTorch path!).
    cap_i32 = captured_indices.to(torch.int32)
    cap_len = captured_kv_lens.to(device=device, dtype=torch.int32)
    cur_len = current_kv_lens.to(device=device, dtype=torch.int32)

    valid_mask = cap_i32 >= 0
    # Compact valid captured indices to the front while preserving order.
    # For prefix-packed inputs this is a no-op; for unsorted inputs it guarantees no -1 holes.
    col_arange = torch.arange(k, dtype=torch.int32, device=device).unsqueeze(0)  # [1, K]
    filled = valid_mask.sum(dim=1, dtype=torch.int32)  # [B]
    fresh = (cur_len - cap_len).clamp(min=0, max=k)  # [B]

    # How many captured entries survive and from which starting index in the compacted prefix.
    overflow = (filled + fresh - k).clamp(min=0)  # [B]
    keep_count = filled - overflow  # [B]

    # Source column for surviving captured entries: src_col = col + overflow (valid for col < keep_count).
    src_col = (col_arange + overflow.unsqueeze(1)).clamp(min=0, max=k - 1).to(torch.int64)
    # Compact cap_i32 first in case caller passed non-prefix-packed rows.
    # Stable sort putting valid (0) before invalid (1) preserves captured ordering.
    pack_key = (~valid_mask).to(torch.int32)
    pack_order = torch.argsort(pack_key, dim=1, stable=True)
    packed_cap = torch.gather(cap_i32, 1, pack_order)
    survivors = torch.gather(packed_cap, 1, src_col)

    is_survivor = col_arange < keep_count.unsqueeze(1)
    is_fresh = (col_arange >= keep_count.unsqueeze(1)) & (
        col_arange < (keep_count + fresh).unsqueeze(1)
    )
    fresh_pos = cap_len.unsqueeze(1) + (col_arange - keep_count.unsqueeze(1))

    result = torch.full((batch_size, k), -1, dtype=torch.int32, device=device)
    result = torch.where(is_survivor, survivors, result)
    result = torch.where(is_fresh, fresh_pos, result)
    dst.copy_(result)
    return dst


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=["batch_size", "k", "stride_cap_row", "stride_out_row"],
        do_not_specialize_on_alignment=["cap_idx_ptr", "cap_len_ptr", "cur_len_ptr", "out_ptr"],
    )
    def _sm103_mtp_reuse_topk_kernel(
        cap_idx_ptr,
        cap_len_ptr,
        cur_len_ptr,
        out_ptr,
        batch_size,
        k,
        stride_cap_row,
        stride_out_row,
        BLOCK_K: tl.constexpr,
    ):
        """1-launch Triton MTP draft index reuse kernel (appends ``1..draft_len`` fresh tokens).

        Assumes ``cap_idx_ptr`` rows are prefix-packed (all valid ``>= 0`` entries before ``-1``
        padding, which is guaranteed by every SM103 decode top-k selector). Zero host sync,
        CUDA-graph capture safe, power-of-two ``BLOCK_K >= k``.
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        if row >= zero_i64 + batch_size:
            return

        stride_cap_i64 = zero_i64 + stride_cap_row
        stride_out_i64 = zero_i64 + stride_out_row

        offs = tl.arange(0, BLOCK_K)
        in_k = offs < k
        cap_row_base = cap_idx_ptr + row * stride_cap_i64
        out_row_base = out_ptr + row * stride_out_i64

        cap_vals = tl.load(cap_row_base + offs.to(tl.int64), mask=in_k, other=-1)
        filled = tl.sum(tl.where(in_k & (cap_vals >= 0), 1, 0), axis=0)

        cap_len = tl.load(cap_len_ptr + row).to(tl.int32)
        cur_len = tl.load(cur_len_ptr + row).to(tl.int32)
        fresh = tl.minimum(tl.maximum(cur_len - cap_len, 0), k)

        overflow = tl.maximum(filled + fresh - k, 0)
        keep_count = filled - overflow

        src_offs = tl.minimum(offs + overflow, k - 1)
        shifted_vals = tl.load(
            cap_row_base + src_offs.to(tl.int64),
            mask=in_k & (offs < keep_count),
            other=-1,
        )

        is_survivor = offs < keep_count
        is_fresh = (offs >= keep_count) & (offs < keep_count + fresh)
        fresh_val = cap_len + (offs - keep_count)

        res = tl.full([BLOCK_K], -1, dtype=tl.int32)
        res = tl.where(is_survivor, shifted_vals, res)
        res = tl.where(is_fresh, fresh_val.to(tl.int32), res)
        tl.store(out_row_base + offs.to(tl.int64), res, mask=in_k)


def append_fresh_draft_tokens_to_topk(
    captured_indices: torch.Tensor,
    captured_kv_lens: torch.Tensor,
    current_kv_lens: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    prefix_packed: bool = True,
) -> torch.Tensor:
    """Append newly drafted token positions to draft step-0 captured top-k indices.

    Uses 1-launch Triton ``_sm103_mtp_reuse_topk_kernel`` on CUDA when ``prefix_packed=True``
    and ``k <= 4096``, and falls back to exact vectorized :func:`append_fresh_draft_tokens_to_topk_ref`
    on CPU or arbitrary ``k`` / non-prefix-packed inputs.
    """
    batch_size, k = int(captured_indices.shape[0]), int(captured_indices.shape[1])
    device = captured_indices.device
    dst = out if out is not None else torch.empty((batch_size, k), dtype=torch.int32, device=device)
    if batch_size == 0 or k == 0:
        return dst

    if (
        captured_indices.is_cuda
        and _HAS_TRITON
        and prefix_packed
        and k <= 4096
        and captured_indices.stride(-1) == 1
        and dst.stride(-1) == 1
    ):
        assert triton is not None
        block_k = max(64, int(triton.next_power_of_2(k)))
        cap_i32 = (
            captured_indices
            if captured_indices.dtype == torch.int32
            else captured_indices.to(torch.int32)
        )
        cap_len_i32 = captured_kv_lens.to(device=device, dtype=torch.int32).contiguous()
        cur_len_i32 = current_kv_lens.to(device=device, dtype=torch.int32).contiguous()
        _sm103_mtp_reuse_topk_kernel[(batch_size,)](
            cap_i32,
            cap_len_i32,
            cur_len_i32,
            dst,
            batch_size,
            k,
            cap_i32.stride(0),
            dst.stride(0),
            BLOCK_K=block_k,
            num_warps=4 if block_k <= 2048 else 8,
        )
        return dst

    return append_fresh_draft_tokens_to_topk_ref(
        captured_indices,
        captured_kv_lens,
        current_kv_lens,
        out=dst,
    )


__all__ = [
    "ML5_INDEX_TOPK",
    "SM103_AUTO_SINGLE_RADIX_MIN_ROWS",
    "SM103_AUTO_SPLIT_RADIX_MAX_ROWS",
    "SM103_AUTO_SPLIT_RADIX_MIN_ROWS",
    "SM103_DEFAULT_SM_COUNT",
    "SM103_RADIX_TOPK_MAX_COLUMNS",
    "SM103_RADIX_TOPK_MIN_COLUMNS",
    "SM103_SINGLEPASS_11B_MAX_ROWS",
    "SM103_SINGLEPASS_11B_MIN_COLS",
    "SM103_SINGLEPASS_11B_MIN_ROWS",
    "SM103_SPLIT_RADIX_MAX_COLUMNS",
    "SM103_SPLIT_RADIX_MAX_PARTITIONS",
    "SM103_SPLIT_RADIX_MAX_ROWS",
    "SM103_SPLIT_RADIX_MIN_COLUMNS",
    "SM103_TOPK_AUX_MIN_ROWS",
    "CompiledSm103SplitRadix",
    "Sm103DecodeTopkWorkspace",
    "Sm103TopkDispatchDecision",
    "append_fresh_draft_tokens_to_topk",
    "append_fresh_draft_tokens_to_topk_ref",
    "build_lifted_split_radix",
    "choose_zeroskip_decode_topk_splits",
    "compute_split_radix_partitions",
    "ensure_sm103_topk_aux_capacity",
    "ensure_sm103_zeroskip_decode_topk_workspace",
    "get_sm103_b4_topk_mode",
    "gvr_topk_decode_dynamic",
    "gvr_topk_decode_ref",
    "has_zeroskip_decode_topk_workspace_capacity",
    "is_lifted_split_radix_compiled",
    "is_sm103_b4_topk_enabled",
    "is_sm103_zeroskip_decode_topk_enabled",
    "is_sm103_zeroskip_midm_guard_bypassed",
    "is_sm103_zeroskip_midm_guarded",
    "is_zeroskip_decode_topk_compiled",
    "plan_sm103_zeroskip_decode_topk",
    "run_lifted_split_radix_topk_decode",
    "run_sm103_b4_decode_topk",
    "run_sm103_zeroskip_decode_topk",
    "select_sm103_decode_topk_backend",
    "warmup_sm103_b4_topk",
    "warmup_sm103_zeroskip_decode_topk",
]
