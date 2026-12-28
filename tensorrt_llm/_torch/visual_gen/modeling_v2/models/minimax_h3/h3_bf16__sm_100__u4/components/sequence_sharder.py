# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.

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

"""H3 packed-row partitioning for the text refiner and audio-video DiT."""

import math
import os
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ..ops.linear import register_h3_tunable_tactics
from ..ops.ulysses_qkv import (
    H3UlyssesTokenShard,
    clear_active_ulysses_token_shard,
    get_active_ulysses_token_shard,
    is_ulysses_group_token_balance_eligible,
    restore_active_ulysses_token_shard,
    set_active_ulysses_token_shard,
    set_active_ulysses_valid_seq_len,
)
from .dense_attention import PADDED_ATTENTION

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping

# ---------------------------------------------------------------------------
# Online-calibrated heterogeneous Ulysses-4 token-GEMM load balancing
# ---------------------------------------------------------------------------
_HETERO_TOKEN_SUPPORTED_WORLD = 4
# SM100 2-CTA tcgen05 (256-row M-tile) alignment; configurable via TRTLLM_H3_HETERO_TOKEN_TILE
_DEFAULT_HETERO_TILE_ALIGN = 256
# tight tail-rank row alignment eliminating up to 224 empty padding rows on rank W-1; configurable via
# TRTLLM_H3_HETERO_TAIL_ALIGN
_DEFAULT_HETERO_TAIL_ALIGN = 32
# matches deployed slot_m2_2cta_gm19 2-CTA 256-row M-tile; override via TRTLLM_H3_HETERO_SWIGLU_TILE_M
_DEFAULT_SWIGLU_TILE_M = 256
# SwPowerCap coupled thermal/clock feedback damping for uncoupled startup calibration; configurable via
# TRTLLM_H3_HETERO_TOKEN_DAMPING
_DEFAULT_SWPOWERCAP_COUPLE_DAMPING = 0.65
# calibrated damping for in-situ 16-step warmup Phase-A measurements (offloads pacing rank on 6-7%+ nodes like T18
# while avoiding overshoot on 3.7-5.2% T14)
_DEFAULT_CLOSED_LOOP_PHASE_A_DAMPING = 0.70
# strict downward clamp around uniform center (min=9216 = 36x256 tiles for S=37886..37912; blocks empirically
# falsified M=8960 by default)
_DEFAULT_CLOSED_LOOP_PHASE_A_MAX_DELTA_ROWS = 256
# cliff-safe upward clamp (max=9728; avoids 9984 8th-wave VF_BUBBLE_TRAP verified in STEP3A)
_DEFAULT_CLOSED_LOOP_PHASE_A_MAX_DELTA_UP_ROWS = 256
_DEFAULT_CLOSED_LOOP_PHASE_A_DEADBAND_SPREAD_PCT = (
    1.5  # 1.5% closed-loop spread deadband before offloading pacing rank
)
_DEFAULT_DEADBAND_SPREAD_PCT = 1.0  # 1.0% homogeneity deadband
_DEFAULT_DEADBAND_GAIN_PCT = 0.2
_DEFAULT_MAX_IMBALANCE_FRAC = 0.18
_DEFAULT_MIN_ROWS_FLOOR = 7168
_DEFAULT_CALIB_M = 9440
_DEFAULT_CALIB_WARMUP_S = 10.0
_DEFAULT_CALIB_MEASURE_S = 2.0

# Exact MiniMax-H3 Phase-A BF16 GEMM dimensions for steady-state SwPowerCap probing.
_H3_CALIB_K_DIM = 5376
_H3_CALIB_QKV_N = 21504
_H3_CALIB_OUT_K = 7168
_H3_CALIB_FFN_N = 28672
_H3_CALIB_FFN_K = 14336

# Once-per-process calibration cache: (group_name, world_size, dev_idx) -> per_rank_ms | None
_CALIBRATED_PHASE_A_MS_CACHE: dict[tuple[str, int, int], tuple[float, ...] | None] = {}
# Planned schedule cache: (group_name, world_size, dev_idx, seq_len, align, damping, swiglu_tile_m, safe_mode) ->
# rank_rows | None
_PLANNED_TOKEN_ROWS_CACHE: dict[
    tuple[str, int, int, int, int, int, float, int, str], tuple[int, ...] | None
] = {}
# Closed-loop steady-state Phase-A override updated from real in-situ 4-event step timings.
_CLOSED_LOOP_PHASE_A_MS: dict[tuple[str, int, int], tuple[float, ...]] = {}
# Phase-A rollback safe-mode lock: (group_name, world_size, dev_idx) -> "min_spread" | "uniform"
_CLOSED_LOOP_PHASE_A_SAFE_MODE: dict[tuple[str, int, int], str] = {}
# Most recently resolved token partition per group/device (used by closed-loop Phase-A verification).
_LAST_RESOLVED_TOKEN_ROWS: dict[tuple[str, int, int], tuple[int, ...]] = {}
_ENABLED_HETERO_TOKEN_GROUPS: set[tuple[str, int, int]] = set()


def _is_sm100_cuda() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _prefix_offsets(rank_rows: Sequence[int]) -> tuple[int, ...]:
    offs = [0]
    acc = 0
    for m in rank_rows:
        acc += int(m)
        offs.append(acc)
    return tuple(offs)


def _uniform_partition(
    sequence_length: int, world_size: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    pad = _padding_to_multiple(sequence_length, world_size)
    rows = (sequence_length + pad) // world_size
    rank_rows = tuple(rows for _ in range(world_size))
    return rank_rows, _prefix_offsets(rank_rows)


def _resolve_hetero_tile_align(default: int = _DEFAULT_HETERO_TILE_ALIGN) -> int:
    """Resolve configurable token-shard row alignment from ``TRTLLM_H3_HETERO_TOKEN_TILE``."""
    raw = os.environ.get("TRTLLM_H3_HETERO_TOKEN_TILE")
    if raw is None or not raw.strip():
        return int(default)
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring non-integer TRTLLM_H3_HETERO_TOKEN_TILE={raw!r}; "
            f"using default align={default}."
        )
        return int(default)
    if val <= 0:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring non-positive TRTLLM_H3_HETERO_TOKEN_TILE={val}; "
            f"using default align={default}."
        )
        return int(default)
    return val


def _resolve_hetero_token_damping() -> float:
    """Resolve SwPowerCap coupled-feedback damping from ``TRTLLM_H3_HETERO_TOKEN_DAMPING``.

    Defaults to ``0.65`` when ``TRTLLM_H3_HETERO_FMHA`` is enabled (accounting for steady-state
    clock-spread compression once heterogeneous FMHA heads engage under ``SwPowerCap``), and
    ``1.0`` (undamped) when ``TRTLLM_H3_HETERO_FMHA`` is disabled. Clamped to ``(0.0, 1.0]``.
    """
    default = (
        _DEFAULT_SWPOWERCAP_COUPLE_DAMPING
        if _env_enabled("TRTLLM_H3_HETERO_FMHA", default=True)
        else 1.0
    )
    raw = os.environ.get("TRTLLM_H3_HETERO_TOKEN_DAMPING")
    if raw is None or not raw.strip():
        return float(default)
    try:
        val = float(raw.strip())
    except ValueError:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring non-numeric TRTLLM_H3_HETERO_TOKEN_DAMPING={raw!r}; "
            f"using default damping={default}."
        )
        return float(default)
    if not math.isfinite(val) or val <= 0.0:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring invalid TRTLLM_H3_HETERO_TOKEN_DAMPING={val}; "
            f"using default damping={default}."
        )
        return float(default)
    return min(1.0, val)


def _resolve_hetero_tail_align(align: int, default: int = _DEFAULT_HETERO_TAIL_ALIGN) -> int:
    """Resolve trailing-rank row alignment from ``TRTLLM_H3_HETERO_TAIL_ALIGN`` (default 32)."""
    raw = os.environ.get("TRTLLM_H3_HETERO_TAIL_ALIGN")
    if raw is None or not raw.strip():
        val = int(default)
    else:
        try:
            val = int(raw.strip())
        except ValueError:
            logger.warning(
                f"H3HeteroTokenBalance: ignoring non-integer TRTLLM_H3_HETERO_TAIL_ALIGN={raw!r}; "
                f"using default tail_align={default}."
            )
            val = int(default)
    if val <= 0 or val >= align or (align % val) != 0:
        return int(align)
    return int(val)


def _resolve_hetero_swiglu_tile_m(default: int = _DEFAULT_SWIGLU_TILE_M) -> int:
    """Resolve FFN SwiGLU M-tile size from ``TRTLLM_H3_HETERO_SWIGLU_TILE_M`` (default 256)."""
    raw = os.environ.get("TRTLLM_H3_HETERO_SWIGLU_TILE_M")
    if raw is None or not raw.strip():
        return int(default)
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring non-integer TRTLLM_H3_HETERO_SWIGLU_TILE_M={raw!r}; "
            f"using default swiglu_tile_m={default}."
        )
        return int(default)
    if val <= 0:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring non-positive TRTLLM_H3_HETERO_SWIGLU_TILE_M={val}; "
            f"using default swiglu_tile_m={default}."
        )
        return int(default)
    return val


def _phase_a_tile_effective_rows(
    m_rows: int,
    *,
    qkv_tile_m: int = 256,
    swiglu_tile_m: int = _DEFAULT_SWIGLU_TILE_M,
    out_tile_m: int = 256,
    swiglu_tile_blend: float = 0.85,
    qkv_tile_blend: float = 0.85,
) -> float:
    """FLOP-weighted effective Phase-A row cost accounting for SM100 MMA tile quantization.

    Strictly non-decreasing in ``m_rows``, guaranteeing exact global minimax optimality
    under greedy water-filling over tile counts.
    """
    m = float(m_rows)
    qkv_ceil = float(((m_rows + qkv_tile_m - 1) // qkv_tile_m) * qkv_tile_m)
    swi_ceil = float(((m_rows + swiglu_tile_m - 1) // swiglu_tile_m) * swiglu_tile_m)
    out_ceil = float(((m_rows + out_tile_m - 1) // out_tile_m) * out_tile_m)

    qkv_eff = qkv_tile_blend * qkv_ceil + (1.0 - qkv_tile_blend) * m
    swi_eff = swiglu_tile_blend * swi_ceil + (1.0 - swiglu_tile_blend) * m
    out_eff = 0.50 * out_ceil + 0.50 * m
    return 0.2899 * qkv_eff + 0.0966 * out_eff + 0.3865 * swi_eff + 0.1933 * m + 0.0337 * m


def plan_hetero_token_rows(
    sequence_length: int,
    world_size: int,
    per_rank_ms: Sequence[float],
    *,
    align: int = _DEFAULT_HETERO_TILE_ALIGN,
    tail_align: int = _DEFAULT_HETERO_TAIL_ALIGN,
    damping: float = _DEFAULT_SWPOWERCAP_COUPLE_DAMPING,
    max_imbalance_frac: float = _DEFAULT_MAX_IMBALANCE_FRAC,
    min_rows_floor: int = _DEFAULT_MIN_ROWS_FLOOR,
    max_rows_cap: int | None = None,
    deadband_spread_pct: float = _DEFAULT_DEADBAND_SPREAD_PCT,
    deadband_gain_pct: float = _DEFAULT_DEADBAND_GAIN_PCT,
    swiglu_tile_m: int = _DEFAULT_SWIGLU_TILE_M,
) -> tuple[tuple[int, ...], dict[str, float | int | str | bool]]:
    """Solve for optimal tile-aligned per-rank token rows ``(M_0, ..., M_{W-1})``.

    Uses exact greedy minimax water-filling over ``align``-row tiles (``align=256`` by default
    for SM100 2-CTA ``tcgen05`` tile alignment; override via ``TRTLLM_H3_HETERO_TOKEN_TILE``)
    with ``SwPowerCap`` coupled-feedback damping (``damping=0.65`` by default when
    ``hetero_fmha`` is active, clamped to ``(0.0, 1.0]``) and a 1.0% raw-spread homogeneity
    deadband so homogeneous nodes stay on exact uniform sharding.
    """
    if len(per_rank_ms) != world_size:
        raise ValueError(f"Expected {world_size} rank timings, got {len(per_rank_ms)}.")
    if any(t <= 0.0 or not math.isfinite(t) for t in per_rank_ms):
        raise ValueError(f"Invalid per_rank_ms: {per_rank_ms}")
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}.")
    d = float(damping)
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError(f"damping must be finite and > 0, got {damping}.")
    d = min(1.0, d)

    unif_s_padded = ((sequence_length + world_size - 1) // world_size) * world_size
    m_unif_ref = unif_s_padded // world_size
    eff_tail_align = (
        int(tail_align)
        if (tail_align > 0 and tail_align < align and (align % tail_align) == 0)
        else int(align)
    )
    s_pad_align = ((sequence_length + align - 1) // align) * align
    s_padded = ((sequence_length + eff_tail_align - 1) // eff_tail_align) * eff_tail_align
    tail_trim = s_pad_align - s_padded
    total_tiles = s_pad_align // align
    if total_tiles < world_size or sequence_length < world_size * align:
        rows = tuple(m_unif_ref for _ in range(world_size))
        return rows, {
            "align": align,
            "swiglu_tile_m": int(swiglu_tile_m),
            "damping": round(d, 4),
            "s_padded": unif_s_padded,
            "spread_pct": 0.0,
            "predicted_gain_pct": 0.0,
            "used_uniform_fallback": True,
            "reason": "sequence_too_short",
        }

    mean_ms = sum(per_rank_ms) / world_size
    spread_pct = ((max(per_rank_ms) - min(per_rank_ms)) / mean_ms) * 100.0
    eff_ms = [mean_ms + d * (float(t) - mean_ms) for t in per_rank_ms]

    base_eff = _phase_a_tile_effective_rows(m_unif_ref, swiglu_tile_m=swiglu_tile_m)

    def rank_cost(r: int, m_rows: int) -> float:
        cand_eff = _phase_a_tile_effective_rows(m_rows, swiglu_tile_m=swiglu_tile_m)
        return (cand_eff / base_eff) * eff_ms[r]

    unif_max_cost = max(rank_cost(r, m_unif_ref) for r in range(world_size))

    if spread_pct < deadband_spread_pct:
        rows = tuple(m_unif_ref for _ in range(world_size))
        return rows, {
            "align": align,
            "swiglu_tile_m": int(swiglu_tile_m),
            "damping": round(d, 4),
            "s_padded": unif_s_padded,
            "spread_pct": round(spread_pct, 4),
            "predicted_gain_pct": 0.0,
            "used_uniform_fallback": True,
            "reason": "homogeneous_deadband",
        }

    mean_rows = s_padded / world_size
    lo_rows = int(math.floor(mean_rows * (1.0 - max_imbalance_frac)))
    hi_rows = int(math.ceil(mean_rows * (1.0 + max_imbalance_frac)))
    if mean_rows >= min_rows_floor + align:
        lo_rows = max(lo_rows, min_rows_floor)
    if max_rows_cap is not None and mean_rows <= max_rows_cap:
        hi_rows = min(hi_rows, max_rows_cap)

    r_tail = (
        min(range(world_size), key=lambda r: (round(float(per_rank_ms[r]), 9), r))
        if tail_trim > 0
        else (world_size - 1)
    )
    tail_rem = (align - tail_trim) if tail_trim > 0 else 0

    def _rows_for_rank(r: int, t: int) -> int:
        return (t * align - tail_trim) if (r == r_tail) else (t * align)

    min_tiles_per_rank: list[int] = []
    max_tiles_per_rank: list[int] = []
    for r in range(world_size):
        trim_r = tail_trim if (r == r_tail) else 0
        hi_rows_r = (hi_rows + tail_rem) if (r == r_tail and tail_rem > 0) else hi_rows
        min_t = max(1, (lo_rows + trim_r + align - 1) // align)
        max_t = max(min_t, (hi_rows_r + trim_r) // align)
        min_tiles_per_rank.append(min_t)
        max_tiles_per_rank.append(max_t)
    while sum(min_tiles_per_rank) > total_tiles:
        reducible = [r for r in range(world_size) if min_tiles_per_rank[r] > 1]
        if not reducible:
            break
        r_hi = max(reducible, key=lambda r: (min_tiles_per_rank[r], r))
        min_tiles_per_rank[r_hi] -= 1
    while sum(max_tiles_per_rank) < total_tiles:
        r_lo = min(range(world_size), key=lambda r: (_rows_for_rank(r, max_tiles_per_rank[r]), r))
        max_tiles_per_rank[r_lo] += 1

    tiles = list(min_tiles_per_rank)
    remaining = total_tiles - sum(tiles)

    for _ in range(remaining):
        best_r = -1
        best_key: tuple[float, float, float, int, int] | None = None
        for r in range(world_size):
            if tiles[r] >= max_tiles_per_rank[r]:
                continue
            cand_m = _rows_for_rank(r, tiles[r] + 1)
            c_next = rank_cost(r, cand_m)
            lin_next = (float(cand_m) / float(m_unif_ref)) * eff_ms[r]
            pref_mult = 512 if (align >= 256 and swiglu_tile_m >= 512) else 256
            not_pref_tile = 0 if (cand_m % pref_mult == 0) else 1
            # Deterministic speed-ordered tie-breaker: faster rank (smaller per_rank_ms) wins extra tile first.
            key = (
                round(c_next, 9),
                round(float(per_rank_ms[r]), 9),
                round(lin_next, 9),
                not_pref_tile,
                r,
            )
            if best_key is None or key < best_key:
                best_key = key
                best_r = r
        assert best_r >= 0
        tiles[best_r] += 1

    # Rank-invariant SM100 M-shape wave-cliff 1-tile pairwise swap polish (high-skew >7% only).
    if align == 256 and world_size == 4 and spread_pct > 7.0 and max_imbalance_frac > 0.12:

        def _cliff_cost(r_idx: int, t_val: int) -> float:
            m_val = _rows_for_rank(r_idx, t_val)
            mult = _V13_SM100_M_EFFICIENCY_FACTOR.get(m_val, 1.0)
            return rank_cost(r_idx, m_val) * mult

        def _state_obj(t_vec: list[int]) -> tuple[float, float, tuple[int, ...]]:
            cs = [_cliff_cost(r_idx, t_vec[r_idx]) for r_idx in range(world_size)]
            # Rank-invariant tie-break using sorted (per_rank_ms, m_val) instead of raw rank index order.
            sig = tuple(
                _rows_for_rank(r_idx, t_vec[r_idx])
                for r_idx in sorted(
                    range(world_size), key=lambda k: (round(float(per_rank_ms[k]), 9), k)
                )
            )
            return (round(max(cs), 9), round(sum(cs), 9), sig)

        for _ in range(8):
            cur_obj = _state_obj(tiles)
            best_swap: tuple[int, int] | None = None
            best_obj = cur_obj
            for r_from in range(world_size):
                if tiles[r_from] <= min_tiles_per_rank[r_from]:
                    continue
                for r_to in range(world_size):
                    if r_to == r_from or tiles[r_to] >= max_tiles_per_rank[r_to]:
                        continue
                    cand_t = list(tiles)
                    cand_t[r_from] -= 1
                    cand_t[r_to] += 1
                    cand_obj = _state_obj(cand_t)
                    if cand_obj < best_obj:
                        best_obj = cand_obj
                        best_swap = (r_from, r_to)
            if best_swap is None:
                break
            tiles[best_swap[0]] -= 1
            tiles[best_swap[1]] += 1

    rows = tuple(_rows_for_rank(r, tiles[r]) for r in range(world_size))
    cand_max_cost = max(rank_cost(r, rows[r]) for r in range(world_size))
    predicted_gain_pct = ((unif_max_cost - cand_max_cost) / max(unif_max_cost, 1e-12)) * 100.0

    if predicted_gain_pct < deadband_gain_pct or len(set(rows)) == 1:
        rows = tuple(m_unif_ref for _ in range(world_size))
        return rows, {
            "align": align,
            "swiglu_tile_m": int(swiglu_tile_m),
            "damping": round(d, 4),
            "s_padded": unif_s_padded,
            "spread_pct": round(spread_pct, 4),
            "predicted_gain_pct": round(predicted_gain_pct, 4),
            "used_uniform_fallback": True,
            "reason": "gain_below_deadband",
        }

    return rows, {
        "align": align,
        "tail_align": eff_tail_align,
        "swiglu_tile_m": int(swiglu_tile_m),
        "damping": round(d, 4),
        "s_padded": s_padded,
        "spread_pct": round(spread_pct, 4),
        "unif_max_cost_ms": round(unif_max_cost, 6),
        "cand_max_cost_ms": round(cand_max_cost, 6),
        "predicted_gain_pct": round(predicted_gain_pct, 4),
        "used_uniform_fallback": False,
        "reason": "minimax_solved",
    }


def _parse_explicit_rank_rows(
    raw: str, *, sequence_length: int, world_size: int
) -> tuple[int, ...] | None:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != world_size:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring TRTLLM_H3_HETERO_TOKEN_ROWS={raw!r} "
            f"(expected {world_size} integers)."
        )
        return None
    try:
        rows = tuple(int(p) for p in parts)
    except ValueError:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring non-integer TRTLLM_H3_HETERO_TOKEN_ROWS={raw!r}."
        )
        return None
    if any(r <= 0 for r in rows) or sum(rows) < sequence_length:
        logger.warning(
            f"H3HeteroTokenBalance: ignoring invalid TRTLLM_H3_HETERO_TOKEN_ROWS={rows} "
            f"for sequence_length={sequence_length}."
        )
        return None
    return rows


def _calibrate_rank_phase_a_ms(
    sharder: "H3SequenceSharder", device: torch.device
) -> tuple[float, ...] | None:
    """Measure per-rank steady-state BF16 Phase-A GEMM speed once per process.

    Runs simultaneous zero-barrier BF16 Tensor Core saturation matching MiniMax-H3's
    Phase-A GEMM mix (QKV, out_proj, gate_up, down_proj) so each GPU settles at its true
    SwPowerCap operating clock. Barriers sit strictly outside ``try/except`` to guarantee
    deadlock-free fallback on any single-rank failure.
    """
    group = sharder.group
    group_name = sharder.group_name
    if (
        group is None
        or not group_name
        or device.type != "cuda"
        or not dist.is_available()
        or not dist.is_initialized()
    ):
        return None

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cache_key = (group_name, sharder.size, dev_idx)
    if cache_key in _CALIBRATED_PHASE_A_MS_CACHE:
        return _CALIBRATED_PHASE_A_MS_CACHE[cache_key]

    m_cal = int(os.environ.get("TRTLLM_H3_HETERO_TOKEN_CALIB_M", str(_DEFAULT_CALIB_M)))
    warmup_s = float(
        os.environ.get(
            "TRTLLM_H3_HETERO_TOKEN_WARMUP_S",
            os.environ.get("TRTLLM_H3_HETERO_THERMAL_PREWARM_S", str(_DEFAULT_CALIB_WARMUP_S)),
        )
    )
    measure_s = float(
        os.environ.get("TRTLLM_H3_HETERO_TOKEN_MEASURE_S", str(_DEFAULT_CALIB_MEASURE_S))
    )
    batch_calls = 4
    batch_times_ms: list[float] = []
    local_err: str | None = None

    dist.barrier(group=group)
    try:
        with torch.cuda.device(device), torch.no_grad():
            x = torch.randn((m_cal, _H3_CALIB_K_DIM), dtype=torch.bfloat16, device=device) * 0.25
            w_gu_t = (
                torch.randn((_H3_CALIB_K_DIM, _H3_CALIB_FFN_N), dtype=torch.bfloat16, device=device)
                * 0.02
            )
            w_qkv_t = w_gu_t[:, :_H3_CALIB_QKV_N]
            x_ff = torch.randn((m_cal, _H3_CALIB_FFN_K), dtype=torch.bfloat16, device=device) * 0.25
            x_out = x_ff[:, :_H3_CALIB_OUT_K]
            w_down_t = (
                torch.randn((_H3_CALIB_FFN_K, _H3_CALIB_K_DIM), dtype=torch.bfloat16, device=device)
                * 0.02
            )
            w_out_t = w_down_t[:_H3_CALIB_OUT_K, :]

            o_gu = torch.empty((m_cal, _H3_CALIB_FFN_N), dtype=torch.bfloat16, device=device)
            o_qkv = o_gu[:, :_H3_CALIB_QKV_N]
            o_k = torch.empty((m_cal, _H3_CALIB_K_DIM), dtype=torch.bfloat16, device=device)

            def _run_probe(
                x=x,
                w_qkv_t=w_qkv_t,
                o_qkv=o_qkv,
                x_out=x_out,
                w_out_t=w_out_t,
                o_k=o_k,
                w_gu_t=w_gu_t,
                o_gu=o_gu,
                x_ff=x_ff,
                w_down_t=w_down_t,
            ) -> None:
                torch.mm(x, w_qkv_t, out=o_qkv)
                torch.mm(x_out, w_out_t, out=o_k)
                torch.mm(x, w_gu_t, out=o_gu)
                torch.mm(x_ff, w_down_t, out=o_k)

            # Prime cuBLASLt handles before starting the thermal-settling clock.
            for _ in range(3):
                _run_probe()
            torch.cuda.synchronize(device)

            # 2-slot CUDA event ring keeps GPU at 100% continuous ~1000W duty cycle while
            # tracking true GPU wall-clock burn time (prevents async queue backlog overflow).
            if warmup_s > 0.0:
                ev_ring = [torch.cuda.Event(), torch.cuda.Event()]
                slot = 0
                _run_probe()
                ev_ring[0].record()
                t_warm = time.perf_counter()
                while time.perf_counter() - t_warm < warmup_s:
                    next_slot = 1 - slot
                    _run_probe()
                    ev_ring[next_slot].record()
                    ev_ring[slot].synchronize()
                    slot = next_slot
                ev_ring[slot].synchronize()

            t0 = time.perf_counter()
            while time.perf_counter() - t0 < measure_s or len(batch_times_ms) < 8:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(batch_calls):
                    _run_probe()
                ev1.record()
                ev1.synchronize()
                batch_times_ms.append(ev0.elapsed_time(ev1) / batch_calls)

            del _run_probe
            del x, w_gu_t, w_qkv_t, x_ff, x_out, w_down_t, w_out_t, o_gu, o_qkv, o_k
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        local_err = str(exc)

    steady_batches = (
        batch_times_ms[len(batch_times_ms) // 4 :] if len(batch_times_ms) >= 4 else batch_times_ms
    )
    local_med_ms = (
        float(statistics.median(steady_batches)) if (local_err is None and steady_batches) else -1.0
    )
    dist.barrier(group=group)
    gathered_ms: list[float] = [0.0] * sharder.size
    dist.all_gather_object(gathered_ms, local_med_ms, group=group)
    if any(t <= 0.0 or not math.isfinite(t) for t in gathered_ms):
        if sharder.rank == 0 or local_err is not None:
            logger.warning(
                f"H3HeteroTokenBalance: calibration failed on >=1 rank "
                f"(local_err={local_err!r}); falling back to uniform sharding."
            )
        _CALIBRATED_PHASE_A_MS_CACHE[cache_key] = None
        return None

    result = tuple(float(t) for t in gathered_ms)
    _CALIBRATED_PHASE_A_MS_CACHE[cache_key] = result
    if sharder.rank == 0:
        mean_ms = sum(result) / len(result)
        spread_pct = ((max(result) - min(result)) / mean_ms) * 100.0
        logger.info(
            f"H3HeteroTokenBalance: calibrated Phase-A speeds at M={m_cal}: "
            f"per_rank_ms={[round(v, 4) for v in result]} (spread={spread_pct:.2f}%)."
        )
    return result


def seed_calibrated_phase_a_ms(
    group_name: str,
    world_size: int,
    device: torch.device,
    per_rank_ms: Sequence[float],
    *,
    rank: int = 0,
    m_cal: int = _DEFAULT_CALIB_M,
) -> tuple[float, ...] | None:
    """Populate the Phase-A GEMM calibration cache from unified thermal-settling calibration."""
    if not group_name or world_size <= 0 or len(per_rank_ms) != world_size:
        return None
    vals = tuple(float(t) for t in per_rank_ms)
    if any(t <= 0.0 or not math.isfinite(t) for t in vals):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cache_key = (group_name, int(world_size), int(dev_idx))
    _ENABLED_HETERO_TOKEN_GROUPS.add(cache_key)
    _CALIBRATED_PHASE_A_MS_CACHE[cache_key] = vals
    if rank == 0:
        mean_ms = sum(vals) / len(vals)
        spread_pct = ((max(vals) - min(vals)) / mean_ms) * 100.0
        logger.info(
            f"H3HeteroTokenBalance: seeded steady-state Phase-A speeds at M={m_cal} "
            f"from unified thermal calibration: per_rank_ms={[round(v, 4) for v in vals]} "
            f"(spread={spread_pct:.2f}%)."
        )
    return vals


def reset_hetero_token_balance_cache() -> None:
    """Clear cached Phase-A calibration timings, closed-loop overrides, and planned schedules."""
    _CALIBRATED_PHASE_A_MS_CACHE.clear()
    _PLANNED_TOKEN_ROWS_CACHE.clear()
    _CLOSED_LOOP_PHASE_A_MS.clear()
    _CLOSED_LOOP_PHASE_A_SAFE_MODE.clear()
    _LAST_RESOLVED_TOKEN_ROWS.clear()
    _ENABLED_HETERO_TOKEN_GROUPS.clear()


_V10_PREWARM_M_SHAPES: tuple[int, ...] = (
    7680,
    7936,
    7968,
    8192,
    8224,
    8448,
    8480,
    8704,
    8736,
    8960,
    8992,
    9216,
    9248,
    9472,
    9504,
    9728,
    9760,
    9984,
    10016,
    10240,
    10272,
    10496,
    10528,
)

_V10_SPREAD_ADAPTIVE_MIN_FLOOR = 8192

# Empirically measured rank-invariant SM100 Phase-A (to_out + ffn_down) M-shape wave-cliff
# efficiency multipliers relative to smooth linear scaling (screen-v13-ablation-005 on GB200):
#   8192 (32x256): -157.5 us ffn_down sweet spot (0.945x)
#   8448 / 8704 / 8960 (33..35x256): +9.6%..+12.5% wave cliffs (slower than 8192 / 9216)
#   10016 (39x256+32): +87 us to_out cliff (slower than 9984 / 10240 / 10272)
# Active only in high-skew (>7% spread) 256-tile swap polish; low-skew nodes (<=7%) are untouched.
_V13_SM100_M_EFFICIENCY_FACTOR: dict[int, float] = {
    8192: 0.945,
    8448: 1.035,
    8704: 1.020,
    8960: 1.050,
    10016: 1.045,
}


def _resolve_closed_loop_phase_a_damping(per_rank_ms: Sequence[float] | None) -> float:
    """Spread-adaptive closed-loop Phase-A damping: 0.70 for <=7% skew, ramping to 1.00 by 19%."""
    raw_cl_damp = os.environ.get("TRTLLM_H3_CLOSED_LOOP_PHASE_A_DAMPING", "").strip()
    if raw_cl_damp:
        return float(raw_cl_damp)
    if os.environ.get("TRTLLM_H3_HETERO_TOKEN_DAMPING"):
        return _resolve_hetero_token_damping()
    if (
        per_rank_ms is None
        or len(per_rank_ms) == 0
        or not all(math.isfinite(float(t)) and float(t) > 0.0 for t in per_rank_ms)
    ):
        return _DEFAULT_CLOSED_LOOP_PHASE_A_DAMPING
    t_min = min(float(t) for t in per_rank_ms)
    t_max = max(float(t) for t in per_rank_ms)
    spread_pct = ((t_max - t_min) / max(t_min, 1e-12)) * 100.0
    if spread_pct <= 7.0:
        return _DEFAULT_CLOSED_LOOP_PHASE_A_DAMPING
    return min(1.0, round(_DEFAULT_CLOSED_LOOP_PHASE_A_DAMPING + 0.025 * (spread_pct - 7.0), 4))


def _prewarm_m_shapes() -> tuple[int, ...]:
    return _V10_PREWARM_M_SHAPES


def _resolve_closed_loop_phase_a_bounds(
    sequence_length: int,
    world_size: int,
    align: int,
    per_rank_ms: Sequence[float] | None,
) -> tuple[int, int, float]:
    """Compute spread-adaptive ``(eff_min_floor, eff_max_cap, max_imbalance_frac)``."""
    s_pad_align = ((int(sequence_length) + int(align) - 1) // int(align)) * int(align)
    m_center = ((s_pad_align // int(world_size)) // int(align)) * int(align)

    spread_pct = 0.0
    if (
        per_rank_ms is not None
        and len(per_rank_ms) == int(world_size)
        and all(math.isfinite(float(t)) and float(t) > 0.0 for t in per_rank_ms)
    ):
        t_min = min(float(t) for t in per_rank_ms)
        t_max = max(float(t) for t in per_rank_ms)
        spread_pct = ((t_max - t_min) / max(t_min, 1e-12)) * 100.0

    raw_down = os.environ.get("TRTLLM_H3_CLOSED_LOOP_PHASE_A_MAX_DELTA_DOWN_ROWS", "").strip()
    raw_up = os.environ.get("TRTLLM_H3_CLOSED_LOOP_PHASE_A_MAX_DELTA_UP_ROWS", "").strip()
    raw_imbal = os.environ.get("TRTLLM_H3_HETERO_TOKEN_MAX_IMBALANCE_FRAC", "").strip()

    if spread_pct <= 7.0:
        default_down = 256
        default_up = 256
        default_imbal = 0.12
    else:
        steps = min(5, max(1, int(math.ceil((spread_pct - 5.0) / 4.0))))
        default_down = min(1280, steps * 256)
        default_up = min(768, max(256, (steps - 1) * 256))
        default_imbal = 0.18

    max_delta_down = int(raw_down) if raw_down else default_down
    max_delta_up = int(raw_up) if raw_up else default_up
    max_imbalance_frac = float(raw_imbal) if raw_imbal else default_imbal

    min_floor_guard = _DEFAULT_MIN_ROWS_FLOOR if raw_down else _V10_SPREAD_ADAPTIVE_MIN_FLOOR
    eff_min_floor = max(min_floor_guard, m_center - max_delta_down)
    eff_max_cap = m_center + max_delta_up
    return eff_min_floor, eff_max_cap, max_imbalance_frac


def compute_safe_phase_a_fallback_rows(
    sequence_length: int,
    world_size: int,
    per_rank_ms: Sequence[float] | None,
    *,
    align: int = _DEFAULT_HETERO_TILE_ALIGN,
    tail_align: int = _DEFAULT_HETERO_TAIL_ALIGN,
    prev_rows: Sequence[int] | None = None,
) -> tuple[tuple[int, ...], str]:
    """Return rank-invariant ``(safe_rank_rows, reason)`` for synchronous Phase-A rollback."""
    unif_rows, _ = _uniform_partition(sequence_length, world_size)
    if align <= 0 or world_size <= 0 or sequence_length < world_size * align:
        return unif_rows, "strict_uniform"
    if prev_rows is not None and len(prev_rows) == world_size:
        if (max(int(r) for r in prev_rows) - min(int(r) for r in prev_rows)) <= align:
            return unif_rows, "strict_uniform"
    eff_tail_align = (
        int(tail_align)
        if (tail_align > 0 and tail_align < align and (align % tail_align) == 0)
        else int(align)
    )
    s_pad_align = ((sequence_length + align - 1) // align) * align
    s_pad_tail = ((sequence_length + eff_tail_align - 1) // eff_tail_align) * eff_tail_align
    tail_trim = s_pad_align - s_pad_tail
    total_tiles = s_pad_align // align
    q, rem = divmod(total_tiles, world_size)
    if (
        per_rank_ms is not None
        and len(per_rank_ms) == world_size
        and all(math.isfinite(float(t)) and float(t) > 0.0 for t in per_rank_ms)
    ):
        order = sorted(range(world_size), key=lambda r: (round(float(per_rank_ms[r]), 9), r))
    else:
        order = list(range(world_size))
    if rem == 0:
        if tail_trim > 0:
            r_trim = order[-1]
            rows_eq = tuple(
                (q * align - tail_trim) if (r == r_trim) else (q * align) for r in range(world_size)
            )
        else:
            rows_eq = tuple(q * align for _ in range(world_size))
        return rows_eq, "uniform_tile_aligned"
    tiles = [q] * world_size
    if tail_trim > 0:
        r_trim = order[0]
        tiles[r_trim] += 1
        for r in order[1:rem]:
            tiles[r] += 1
        rows_out = tuple(
            (tiles[r] * align - tail_trim) if (r == r_trim) else (tiles[r] * align)
            for r in range(world_size)
        )
    else:
        for r in order[:rem]:
            tiles[r] += 1
        rows_out = tuple(tiles[r] * align for r in range(world_size))
    return rows_out, "min_spread_tile_aligned"


def preview_closed_loop_phase_a_rows(
    sequence_length: int,
    world_size: int,
    per_rank_ms: Sequence[float],
) -> tuple[tuple[int, ...], dict]:
    """Deterministically preview closed-loop Phase-A rows under deployed spread-adaptive bounds."""
    align = _resolve_hetero_tile_align(_DEFAULT_HETERO_TILE_ALIGN)
    tail_align = _resolve_hetero_tail_align(align, _DEFAULT_HETERO_TAIL_ALIGN)
    swiglu_tile_m = _resolve_hetero_swiglu_tile_m(_DEFAULT_SWIGLU_TILE_M)
    damping = _resolve_closed_loop_phase_a_damping(per_rank_ms)
    eff_min_floor, eff_max_cap, max_imbalance_frac = _resolve_closed_loop_phase_a_bounds(
        int(sequence_length),
        int(world_size),
        align,
        per_rank_ms,
    )
    deadband_spread = float(
        os.environ.get(
            "TRTLLM_H3_HETERO_TOKEN_DEADBAND_PCT",
            str(_DEFAULT_CLOSED_LOOP_PHASE_A_DEADBAND_SPREAD_PCT),
        )
    )
    deadband_gain = float(
        os.environ.get(
            "TRTLLM_H3_HETERO_TOKEN_GAIN_MIN_PCT",
            str(_DEFAULT_DEADBAND_GAIN_PCT),
        )
    )
    return plan_hetero_token_rows(
        int(sequence_length),
        int(world_size),
        per_rank_ms,
        align=align,
        tail_align=tail_align,
        damping=damping,
        min_rows_floor=eff_min_floor,
        max_rows_cap=eff_max_cap,
        max_imbalance_frac=max_imbalance_frac,
        deadband_spread_pct=deadband_spread,
        deadband_gain_pct=deadband_gain,
        swiglu_tile_m=swiglu_tile_m,
    )


def update_closed_loop_phase_a_ms(
    group_name: str,
    world_size: int,
    device: torch.device,
    per_rank_ms: Sequence[float],
    *,
    rank: int = 0,
) -> tuple[float, ...] | None:
    """Install closed-loop steady-state Phase-A per-rank timing override for future token plans.

    Invalidates ``_PLANNED_TOKEN_ROWS_CACHE`` entries for ``(group_name, world_size, dev_idx)``
    so subsequent requests use the refined Phase-A speed ratios with calibrated damping
    (default ``0.70``) and strict ``+-256`` row clamping around the uniform tile center
    (``[9216, 9728]`` at ``S=37886..37912``, blocking both ``M=8960`` and the ``M=9984`` cliff).
    """
    if not group_name or world_size <= 0 or len(per_rank_ms) != world_size:
        return None
    vals = tuple(float(t) for t in per_rank_ms)
    if any(t <= 0.0 or not math.isfinite(t) for t in vals):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cache_key = (group_name, int(world_size), int(dev_idx))
    _ENABLED_HETERO_TOKEN_GROUPS.add(cache_key)
    _CLOSED_LOOP_PHASE_A_MS[cache_key] = vals
    _CALIBRATED_PHASE_A_MS_CACHE[cache_key] = vals
    for plan_key in [entry for entry in _PLANNED_TOKEN_ROWS_CACHE if entry[:3] == cache_key]:
        _PLANNED_TOKEN_ROWS_CACHE.pop(plan_key, None)
    if _is_sm100_cuda():
        for m_pre in _prewarm_m_shapes():
            try:
                register_h3_tunable_tactics(m_pre)
            except Exception:
                pass
    if rank == 0:
        mean_ms = sum(vals) / len(vals)
        spread_pct = ((max(vals) - min(vals)) / mean_ms) * 100.0
        logger.info(
            f"H3HeteroTokenBalance[closed_loop]: updated Phase-A steady-state speeds: "
            f"per_rank_ms={[round(v, 4) for v in vals]} (spread={spread_pct:.2f}%)."
        )
    return vals


def rollback_closed_loop_phase_a_ms(
    group_name: str,
    world_size: int,
    device: torch.device,
    *,
    fallback_mode: str = "min_spread",
    fallback_per_rank_ms: Sequence[float] | None = None,
    rank: int = 0,
    reason: str = "",
) -> str | None:
    """Roll back Phase-A token sharding to a verified safer fallback and lock against oscillation.

    ``fallback_mode`` selects ``"min_spread"`` (uniform ``9472`` on 148-tile prompts and single-tile
    shifted ``(9728,9472,9472,9472)`` on 149-tile prompts) or ``"uniform"`` (strict uniform).
    """
    if not group_name or world_size <= 0:
        return None
    mode = str(fallback_mode).strip().lower()
    if mode not in ("min_spread", "uniform"):
        mode = "min_spread"
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cache_key = (group_name, int(world_size), int(dev_idx))
    _CLOSED_LOOP_PHASE_A_SAFE_MODE[cache_key] = mode
    if (
        fallback_per_rank_ms is not None
        and len(fallback_per_rank_ms) == world_size
        and all(math.isfinite(float(t)) and float(t) > 0.0 for t in fallback_per_rank_ms)
    ):
        vals = tuple(float(t) for t in fallback_per_rank_ms)
        _CLOSED_LOOP_PHASE_A_MS[cache_key] = vals
        _CALIBRATED_PHASE_A_MS_CACHE[cache_key] = vals
    for pk in [k for k in _PLANNED_TOKEN_ROWS_CACHE if k[:3] == cache_key]:
        _PLANNED_TOKEN_ROWS_CACHE.pop(pk, None)
    if rank == 0:
        logger.info(
            f"H3HeteroTokenBalance[rollback]: locked Phase-A safe_mode={mode!r}"
            + (f" ({reason})" if reason else "")
            + "."
        )
    return mode


def get_closed_loop_phase_a_ms(
    group_name: str,
    world_size: int,
    device: torch.device,
) -> tuple[float, ...] | None:
    """Return active closed-loop Phase-A timing override if installed."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return _CLOSED_LOOP_PHASE_A_MS.get((group_name, int(world_size), int(dev_idx)))


def get_closed_loop_phase_a_safe_mode(
    group_name: str,
    world_size: int,
    device: torch.device,
) -> str | None:
    """Return active Phase-A rollback safe mode (``'min_spread'`` or ``'uniform'``) if locked."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return _CLOSED_LOOP_PHASE_A_SAFE_MODE.get((group_name, int(world_size), int(dev_idx)))


def get_last_resolved_token_rows(
    group_name: str,
    world_size: int,
    device: torch.device,
) -> tuple[int, ...] | None:
    """Return the most recently resolved token row partition for ``(group_name, world_size, dev)``."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return _LAST_RESOLVED_TOKEN_ROWS.get((group_name, int(world_size), int(dev_idx)))


def prewarm_hetero_token_balance(transformer: Any) -> tuple[float, ...] | None:
    """Run one-time steady-state Phase-A calibration outside request timing (at load/compile)."""
    if not _env_enabled("TRTLLM_H3_HETERO_TOKEN_BALANCE", default=True):
        return None
    if os.environ.get("TRTLLM_H3_HETERO_TOKEN_ROWS"):
        return None
    sharder = getattr(transformer, "sharder", None)
    if not isinstance(sharder, H3SequenceSharder):
        model_cfg = getattr(transformer, "model_config", None)
        vgm = getattr(model_cfg, "visual_gen_mapping", None)
        if vgm is None:
            vgm = getattr(transformer, "visual_gen_mapping", None)
        if vgm is None:
            return None
        cfg = getattr(transformer, "config", None)
        num_heads = int(getattr(cfg, "num_attention_heads", 56))
        sharder = H3SequenceSharder(vgm, num_attention_heads=num_heads)
    if (
        sharder.size != _HETERO_TOKEN_SUPPORTED_WORLD
        or sharder.ulysses_size != _HETERO_TOKEN_SUPPORTED_WORLD
        or sharder.ring_size != 1
        or sharder.group is None
        or not sharder.group_name
    ):
        return None
    if not is_ulysses_group_token_balance_eligible(sharder.group_name):
        return None
    if not _is_sm100_cuda():
        return None
    try:
        param = next(transformer.parameters(), None)
        device = (
            param.device
            if param is not None and param.device.type == "cuda"
            else torch.device("cuda", torch.cuda.current_device())
        )
    except Exception:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type != "cuda":
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    _ENABLED_HETERO_TOKEN_GROUPS.add((sharder.group_name, int(sharder.size), int(dev_idx)))
    for m_pre in _prewarm_m_shapes():
        try:
            register_h3_tunable_tactics(m_pre)
        except Exception:  # noqa: BLE001
            pass
    return _calibrate_rank_phase_a_ms(sharder, device)


def _resolve_dit_token_partition(
    *,
    sharder: "H3SequenceSharder",
    sequence_length: int,
    batch_size: int,
    device: torch.device,
    supports_key_padding_mask: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], bool]:
    """Return ``(rank_rows, rank_offsets, is_uneven)`` for DiT sequence sharding.

    Automatically falls back to exact uniform partitioning when:
      - ``TRTLLM_H3_HETERO_TOKEN_BALANCE=0``,
      - ``ulysses_size != 4`` or ``ring_size != 1`` or ``batch_size != 1``,
      - attention backend cannot honour trailing padding (``not supports_key_padding_mask``),
      - group opted out (e.g., async Ulysses or fused-QKV inner attention),
      - sequence is too short for tile-aligned sharding, or
      - measured inter-rank timing spread is below the 1.0% homogeneity deadband.
    """
    unif_rows, unif_offs = _uniform_partition(sequence_length, sharder.size)
    if (
        not _env_enabled("TRTLLM_H3_HETERO_TOKEN_BALANCE", default=True)
        or sharder.size != _HETERO_TOKEN_SUPPORTED_WORLD
        or sharder.ulysses_size != _HETERO_TOKEN_SUPPORTED_WORLD
        or sharder.ring_size != 1
        or not sharder.group_name
        or sharder.group is None
        or batch_size != 1
        or not supports_key_padding_mask
        or not is_ulysses_group_token_balance_eligible(sharder.group_name)
    ):
        return unif_rows, unif_offs, False

    raw_rows = os.environ.get("TRTLLM_H3_HETERO_TOKEN_ROWS")
    if raw_rows:
        explicit = _parse_explicit_rank_rows(
            raw_rows, sequence_length=sequence_length, world_size=sharder.size
        )
        if explicit is not None and any(r != explicit[0] for r in explicit):
            return explicit, _prefix_offsets(explicit), True
        return unif_rows, unif_offs, False

    if device.type != "cuda" or not _is_sm100_cuda():
        return unif_rows, unif_offs, False

    align = _resolve_hetero_tile_align(_DEFAULT_HETERO_TILE_ALIGN)
    if align <= 0 or sequence_length < sharder.size * align:
        return unif_rows, unif_offs, False

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cache_key = (sharder.group_name, sharder.size, dev_idx)
    if (
        cache_key not in _ENABLED_HETERO_TOKEN_GROUPS
        and os.environ.get("TRTLLM_H3_HETERO_TOKEN_BALANCE") is None
    ):
        return unif_rows, unif_offs, False
    has_closed_loop_a = cache_key in _CLOSED_LOOP_PHASE_A_MS
    safe_mode = _CLOSED_LOOP_PHASE_A_SAFE_MODE.get(cache_key)
    # When closed-loop Phase-A override is active, apply calibrated damping=0.70 and strictly
    # clamp M_local within +-256 of the uniform tile center ([9216, 9728] for S=37886..37912),
    # blocking both empirically falsified M=8960 and the 39-tile M=9984 8th-wave SM100 cliff.
    if has_closed_loop_a:
        damping = _resolve_closed_loop_phase_a_damping(_CLOSED_LOOP_PHASE_A_MS[cache_key])
    else:
        damping = _resolve_hetero_token_damping()
    raw_down = os.environ.get("TRTLLM_H3_CLOSED_LOOP_PHASE_A_MAX_DELTA_DOWN_ROWS", "").strip()
    raw_up = os.environ.get("TRTLLM_H3_CLOSED_LOOP_PHASE_A_MAX_DELTA_UP_ROWS", "").strip()
    raw_imbal = os.environ.get("TRTLLM_H3_HETERO_TOKEN_MAX_IMBALANCE_FRAC", "").strip()
    tail_align = _resolve_hetero_tail_align(align, _DEFAULT_HETERO_TAIL_ALIGN)
    swiglu_tile_m = _resolve_hetero_swiglu_tile_m(_DEFAULT_SWIGLU_TILE_M)
    plan_key = (
        sharder.group_name,
        sharder.size,
        dev_idx,
        int(sequence_length),
        align,
        tail_align,
        round(damping, 6),
        swiglu_tile_m,
        safe_mode or "",
        raw_down,
        raw_up,
        raw_imbal,
    )
    if plan_key in _PLANNED_TOKEN_ROWS_CACHE:
        cached_rows = _PLANNED_TOKEN_ROWS_CACHE[plan_key]
        if cached_rows is None:
            _LAST_RESOLVED_TOKEN_ROWS[cache_key] = unif_rows
            return unif_rows, unif_offs, False
        _LAST_RESOLVED_TOKEN_ROWS[cache_key] = cached_rows
        return cached_rows, _prefix_offsets(cached_rows), True

    if safe_mode == "uniform":
        _PLANNED_TOKEN_ROWS_CACHE[plan_key] = None
        _LAST_RESOLVED_TOKEN_ROWS[cache_key] = unif_rows
        if sharder.rank == 0:
            logger.info(
                f"H3HeteroTokenBalance: keeping uniform sharding for S={sequence_length} "
                f"(reason=phase_a_rollback_uniform, swiglu_tile_m={swiglu_tile_m})."
            )
        return unif_rows, unif_offs, False

    per_rank_ms = _calibrate_rank_phase_a_ms(sharder, device)
    if per_rank_ms is None:
        _PLANNED_TOKEN_ROWS_CACHE[plan_key] = None
        _LAST_RESOLVED_TOKEN_ROWS[cache_key] = unif_rows
        return unif_rows, unif_offs, False

    if safe_mode == "min_spread":
        safe_rows, safe_reason = compute_safe_phase_a_fallback_rows(
            sequence_length,
            sharder.size,
            per_rank_ms,
            align=align,
            tail_align=tail_align,
        )
        if len(set(safe_rows)) == 1:
            _PLANNED_TOKEN_ROWS_CACHE[plan_key] = None
            _LAST_RESOLVED_TOKEN_ROWS[cache_key] = unif_rows
            if sharder.rank == 0:
                logger.info(
                    f"H3HeteroTokenBalance: keeping uniform sharding for S={sequence_length} "
                    f"(reason=phase_a_rollback_{safe_reason}, swiglu_tile_m={swiglu_tile_m})."
                )
            return unif_rows, unif_offs, False
        _PLANNED_TOKEN_ROWS_CACHE[plan_key] = safe_rows
        _LAST_RESOLVED_TOKEN_ROWS[cache_key] = safe_rows
        if sharder.rank == 0:
            logger.info(
                f"H3HeteroTokenBalance: enabled phase_a_rollback_{safe_reason} for S={sequence_length}: "
                f"rank_rows={safe_rows} (S_padded={sum(safe_rows)}, swiglu_tile_m={swiglu_tile_m})."
            )
        return safe_rows, _prefix_offsets(safe_rows), True

    default_db = (
        _DEFAULT_CLOSED_LOOP_PHASE_A_DEADBAND_SPREAD_PCT
        if has_closed_loop_a
        else _DEFAULT_DEADBAND_SPREAD_PCT
    )
    deadband_spread = float(os.environ.get("TRTLLM_H3_HETERO_TOKEN_DEADBAND_PCT", str(default_db)))
    deadband_gain = float(
        os.environ.get("TRTLLM_H3_HETERO_TOKEN_GAIN_MIN_PCT", str(_DEFAULT_DEADBAND_GAIN_PCT))
    )

    # ``per_rank_ms`` was already synchronized via all_gather_object across ``sharder.group``,
    # and ``plan_hetero_token_rows`` is pure-Python deterministic. Solving locally on every rank
    # avoids a ~2.6-6.8 ms per-prompt Gloo/TCP ``broadcast_object_list`` barrier whenever a new
    # prompt produces an unseen ``sequence_length``.
    force_bcast = _env_enabled("TRTLLM_H3_HETERO_TOKEN_BCAST", default=False)
    eff_min_floor, eff_max_cap, eff_max_imbalance_frac = _resolve_closed_loop_phase_a_bounds(
        sequence_length,
        sharder.size,
        align,
        per_rank_ms,
    )
    if not force_bcast or sharder.rank == 0:
        solved_rows, meta = plan_hetero_token_rows(
            sequence_length,
            sharder.size,
            per_rank_ms,
            align=align,
            tail_align=tail_align,
            damping=damping,
            min_rows_floor=eff_min_floor,
            max_rows_cap=eff_max_cap,
            max_imbalance_frac=eff_max_imbalance_frac,
            deadband_spread_pct=deadband_spread,
            deadband_gain_pct=deadband_gain,
            swiglu_tile_m=swiglu_tile_m,
        )
        chosen: tuple[int, ...] | None = None if meta["used_uniform_fallback"] else solved_rows
        if sharder.rank == 0:
            if chosen is not None:
                logger.info(
                    f"H3HeteroTokenBalance: enabled calibrated_tile_a{align}_"
                    f"t{meta.get('tail_align', align)} for S={sequence_length}: "
                    f"rank_rows={chosen} (S_padded={meta['s_padded']}, "
                    f"swiglu_tile_m={meta['swiglu_tile_m']}, "
                    f"spread={meta['spread_pct']:.2f}%, damping={meta['damping']:.2f}, "
                    f"pred_gain={meta['predicted_gain_pct']:.2f}%)."
                )
            else:
                logger.info(
                    f"H3HeteroTokenBalance: keeping uniform sharding for S={sequence_length} "
                    f"(reason={meta['reason']}, swiglu_tile_m={meta['swiglu_tile_m']}, "
                    f"spread={meta['spread_pct']:.2f}%, damping={meta['damping']:.2f})."
                )
    else:
        chosen = None

    if force_bcast and dist.is_available() and dist.is_initialized():
        bcast = [chosen]
        src_global = dist.get_global_rank(sharder.group, 0)
        dist.broadcast_object_list(bcast, src=src_global, group=sharder.group)
        chosen = bcast[0]

    _PLANNED_TOKEN_ROWS_CACHE[plan_key] = chosen
    if chosen is None:
        _LAST_RESOLVED_TOKEN_ROWS[cache_key] = unif_rows
        return unif_rows, unif_offs, False
    _LAST_RESOLVED_TOKEN_ROWS[cache_key] = chosen
    return chosen, _prefix_offsets(chosen), True


def _tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return t._version
    except RuntimeError:
        return None


class H3SequenceSharder:
    """Partition padded H3 rows for the token refiner and DiT."""

    def __init__(self, mapping: "VisualGenMapping | None", *, num_attention_heads: int):
        if mapping is None:
            self.size, self.rank, self.group = 1, 0, None
            self.ulysses_size, self.ring_size = 1, 1
            self.group_name: str | None = None
            return
        self.size, self.rank, self.group = mapping.seq_size, mapping.seq_rank, mapping.seq_group()
        self.ulysses_size = int(getattr(mapping, "ulysses_size", self.size))
        self.ring_size = int(getattr(mapping, "ring_size", 1))
        self.group_name = (
            getattr(self.group, "group_name", None) if self.group is not None else None
        )
        if self.size > 1 and self.group is None:
            raise ValueError("H3 sequence sharding requires a sequence process group.")
        if num_attention_heads % mapping.ulysses_size:
            raise ValueError(
                f"num_attention_heads={num_attention_heads} must be divisible by "
                f"ulysses_size={mapping.ulysses_size}"
            )

    def shard(
        self,
        tensor: torch.Tensor,
        dim: int,
        *,
        row_start: int | None = None,
        rows: int | None = None,
    ) -> torch.Tensor:
        if self.size == 1:
            return tensor
        if row_start is not None and rows is not None:
            return tensor.narrow(dim, row_start, rows).contiguous()
        local_rows, remainder = divmod(tensor.size(dim), self.size)
        if remainder:
            raise ValueError(
                f"H3 sequence length {tensor.size(dim)} must be divisible by {self.size}."
            )
        return tensor.narrow(dim, self.rank * local_rows, local_rows).contiguous()

    def shard_rope(
        self,
        rope: tuple[torch.Tensor, torch.Tensor],
        *,
        seq_len: int,
        seq_dim: int,
        row_start: int | None = None,
        rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 1:
            return rope
        cos, sin = rope
        if cos.size(seq_dim) != seq_len:
            raise ValueError(f"H3 RoPE has {cos.size(seq_dim)} rows, expected {seq_len}.")
        return (
            self.shard(cos, seq_dim, row_start=row_start, rows=rows),
            self.shard(sin, seq_dim, row_start=row_start, rows=rows),
        )

    def gather(
        self,
        tensor: torch.Tensor,
        dim: int,
        *,
        unpad_to: int,
        rank_rows: Sequence[int] | None = None,
    ) -> torch.Tensor:
        if self.size == 1:
            return tensor
        tensor = tensor.contiguous()
        eff_rank_rows = tuple(int(r) for r in rank_rows) if rank_rows is not None else None
        if eff_rank_rows is None:
            batch_hint = tensor.shape[0] if (dim == 1 and tensor.ndim >= 2) else 1
            active_spec = get_active_ulysses_token_shard(
                self.group_name,
                local_rows=tensor.size(dim),
                batch=batch_hint,
                world_size=self.size,
            )
            if active_spec is not None:
                eff_rank_rows = active_spec.rank_rows

        if eff_rank_rows is not None and any(r != eff_rank_rows[0] for r in eff_rank_rows):
            if len(eff_rank_rows) != self.size:
                raise ValueError(
                    f"rank_rows length {len(eff_rank_rows)} != sharder.size {self.size}."
                )
            if tensor.size(dim) != eff_rank_rows[self.rank]:
                raise ValueError(
                    f"Expected local tensor.size({dim})={eff_rank_rows[self.rank]}, "
                    f"got {tensor.size(dim)}."
                )
            t = tensor.movedim(dim, 0).contiguous()
            max_rows = max(eff_rank_rows)
            if t.shape[0] < max_rows:
                send_buf = torch.cat((t, t.new_zeros((max_rows - t.shape[0], *t.shape[1:]))), dim=0)
            else:
                send_buf = t
            gathered = send_buf.new_empty((self.size, max_rows, *t.shape[1:]))
            all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            all_gather_single(gathered, send_buf, group=self.group)
            parts = [gathered[q, : eff_rank_rows[q]] for q in range(self.size)]
            return torch.cat(parts, dim=0).movedim(0, dim).contiguous().narrow(dim, 0, unpad_to)

        if dim == 1 and tensor.ndim >= 2 and tensor.shape[0] == 1:
            gathered = tensor.new_empty((self.size * tensor.shape[1], *tensor.shape[2:]))
            all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            all_gather_single(gathered, tensor.squeeze(0), group=self.group)
            return gathered.unsqueeze(0).narrow(1, 0, unpad_to)
        parts = [torch.empty_like(tensor) for _ in range(self.size)]
        dist.all_gather(parts, tensor, group=self.group)
        return torch.cat(parts, dim=dim).narrow(dim, 0, unpad_to)


def _pad_tensor_dim(
    tensor: torch.Tensor,
    dim: int,
    pad: int,
    value: float | int | bool = 0,
) -> torch.Tensor:
    if pad == 0:
        return tensor
    pad_shape = list(tensor.shape)
    pad_shape[dim] = pad
    return torch.cat([tensor, tensor.new_full(pad_shape, value)], dim=dim)


def _padding_to_multiple(seq_len: int, multiple: int) -> int:
    if multiple <= 1:
        return 0
    return (multiple - seq_len % multiple) % multiple


def _pad_rotary_emb(
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    pad: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = rotary_emb
    return (
        _pad_tensor_dim(cos, 0, pad, 1.0),
        _pad_tensor_dim(sin, 0, pad, 0.0),
    )


def _shard_zero_offset(
    tensor: torch.Tensor,
    dim: int,
    row_start: int,
    rows: int,
    pad_value: float | int = 0,
) -> torch.Tensor:
    """Slice ``rows`` elements along ``dim`` starting at ``row_start`` with zero storage offset.

    Any positions past ``tensor.size(dim)`` are filled with ``pad_value`` without materializing a
    full padded copy of ``tensor``. Always returning a contiguous zero-offset tensor keeps
    ``torch.compile`` guards invariant across warmup and variable-length served prompts.
    """
    total = tensor.size(dim)
    valid_start = min(row_start, total)
    valid_end = min(row_start + rows, total)
    valid_count = valid_end - valid_start
    if valid_count == rows:
        return tensor.narrow(dim, valid_start, rows).contiguous().clone()
    out_shape = list(tensor.shape)
    out_shape[dim] = rows
    out = tensor.new_full(out_shape, pad_value)
    if valid_count > 0:
        out.narrow(dim, 0, valid_count).copy_(tensor.narrow(dim, valid_start, valid_count))
    return out


def _contiguous_span(indices_cpu: torch.Tensor) -> tuple[bool, int, int]:
    """Return ``(is_contiguous, start, end)`` for a 1-D integer CPU index tensor."""
    length = int(indices_cpu.numel())
    if length == 0:
        return True, 0, 0
    start = int(indices_cpu[0].item())
    if length == 1:
        return True, start, start + 1
    if int(indices_cpu[-1].item()) != start + length - 1:
        return False, 0, 0
    if torch.equal(indices_cpu, torch.arange(start, start + length, dtype=indices_cpu.dtype)):
        return True, start, start + length
    return False, 0, 0


def _partition_global_indices(
    global_indices_cpu: torch.Tensor,
    rank_offsets: tuple[int, ...],
    world_size: int,
    my_rank: int,
    device: torch.device,
    out_of_range_msg: str,
) -> tuple[
    list[int],
    list[tuple[bool, int, int]],
    list[torch.Tensor | None],
    int,
    tuple[bool, int, int],
    torch.Tensor | None,
    tuple[bool, int, int],
    torch.Tensor | None,
]:
    """Partition 1-D global row positions across Ulysses ranks.

    Uses O(1) interval intersection when ``global_indices_cpu`` is a contiguous
    ``arange`` span (the standard MiniMax-H3 packed layout), avoiding 4x full-sequence
    ``torch.nonzero`` scans (~0.9-1.0 ms/req), with exact ``torch.nonzero`` fallback
    for arbitrary non-contiguous layouts.
    """
    total = int(global_indices_cpu.numel())
    is_contig, g_start, g_end = _contiguous_span(global_indices_cpu)
    if is_contig:
        all_counts: list[int] = []
        all_spans: list[tuple[bool, int, int]] = []
        all_src_idx_cpu: list[torch.Tensor | None] = []
        num_local = 0
        src_span: tuple[bool, int, int] = (True, 0, 0)
        pack_span: tuple[bool, int, int] = (True, 0, 0)
        for q in range(world_size):
            q_start = rank_offsets[q]
            q_end = rank_offsets[q + 1]
            if g_end > g_start:
                lo = max(g_start, q_start)
                hi = min(g_end, q_end)
            else:
                lo = 0
                hi = 0
            if lo < hi:
                cnt = hi - lo
                span = (True, lo - g_start, hi - g_start)
                p_span = (True, lo - q_start, hi - q_start)
            else:
                cnt = 0
                span = (True, 0, 0)
                p_span = (True, 0, 0)
            all_counts.append(cnt)
            all_spans.append(span)
            all_src_idx_cpu.append(None)
            if q == my_rank:
                num_local = cnt
                src_span = span
                pack_span = p_span
        if sum(all_counts) != total:
            raise ValueError(out_of_range_msg)
        return (
            all_counts,
            all_spans,
            all_src_idx_cpu,
            num_local,
            src_span,
            None,
            pack_span,
            None,
        )

    all_counts = []
    all_spans = []
    all_src_idx_cpu = []
    my_src_idx = torch.empty(0, dtype=torch.long)
    for q in range(world_size):
        q_start = rank_offsets[q]
        q_end = rank_offsets[q + 1]
        idx = torch.nonzero(
            (global_indices_cpu >= q_start) & (global_indices_cpu < q_end), as_tuple=False
        ).squeeze(-1)
        span = _contiguous_span(idx)
        all_counts.append(int(idx.numel()))
        all_spans.append(span)
        all_src_idx_cpu.append(None if span[0] else idx)
        if q == my_rank:
            my_src_idx = idx
    if sum(all_counts) != total:
        raise ValueError(out_of_range_msg)
    num_local = int(my_src_idx.numel())
    src_span = all_spans[my_rank]
    src_idx_dev = None if src_span[0] else my_src_idx.to(device)
    my_pack_pos = global_indices_cpu[my_src_idx] - rank_offsets[my_rank]
    pack_span = _contiguous_span(my_pack_pos)
    pack_pos_dev = None if pack_span[0] else my_pack_pos.to(device)
    return (
        all_counts,
        all_spans,
        all_src_idx_cpu,
        num_local,
        src_span,
        src_idx_dev,
        pack_span,
        pack_pos_dev,
    )


def _compute_dit_padding_metadata(
    sequence_length: int,
    pad: int,
    token_tags: torch.Tensor,
    token_tags_for_mask: torch.Tensor,
    batch_size: int,
    backend: str,
    supports_key_padding_mask: bool,
    requires_trailing_padding: bool,
    *,
    has_existing_padding: bool | None = None,
    valid_seq_len_if_padded: int | None = None,
    has_interior_padding: bool | None = None,
    supports_valid_seq_len: bool | None = None,
) -> tuple[torch.Tensor | None, int | None]:
    if has_existing_padding is None:
        has_existing_padding = bool((token_tags < 0).any())
    valid_seq_len = None
    key_padding_mask = None
    if pad or has_existing_padding:
        if not supports_key_padding_mask:
            raise NotImplementedError(
                "Padded packed sequences (negative token_tags) need an attention "
                "backend that honours key_padding_mask; the "
                f"{backend} backend cannot express it under this configuration. Use "
                f"{PADDED_ATTENTION}."
            )
        use_valid_seq_len = (
            backend == "TRTLLM" if supports_valid_seq_len is None else bool(supports_valid_seq_len)
        )
        # Ulysses appends trailing padding only, so interior padding depends only on the unpadded tags.
        interior = False
        if has_existing_padding and (
            requires_trailing_padding
            or (use_valid_seq_len and backend in ("VANILLA", "FLASHINFER"))
        ):
            interior = (
                has_interior_padding
                if has_interior_padding is not None
                else bool(((token_tags_for_mask[:-1] < 0) & (token_tags_for_mask[1:] >= 0)).any())
            )
        if requires_trailing_padding and interior:
            raise NotImplementedError(
                f"{backend} requires trailing packed-row padding; use VANILLA or unquantized "
                "FLASHINFER for interior padding."
            )
        if backend == "TRTLLM" or (
            use_valid_seq_len and backend in ("VANILLA", "FLASHINFER") and not interior
        ):
            valid_seq_len = sequence_length
            if has_existing_padding:
                valid_seq_len = (
                    valid_seq_len_if_padded
                    if valid_seq_len_if_padded is not None
                    else int((token_tags >= 0).sum().item())
                )
        else:
            # Attention caches use the mask version to detect changes.
            with torch.inference_mode(False):
                key_padding_mask = (token_tags_for_mask >= 0).unsqueeze(0).expand(batch_size, -1)
    return key_padding_mask, valid_seq_len


def shard_refiner_inputs(
    hidden_states: torch.Tensor,
    sharder: H3SequenceSharder,
    backend: str,
    supports_key_padding_mask: bool,
    *,
    supports_valid_seq_len: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
    # Token refiner always uses uniform sharding; clear any active DiT uneven shard state.
    clear_active_ulysses_token_shard(sharder.group_name)
    seq_len = hidden_states.shape[1]
    pad = _padding_to_multiple(seq_len, sharder.size)
    key_padding_mask = None
    if pad:
        if not supports_key_padding_mask:
            raise NotImplementedError(
                "Padded token-refiner sequences require key_padding_mask support; "
                f"use {PADDED_ATTENTION}."
            )
        use_valid_seq_len = (
            backend == "TRTLLM" if supports_valid_seq_len is None else bool(supports_valid_seq_len)
        )
        if not (
            backend == "TRTLLM" or (use_valid_seq_len and backend in ("VANILLA", "FLASHINFER"))
        ):
            # Attention caches use the mask version to detect changes.
            with torch.inference_mode(False):
                valid = hidden_states.new_ones((hidden_states.shape[0], seq_len), dtype=torch.bool)
                key_padding_mask = _pad_tensor_dim(valid, 1, pad, False)
        hidden_states = _pad_tensor_dim(hidden_states, 1, pad)
    hidden_states = sharder.shard(hidden_states, dim=1)
    return hidden_states, key_padding_mask, seq_len if pad else None


def shard_dit_inputs(
    packed_hidden_states: torch.Tensor,
    adaln_indices: torch.Tensor,
    timestep_indices: torch.Tensor,
    token_tags: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    sharder: H3SequenceSharder,
    backend: str,
    supports_key_padding_mask: bool,
    requires_trailing_padding: bool,
    *,
    has_existing_padding: bool | None = None,
    valid_seq_len_if_padded: int | None = None,
    has_interior_padding: bool | None = None,
    supports_valid_seq_len: bool | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor],
    torch.Tensor | None,
    int | None,
    torch.Tensor,
]:
    """Pad and shard the DiT inputs across Ulysses ranks.

    The returned token tags cover the whole padded sequence, which each
    attention call sees.
    """
    sequence_length = token_tags.shape[0]
    batch_size = int(packed_hidden_states.shape[0])
    rank_rows, rank_offsets, is_uneven = _resolve_dit_token_partition(
        sharder=sharder,
        sequence_length=sequence_length,
        batch_size=batch_size,
        device=packed_hidden_states.device,
        supports_key_padding_mask=supports_key_padding_mask,
    )
    padded_sequence_length = rank_offsets[-1]
    pad = padded_sequence_length - sequence_length
    row_start = rank_offsets[sharder.rank]
    local_rows = rank_rows[sharder.rank]

    if is_uneven and sharder.group_name:
        set_active_ulysses_token_shard(
            sharder.group_name,
            rank=sharder.rank,
            world_size=sharder.size,
            rank_rows=rank_rows,
            device=packed_hidden_states.device,
        )
        if packed_hidden_states.is_cuda and packed_hidden_states.dtype == torch.bfloat16:
            register_h3_tunable_tactics(batch_size * local_rows)
    else:
        clear_active_ulysses_token_shard(sharder.group_name)

    if has_existing_padding is None:
        has_existing_padding = bool((token_tags < 0).any())
    token_tags_for_mask = token_tags
    if pad:
        packed_hidden_states = _pad_tensor_dim(packed_hidden_states, 1, pad)
        adaln_indices = _pad_tensor_dim(adaln_indices, 0, pad)
        timestep_indices = _pad_tensor_dim(timestep_indices, 0, pad)
        token_tags_for_mask = _pad_tensor_dim(token_tags, 0, pad, -1)
        rotary_emb = _pad_rotary_emb(rotary_emb, pad)

    key_padding_mask, valid_seq_len = _compute_dit_padding_metadata(
        sequence_length=sequence_length,
        pad=pad,
        token_tags=token_tags,
        token_tags_for_mask=token_tags_for_mask,
        batch_size=batch_size,
        backend=backend,
        supports_key_padding_mask=supports_key_padding_mask,
        requires_trailing_padding=requires_trailing_padding,
        has_existing_padding=has_existing_padding,
        valid_seq_len_if_padded=valid_seq_len_if_padded,
        has_interior_padding=has_interior_padding,
        supports_valid_seq_len=supports_valid_seq_len,
    )
    if sharder.group_name:
        set_active_ulysses_valid_seq_len(sharder.group_name, valid_seq_len)

    packed_hidden_states = sharder.shard(
        packed_hidden_states, dim=1, row_start=row_start, rows=local_rows
    )
    adaln_indices = sharder.shard(adaln_indices, dim=0, row_start=row_start, rows=local_rows)
    timestep_indices = sharder.shard(timestep_indices, dim=0, row_start=row_start, rows=local_rows)
    rotary_emb = sharder.shard_rope(
        rotary_emb,
        seq_len=padded_sequence_length,
        seq_dim=0,
        row_start=row_start,
        rows=local_rows,
    )
    return (
        packed_hidden_states,
        adaln_indices,
        timestep_indices,
        rotary_emb,
        key_padding_mask,
        valid_seq_len,
        token_tags_for_mask,
    )


@dataclass
class H3ShardedStepPlan:
    """Request-static plan keeping DiT latents sequence-sharded across denoise steps.

    Each Ulysses rank owns packed rows ``[row_start, row_start + rows_per_rank)`` of the
    padded sequence. Static text, conditioning-video, conditioning-audio, and padding rows
    are pre-populated once in ``packed_work_buf`` (omitted on ranks whose entire slice is
    generated video or audio). Every denoising step runs ``proj_in`` / ``proj_out`` and
    elementwise ``scheduler.step`` strictly on local generated rows without any per-step
    hidden-state ``AllGather``. After the final step, ``gather_latents`` performs one
    packed ``all_gather_into_tensor`` of the small FP32 video+audio latents.
    """

    sharder: H3SequenceSharder
    sequence_length: int
    padded_sequence_length: int
    rows_per_rank: int
    row_start: int
    batch_size: int
    hidden_size: int
    model_dtype: torch.dtype
    rotary_emb_local: tuple[torch.Tensor, torch.Tensor]
    key_padding_mask: torch.Tensor | None
    valid_seq_len: int | None
    padded_token_tags: torch.Tensor
    token_tags_nonneg_local: torch.Tensor
    step_indices_local: dict[
        tuple[int, int],
        tuple[torch.Tensor, torch.Tensor, int | None, int | None, torch.Tensor, torch.Tensor],
    ]
    total_gen_video: int
    num_local_video: int
    video_src_contiguous: bool
    video_src_start: int
    video_src_end: int
    video_src_idx_dev: torch.Tensor | None
    video_pack_contiguous: bool
    video_pack_start: int
    video_pack_end: int
    video_pack_pos_dev: torch.Tensor | None
    total_gen_audio: int
    num_local_audio: int
    audio_src_contiguous: bool
    audio_src_start: int
    audio_src_end: int
    audio_src_idx_dev: torch.Tensor | None
    audio_pack_contiguous: bool
    audio_pack_start: int
    audio_pack_end: int
    audio_pack_pos_dev: torch.Tensor | None
    full_rank_video_only: bool
    full_rank_audio_only: bool
    packed_work_buf: torch.Tensor | None
    all_rank_video_counts: tuple[int, ...]
    all_rank_audio_counts: tuple[int, ...]
    all_rank_video_spans: tuple[tuple[bool, int, int], ...]
    all_rank_audio_spans: tuple[tuple[bool, int, int], ...]
    all_rank_video_src_idx_cpu: tuple[torch.Tensor | None, ...]
    all_rank_audio_src_idx_cpu: tuple[torch.Tensor | None, ...]
    video_ranks_ordered_contiguous: bool
    audio_ranks_ordered_contiguous: bool
    rank_rows: tuple[int, ...] = ()
    rank_offsets: tuple[int, ...] = ()
    token_shard: H3UlyssesTokenShard | None = None

    def shard_row_tensor(self, tensor: torch.Tensor, pad_value: float | int = 0) -> torch.Tensor:
        return _shard_zero_offset(
            tensor, 0, self.row_start, self.rows_per_rank, pad_value=pad_value
        )

    def get_step_indices(
        self,
        timestep_indices: torch.Tensor,
        conditioning_timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        entry = self.step_indices_local.get((id(timestep_indices), id(conditioning_timesteps)))
        if entry is None:
            return None
        ts_idx, cond_ts, idx_ver, cond_ver, adaln_local, ts_local = entry
        if (
            timestep_indices is ts_idx
            and conditioning_timesteps is cond_ts
            and _tensor_version(timestep_indices) == idx_ver
            and _tensor_version(conditioning_timesteps) == cond_ver
        ):
            return adaln_local, ts_local
        return None

    def slice_initial_latents(
        self,
        full_gen_video: torch.Tensor,
        full_gen_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract this rank's local generated video and audio latent rows."""
        if full_gen_video.shape[1] != self.total_gen_video:
            raise ValueError(
                f"Expected {self.total_gen_video} generated video rows, got {full_gen_video.shape[1]}."
            )
        if full_gen_audio.shape[1] != self.total_gen_audio:
            raise ValueError(
                f"Expected {self.total_gen_audio} generated audio rows, got {full_gen_audio.shape[1]}."
            )
        if self.num_local_video == 0:
            local_video = full_gen_video.new_empty(
                (full_gen_video.shape[0], 0, full_gen_video.shape[-1])
            )
        elif self.video_src_contiguous:
            local_video = (
                full_gen_video[:, self.video_src_start : self.video_src_end].contiguous().clone()
            )
        else:
            assert self.video_src_idx_dev is not None
            local_video = full_gen_video.index_select(1, self.video_src_idx_dev).contiguous()

        if self.num_local_audio == 0:
            local_audio = full_gen_audio.new_empty(
                (full_gen_audio.shape[0], 0, full_gen_audio.shape[-1])
            )
        elif self.audio_src_contiguous:
            local_audio = (
                full_gen_audio[:, self.audio_src_start : self.audio_src_end].contiguous().clone()
            )
        else:
            assert self.audio_src_idx_dev is not None
            local_audio = full_gen_audio.index_select(1, self.audio_src_idx_dev).contiguous()
        return local_video, local_audio

    def prepare_local_runtime_state(self) -> None:
        """Restore per-rank Ulysses token-shard and valid-seq-len runtime metadata."""
        if not torch.compiler.is_compiling():
            if self.token_shard is not None:
                restore_active_ulysses_token_shard(self.token_shard)
            else:
                clear_active_ulysses_token_shard(self.sharder.group_name)
            if self.sharder.group_name:
                set_active_ulysses_valid_seq_len(self.sharder.group_name, self.valid_seq_len)

    def pack_local(
        self,
        video_embeds: torch.Tensor | None,
        audio_embeds: torch.Tensor | None,
        *,
        allow_fp32_out: bool = False,
    ) -> torch.Tensor:
        """Assemble this rank's ``[B, rows_per_rank, C]`` packed hidden states."""
        self.prepare_local_runtime_state()
        if self.full_rank_video_only:
            assert video_embeds is not None
            if (
                allow_fp32_out
                and video_embeds.dtype == torch.float32
                and video_embeds.is_contiguous()
                and video_embeds.storage_offset() == 0
            ):
                return video_embeds
            out = video_embeds.to(self.model_dtype)
            if out.is_contiguous() and out.storage_offset() == 0:
                return out
            return out.contiguous().clone()
        if self.full_rank_audio_only:
            assert audio_embeds is not None
            if (
                allow_fp32_out
                and audio_embeds.dtype == torch.float32
                and audio_embeds.is_contiguous()
                and audio_embeds.storage_offset() == 0
            ):
                return audio_embeds
            out = audio_embeds.to(self.model_dtype)
            if out.is_contiguous() and out.storage_offset() == 0:
                return out
            return out.contiguous().clone()

        assert self.packed_work_buf is not None
        needs_out_of_place = (
            torch.is_grad_enabled()
            or self.packed_work_buf.requires_grad
            or (video_embeds is not None and video_embeds.requires_grad)
            or (audio_embeds is not None and audio_embeds.requires_grad)
        )
        if needs_out_of_place:
            buf = self.packed_work_buf.clone()
            if self.num_local_audio > 0:
                assert audio_embeds is not None
                pos = (
                    torch.arange(
                        self.audio_pack_start,
                        self.audio_pack_end,
                        device=buf.device,
                        dtype=torch.long,
                    )
                    if self.audio_pack_contiguous
                    else self.audio_pack_pos_dev
                )
                assert pos is not None
                buf = buf.index_copy(1, pos, audio_embeds.to(self.model_dtype))
            if self.num_local_video > 0:
                assert video_embeds is not None
                pos = (
                    torch.arange(
                        self.video_pack_start,
                        self.video_pack_end,
                        device=buf.device,
                        dtype=torch.long,
                    )
                    if self.video_pack_contiguous
                    else self.video_pack_pos_dev
                )
                assert pos is not None
                buf = buf.index_copy(1, pos, video_embeds.to(self.model_dtype))
            return buf

        buf = self.packed_work_buf
        if self.num_local_audio > 0:
            assert audio_embeds is not None
            if self.audio_pack_contiguous:
                # Directly casts FP32 -> model_dtype into the destination slice without temp buffer.
                buf[:, self.audio_pack_start : self.audio_pack_end].copy_(audio_embeds)
            else:
                assert self.audio_pack_pos_dev is not None
                buf.index_copy_(1, self.audio_pack_pos_dev, audio_embeds.to(self.model_dtype))
        if self.num_local_video > 0:
            assert video_embeds is not None
            if self.video_pack_contiguous:
                buf[:, self.video_pack_start : self.video_pack_end].copy_(video_embeds)
            else:
                assert self.video_pack_pos_dev is not None
                buf.index_copy_(1, self.video_pack_pos_dev, video_embeds.to(self.model_dtype))
        return buf

    def extract_local_hidden(
        self, packed_local: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Slice local generated video and audio hidden rows after ``norm_out``."""
        if self.num_local_video == 0:
            video_hidden = None
        elif self.full_rank_video_only:
            video_hidden = packed_local
        elif self.video_pack_contiguous:
            video_hidden = packed_local[:, self.video_pack_start : self.video_pack_end]
        else:
            assert self.video_pack_pos_dev is not None
            video_hidden = packed_local.index_select(1, self.video_pack_pos_dev)

        if self.num_local_audio == 0:
            audio_hidden = None
        elif self.full_rank_audio_only:
            audio_hidden = packed_local
        elif self.audio_pack_contiguous:
            audio_hidden = packed_local[:, self.audio_pack_start : self.audio_pack_end]
        else:
            assert self.audio_pack_pos_dev is not None
            audio_hidden = packed_local.index_select(1, self.audio_pack_pos_dev)
        return video_hidden, audio_hidden

    def gather_latents(
        self,
        local_video: torch.Tensor,
        local_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather final generated video and audio latents across Ulysses ranks in one collective."""
        batch_size = local_video.shape[0]
        if local_audio.shape[0] != batch_size:
            raise ValueError(
                f"Video batch size {batch_size} does not match audio batch size "
                f"{local_audio.shape[0]}."
            )
        if local_video.shape[1] != self.num_local_video:
            raise ValueError(
                f"Expected {self.num_local_video} local video rows, got {local_video.shape[1]}."
            )
        if local_audio.shape[1] != self.num_local_audio:
            raise ValueError(
                f"Expected {self.num_local_audio} local audio rows, got {local_audio.shape[1]}."
            )
        video_dim = local_video.shape[-1]
        audio_dim = local_audio.shape[-1]
        video_dtype = local_video.dtype
        audio_dtype = local_audio.dtype
        if video_dtype != audio_dtype:
            gather_dtype = torch.promote_types(video_dtype, audio_dtype)
            local_video_g = local_video.to(gather_dtype)
            local_audio_g = local_audio.to(gather_dtype)
        else:
            gather_dtype = video_dtype
            local_video_g = local_video
            local_audio_g = local_audio

        rank_elems = [
            nv * video_dim + na * audio_dim
            for nv, na in zip(self.all_rank_video_counts, self.all_rank_audio_counts, strict=True)
        ]
        max_elems = max(rank_elems) if rank_elems else 0
        if max_elems == 0:
            return (
                local_video.new_empty((batch_size, 0, video_dim), dtype=video_dtype),
                local_audio.new_empty((batch_size, 0, audio_dim), dtype=audio_dtype),
            )

        send_buf = local_video_g.new_empty((batch_size, max_elems), dtype=gather_dtype)
        v_elems = self.num_local_video * video_dim
        a_elems = self.num_local_audio * audio_dim
        if v_elems > 0:
            send_buf[:, :v_elems].copy_(local_video_g.contiguous().view(batch_size, v_elems))
        if a_elems > 0:
            send_buf[:, v_elems : v_elems + a_elems].copy_(
                local_audio_g.contiguous().view(batch_size, a_elems)
            )

        send_flat = send_buf.reshape(-1).contiguous()
        recv_flat = send_flat.new_empty((self.sharder.size * batch_size * max_elems,))
        all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        all_gather_single(recv_flat, send_flat, group=self.sharder.group)
        recv = recv_flat.view(self.sharder.size, batch_size, max_elems)

        if self.total_gen_video == 0:
            full_video = local_video.new_empty((batch_size, 0, video_dim), dtype=video_dtype)
        elif self.video_ranks_ordered_contiguous:
            v_chunks = [
                recv[q, :, : nv * video_dim].reshape(batch_size, nv, video_dim)
                for q, nv in enumerate(self.all_rank_video_counts)
                if nv > 0
            ]
            full_video = (
                v_chunks[0].contiguous().clone()
                if len(v_chunks) == 1
                else torch.cat(v_chunks, dim=1)
            ).to(video_dtype)
        else:
            full_video = local_video.new_empty(
                (batch_size, self.total_gen_video, video_dim), dtype=video_dtype
            )
            for q, nv in enumerate(self.all_rank_video_counts):
                if nv == 0:
                    continue
                chunk = (
                    recv[q, :, : nv * video_dim].reshape(batch_size, nv, video_dim).to(video_dtype)
                )
                is_contig, start, end = self.all_rank_video_spans[q]
                if is_contig:
                    full_video[:, start:end].copy_(chunk)
                else:
                    idx_cpu = self.all_rank_video_src_idx_cpu[q]
                    assert idx_cpu is not None
                    full_video.index_copy_(1, idx_cpu.to(full_video.device), chunk)

        if self.total_gen_audio == 0:
            full_audio = local_audio.new_empty((batch_size, 0, audio_dim), dtype=audio_dtype)
        elif self.audio_ranks_ordered_contiguous:
            a_chunks = [
                recv[q, :, nv * video_dim : nv * video_dim + na * audio_dim].reshape(
                    batch_size, na, audio_dim
                )
                for q, (nv, na) in enumerate(
                    zip(self.all_rank_video_counts, self.all_rank_audio_counts, strict=True)
                )
                if na > 0
            ]
            full_audio = (
                a_chunks[0].contiguous().clone()
                if len(a_chunks) == 1
                else torch.cat(a_chunks, dim=1)
            ).to(audio_dtype)
        else:
            full_audio = local_audio.new_empty(
                (batch_size, self.total_gen_audio, audio_dim), dtype=audio_dtype
            )
            for q, (nv, na) in enumerate(
                zip(self.all_rank_video_counts, self.all_rank_audio_counts, strict=True)
            ):
                if na == 0:
                    continue
                chunk = (
                    recv[q, :, nv * video_dim : nv * video_dim + na * audio_dim]
                    .reshape(batch_size, na, audio_dim)
                    .to(audio_dtype)
                )
                is_contig, start, end = self.all_rank_audio_spans[q]
                if is_contig:
                    full_audio[:, start:end].copy_(chunk)
                else:
                    idx_cpu = self.all_rank_audio_src_idx_cpu[q]
                    assert idx_cpu is not None
                    full_audio.index_copy_(1, idx_cpu.to(full_audio.device), chunk)

        return full_video, full_audio


def _is_ordered_contiguous(
    counts: list[int],
    spans: list[tuple[bool, int, int]],
    total: int,
) -> bool:
    cursor = 0
    for cnt, (is_contig, start, end) in zip(counts, spans, strict=True):
        if cnt == 0:
            continue
        if not is_contig or start != cursor:
            return False
        cursor = end
    return cursor == total


def build_sharded_step_plan(
    *,
    sharder: H3SequenceSharder,
    sequence_length: int,
    token_tags: torch.Tensor,
    cpu_video_indices: torch.Tensor,
    cpu_audio_indices: torch.Tensor,
    cpu_text_indices: torch.Tensor,
    num_condition_video_rows: int,
    num_condition_audio_rows: int,
    text_embeds: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    backend: str,
    supports_key_padding_mask: bool,
    requires_trailing_padding: bool,
    has_existing_padding: bool | None = None,
    valid_seq_len_if_padded: int | None = None,
    has_interior_padding: bool | None = None,
    supports_valid_seq_len: bool | None = None,
    token_tags_nonneg: torch.Tensor | None = None,
    condition_video_latents: torch.Tensor | None = None,
    condition_audio_latents: torch.Tensor | None = None,
    project_cond_video: Callable[[torch.Tensor], torch.Tensor] | None = None,
    project_cond_audio: Callable[[torch.Tensor], torch.Tensor] | None = None,
    timestep_plan: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    adaln_indices_i32_map: dict[tuple[int, int], torch.Tensor] | None = None,
    modality_num: int = 3,
) -> H3ShardedStepPlan:
    """Build a request-static ``H3ShardedStepPlan`` for ``sharder.rank``."""
    if sharder.size <= 1:
        raise ValueError("H3ShardedStepPlan requires sharder.size > 1.")
    if token_tags.shape != (sequence_length,):
        raise ValueError("token_tags must match sequence_length.")
    if num_condition_video_rows > 0 and condition_video_latents is None:
        raise ValueError("condition_video_latents is required when num_condition_video_rows > 0.")
    if num_condition_audio_rows > 0 and condition_audio_latents is None:
        raise ValueError("condition_audio_latents is required when num_condition_audio_rows > 0.")

    batch_size = int(text_embeds.shape[0])
    hidden_size = int(text_embeds.shape[-1])
    model_dtype = text_embeds.dtype
    device = text_embeds.device

    rank_rows, rank_offsets, is_uneven = _resolve_dit_token_partition(
        sharder=sharder,
        sequence_length=sequence_length,
        batch_size=batch_size,
        device=device,
        supports_key_padding_mask=supports_key_padding_mask,
    )
    padded_sequence_length = rank_offsets[-1]
    pad = padded_sequence_length - sequence_length
    rows_per_rank = rank_rows[sharder.rank]
    row_start = rank_offsets[sharder.rank]
    row_end = rank_offsets[sharder.rank + 1]

    token_shard: H3UlyssesTokenShard | None = None
    if is_uneven and sharder.group_name:
        token_shard = set_active_ulysses_token_shard(
            sharder.group_name,
            rank=sharder.rank,
            world_size=sharder.size,
            rank_rows=rank_rows,
            device=device,
        )
        if device.type == "cuda" and model_dtype == torch.bfloat16:
            register_h3_tunable_tactics(batch_size * rows_per_rank)
    else:
        clear_active_ulysses_token_shard(sharder.group_name)

    if has_existing_padding is None:
        has_existing_padding = bool((token_tags < 0).any())
    padded_token_tags = _pad_tensor_dim(token_tags, 0, pad, -1) if pad else token_tags
    key_padding_mask, valid_seq_len = _compute_dit_padding_metadata(
        sequence_length=sequence_length,
        pad=pad,
        token_tags=token_tags,
        token_tags_for_mask=padded_token_tags,
        batch_size=batch_size,
        backend=backend,
        supports_key_padding_mask=supports_key_padding_mask,
        requires_trailing_padding=requires_trailing_padding,
        has_existing_padding=has_existing_padding,
        valid_seq_len_if_padded=valid_seq_len_if_padded,
        has_interior_padding=has_interior_padding,
        supports_valid_seq_len=supports_valid_seq_len,
    )
    if sharder.group_name:
        set_active_ulysses_valid_seq_len(sharder.group_name, valid_seq_len)

    cos, sin = rotary_emb
    if cos.size(0) != sequence_length or sin.size(0) != sequence_length:
        raise ValueError("rotary_emb length must match sequence_length.")
    rotary_emb_local = (
        _shard_zero_offset(cos, 0, row_start, rows_per_rank, pad_value=1.0),
        _shard_zero_offset(sin, 0, row_start, rows_per_rank, pad_value=0.0),
    )

    if token_tags_nonneg is None:
        token_tags_nonneg = token_tags if not has_existing_padding else token_tags.clamp(min=0)
    token_tags_nonneg_local = _shard_zero_offset(
        token_tags_nonneg, 0, row_start, rows_per_rank, pad_value=0
    )

    step_indices_local: dict[
        tuple[int, int],
        tuple[torch.Tensor, torch.Tensor, int | None, int | None, torch.Tensor, torch.Tensor],
    ] = {}
    if timestep_plan is not None:
        # ``row_timestep_plan`` shares only 1-2 unique ``ts_idx`` (and ``full_adaln``) tensors
        # across all 50 denoising steps. Deduplicating by ``(id, version)`` reduces ~100 serial
        # D2D copies (~1.45 ms/req) to 2-4 copies while preserving exact read-only semantics.
        cached_ts_local: dict[tuple[int, int | None], torch.Tensor] = {}
        cached_adaln_local: dict[tuple[int, int | None], torch.Tensor] = {}
        cached_adaln_from_ts: dict[tuple[int, int | None], torch.Tensor] = {}
        for unique_ts, ts_idx in timestep_plan:
            key = (id(ts_idx), id(unique_ts))
            ts_ver = _tensor_version(ts_idx)
            ts_cache_key = (id(ts_idx), ts_ver)
            ts_local = cached_ts_local.get(ts_cache_key)
            if ts_local is None:
                ts_local = _shard_zero_offset(ts_idx, 0, row_start, rows_per_rank, pad_value=0)
                cached_ts_local[ts_cache_key] = ts_local
            full_adaln = (
                adaln_indices_i32_map.get(key) if adaln_indices_i32_map is not None else None
            )
            if full_adaln is not None:
                adaln_key = (id(full_adaln), _tensor_version(full_adaln))
                adaln_local = cached_adaln_local.get(adaln_key)
                if adaln_local is None:
                    adaln_local = _shard_zero_offset(
                        full_adaln, 0, row_start, rows_per_rank, pad_value=0
                    )
                    cached_adaln_local[adaln_key] = adaln_local
            else:
                adaln_local = cached_adaln_from_ts.get(ts_cache_key)
                if adaln_local is None:
                    adaln_local = (ts_local * modality_num + token_tags_nonneg_local).to(
                        torch.int32
                    )
                    cached_adaln_from_ts[ts_cache_key] = adaln_local
            step_indices_local[key] = (
                ts_idx,
                unique_ts,
                ts_ver,
                _tensor_version(unique_ts),
                adaln_local,
                ts_local,
            )

    vid_cpu = cpu_video_indices.detach().cpu().to(torch.long)
    aud_cpu = cpu_audio_indices.detach().cpu().to(torch.long)
    txt_cpu = cpu_text_indices.detach().cpu().to(torch.long)

    cond_video_global = vid_cpu[:num_condition_video_rows]
    gen_video_global = vid_cpu[num_condition_video_rows:]
    cond_audio_global = aud_cpu[:num_condition_audio_rows]
    gen_audio_global = aud_cpu[num_condition_audio_rows:]
    total_gen_video = int(gen_video_global.numel())
    total_gen_audio = int(gen_audio_global.numel())

    (
        all_rank_video_counts,
        all_rank_video_spans,
        all_rank_video_src_idx_cpu,
        num_local_video,
        (v_src_contig, v_src_start, v_src_end),
        v_src_idx_dev,
        (v_pack_contig, v_pack_start, v_pack_end),
        v_pack_pos_dev,
    ) = _partition_global_indices(
        gen_video_global,
        rank_offsets,
        sharder.size,
        sharder.rank,
        device,
        "Generated video indices fall outside [0, padded_sequence_length); cannot shard.",
    )
    (
        all_rank_audio_counts,
        all_rank_audio_spans,
        all_rank_audio_src_idx_cpu,
        num_local_audio,
        (a_src_contig, a_src_start, a_src_end),
        a_src_idx_dev,
        (a_pack_contig, a_pack_start, a_pack_end),
        a_pack_pos_dev,
    ) = _partition_global_indices(
        gen_audio_global,
        rank_offsets,
        sharder.size,
        sharder.rank,
        device,
        "Generated audio indices fall outside [0, padded_sequence_length); cannot shard.",
    )

    full_rank_video_only = (
        rows_per_rank > 0
        and v_pack_contig
        and v_pack_start == 0
        and v_pack_end == rows_per_rank
        and num_local_audio == 0
    )
    full_rank_audio_only = (
        rows_per_rank > 0
        and a_pack_contig
        and a_pack_start == 0
        and a_pack_end == rows_per_rank
        and num_local_video == 0
    )

    packed_work_buf: torch.Tensor | None = None
    if not full_rank_video_only and not full_rank_audio_only:
        packed_work_buf = text_embeds.new_zeros((batch_size, rows_per_rank, hidden_size))

        def _scatter_static(
            global_positions: torch.Tensor,
            src_tensor: torch.Tensor | None,
            projector: Callable[[torch.Tensor], torch.Tensor] | None,
        ) -> None:
            if src_tensor is None or global_positions.numel() == 0:
                return
            g_contig, g_start, g_end = _contiguous_span(global_positions)
            if g_contig:
                lo = max(g_start, row_start)
                hi = min(g_end, row_end)
                if lo >= hi:
                    return
                s_contig, s0, s1 = True, lo - g_start, hi - g_start
                p_contig, p0, p1 = True, lo - row_start, hi - row_start
                src_idx = None
                pack_pos = None
            else:
                src_idx = torch.nonzero(
                    (global_positions >= row_start) & (global_positions < row_end), as_tuple=False
                ).squeeze(-1)
                if src_idx.numel() == 0:
                    return
                pack_pos = global_positions[src_idx] - row_start
                s_contig, s0, s1 = _contiguous_span(src_idx)
                p_contig, p0, p1 = _contiguous_span(pack_pos)
            if s_contig:
                local_src = src_tensor[:, s0:s1]
            else:
                assert src_idx is not None
                local_src = src_tensor.index_select(1, src_idx.to(device))
            if projector is not None:
                local_src = projector(local_src)
            assert packed_work_buf is not None
            if p_contig:
                packed_work_buf[:, p0:p1].copy_(local_src)
            else:
                assert pack_pos is not None
                packed_work_buf.index_copy_(1, pack_pos.to(device), local_src.to(model_dtype))

        _scatter_static(txt_cpu, text_embeds, None)
        _scatter_static(cond_video_global, condition_video_latents, project_cond_video)
        _scatter_static(cond_audio_global, condition_audio_latents, project_cond_audio)

    return H3ShardedStepPlan(
        sharder=sharder,
        sequence_length=sequence_length,
        padded_sequence_length=padded_sequence_length,
        rows_per_rank=rows_per_rank,
        row_start=row_start,
        batch_size=batch_size,
        hidden_size=hidden_size,
        model_dtype=model_dtype,
        rotary_emb_local=rotary_emb_local,
        key_padding_mask=key_padding_mask,
        valid_seq_len=valid_seq_len,
        padded_token_tags=padded_token_tags,
        token_tags_nonneg_local=token_tags_nonneg_local,
        step_indices_local=step_indices_local,
        total_gen_video=total_gen_video,
        num_local_video=num_local_video,
        video_src_contiguous=v_src_contig,
        video_src_start=v_src_start,
        video_src_end=v_src_end,
        video_src_idx_dev=v_src_idx_dev,
        video_pack_contiguous=v_pack_contig,
        video_pack_start=v_pack_start,
        video_pack_end=v_pack_end,
        video_pack_pos_dev=v_pack_pos_dev,
        total_gen_audio=total_gen_audio,
        num_local_audio=num_local_audio,
        audio_src_contiguous=a_src_contig,
        audio_src_start=a_src_start,
        audio_src_end=a_src_end,
        audio_src_idx_dev=a_src_idx_dev,
        audio_pack_contiguous=a_pack_contig,
        audio_pack_start=a_pack_start,
        audio_pack_end=a_pack_end,
        audio_pack_pos_dev=a_pack_pos_dev,
        full_rank_video_only=full_rank_video_only,
        full_rank_audio_only=full_rank_audio_only,
        packed_work_buf=packed_work_buf,
        all_rank_video_counts=tuple(all_rank_video_counts),
        all_rank_audio_counts=tuple(all_rank_audio_counts),
        all_rank_video_spans=tuple(all_rank_video_spans),
        all_rank_audio_spans=tuple(all_rank_audio_spans),
        all_rank_video_src_idx_cpu=tuple(all_rank_video_src_idx_cpu),
        all_rank_audio_src_idx_cpu=tuple(all_rank_audio_src_idx_cpu),
        video_ranks_ordered_contiguous=_is_ordered_contiguous(
            all_rank_video_counts, all_rank_video_spans, total_gen_video
        ),
        audio_ranks_ordered_contiguous=_is_ordered_contiguous(
            all_rank_audio_counts, all_rank_audio_spans, total_gen_audio
        ),
        rank_rows=rank_rows,
        rank_offsets=rank_offsets,
        token_shard=token_shard,
    )
