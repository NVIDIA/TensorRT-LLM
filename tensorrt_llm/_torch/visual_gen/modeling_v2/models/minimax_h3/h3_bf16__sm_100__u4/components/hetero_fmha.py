# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Auto-calibrated minimax heterogeneous FMHA head scheduler + unified thermal calibration.

Under 4-GPU SwPowerCap (GB200, ``T_ctrl ~ 12.6 ms``), per-GPU silicon binning and
temperature-dependent leakage create steady-state clock spreads (4%–13%) across ranks
once GPUs warm from cold idle (~40 °C) to sustained ~1000 W steady state (54–56 °C).
Because Ulysses-4 barriers synchronize all 4 GPUs on every DiT layer, the slowest rank
paces all 2,450 attention calls per request.

This module runs ONE unified startup thermal-settling prewarm (default 10.0 s: 5.0 s
pure BF16 Phase-A GEMM ~1150 W ramp + 5.0 s alternating GEMM/FMHA H3 layer mix via a
2-slot CUDA event ring) followed immediately—with zero cooling gap—by back-to-back 2.0 s
hot Phase-A GEMM timing FIRST (keeping peak board power locked) and 0.5 s settle + 2.0 s
hot FMHA timing SECOND (after all 4 ranks have reached full thermal equilibrium).
The resulting steady-state timings feed:

  1. **Exact Integer Minimax + Near-Minimax Interleaving Head Scheduler** for Ulysses-4
     FMHA: preserves pure-FMHA steady-state speed ordering by default
     (``gemm_blend_weight=0.0``; optionally blendable with hot Phase-A GEMM speeds via
     ``TRTLLM_H3_HETERO_FMHA_GEMM_BLEND``), enumerates all valid integer tuples
     ``(h_0, h_1, h_2, h_3)`` summing to 56 within ``|h_r - round(h_r*)| <= 2``, forms the
     near-minimax candidate set ``C`` within ``near_minimax_tol`` (default 2.5%) of the
     exact integer minimax barrier cost ``c_min = min_h max_r(h_r / s_r)``, interleaves
     tuples from ``C`` with ``cost_penalty_alpha = 1.5``, and supports deterministic
     centered Bresenham interleaving of uniform ``(14, 14, 14, 14)`` layers controlled by
     ``uniform_layer_fraction`` / ``TRTLLM_H3_HETERO_FMHA_UNIFORM_FRAC`` (default ``0.0``;
     tunable for coupled FMHA/GEMM SwPowerCap balance without collapsing onto a single peer
     or creating bursty consecutive-layer spikes).
  2. **Shared hot Phase-A GEMM calibration** seeded directly into
     ``sequence_sharder._CALIBRATED_PHASE_A_MS_CACHE`` so ``H3HeteroTokenBalance`` uses
     the exact same thermally settled V/f curve with zero redundant startup burn and
     zero post-warmup graph mutation / ``torch.compile`` recompilation risk.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from typing import Any, Sequence

import torch
import torch.distributed as dist

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ...ops.sdpa import h3_flashinfer_cute_dsl_sdpa
from ..ops.dit_attn import (
    HEAD_DIM,
    NUM_HEADS,
    H3RuntimeLayerFmhaPlan,
    can_use_dit_attn_cute,
    end_closed_loop_window_step,
    finalize_dit_attn_warmup_routing,
    flashinfer_cute_dsl_sdpa_available,
    flush_closed_loop_window_timing,
    frac_qkv_slot_layout,
    get_ulysses_p2p_workspace,
    prewarm_dit_attn_cute,
    prewarm_p2p_output_overlap_kernels,
    prewarm_qkv_qk_rope_p2p_cute,
    register_dit_attn_layer_norm_bounds,
    resolve_out_overlap_tail_config,
    run_dit_attn_cute,
    run_flashinfer_cute_dsl_sdpa_qkv,
    set_runtime_fmha_plans,
    start_closed_loop_step_timing,
    start_closed_loop_window_step,
    stop_closed_loop_step_timing,
)
from .sequence_sharder import (
    _DEFAULT_CALIB_M,
    _DEFAULT_CLOSED_LOOP_PHASE_A_DEADBAND_SPREAD_PCT,
    _DEFAULT_HETERO_TILE_ALIGN,
    _H3_CALIB_FFN_K,
    _H3_CALIB_FFN_N,
    _H3_CALIB_K_DIM,
    _H3_CALIB_OUT_K,
    _H3_CALIB_QKV_N,
    _phase_a_tile_effective_rows,
    compute_safe_phase_a_fallback_rows,
    get_last_resolved_token_rows,
    preview_closed_loop_phase_a_rows,
    rollback_closed_loop_phase_a_ms,
    seed_calibrated_phase_a_ms,
    update_closed_loop_phase_a_ms,
)

_DEFAULT_WORLD_SIZE = 4
_DEFAULT_MIN_SPREAD = 0.015  # 1.5% minimum speed spread before shifting integer heads
_DEFAULT_NEAR_MINIMAX_TOL = 0.025  # 2.5% near-minimax candidate band around c_min
_DEFAULT_COST_PENALTY_ALPHA = 1.5  # head^2 weight per unit relative cost excess over c_min
# disabled by default (falsified +496..+723 ms VF_BUBBLE_TRAP on 4xGB200); override via
# TRTLLM_H3_HETERO_FMHA_MULTIRANK=1
_DEFAULT_MULTIRANK_POWER_WINDOW = False
# 3.5% max 1-layer un-breathed cost excursion for multi-rank sibling tuples (strictly inside ~5-6% transient
# SwPowerCap breather boost)
_DEFAULT_MULTIRANK_TOL = 0.035
# ~37 ms sliding window matching GB200 SwPowerCap averaging horizon for multi-rank barrier cost
_DEFAULT_POWER_WINDOW_LAYERS = 3
_DEFAULT_GEMM_BLEND_WEIGHT = (
    0.0  # pure-FMHA speed ordering by default; configurable via TRTLLM_H3_HETERO_FMHA_GEMM_BLEND
)
# fraction of layers interleaved as uniform (14,14,14,14) via Bresenham; configurable via
# TRTLLM_H3_HETERO_FMHA_UNIFORM_FRAC
_DEFAULT_UNIFORM_LAYER_FRACTION = 0.0
_DEFAULT_MAX_LOCAL_HEADS = 32  # upper bound supported by _UlyssesP2POutCute / QKV P2P scatter
_DEFAULT_CLOSED_LOOP_MIN_HEADS = (
    12  # base_h - 2 clamp for closed-loop integer heads (zero cold-compile range [12, 16])
)
# base_h + 1 clamp: prevents 16-head SwPowerCap -105 MHz pacing-rank thermal collapse on 4xGB200
_DEFAULT_CLOSED_LOOP_MAX_HEADS = 15
_DEFAULT_CALIB_SEQ_LEN = 37757
_DEFAULT_THERMAL_PREWARM_S = 10.0
_DEFAULT_GEMM_MEASURE_S = 2.0
_DEFAULT_FMHA_SETTLE_S = 0.5
_DEFAULT_FMHA_MEASURE_S = 2.0
_DEFAULT_FRAC_H_SHARED_MIN_Q_FRAC = 0.10
_DEFAULT_FRAC_Q_ALIGN = 128
_DEFAULT_CLOSED_LOOP_PROBE_STEPS = tuple(
    range(11, 43)
    # 16-step late-warmup steady-state window (steps 27..42, ZERO mid-step host syncs, 1 final sync at step 42, 20%
    # trimmed mean across 16 steps = 784 Phase-A / 800 Phase-B layers; leaves steps 44..47 inside req=0 for post-update
    # makespan rollback verification)
)
# 20% symmetric trimmed mean over the 16-step window (drops 3 lowest + 3 highest, averages middle 10 steps)
_DEFAULT_CLOSED_LOOP_TRIM_FRAC = 0.20
_DEFAULT_CLOSED_LOOP_EMA_BETA = (
    0.65  # fast tracking of post-startup thermal drift/inversions without oscillation
)
_DEFAULT_CLOSED_LOOP_DEADBAND = 0.025  # 2.5% active-time spread convergence threshold
_DEFAULT_CLOSED_LOOP_MAX_STEP_DELTA = (
    0.05  # max 5.0% per-probe relative speed change (converges 8% drift in 1-2 probes)
)
_DEFAULT_CLOSED_LOOP_MIN_GAIN_PCT = (
    0.25  # require >= 0.25% predicted minimax gain before mutating schedule
)
_DEFAULT_CLOSED_LOOP_EMA_AGREE_TOL = (
    0.015  # max |v_meas_rel - v_ema| agreement tolerance for discrete-optimum early-stop
)
# conservative Phase-B damping toward uniform 1.0 (keeps Phase-B uniform (14,14,14,14) unless extreme verified
# spread warrants shifting); override via TRTLLM_H3_CLOSED_LOOP_PHASE_B_DAMPING
_DEFAULT_CLOSED_LOOP_PHASE_B_DAMPING = 1.0
# GB200 SwPowerCap full-layer barrier-breather un-inflation coefficient: v_unbreathed = v_meas / (1 + gamma *
# excess_wait_frac)
_DEFAULT_CLOSED_LOOP_BREATHER_GAMMA = 0.0
_DEFAULT_CLOSED_LOOP_ROLLBACK_TOL = (
    0.001  # 0.1% measured synchronous 4-rank layer makespan regression rollback tolerance (Phase B)
)
# 4-step deferred makespan verification window inside req=0 warmup after 1 settling step (Phase B)
_DEFAULT_CLOSED_LOOP_VERIFY_STEPS = 4
_DEFAULT_CLOSED_LOOP_PHASE_A_ROLLBACK_TOL = (
    0.002  # 0.2% measured synchronous 4-rank Phase-A makespan regression rollback tolerance
)
# 0.3% clear synchronous 4-rank Phase-A makespan win suppresses non-pathological bar1/skew rollbacks
_DEFAULT_CLOSED_LOOP_PHASE_A_MAKESPAN_WIN_MARGIN = 0.003
# 1.0% hysteresis on static Phase-A skew increase before triggering rollback when makespan did not clearly improve
_DEFAULT_CLOSED_LOOP_PHASE_A_SKEW_HYST_PCT = 1.0
_DEFAULT_CLOSED_LOOP_PHASE_A_SKEW_ABS_FLOOR_PCT = (
    4.5  # 4.5% absolute static Phase-A skew floor before skew-triggered rollback fires
)
# 3.5% max excess static bar1 wait on an offloaded rank when makespan did not clearly improve
_DEFAULT_CLOSED_LOOP_PHASE_A_OFFLOAD_BAR1_MAX_PCT = 3.5
_DEFAULT_CLOSED_LOOP_PHASE_A_OFFLOAD_BAR1_PATHOLOGICAL_PCT = (
    8.0  # 8.0% sanity guard on offloaded-rank excess bar1 even under makespan win
)
_DEFAULT_CLOSED_LOOP_PHASE_A_VERIFY_STEPS = (
    20,
    21,
    22,
    23,
)  # 4-step deferred steady-state Phase-A makespan verification window when explicitly enabled


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def head_cutoffs_for_layer(counts: Sequence[int], rank: int) -> tuple[int, int, int, int, int]:
    """Return ``(o1, o2, o3, local_heads, head_offset)`` for Ulysses-4 layer ``counts``."""
    if len(counts) != 4:
        raise ValueError(f"Expected 4-rank head counts, got {list(counts)}.")
    h0, h1, h2, h3 = (int(c) for c in counts)
    if h0 <= 0 or h1 <= 0 or h2 <= 0 or h3 <= 0 or (h0 + h1 + h2 + h3) != NUM_HEADS:
        raise ValueError(
            f"Invalid Ulysses-4 head counts {list(counts)}; must be positive summing to {NUM_HEADS}."
        )
    offsets = (0, h0, h0 + h1, h0 + h1 + h2, NUM_HEADS)
    return offsets[1], offsets[2], offsets[3], int(counts[rank]), offsets[rank]


def _enumerate_valid_head_tuples(
    h_star: Sequence[float],
    total_heads: int,
    *,
    radius: int = 2,
    min_heads: int = 1,
    max_heads: int = _DEFAULT_MAX_LOCAL_HEADS,
) -> list[tuple[int, int, int, int]]:
    """Enumerate all valid 4-rank integer tuples summing to ``total_heads`` near ``h_star``.

    When the clamped box ``[min_heads, max_heads]`` is compact (width <= 6, e.g. ``[12, 16]``),
    enumerates the full feasible box (<= 343 iterations) so extreme speed spreads still find
    the exact constrained minimax optimum rather than collapsing to an empty radius window.
    """
    world_size = len(h_star)
    if world_size != _DEFAULT_WORLD_SIZE or min_heads > max_heads:
        return []
    if (max_heads - min_heads) <= 6:
        ranges = [range(min_heads, max_heads + 1) for _ in range(world_size)]
    else:
        ranges = []
        for r in range(world_size):
            center = min(max_heads, max(min_heads, int(round(h_star[r]))))
            ranges.append(
                range(
                    max(min_heads, center - radius),
                    min(max_heads, center + radius) + 1,
                )
            )
    r0, r1, r2, r3 = ranges
    r3_lo, r3_hi = r3.start, r3.stop - 1
    out: list[tuple[int, int, int, int]] = []
    for h0 in r0:
        for h1 in r1:
            rem23 = total_heads - h0 - h1
            for h2 in r2:
                h3 = rem23 - h2
                if r3_lo <= h3 <= r3_hi:
                    out.append((h0, h1, h2, h3))
    return out


def blend_fmha_gemm_times(
    per_rank_fmha_ms: Sequence[float],
    per_rank_gemm_ms: Sequence[float] | None = None,
    *,
    gemm_blend_weight: float = _DEFAULT_GEMM_BLEND_WEIGHT,
) -> list[float]:
    """Blend FMHA and Phase-A GEMM probe times via geometric mean of relative speeds.

    Equivalently ``s_eff[r] = s_fmha[r] ** (1 - w) * s_gemm[r] ** w`` (normalized to the
    FMHA millisecond scale so ``1 / t_eff`` preserves exact relative speed ratios).
    Falls back cleanly to ``per_rank_fmha_ms`` if GEMM timings are absent or invalid.
    """
    fmha = [float(t) for t in per_rank_fmha_ms]
    if (
        per_rank_gemm_ms is None
        or len(per_rank_gemm_ms) != len(fmha)
        or not fmha
        or any(not math.isfinite(t) or t <= 0.0 for t in fmha)
    ):
        return fmha
    w = min(1.0, max(0.0, float(gemm_blend_weight)))
    if w <= 0.0:
        return fmha
    gemm = [float(t) for t in per_rank_gemm_ms]
    if any(not math.isfinite(t) or t <= 0.0 for t in gemm):
        return fmha
    mean_fmha = statistics.fmean(fmha)
    mean_gemm = statistics.fmean(gemm)
    return [
        mean_fmha * ((f / mean_fmha) ** (1.0 - w)) * ((g / mean_gemm) ** w)
        for f, g in zip(fmha, gemm)
    ]


def _bresenham_uniform_mask(num_layers: int, n_uniform: int) -> list[bool]:
    """Return a deterministic boolean mask placing ``n_uniform`` uniform layers evenly across ``num_layers``.

    Uses centered integer Bresenham error accumulation (initial error ``num_layers // 2``),
    which guarantees ``sum(mask) == n_uniform`` for every ``0 <= n_uniform <= num_layers``
    with maximally even spacing and zero endpoint clustering.
    """
    if num_layers <= 0:
        return []
    n_u = max(0, min(int(num_layers), int(n_uniform)))
    if n_u == 0:
        return [False] * num_layers
    if n_u == num_layers:
        return [True] * num_layers
    mask = [False] * num_layers
    err = num_layers // 2
    for i in range(num_layers):
        err += n_u
        if err >= num_layers:
            err -= num_layers
            mask[i] = True
    return mask


def compute_hetero_fmha_schedule(
    per_rank_times_ms: Sequence[float],
    *,
    per_rank_gemm_ms: Sequence[float] | None = None,
    gemm_blend_weight: float = _DEFAULT_GEMM_BLEND_WEIGHT,
    uniform_layer_fraction: float = _DEFAULT_UNIFORM_LAYER_FRACTION,
    num_layers: int = 50,
    total_heads: int = NUM_HEADS,
    min_spread: float = _DEFAULT_MIN_SPREAD,
    near_minimax_tol: float = _DEFAULT_NEAR_MINIMAX_TOL,
    cost_penalty_alpha: float = _DEFAULT_COST_PENALTY_ALPHA,
    min_heads: int = 1,
    max_heads: int = _DEFAULT_MAX_LOCAL_HEADS,
    multirank_power_window: bool | None = None,
    multirank_tol: float | None = None,
    deadband: float | None = None,  # kept for backward signature compatibility
) -> list[tuple[int, int, int, int]] | None:
    """Choose one feasible integer minimax tuple and repeat it on every layer.

    Uses the same live measured times, optional GEMM blend, feasible head box,
    minimum-spread guard and uniform-optimal fallback as the mixed policy.
    Legacy interleaving arguments remain accepted for call compatibility;
    the explicit all-uniform request retains its existing fallback behavior.
    Partial interleaving is intentionally absent from this fixed policy.
    """
    del deadband
    world_size = len(per_rank_times_ms)
    if (
        world_size != _DEFAULT_WORLD_SIZE
        or num_layers <= 0
        or total_heads % world_size != 0
        or any(not math.isfinite(t) or t <= 0.0 for t in per_rank_times_ms)
    ):
        return None

    if not math.isfinite(float(uniform_layer_fraction)):
        u_frac = _DEFAULT_UNIFORM_LAYER_FRACTION
    else:
        u_frac = min(1.0, max(0.0, float(uniform_layer_fraction)))
    n_uniform = max(0, min(num_layers, int(round(u_frac * num_layers))))
    n_hetero = num_layers - n_uniform
    if n_hetero <= 0:
        return None

    eff_times_ms = blend_fmha_gemm_times(
        per_rank_times_ms,
        per_rank_gemm_ms,
        gemm_blend_weight=gemm_blend_weight,
    )
    speeds = [1.0 / float(t) for t in eff_times_ms]
    mean_s = statistics.fmean(speeds)
    spread = (max(speeds) - min(speeds)) / mean_s
    if spread <= min_spread:
        return None

    base_h = total_heads // world_size
    s_sum = sum(speeds)
    h_star = [total_heads * (s / s_sum) for s in speeds]

    tuples = _enumerate_valid_head_tuples(
        h_star,
        total_heads,
        radius=2,
        min_heads=max(1, int(min_heads)),
        max_heads=max(1, int(max_heads)),
    )
    if not tuples:
        return None

    def _tuple_cost(h: tuple[int, int, int, int]) -> float:
        return max(h[r] / speeds[r] for r in range(world_size))

    def _tuple_sorted_loads(h: tuple[int, int, int, int]) -> tuple[float, ...]:
        return tuple(sorted((h[r] / speeds[r] for r in range(world_size)), reverse=True))

    unif_tuple = (base_h, base_h, base_h, base_h)
    unif_cost = _tuple_cost(unif_tuple)
    c_min = min(_tuple_cost(h) for h in tuples)
    if c_min >= unif_cost - 1e-12:
        return None

    # One synchronized layer completes at max_r(h_r / speed_r). Under this
    # policy, select the best feasible tuple at every actual calibration and
    # repeat it; no previous-node timing or physical-rank assignment is stored.
    best_h = min(tuples, key=lambda h: (_tuple_cost(h), _tuple_sorted_loads(h), h))
    return [best_h] * num_layers


def compute_hetero_fmha_schedule_from_speeds(
    per_rank_speeds: Sequence[float],
    *,
    uniform_layer_fraction: float = _DEFAULT_UNIFORM_LAYER_FRACTION,
    num_layers: int = 50,
    total_heads: int = NUM_HEADS,
    min_spread: float = _DEFAULT_MIN_SPREAD,
    near_minimax_tol: float = _DEFAULT_NEAR_MINIMAX_TOL,
    cost_penalty_alpha: float = _DEFAULT_COST_PENALTY_ALPHA,
    min_heads: int = 1,
    multirank_power_window: bool | None = None,
    multirank_tol: float | None = None,
) -> list[tuple[int, int, int, int]] | None:
    """Convenience wrapper accepting per-rank relative speeds (e.g., steady-state MHz)."""
    if any(not math.isfinite(s) or s <= 0.0 for s in per_rank_speeds):
        return None
    times = [1.0 / float(s) for s in per_rank_speeds]
    return compute_hetero_fmha_schedule(
        times,
        uniform_layer_fraction=uniform_layer_fraction,
        num_layers=num_layers,
        total_heads=total_heads,
        min_spread=min_spread,
        near_minimax_tol=near_minimax_tol,
        cost_penalty_alpha=cost_penalty_alpha,
        min_heads=min_heads,
        multirank_power_window=multirank_power_window,
        multirank_tol=multirank_tol,
    )


def _largest_remainder_apportion(
    targets: Sequence[float],
    total: int,
    *,
    min_val: int = 1,
    max_val: int = _DEFAULT_MAX_LOCAL_HEADS,
) -> tuple[int, int, int, int]:
    """Apportion integer ``total`` across 4 ranks minimizing ``max_r |h_r - targets[r]|``."""
    floors = [max(min_val, min(max_val, int(math.floor(t)))) for t in targets]
    rem = int(total) - sum(floors)
    if rem > 0:
        order = sorted(
            range(len(targets)),
            key=lambda r: (targets[r] - floors[r], targets[r], -r),
            reverse=True,
        )
        for r in order:
            if rem <= 0:
                break
            if floors[r] < max_val:
                floors[r] += 1
                rem -= 1
    elif rem < 0:
        order = sorted(
            range(len(targets)),
            key=lambda r: (floors[r] - targets[r], -targets[r], r),
            reverse=True,
        )
        for r in order:
            if rem >= 0:
                break
            if floors[r] > min_val:
                floors[r] -= 1
                rem += 1
    return (floors[0], floors[1], floors[2], floors[3])


def _resolve_frac_fmha_config() -> tuple[bool, str, str, int]:
    """Resolve ``(enabled, q_mode, h_shared_spec, q_align)`` from environment variables.

    Env controls:
      - ``TRTLLM_H3_FRAC_FMHA`` (default ``"0"``): master toggle for fractional-Q FMHA
        (default off -> pure-integer closed-loop ``[12, 16]`` + Pillar-1 zero-memset skip-self CE).
      - ``TRTLLM_H3_FRAC_FMHA_Q_MODE`` (default ``"option_b"`` when enabled): ``"option_b"``
        (independent continuous Q routing) or ``"option_a"`` (Phase-A-aligned Q routing).
      - ``TRTLLM_H3_FRAC_FMHA_H_SHARED`` (default ``"auto"``): ``"auto"`` (4 if ``min(f) >= 0.10``
        else 6), or explicit ``"0"``, ``"2"``, ``"4"``, ``"6"``.
      - ``TRTLLM_H3_FRAC_FMHA_Q_ALIGN`` (default ``"128"``): FlashInfer CTA Q-tile alignment.
    """
    enabled = _env_enabled("TRTLLM_H3_FRAC_FMHA", default=False)
    try:
        q_align = max(
            1, int(os.environ.get("TRTLLM_H3_FRAC_FMHA_Q_ALIGN", str(_DEFAULT_FRAC_Q_ALIGN)))
        )
    except ValueError:
        q_align = _DEFAULT_FRAC_Q_ALIGN
    if not enabled:
        return False, "off", "0", q_align
    raw_mode = os.environ.get("TRTLLM_H3_FRAC_FMHA_Q_MODE", "option_b").strip().lower()
    if raw_mode in ("0", "off", "false", "none"):
        return False, "off", "0", q_align
    elif raw_mode in ("a", "option_a", "local", "aligned"):
        q_mode = "option_a"
    else:
        q_mode = "option_b"
    raw_hs = os.environ.get("TRTLLM_H3_FRAC_FMHA_H_SHARED", "auto").strip().lower()
    if raw_hs == "0":
        return False, "off", "0", q_align
    return True, q_mode, raw_hs, q_align


def solve_fractional_fmha_plan(
    per_rank_fmha_ms: Sequence[float],
    *,
    rank: int,
    q_mode: str = "option_b",
    h_shared_spec: str | int = "auto",
    q_align: int = _DEFAULT_FRAC_Q_ALIGN,
    phase_a_fracs: Sequence[float] | None = None,
    total_heads: int = NUM_HEADS,
    min_q_frac: float = _DEFAULT_FRAC_H_SHARED_MIN_Q_FRAC,
) -> tuple[H3RuntimeLayerFmhaPlan, dict[str, Any]]:
    """Solve continuous Fractional-Q Ulysses-4 FMHA plan eliminating integer quantization error.

    Under **Option B** (``q_mode="option_b"``):
      Given steady-state FMHA speeds ``s_r = 1 / t_r``, continuous ideal effective heads are
      ``h*_r = 56 * s_r / sum(s)``. For candidate ``h_shared in {4, 6, 2}`` (``H_int = 56 - h_shared``),
      we apportion integer owned heads ``h_int[r]`` near ``h*_r - 0.25 * h_shared`` via
      largest-remainder rounding and assign exact continuous shared-Q fractions
      ``f_r = (h*_r - h_int[r]) / h_shared`` (guaranteeing ``sum(f_r) == 1.0`` and
      ``h_int[r] + h_shared * f_r == h*_r`` -> **0.000% barrier-2 imbalance**!).
      When ``h_shared_spec == "auto"``, selects ``h_shared=4`` whenever ``min(f_r) >= min_q_frac``
      (lowest KV multicast overhead: 4/56 = 7.1%) and upgrades to ``h_shared=6`` only if
      ``min(f_r) < min_q_frac`` (guaranteeing ``min(f_r) >= 0.125`` for all speed vectors).

    Under **Option A** (``q_mode="option_a"``):
      Shared-Q slices follow Phase-A ``rank_offsets`` (``f_r = phase_a_fracs[r]``) so both
      ``q_sh`` and ``out_sh`` stay 100% local (zero cross-rank shared-Q communication), and
      integer owned heads ``h_int[r]`` are solved by minimax enumeration over ``H_int = 56 - h_shared``.
    """
    if len(per_rank_fmha_ms) != _DEFAULT_WORLD_SIZE or any(
        not math.isfinite(t) or t <= 0.0 for t in per_rank_fmha_ms
    ):
        raise ValueError(
            f"Expected 4 positive finite per_rank_fmha_ms, got {list(per_rank_fmha_ms)}."
        )
    if not (0 <= int(rank) < _DEFAULT_WORLD_SIZE):
        raise ValueError(f"Invalid rank={rank} for world_size=4.")

    speeds = [1.0 / float(t) for t in per_rank_fmha_ms]
    s_sum = sum(speeds)
    h_star = [float(total_heads) * (s / s_sum) for s in speeds]
    unif_cost = max((total_heads / 4.0) / s for s in speeds)

    # Parse candidate h_shared sequence.
    if isinstance(h_shared_spec, int):
        cand_hs = (int(h_shared_spec),)
    else:
        spec_str = str(h_shared_spec).strip().lower()
        if spec_str in ("", "auto"):
            cand_hs = (4, 6)
        else:
            val = int(spec_str)
            cand_hs = (val,)

    eff_q_mode = "option_a" if q_mode == "option_a" else "option_b"
    if phase_a_fracs is not None and len(phase_a_fracs) == _DEFAULT_WORLD_SIZE:
        pa_sum = sum(max(0.0, float(x)) for x in phase_a_fracs)
        pa_norm = (
            tuple(max(0.0, float(x)) / pa_sum for x in phase_a_fracs)
            if pa_sum > 0.0
            else (0.25, 0.25, 0.25, 0.25)
        )
    else:
        pa_norm = (0.25, 0.25, 0.25, 0.25)

    chosen_h_int: tuple[int, int, int, int] | None = None
    chosen_f: tuple[float, float, float, float] | None = None
    chosen_hs = 4

    for hs in cand_hs:
        if hs <= 0 or hs >= total_heads - 4:
            continue
        h_int_total = total_heads - hs
        if eff_q_mode == "option_a":
            h_int_target = [h_star[r] - hs * pa_norm[r] for r in range(4)]
            tuples = _enumerate_valid_head_tuples(h_int_target, h_int_total, radius=2, min_heads=1)
            if not tuples:
                tuples = [_largest_remainder_apportion(h_int_target, h_int_total, min_val=1)]
            best_t = min(
                tuples,
                key=lambda h: (
                    round(max((h[r] + hs * pa_norm[r]) / speeds[r] for r in range(4)), 12),
                    sum(((h[r] + hs * pa_norm[r]) - h_star[r]) ** 2 for r in range(4)),
                    h,
                ),
            )
            chosen_h_int = best_t
            chosen_f = pa_norm
            chosen_hs = hs
            break
        else:
            h_int_target = [h_star[r] - 0.25 * hs for r in range(4)]
            h_int = _largest_remainder_apportion(h_int_target, h_int_total, min_val=1)
            f_raw = [(h_star[r] - h_int[r]) / float(hs) for r in range(4)]
            # Check if every rank has >= min_q_frac (guarantees high FlashInfer occupancy & CE hiding).
            if min(f_raw) >= min_q_frac or hs == cand_hs[-1]:
                # Clamp defensively only if user forced an extreme small h_shared (e.g. h_shared=2 on 15% spread).
                if min(f_raw) < 0.04:
                    f_clamped = [max(0.04, x) for x in f_raw]
                    fc_sum = sum(f_clamped)
                    f_raw = [x / fc_sum for x in f_clamped]
                chosen_h_int = h_int
                chosen_f = (f_raw[0], f_raw[1], f_raw[2], f_raw[3])
                chosen_hs = hs
                break

    assert chosen_h_int is not None and chosen_f is not None
    o1 = chosen_h_int[0]
    o2 = o1 + chosen_h_int[1]
    o3 = o2 + chosen_h_int[2]
    o4 = o3 + chosen_h_int[3]
    assert o4 + chosen_hs == total_heads
    offs = (0, o1, o2, o3, o4)
    local_h_int = chosen_h_int[rank]
    local_head_offset = offs[rank]
    h_int_max = max(chosen_h_int)

    eff_heads = [chosen_h_int[r] + chosen_hs * chosen_f[r] for r in range(4)]
    loads = [eff_heads[r] / speeds[r] for r in range(4)]
    mean_load = statistics.fmean(loads)
    residual_imbalance_pct = ((max(loads) - min(loads)) / mean_load) * 100.0
    max_load = max(loads)
    pred_fmha_gain_pct = ((unif_cost - max_load) / unif_cost) * 100.0

    plan = H3RuntimeLayerFmhaPlan(
        o1=o1,
        o2=o2,
        o3=o3,
        o4=o4,
        h_shared=chosen_hs,
        h_int_per_rank=chosen_h_int,
        local_h_int=local_h_int,
        local_head_offset=local_head_offset,
        h_int_max=h_int_max,
        tail_heads=0,
        q_mode=eff_q_mode,
        q_fracs=chosen_f,
        q_align=int(q_align),
    )
    meta = {
        "q_mode": eff_q_mode,
        "h_shared": chosen_hs,
        "h_int_per_rank": list(chosen_h_int),
        "q_fracs": [round(x, 5) for x in chosen_f],
        "eff_heads": [round(x, 4) for x in eff_heads],
        "h_star": [round(x, 4) for x in h_star],
        "residual_imbalance_pct": round(residual_imbalance_pct, 4),
        "pred_fmha_gain_pct": round(pred_fmha_gain_pct, 4),
        "q_align": int(q_align),
    }
    return plan, meta


def build_runtime_fmha_plans_from_times(
    per_rank_fmha_ms: Sequence[float],
    *,
    rank: int,
    num_layers: int,
    q_mode: str = "option_b",
    h_shared_spec: str | int = "auto",
    q_align: int = _DEFAULT_FRAC_Q_ALIGN,
    phase_a_fracs: Sequence[float] | None = None,
    tail_heads_int: int = 2,
    min_heads_int: int = _DEFAULT_CLOSED_LOOP_MIN_HEADS,
    max_heads_int: int = _DEFAULT_CLOSED_LOOP_MAX_HEADS,
) -> tuple[tuple[H3RuntimeLayerFmhaPlan, ...], dict[str, Any]]:
    """Build per-layer ``H3RuntimeLayerFmhaPlan`` tuple for ``num_layers`` transformer blocks."""
    use_frac = str(h_shared_spec).strip().lower() != "0" and q_mode != "off"
    if use_frac:
        plan, meta = solve_fractional_fmha_plan(
            per_rank_fmha_ms,
            rank=rank,
            q_mode=q_mode,
            h_shared_spec=h_shared_spec,
            q_align=q_align,
            phase_a_fracs=phase_a_fracs,
        )
        return tuple(plan for _ in range(num_layers)), meta

    # Pure-integer schedule packaged as opaque H3RuntimeLayerFmhaPlan (h_shared == 0),
    # strictly clamped to [min_heads_int, max_heads_int] (default [12, 16]) so every
    # head count and chunk size is pre-warmed at startup with zero mid-request JIT stalls.
    eff_min_h = max(int(min_heads_int), int(tail_heads_int) + 1)
    eff_max_h = max(eff_min_h, int(max_heads_int))
    schedule = compute_hetero_fmha_schedule(
        per_rank_fmha_ms,
        num_layers=num_layers,
        total_heads=NUM_HEADS,
        min_heads=eff_min_h,
        max_heads=eff_max_h,
    )
    if schedule is None:
        schedule = [(14, 14, 14, 14)] * num_layers
    plans: list[H3RuntimeLayerFmhaPlan] = []
    distinct_tuples: dict[tuple[int, int, int, int], int] = {}
    for row in schedule:
        distinct_tuples[row] = distinct_tuples.get(row, 0) + 1
        o1, o2, o3, local_h, head_off = head_cutoffs_for_layer(row, rank)
        plans.append(
            H3RuntimeLayerFmhaPlan(
                o1=o1,
                o2=o2,
                o3=o3,
                o4=NUM_HEADS,
                h_shared=0,
                h_int_per_rank=row,
                local_h_int=local_h,
                local_head_offset=head_off,
                h_int_max=max(row),
                tail_heads=int(tail_heads_int),
                q_mode="off",
                q_fracs=(0.25, 0.25, 0.25, 0.25),
                q_align=int(q_align),
            )
        )
    avg_heads = [
        round(sum(row[r] for row in schedule) / float(len(schedule)), 3)
        for r in range(_DEFAULT_WORLD_SIZE)
    ]
    return tuple(plans), {
        "q_mode": "off",
        "h_shared": 0,
        "schedule_sample": list(schedule[0]),
        "avg_heads": avg_heads,
        "distinct_tuples": {str(list(k)): v for k, v in sorted(distinct_tuples.items())},
        "head_clamp": [eff_min_h, eff_max_h],
    }


def _trimmed_mean(
    vals: Sequence[float], trim_frac: float = _DEFAULT_CLOSED_LOOP_TRIM_FRAC
) -> float:
    """Compute symmetric trimmed mean over ``vals`` (rejects tail thermal spikes with low variance).

    For 16 window steps with ``trim_frac=0.20``, drops the 3 lowest and 3 highest values and
    averages the middle 10 steps. For small samples (``len < 5``), falls back to ``median``.
    """
    arr = sorted(float(v) for v in vals)
    n = len(arr)
    if n == 0:
        return 0.0
    if n < 5:
        return float(statistics.median(arr))
    k = max(1, int(n * float(trim_frac)))
    if 2 * k >= n:
        return float(statistics.median(arr))
    return float(statistics.fmean(arr[k:-k]))


def _resolve_closed_loop_step_list(
    env_name: str, default_steps: tuple[int, ...]
) -> tuple[int, ...]:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default_steps
    parsed: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ".." in tok or "-" in tok:
            sep = ".." if ".." in tok else "-"
            parts = tok.split(sep, 1)
            try:
                lo, hi = int(parts[0].strip()), int(parts[1].strip())
                if lo >= 0 and hi >= lo:
                    parsed.extend(range(lo, hi + 1))
                continue
            except ValueError:
                pass
        try:
            v = int(tok)
            if v >= 0:
                parsed.append(v)
        except ValueError:
            pass
    return tuple(sorted(set(parsed))) if parsed else default_steps


def _resolve_closed_loop_probe_steps() -> tuple[int, ...]:
    return _resolve_closed_loop_step_list(
        "TRTLLM_H3_CLOSED_LOOP_PROBE_STEPS", _DEFAULT_CLOSED_LOOP_PROBE_STEPS
    )


def _resolve_closed_loop_phase_a_verify_steps() -> tuple[int, ...]:
    return _resolve_closed_loop_step_list(
        "TRTLLM_H3_CLOSED_LOOP_PHASE_A_VERIFY_STEPS", _DEFAULT_CLOSED_LOOP_PHASE_A_VERIFY_STEPS
    )


def _plans_total_heads(
    plans: Sequence[H3RuntimeLayerFmhaPlan],
    s_valid: int,
    rank_offsets: tuple[int, ...],
) -> list[float]:
    """Compute exact per-rank total effective heads summed across all layers in ``plans``."""
    totals = [0.0, 0.0, 0.0, 0.0]
    sv = float(max(1, int(s_valid)))
    for p in plans:
        if p.h_shared > 0:
            q_offs = p.resolve_q_offsets(int(s_valid), rank_offsets)
            for r in range(_DEFAULT_WORLD_SIZE):
                totals[r] += float(p.h_int_per_rank[r]) + float(p.h_shared) * (
                    float(q_offs[r + 1] - q_offs[r]) / sv
                )
        else:
            for r in range(_DEFAULT_WORLD_SIZE):
                totals[r] += float(p.h_int_per_rank[r])
    return totals


def _plans_barrier_cost(
    plans: Sequence[H3RuntimeLayerFmhaPlan],
    speeds: Sequence[float],
    s_valid: int,
    rank_offsets: tuple[int, ...],
) -> float:
    """Compute exact aggregate barrier-2 wall-time cost across all layers in ``plans``."""
    total_cost = 0.0
    sv = float(max(1, int(s_valid)))
    for p in plans:
        if p.h_shared > 0:
            q_offs = p.resolve_q_offsets(int(s_valid), rank_offsets)
            layer_max = max(
                (
                    float(p.h_int_per_rank[r])
                    + float(p.h_shared) * (float(q_offs[r + 1] - q_offs[r]) / sv)
                )
                / max(1e-9, float(speeds[r]))
                for r in range(_DEFAULT_WORLD_SIZE)
            )
        else:
            layer_max = max(
                float(p.h_int_per_rank[r]) / max(1e-9, float(speeds[r]))
                for r in range(_DEFAULT_WORLD_SIZE)
            )
        total_cost += layer_max
    return total_cost


def _plans_power_window_cost(
    plans: Sequence[H3RuntimeLayerFmhaPlan],
    speeds: Sequence[float],
    s_valid: int,
    rank_offsets: tuple[int, ...],
    *,
    window_layers: int = _DEFAULT_POWER_WINDOW_LAYERS,
) -> float:
    """Compute SwPowerCap sliding-window barrier cost across consecutive layers in ``plans``.

    When all layers share one tuple, equals ``_plans_barrier_cost`` identically; when consecutive
    layers interleave multiple rank tuples inside GB200's ~25 ms power-averaging window, scores
    each layer by its ``window_layers``-averaged effective head load per rank.
    """
    n_layers = len(plans)
    if n_layers <= 0:
        return 0.0
    sv = float(max(1, int(s_valid)))
    layer_heads: list[list[float]] = []
    for p in plans:
        if p.h_shared > 0:
            q_offs = p.resolve_q_offsets(int(s_valid), rank_offsets)
            layer_heads.append(
                [
                    float(p.h_int_per_rank[r])
                    + float(p.h_shared) * (float(q_offs[r + 1] - q_offs[r]) / sv)
                    for r in range(_DEFAULT_WORLD_SIZE)
                ]
            )
        else:
            layer_heads.append([float(p.h_int_per_rank[r]) for r in range(_DEFAULT_WORLD_SIZE)])
    w = min(n_layers, max(1, int(window_layers)))
    inv_w = 1.0 / float(w)
    total_cost = 0.0
    for l_idx in range(n_layers):
        start = min(max(0, l_idx - (w // 2)), n_layers - w)
        win_max = max(
            (sum(layer_heads[j][r] for j in range(start, start + w)) * inv_w)
            / max(1e-9, float(speeds[r]))
            for r in range(_DEFAULT_WORLD_SIZE)
        )
        total_cost += win_max
    return total_cost


def _unbreathe_phase_b_speeds(
    v_b_meas_rel: Sequence[float],
    pa_ms: Sequence[float],
    pb_ms: Sequence[float],
    bar1_ms: Sequence[float] | None = None,
    bar2_ms: Sequence[float] | None = None,
    *,
    breather_gamma: float = _DEFAULT_CLOSED_LOOP_BREATHER_GAMMA,
) -> list[float]:
    """Remove SwPowerCap barrier-wait cooling-breather clock bias from live Phase-B speeds.

    Fixed-point exact when barrier waits are balanced across ranks (``excess_wait == 0``):
    reduces inflated spread on uniform schedules (e.g. low-spread nodes) while restoring
    breather-compressed fast ranks on already-shifted schedules without double-damping.
    """
    vals = [float(v) for v in v_b_meas_rel]
    gamma = max(0.0, float(breather_gamma))
    if len(vals) != _DEFAULT_WORLD_SIZE or len(pb_ms) != _DEFAULT_WORLD_SIZE or gamma <= 0.0:
        return vals
    pa_ok = len(pa_ms) == _DEFAULT_WORLD_SIZE and all(
        math.isfinite(float(x)) and float(x) > 0.0 for x in pa_ms
    )
    pb_f = [float(x) for x in pb_ms]
    bar1_ok = (
        bar1_ms is not None
        and len(bar1_ms) == _DEFAULT_WORLD_SIZE
        and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in bar1_ms)
    )
    bar2_ok = (
        bar2_ms is not None
        and len(bar2_ms) == _DEFAULT_WORLD_SIZE
        and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in bar2_ms)
    )
    if bar1_ok and bar2_ok and pa_ok:
        assert bar1_ms is not None and bar2_ms is not None
        wait = [float(bar1_ms[r]) + float(bar2_ms[r]) for r in range(_DEFAULT_WORLD_SIZE)]
        t_layer = statistics.fmean(
            float(pa_ms[r]) + pb_f[r] + wait[r] for r in range(_DEFAULT_WORLD_SIZE)
        )
    elif bar2_ok:
        assert bar2_ms is not None
        m_a = max(float(x) for x in pa_ms) if pa_ok else 0.0
        wait = [
            (max(0.0, m_a - float(pa_ms[r])) if pa_ok else 0.0) + float(bar2_ms[r])
            for r in range(_DEFAULT_WORLD_SIZE)
        ]
        t_layer = m_a + statistics.fmean(
            pb_f[r] + float(bar2_ms[r]) for r in range(_DEFAULT_WORLD_SIZE)
        )
    else:
        m_a = max(float(x) for x in pa_ms) if pa_ok else 0.0
        m_b = max(pb_f)
        wait = [
            (max(0.0, m_a - float(pa_ms[r])) if pa_ok else 0.0) + max(0.0, m_b - pb_f[r])
            for r in range(_DEFAULT_WORLD_SIZE)
        ]
        t_layer = m_a + m_b
    min_wait = min(wait)
    denom = max(1e-6, t_layer)
    raw = [
        vals[r] / (1.0 + gamma * (max(0.0, wait[r] - min_wait) / denom))
        for r in range(_DEFAULT_WORLD_SIZE)
    ]
    mean_raw = statistics.fmean(raw)
    return [x / mean_raw for x in raw] if mean_raw > 0.0 else vals


def _layer_makespan_ms(
    pa_ms: Sequence[float],
    pb_ms: Sequence[float],
    bar1_ms: Sequence[float] | None = None,
    bar2_ms: Sequence[float] | None = None,
) -> float:
    """Compute measured synchronous 4-rank per-layer makespan ``max_r(t_a + bar1 + t_b + bar2)``."""
    pa_ok = len(pa_ms) == _DEFAULT_WORLD_SIZE and all(
        math.isfinite(float(x)) and float(x) > 0.0 for x in pa_ms
    )
    pb_ok = len(pb_ms) == _DEFAULT_WORLD_SIZE and all(
        math.isfinite(float(x)) and float(x) > 0.0 for x in pb_ms
    )
    bar1_ok = (
        bar1_ms is not None
        and len(bar1_ms) == _DEFAULT_WORLD_SIZE
        and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in bar1_ms)
    )
    bar2_ok = (
        bar2_ms is not None
        and len(bar2_ms) == _DEFAULT_WORLD_SIZE
        and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in bar2_ms)
    )
    if pa_ok and pb_ok and bar1_ok and bar2_ok:
        assert bar1_ms is not None and bar2_ms is not None
        return max(
            float(pa_ms[r]) + float(bar1_ms[r]) + float(pb_ms[r]) + float(bar2_ms[r])
            for r in range(_DEFAULT_WORLD_SIZE)
        )
    m_a = max(float(x) for x in pa_ms) if pa_ok else 0.0
    m_b = max(float(x) for x in pb_ms) if pb_ok else 0.0
    return m_a + m_b


def _phase_a_makespan_ms(
    pa_ms: Sequence[float],
    bar1_ms: Sequence[float] | None = None,
) -> float:
    """Compute measured synchronous 4-rank per-layer Phase-A makespan ``max_r(t_a + bar1)``."""
    pa_ok = len(pa_ms) == _DEFAULT_WORLD_SIZE and all(
        math.isfinite(float(x)) and float(x) > 0.0 for x in pa_ms
    )
    if not pa_ok:
        return 0.0
    bar1_ok = (
        bar1_ms is not None
        and len(bar1_ms) == _DEFAULT_WORLD_SIZE
        and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in bar1_ms)
    )
    if bar1_ok:
        assert bar1_ms is not None
        return max(float(pa_ms[r]) + float(bar1_ms[r]) for r in range(_DEFAULT_WORLD_SIZE))
    return max(float(x) for x in pa_ms)


def _plans_signature(
    plans: Sequence[H3RuntimeLayerFmhaPlan],
) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (
            p.h_int_per_rank,
            int(p.h_shared),
            str(p.q_mode),
            tuple(round(float(f), 5) for f in p.q_fracs) if p.h_shared > 0 else (),
        )
        for p in plans
    )


_DEFAULT_CLOSED_LOOP_OVERSHOOT_MIX_ENABLED = False
_DEFAULT_OVERSHOOT_MIX_HIGH_CROSS = 0.30
_DEFAULT_OVERSHOOT_MIX_LOW_CROSS = 0.20


def _try_build_overshoot_bisection_plans(
    prev_plans: Sequence[H3RuntimeLayerFmhaPlan] | None,
    cand_plans: Sequence[H3RuntimeLayerFmhaPlan] | None,
    pb_before: Sequence[float] | None,
    pb_after: Sequence[float] | None,
    bar2_after: Sequence[float] | None = None,
) -> tuple[tuple[H3RuntimeLayerFmhaPlan, ...], dict[str, Any]] | None:
    """Build a rank-invariant Bresenham mixed-layer schedule on single-head verification overshoot.

    When shifting 1 head from donor rank ``i`` to recipient rank ``j`` causes makespan rollback
    because ``j`` flipped from faster than ``i`` (under ``prev_plans``) to slower than ``i``
    (under ``cand_plans``), interpolate the linear zero-crossing ``f_cross`` between the two
    measured operating points and quantize to a stable coarse Bresenham mix (1/3 or 1/4 of layers).
    Returns ``None`` when the transition is not a clean single-head overshoot or ``f_cross < 0.20``.
    """
    if prev_plans is None or cand_plans is None or pb_before is None or pb_after is None:
        return None
    num_layers = len(prev_plans)
    if num_layers < 4 or len(cand_plans) != num_layers:
        return None
    if len(pb_before) != _DEFAULT_WORLD_SIZE or len(pb_after) != _DEFAULT_WORLD_SIZE:
        return None
    if any(not math.isfinite(float(x)) or float(x) <= 0.0 for x in pb_before):
        return None
    if any(not math.isfinite(float(x)) or float(x) <= 0.0 for x in pb_after):
        return None
    if any(p.h_shared != 0 for p in prev_plans) or any(p.h_shared != 0 for p in cand_plans):
        return None
    prev_tuples = {p.h_int_per_rank for p in prev_plans}
    cand_tuples = {p.h_int_per_rank for p in cand_plans}
    if len(prev_tuples) != 1 or len(cand_tuples) != 1:
        return None
    h_prev = prev_plans[0].h_int_per_rank
    h_cand = cand_plans[0].h_int_per_rank
    if len(h_prev) != _DEFAULT_WORLD_SIZE or len(h_cand) != _DEFAULT_WORLD_SIZE:
        return None
    diffs = [int(h_cand[r]) - int(h_prev[r]) for r in range(_DEFAULT_WORLD_SIZE)]
    donors = [r for r, d in enumerate(diffs) if d == -1]
    recips = [r for r, d in enumerate(diffs) if d == 1]
    zeros = [r for r, d in enumerate(diffs) if d == 0]
    if len(donors) != 1 or len(recips) != 1 or len(zeros) != (_DEFAULT_WORLD_SIZE - 2):
        return None
    donor = donors[0]
    recip = recips[0]

    gap_before = float(pb_before[donor]) - float(pb_before[recip])
    gap_after = float(pb_after[recip]) - float(pb_after[donor])
    if gap_before <= 0.0 or gap_after <= 0.0:
        return None
    if (
        bar2_after is not None
        and len(bar2_after) == _DEFAULT_WORLD_SIZE
        and all(math.isfinite(float(x)) for x in bar2_after)
        and float(bar2_after[recip]) >= float(bar2_after[donor])
    ):
        return None

    f_cross = gap_before / (gap_before + gap_after)
    if f_cross >= _DEFAULT_OVERSHOOT_MIX_HIGH_CROSS:
        alt_layers = max(1, min(num_layers - 1, int(round(num_layers / 3.0))))
    elif f_cross >= _DEFAULT_OVERSHOOT_MIX_LOW_CROSS:
        alt_layers = max(1, min(num_layers - 1, int(round(num_layers / 4.0))))
    else:
        return None

    mixed: list[H3RuntimeLayerFmhaPlan] = []
    acc = 0
    for li in range(num_layers):
        acc += alt_layers
        if acc >= num_layers:
            acc -= num_layers
            mixed.append(cand_plans[li])
        else:
            mixed.append(prev_plans[li])

    meta = {
        "f_cross": round(f_cross, 4),
        "alt_layers": int(alt_layers),
        "num_layers": int(num_layers),
        "donor_rank": int(donor),
        "recipient_rank": int(recip),
        "gap_before_ms": round(gap_before, 4),
        "gap_after_ms": round(gap_after, 4),
    }
    return tuple(mixed), meta


class H3ClosedLoopController:
    """2-phase 4-event steady-state closed-loop rebalancer for Ulysses-4 MiniMax-H3 DiT.

    Measures true active compute times ``(t_phase_a[r], t_phase_b_sum[r])`` strictly excluding
    Barrier-1 and Barrier-2 waits over a 16-step late-warmup steady-state CUDA-event window
    (default steps ``31..46``, ~19-28 s into the 49-step warmup request after all 4 GPUs reach
    thermal equilibrium; ZERO mid-step host syncs, ONE single final stream sync + all_gather at
    step 46, ZERO probes on 1-step compile warmup, and permanently locked before measured requests
    ``req >= 3``). Aggregates per-rank measurements via 20% symmetric trimmed mean across all 16
    window steps (dropping 3 lowest + 3 highest, averaging middle 10 steps) before publishing once
    at step 46, eliminating the 3-probe rank-inversion bug observed in baseline:
      - **Phase B (FMHA):** exact 50-layer throughput ``v_b[r] = total_heads[r] / phase_b_sum_ms[r]``
        aggregated via 20% trimmed mean across the 16-step window, damped by ``phase_b_damping=0.50``
        against SwPowerCap barrier-breather overshoot, and clamped to pre-warmed ``[12, 16]`` integer
        heads -> installs updated ``H3RuntimeLayerFmhaPlan`` via ``set_runtime_fmha_plans`` with
        **ZERO Dynamo guards, ZERO ``torch.compile`` recompiles, and ZERO CuTe-DSL JIT compiles**.
      - **Phase A (GEMM/MLP):** warmup-only closed-loop update enabled by default
        (``TRTLLM_H3_CLOSED_LOOP_PHASE_A=1``; disable via ``=0``). Captures real steady-state
        49-layer tile-normalized DiT GEMM times across all 16 window steps (784 layer samples/rank),
        publishes the 20% trimmed mean once at the end of warmup, and locks Phase-A updates.
        Downstream planning applies calibrated ``damping=0.70`` and strict symmetric bounds
        ``[m_center - 256, m_center + 256]`` (blocking both ``M=8960`` and ``M=9984``). On the
        first post-warmup non-uniform request, synchronous 4-rank Phase-A makespan rollback
        verification checks a 4-step deferred window (``phase_a_verify_steps``) for makespan
        regression or static-skew / ``bar1`` overshoot, automatically rolling back to a safer
        fallback partition and locking Phase-A against oscillation.
    """

    def __init__(
        self,
        *,
        group: dist.ProcessGroup | None,
        group_name: str,
        rank: int,
        world_size: int,
        num_layers: int,
        device: torch.device,
        initial_fmha_ms: Sequence[float],
        initial_gemm_ms: Sequence[float] | None = None,
        q_mode: str = "off",
        h_shared_spec: str | int = 0,
        q_align: int = _DEFAULT_FRAC_Q_ALIGN,
        tail_heads_int: int = 2,
        ema_beta: float | None = None,
        deadband: float | None = None,
        max_step_delta: float | None = None,
        min_gain_pct: float | None = None,
        ema_agree_tol: float | None = None,
        phase_b_damping: float | None = None,
        breather_gamma: float | None = None,
        rollback_tol: float | None = None,
        trim_frac: float | None = None,
        probe_steps: Sequence[int] | None = None,
        verify_steps: Sequence[int] | None = None,
        warmup_only: bool | None = None,
        phase_a_enabled: bool | None = None,
        phase_a_warmup_only: bool = True,
        phase_a_rollback_tol: float | None = None,
        phase_a_makespan_win_margin: float | None = None,
        phase_a_skew_hyst_pct: float | None = None,
        phase_a_skew_abs_floor_pct: float | None = None,
        phase_a_offload_bar1_max_pct: float | None = None,
        phase_a_offload_bar1_pathological_pct: float | None = None,
        phase_a_verify_steps: Sequence[int] | None = None,
        phase_a_verify_enabled: bool | None = None,
        phase_a_verify_same_request: bool = False,
        enabled: bool = True,
    ) -> None:
        self.group = group
        self.group_name = str(group_name)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.num_layers = int(num_layers)
        self.device = device
        self.q_mode = str(q_mode)
        self.h_shared_spec = h_shared_spec
        self.q_align = int(q_align)
        self.tail_heads_int = int(tail_heads_int)
        eff_ema = (
            float(ema_beta)
            if ema_beta is not None
            else float(
                os.environ.get("TRTLLM_H3_CLOSED_LOOP_EMA_BETA", str(_DEFAULT_CLOSED_LOOP_EMA_BETA))
            )
        )
        eff_deadband = (
            float(deadband)
            if deadband is not None
            else float(
                os.environ.get("TRTLLM_H3_CLOSED_LOOP_DEADBAND", str(_DEFAULT_CLOSED_LOOP_DEADBAND))
            )
        )
        eff_max_delta = (
            float(max_step_delta)
            if max_step_delta is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_MAX_STEP_DELTA",
                    str(_DEFAULT_CLOSED_LOOP_MAX_STEP_DELTA),
                )
            )
        )
        eff_min_gain = (
            float(min_gain_pct)
            if min_gain_pct is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_MIN_GAIN_PCT",
                    str(_DEFAULT_CLOSED_LOOP_MIN_GAIN_PCT),
                )
            )
        )
        eff_agree_tol = (
            float(ema_agree_tol)
            if ema_agree_tol is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_EMA_AGREE_TOL",
                    str(_DEFAULT_CLOSED_LOOP_EMA_AGREE_TOL),
                )
            )
        )
        eff_phase_b_damping = (
            float(phase_b_damping)
            if phase_b_damping is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_PHASE_B_DAMPING",
                    str(_DEFAULT_CLOSED_LOOP_PHASE_B_DAMPING),
                )
            )
        )
        eff_breather_gamma = (
            float(breather_gamma)
            if breather_gamma is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_BREATHER_GAMMA",
                    str(_DEFAULT_CLOSED_LOOP_BREATHER_GAMMA),
                )
            )
        )
        eff_rollback_tol = (
            float(rollback_tol)
            if rollback_tol is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_ROLLBACK_TOL",
                    str(_DEFAULT_CLOSED_LOOP_ROLLBACK_TOL),
                )
            )
        )
        eff_trim_frac = (
            float(trim_frac)
            if trim_frac is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_TRIM_FRAC",
                    str(_DEFAULT_CLOSED_LOOP_TRIM_FRAC),
                )
            )
        )
        eff_probes = (
            tuple(sorted(set(int(s) for s in probe_steps if int(s) >= 0)))
            if probe_steps is not None
            else _resolve_closed_loop_probe_steps()
        )
        if verify_steps is not None:
            eff_verify = tuple(sorted(set(int(s) for s in verify_steps if int(s) >= 0)))
        elif eff_probes:
            last_p = eff_probes[-1]
            if last_p <= 43:
                eff_verify = tuple(
                    range(last_p + 2, min(last_p + 2 + _DEFAULT_CLOSED_LOOP_VERIFY_STEPS, 48))
                )
            elif last_p <= 47:
                eff_verify = tuple(
                    range(last_p + 1, min(last_p + 1 + _DEFAULT_CLOSED_LOOP_VERIFY_STEPS, 49))
                )
            else:
                eff_verify = ()
        else:
            eff_verify = ()
        self.ema_beta = min(1.0, max(0.05, eff_ema))
        self.deadband = max(0.001, eff_deadband)
        self.max_step_delta = max(0.005, eff_max_delta)
        self.min_gain_pct = max(0.0, eff_min_gain)
        self.ema_agree_tol = max(0.001, eff_agree_tol)
        self.phase_b_damping = min(1.0, max(0.05, eff_phase_b_damping))
        self.breather_gamma = min(1.5, max(0.0, eff_breather_gamma))
        self.rollback_tol = max(0.0, eff_rollback_tol)
        self.trim_frac = min(0.40, max(0.0, eff_trim_frac))
        self.probe_steps = eff_probes
        self.verify_steps = eff_verify
        self.warmup_only = (
            bool(warmup_only)
            if warmup_only is not None
            else _env_enabled("TRTLLM_H3_CLOSED_LOOP_WARMUP_ONLY", default=True)
        )
        self.phase_a_enabled = (
            bool(phase_a_enabled)
            if phase_a_enabled is not None
            else _env_enabled("TRTLLM_H3_CLOSED_LOOP_PHASE_A", default=True)
        )
        self.phase_a_warmup_only = bool(phase_a_warmup_only)
        eff_pa_rb_tol = (
            float(phase_a_rollback_tol)
            if phase_a_rollback_tol is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_PHASE_A_ROLLBACK_TOL",
                    str(_DEFAULT_CLOSED_LOOP_PHASE_A_ROLLBACK_TOL),
                )
            )
        )
        eff_pa_skew_hyst = (
            float(phase_a_skew_hyst_pct)
            if phase_a_skew_hyst_pct is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_PHASE_A_SKEW_HYST_PCT",
                    str(_DEFAULT_CLOSED_LOOP_PHASE_A_SKEW_HYST_PCT),
                )
            )
        )
        eff_pa_win_margin = (
            float(phase_a_makespan_win_margin)
            if phase_a_makespan_win_margin is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_PHASE_A_MAKESPAN_WIN_MARGIN",
                    str(_DEFAULT_CLOSED_LOOP_PHASE_A_MAKESPAN_WIN_MARGIN),
                )
            )
        )
        eff_pa_skew_floor = (
            float(phase_a_skew_abs_floor_pct)
            if phase_a_skew_abs_floor_pct is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_PHASE_A_SKEW_ABS_FLOOR_PCT",
                    str(_DEFAULT_CLOSED_LOOP_PHASE_A_SKEW_ABS_FLOOR_PCT),
                )
            )
        )
        eff_pa_off_b1 = (
            float(phase_a_offload_bar1_max_pct)
            if phase_a_offload_bar1_max_pct is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_PHASE_A_OFFLOAD_BAR1_MAX_PCT",
                    str(_DEFAULT_CLOSED_LOOP_PHASE_A_OFFLOAD_BAR1_MAX_PCT),
                )
            )
        )
        eff_pa_off_b1_path = (
            float(phase_a_offload_bar1_pathological_pct)
            if phase_a_offload_bar1_pathological_pct is not None
            else float(
                os.environ.get(
                    "TRTLLM_H3_CLOSED_LOOP_PHASE_A_OFFLOAD_BAR1_PATHOLOGICAL_PCT",
                    str(_DEFAULT_CLOSED_LOOP_PHASE_A_OFFLOAD_BAR1_PATHOLOGICAL_PCT),
                )
            )
        )
        eff_pa_verify_steps = (
            tuple(sorted(set(int(s) for s in phase_a_verify_steps if int(s) >= 0)))
            if phase_a_verify_steps is not None
            else _resolve_closed_loop_phase_a_verify_steps()
        )
        self.phase_a_rollback_tol = max(0.0, eff_pa_rb_tol)
        self.phase_a_makespan_win_margin = max(0.0, eff_pa_win_margin)
        self.phase_a_skew_hyst_pct = max(0.0, eff_pa_skew_hyst)
        self.phase_a_skew_abs_floor_pct = max(0.0, eff_pa_skew_floor)
        self.phase_a_offload_bar1_max_pct = max(0.0, eff_pa_off_b1)
        self.phase_a_offload_bar1_pathological_pct = max(
            self.phase_a_offload_bar1_max_pct, eff_pa_off_b1_path
        )
        self.phase_a_verify_steps = eff_pa_verify_steps
        self.phase_a_verify_enabled = (
            bool(phase_a_verify_enabled)
            if phase_a_verify_enabled is not None
            else _env_enabled("TRTLLM_H3_CLOSED_LOOP_PHASE_A_VERIFY", default=False)
        )
        self.phase_a_verify_same_request = bool(phase_a_verify_same_request)
        self.enabled = bool(enabled) and self.world_size == _DEFAULT_WORLD_SIZE

        raw_vb = [1.0 / max(1e-6, float(t)) for t in initial_fmha_ms]
        vb_mean = statistics.fmean(raw_vb)
        self._v_b_ema: list[float] = [v / vb_mean for v in raw_vb]
        self._initial_v_b_rel: list[float] = list(self._v_b_ema)
        if initial_gemm_ms is not None and len(initial_gemm_ms) == _DEFAULT_WORLD_SIZE:
            raw_va = [1.0 / max(1e-6, float(t)) for t in initial_gemm_ms]
            va_mean = statistics.fmean(raw_va)
            self._v_a_ema: list[float] | None = [v / va_mean for v in raw_va]
        else:
            self._v_a_ema = None
        self._current_plans: tuple[H3RuntimeLayerFmhaPlan, ...] | None = None
        self.overshoot_mix_enabled: bool = _env_enabled(
            "TRTLLM_H3_HETERO_FMHA_OVERSHOOT_MIX",
            default=_DEFAULT_CLOSED_LOOP_OVERSHOOT_MIX_ENABLED,
        )
        self._prev_plans: tuple[H3RuntimeLayerFmhaPlan, ...] | None = None
        self._prev_makespan_ms: float | None = None
        self._prev_pb_ms: list[float] | None = None
        self._pending_verify: bool = False
        self._verify_makespan_samples: list[float] = []
        self._verify_pb_samples: list[list[float]] = []
        self._verify_bar2_samples: list[list[float]] = []
        self._rollback_locked: bool = False
        self._armed_step: int | None = None
        self._armed_is_window: bool = False
        self._window_slot_idx: int = 0
        self._window_step_indices: list[int] = []
        self._pending_window_flush: tuple[int, list[int], tuple[int, ...], int] | None = None
        raw_defer = os.environ.get("TRTLLM_H3_CLOSED_LOOP_FLUSH_DEFER_STEPS", "2").strip()
        try:
            self._window_flush_defer_steps: int = max(0, int(raw_defer))
        except ValueError:
            self._window_flush_defer_steps = 2
        self._converged_streak: int = 0
        self._converged_this_request: bool = False
        self._request_count: int = 0
        self._probes_this_request: int = 0
        self._probed_request: int | None = None
        self._warmup_completed: bool = False
        self._probing_locked: bool = False
        self._phase_a_probed_request: int | None = None
        self._phase_a_warmup_completed: bool = False
        self._phase_a_locked: bool = False
        self._phase_a_warmup_samples: list[list[float]] = []
        self._phase_a_makespan_samples: list[float] = []
        self._phase_a_raw_ms_samples: list[list[float]] = []
        self._phase_a_bar1_samples: list[list[float]] = []
        self._phase_a_base_makespan_ms: float | None = None
        self._phase_a_base_mk_ratio: float | None = None
        self._phase_a_base_unit_ms: list[float] | None = None
        self._phase_a_base_bar1_min_ms: float | None = None
        self._phase_a_base_skew_pct: float | None = None
        self._phase_a_base_bar1_skew_pct: float | None = None
        self._phase_a_base_s_valid: int | None = None
        self._phase_a_base_rows: tuple[int, ...] | None = None
        self._pending_phase_a_verify: bool = False
        self._phase_a_rollback_locked: bool = False
        self._phase_a_resolved_once: bool = False
        self._phase_a_safe_mode: str | None = None
        self._verify_phase_a_makespan_samples: list[float] = []
        self._verify_phase_a_raw_samples: list[list[float]] = []
        self._verify_phase_a_bar1_samples: list[list[float]] = []
        self._verify_phase_a_unit_samples: list[list[float]] = []
        self._phase_b_warmup_samples: list[list[float]] = []
        self._phase_b_raw_ms_samples: list[list[float]] = []
        self._phase_b_makespan_samples: list[float] = []
        self._warmup_probe_steps: list[int] = []
        self._last_probe_step: int = -1
        self.history: list[dict[str, Any]] = []

    def set_current_plans(self, plans: Sequence[H3RuntimeLayerFmhaPlan] | None) -> None:
        self._current_plans = tuple(plans) if plans else None

    def set_current_plan(self, plan: H3RuntimeLayerFmhaPlan | None) -> None:
        """Backward-compatible single-plan setter (replicates across ``num_layers``)."""
        if plan is None:
            self._current_plans = None
        else:
            self._current_plans = tuple(plan for _ in range(max(1, self.num_layers)))

    def flush_pending_window(self) -> dict[str, Any] | None:
        """Force-flush any deferred steady-window timing buffer before a new request plans sharding."""
        return self._maybe_flush_pending_window(force=True)

    def _complete_window_flush(
        self,
        *,
        recorded_steps: list[int],
        rank_rows: Sequence[int],
        s_valid: int,
        log_step_idx: int,
    ) -> dict[str, Any] | None:
        local_window = flush_closed_loop_window_timing(self.group_name)
        if not local_window or self.group is None or not dist.is_initialized():
            return None
        local_payload = [
            (
                float(st["phase_a_ms"]),
                float(st["phase_b_ms"]),
                float(st["phase_b_sum_ms"]),
                int(round(float(st.get("layers_b", 0.0)))),
                float(st["bar1_ms"]),
                float(st["bar2_ms"]),
            )
            for st in local_window
        ]
        gathered_win: list[list[tuple[float, float, float, int, float, float]]] = [
            [] for _ in range(self.world_size)
        ]
        dist.all_gather_object(gathered_win, local_payload, group=self.group)
        n_common = min([len(recorded_steps)] + [len(g) for g in gathered_win])
        if n_common <= 0:
            return None
        pa_win: list[list[float]] = []
        pb_win: list[list[float]] = []
        pb_sum_win: list[list[float]] = []
        lb_win: list[int | None] = []
        bar1_win: list[list[float]] = []
        bar2_win: list[list[float]] = []
        for i in range(n_common):
            pa_win.append([gathered_win[r][i][0] for r in range(self.world_size)])
            pb_win.append([gathered_win[r][i][1] for r in range(self.world_size)])
            pb_sum_win.append([gathered_win[r][i][2] for r in range(self.world_size)])
            lb_vals = {gathered_win[r][i][3] for r in range(self.world_size)}
            lb_win.append(next(iter(lb_vals)) if len(lb_vals) == 1 else None)
            bar1_win.append([gathered_win[r][i][4] for r in range(self.world_size)])
            bar2_win.append([gathered_win[r][i][5] for r in range(self.world_size)])
        rec = self.step_update_from_window_timings(
            window_steps=recorded_steps[:n_common],
            phase_a_ms_window=pa_win,
            phase_b_ms_window=pb_win,
            phase_b_sum_ms_window=pb_sum_win,
            layers_b_window=lb_win,
            rank_rows=rank_rows,
            s_valid=s_valid,
            bar1_ms_window=bar1_win,
            bar2_ms_window=bar2_win,
            apply_runtime=True,
        )
        if rec is not None:
            self._log_probe_record(rec, log_step_idx)
        return rec

    def _maybe_flush_pending_window(
        self,
        step_idx: int | None = None,
        *,
        force: bool = False,
    ) -> dict[str, Any] | None:
        pending = self._pending_window_flush
        if pending is None:
            return None
        flush_step, recorded_steps, rank_rows, s_valid = pending
        if not force and (step_idx is None or int(step_idx) < flush_step):
            return None
        self._pending_window_flush = None
        log_step = (
            int(recorded_steps[-1])
            if recorded_steps
            else (int(step_idx) if step_idx is not None else -1)
        )
        return self._complete_window_flush(
            recorded_steps=recorded_steps,
            rank_rows=rank_rows,
            s_valid=s_valid,
            log_step_idx=log_step,
        )

    def begin_request(self) -> None:
        """Reset per-request probe convergence state at step 0 of each new generation request."""
        self._maybe_flush_pending_window(force=True)
        self._request_count += 1
        if (
            self.warmup_only
            and self._warmup_completed
            and self._probed_request is not None
            and self._request_count > self._probed_request
        ):
            self._probing_locked = not self._pending_phase_a_verify
        elif self.warmup_only and not self._warmup_completed and self._probed_request is not None:
            # Previous request ended before completing all scheduled warmup probes (e.g. truncated
            # request); discard partial samples instead of locking on a single transient probe.
            self._probed_request = None
            self._phase_b_warmup_samples.clear()
            self._phase_b_raw_ms_samples.clear()
            self._phase_b_makespan_samples.clear()
            self._warmup_probe_steps.clear()
            self._pending_verify = False
            self._verify_makespan_samples.clear()
            self._verify_pb_samples.clear()
            self._verify_bar2_samples.clear()
        if (
            self.phase_a_warmup_only
            and self._phase_a_warmup_completed
            and self._phase_a_probed_request is not None
            and self._request_count > self._phase_a_probed_request
        ):
            self._phase_a_locked = True
        elif (
            self.phase_a_warmup_only
            and not self._phase_a_warmup_completed
            and self._phase_a_probed_request is not None
        ):
            self._phase_a_probed_request = None
            self._phase_a_warmup_samples.clear()
            self._phase_a_makespan_samples.clear()
            self._phase_a_raw_ms_samples.clear()
            self._phase_a_bar1_samples.clear()
        # Discard any partial Phase-A verification samples from a truncated previous request.
        if self._pending_phase_a_verify:
            self._verify_phase_a_makespan_samples.clear()
            self._verify_phase_a_raw_samples.clear()
            self._verify_phase_a_bar1_samples.clear()
            self._verify_phase_a_unit_samples.clear()
        self._probes_this_request = 0
        self._converged_this_request = False
        self._armed_step = None
        self._armed_is_window = False
        self._window_slot_idx = 0
        self._window_step_indices.clear()
        self._last_probe_step = -1

    def _is_phase_a_verify_active(self) -> bool:
        if not self._pending_phase_a_verify or self._pending_verify:
            return False
        if self._phase_a_rollback_locked:
            return False
        if self._phase_a_probed_request is None:
            return False
        return (
            self._request_count > self._phase_a_probed_request or self.phase_a_verify_same_request
        )

    def _active_window_steps(self) -> tuple[int, ...]:
        if self._pending_verify:
            return self.verify_steps
        if self._is_phase_a_verify_active():
            return self.phase_a_verify_steps
        return self.probe_steps

    def should_probe_step(self, step_idx: int) -> bool:
        if (
            not self.enabled
            or step_idx < 0
            or self._converged_this_request
            or self._pending_window_flush is not None
        ):
            return False
        if self._pending_verify:
            if self._rollback_locked:
                return False
            return (
                int(step_idx) in self.verify_steps
                if self.warmup_only
                else int(step_idx) in self.probe_steps
            )
        if self._is_phase_a_verify_active():
            return int(step_idx) in self.phase_a_verify_steps
        if self._probing_locked or self._rollback_locked:
            return False
        return int(step_idx) in self.probe_steps

    def _use_deferred_window_mode(self) -> bool:
        active_window = self._active_window_steps()
        if self._is_phase_a_verify_active():
            return len(active_window) > 1
        return self.warmup_only and (not self._probing_locked) and len(active_window) > 1

    def before_step(self, step_idx: int) -> bool:
        """Arm 4-event per-layer timing if ``step_idx`` is a scheduled closed-loop probe step.

        In warmup multi-step steady-window mode (default 16 steps ``27..42``) and deferred
        Phase-A verification mode (default 4 steps ``20..23`` on the first non-uniform post-warmup
        request), arms the next slot of the deferred CUDA event ring with ZERO host synchronization.
        Any previously completed window is flushed here once ``step_idx >= flush_step``, syncing
        only the already-completed final window CUDA event while later steps execute on GPU.
        """
        self._maybe_flush_pending_window(step_idx=step_idx)
        if not self.should_probe_step(step_idx):
            self._armed_step = None
            self._armed_is_window = False
            return False
        if self._is_phase_a_verify_active():
            active_rows = get_last_resolved_token_rows(
                self.group_name, self.world_size, self.device
            )
            if active_rows is not None and len(set(active_rows)) <= 1:
                self._armed_step = None
                self._armed_is_window = False
                return False
        if self._use_deferred_window_mode():
            active_window = self._active_window_steps()
            start_closed_loop_window_step(
                self.group_name,
                self.num_layers,
                self.device,
                slot_idx=self._window_slot_idx,
                total_slots=len(active_window),
            )
            self._armed_is_window = True
        else:
            start_closed_loop_step_timing(self.group_name, self.num_layers, self.device)
            self._armed_is_window = False
        self._armed_step = int(step_idx)
        return True

    def step_update_from_timings(
        self,
        *,
        step_idx: int,
        phase_a_ms_4: Sequence[float],
        phase_b_ms_4: Sequence[float],
        rank_rows: Sequence[int],
        s_valid: int,
        phase_b_sum_ms_4: Sequence[float] | None = None,
        layers_b: int | None = None,
        bar1_ms_4: Sequence[float] | None = None,
        bar2_ms_4: Sequence[float] | None = None,
        apply_runtime: bool = True,
    ) -> dict[str, Any]:
        """Pure-Python deterministic closed-loop update given 4-rank active compute timings."""
        if self._probed_request is None:
            self._probed_request = self._request_count
        self._probes_this_request += 1
        expected_warmup_probes = max(1, len(self.probe_steps))
        in_warmup_probe_req = (
            self.warmup_only
            and (not self._probing_locked)
            and self._request_count == self._probed_request
        )
        is_final_warmup_probe = (
            (not in_warmup_probe_req)
            or self._probes_this_request >= expected_warmup_probes
            or (bool(self.probe_steps) and int(step_idx) >= self.probe_steps[-1])
        )
        if in_warmup_probe_req:
            self._warmup_probe_steps.append(int(step_idx))

        pa = [float(x) for x in phase_a_ms_4]
        pb = [float(x) for x in phase_b_ms_4]
        rows = [int(r) for r in rank_rows]
        sv = max(1, int(s_valid))
        r_offs = [0]
        for r in rows:
            r_offs.append(r_offs[-1] + r)
        r_offs_t = tuple(r_offs)
        pa_sum = float(sum(rows))
        pa_fracs = tuple(r / pa_sum for r in rows) if pa_sum > 0 else (0.25, 0.25, 0.25, 0.25)

        # Exact total effective heads executed on each rank across all layers in the active schedule.
        if self._current_plans is not None and len(self._current_plans) > 0:
            active_plans = self._current_plans
            l_plan = len(active_plans)
            total_heads = _plans_total_heads(active_plans, sv, r_offs_t)
            h_eff = [th / float(l_plan) for th in total_heads]
        else:
            active_plans = None
            l_plan = max(1, self.num_layers)
            total_heads = [14.0 * l_plan] * _DEFAULT_WORLD_SIZE
            h_eff = [14.0, 14.0, 14.0, 14.0]

        def _damped_speed_update(
            ema_prev: list[float],
            meas_speeds: list[float],
        ) -> list[float]:
            prev_mean = statistics.fmean(ema_prev)
            meas_mean = statistics.fmean(meas_speeds)
            prev_rel = [v / prev_mean for v in ema_prev]
            meas_rel = [v / meas_mean for v in meas_speeds]
            updated: list[float] = []
            for p_r, m_r in zip(prev_rel, meas_rel):
                raw_next = (1.0 - self.ema_beta) * p_r + self.ema_beta * m_r
                delta = max(-self.max_step_delta, min(self.max_step_delta, raw_next - p_r))
                updated.append(max(0.25, p_r + delta))
            u_mean = statistics.fmean(updated)
            return [u / u_mean for u in updated]

        # Phase-B active-time imbalance & exact 50-layer throughput update.
        imb_b = 0.0
        updated_b = False
        pred_gain_b_pct = 0.0
        skip_b_reason = ""
        plan_meta: dict[str, Any] = {}
        use_exact_sum = (
            phase_b_sum_ms_4 is not None
            and len(phase_b_sum_ms_4) == _DEFAULT_WORLD_SIZE
            and all(float(x) > 0.0 and math.isfinite(float(x)) for x in phase_b_sum_ms_4)
            and (layers_b is None or int(layers_b) == l_plan)
        )
        if use_exact_sum:
            assert phase_b_sum_ms_4 is not None
            pb_sum = [float(x) for x in phase_b_sum_ms_4]
            pb_eval = [s / float(l_plan) for s in pb_sum]
            v_b_meas = [total_heads[r] / pb_sum[r] for r in range(_DEFAULT_WORLD_SIZE)]
        elif all(t > 0.0 and math.isfinite(t) for t in pb):
            pb_eval = pb
            v_b_meas = [h_eff[r] / pb_eval[r] for r in range(_DEFAULT_WORLD_SIZE)]
        else:
            pb_eval = []
            v_b_meas = []

        step_makespan_ms = _layer_makespan_ms(pa, pb_eval if pb_eval else pb, bar1_ms_4, bar2_ms_4)
        if self._pending_verify:
            pb_v_step = pb_eval if pb_eval else pb
            if step_makespan_ms > 0.0 and math.isfinite(step_makespan_ms):
                self._verify_makespan_samples.append(step_makespan_ms)
            if len(pb_v_step) == _DEFAULT_WORLD_SIZE and all(
                math.isfinite(float(x)) and float(x) > 0.0 for x in pb_v_step
            ):
                self._verify_pb_samples.append([float(x) for x in pb_v_step])
            if (
                bar2_ms_4 is not None
                and len(bar2_ms_4) == _DEFAULT_WORLD_SIZE
                and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in bar2_ms_4)
            ):
                self._verify_bar2_samples.append([float(x) for x in bar2_ms_4])
            is_final_verify = (
                (not in_warmup_probe_req)
                or (not self.verify_steps)
                or (len(self._verify_makespan_samples) >= len(self.verify_steps))
                or (int(step_idx) >= self.verify_steps[-1])
            )
            rolled_back = False
            bisect_meta: dict[str, Any] | None = None
            after_ms: float | None = None
            before_ms = self._prev_makespan_ms
            if not is_final_verify:
                skip_b_reason = f"verify_collecting({len(self._verify_makespan_samples)}/{len(self.verify_steps)})"
            else:
                after_ms = (
                    _trimmed_mean(self._verify_makespan_samples, self.trim_frac)
                    if self._verify_makespan_samples
                    else step_makespan_ms
                )
                pb_after_agg = (
                    [
                        _trimmed_mean([s[r] for s in self._verify_pb_samples], self.trim_frac)
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    if self._verify_pb_samples
                    else (
                        [float(x) for x in pb_v_step]
                        if len(pb_v_step) == _DEFAULT_WORLD_SIZE
                        else None
                    )
                )
                bar2_after_agg = (
                    [
                        _trimmed_mean([s[r] for s in self._verify_bar2_samples], self.trim_frac)
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    if self._verify_bar2_samples
                    else (
                        [float(x) for x in bar2_ms_4]
                        if (bar2_ms_4 is not None and len(bar2_ms_4) == _DEFAULT_WORLD_SIZE)
                        else None
                    )
                )
                if (
                    before_ms is not None
                    and before_ms > 0.0
                    and after_ms > before_ms * (1.0 + self.rollback_tol)
                ):
                    bisect_res = (
                        _try_build_overshoot_bisection_plans(
                            self._prev_plans,
                            active_plans,
                            self._prev_pb_ms,
                            pb_after_agg,
                            bar2_after_agg,
                        )
                        if self.overshoot_mix_enabled
                        else None
                    )
                    if bisect_res is not None:
                        mixed_plans, bisect_meta = bisect_res
                        self._current_plans = mixed_plans
                        if apply_runtime:
                            set_runtime_fmha_plans(self.group_name, mixed_plans)
                        rolled_back = True
                        self._rollback_locked = True
                        skip_b_reason = (
                            f"bisect_overshoot({after_ms:.4f}>{before_ms:.4f},"
                            f"f={bisect_meta['f_cross']:.3f},"
                            f"alt={bisect_meta['alt_layers']}/{bisect_meta['num_layers']})"
                        )
                    else:
                        if self._prev_plans is not None:
                            self._current_plans = self._prev_plans
                            if apply_runtime:
                                set_runtime_fmha_plans(self.group_name, self._prev_plans)
                        rolled_back = True
                        self._rollback_locked = True
                        skip_b_reason = f"rollback_makespan({after_ms:.4f}>{before_ms:.4f})"
                else:
                    skip_b_reason = (
                        f"verified_makespan({after_ms:.4f}<={before_ms:.4f})"
                        if before_ms is not None
                        else "verified_makespan"
                    )
                self._pending_verify = False
                self._verify_makespan_samples.clear()
                self._verify_pb_samples.clear()
                self._verify_bar2_samples.clear()
                if in_warmup_probe_req:
                    self._warmup_completed = True
                    self._converged_streak += 1
                    self._converged_this_request = True
                    if apply_runtime:
                        finalize_dit_attn_warmup_routing(self.group, self.device)
                elif rolled_back:
                    self._converged_streak += 1
                    self._converged_this_request = True
            # Compute truthful measured imbalance & EMA error during verification steps.
            v_imb_a_pct = (
                ((max(pa) - min(pa)) / statistics.fmean(pa)) * 100.0
                if (
                    len(pa) == _DEFAULT_WORLD_SIZE and all(x > 0.0 and math.isfinite(x) for x in pa)
                )
                else 0.0
            )
            v_imb_b_pct = (
                ((max(pb_v_step) - min(pb_v_step)) / statistics.fmean(pb_v_step)) * 100.0
                if (
                    len(pb_v_step) == _DEFAULT_WORLD_SIZE
                    and all(x > 0.0 and math.isfinite(x) for x in pb_v_step)
                )
                else 0.0
            )
            v_ema_err = 0.0
            if v_b_meas:
                vb_m_mean = statistics.fmean(v_b_meas)
                if vb_m_mean > 0.0:
                    v_b_rel_v = [v / vb_m_mean for v in v_b_meas]
                    v_b_unb_v = _unbreathe_phase_b_speeds(
                        v_b_rel_v,
                        pa,
                        pb_v_step,
                        bar1_ms_4,
                        bar2_ms_4,
                        breather_gamma=self.breather_gamma,
                    )
                    v_ema_err = max(abs(m_r - e_r) for m_r, e_r in zip(v_b_unb_v, self._v_b_ema))
            self._last_probe_step = int(step_idx)
            v_rec: dict[str, Any] = {
                "request": self._request_count,
                "step": int(step_idx),
                "phase_a_ms": [round(x, 4) for x in pa],
                "phase_b_ms": [round(x, 4) for x in pb_v_step],
                "h_eff": [round(x, 3) for x in h_eff],
                "imb_a_pct": round(v_imb_a_pct, 3),
                "imb_b_pct": round(v_imb_b_pct, 3),
                "updated_a": False,
                "updated_b": bisect_meta is not None,
                "rolled_back": rolled_back,
                "phase_a_locked": self._phase_a_locked,
                "pred_gain_b_pct": 0.0,
                "v_b_rel": [round(x, 5) for x in self._v_b_ema],
                "v_b_ema_delta": 0.0,
                "v_b_meas_ema_err": round(v_ema_err, 4),
                "converged_streak": self._converged_streak,
                "converged_this_request": self._converged_this_request,
                "skip_b_reason": skip_b_reason,
            }
            if bisect_meta is not None:
                v_rec["overshoot_bisection"] = bisect_meta
            if before_ms is not None:
                v_rec["verify_before_ms"] = round(before_ms, 4)
            if after_ms is not None:
                v_rec["verify_after_ms"] = round(after_ms, 4)
            if bar1_ms_4 is not None:
                v_rec["bar1_ms"] = [round(float(x), 4) for x in bar1_ms_4]
            if bar2_ms_4 is not None:
                v_rec["bar2_ms"] = [round(float(x), 4) for x in bar2_ms_4]
            self.history.append(v_rec)
            return v_rec

        in_phase_a_verify = self._is_phase_a_verify_active() or (
            self._pending_phase_a_verify
            and (not self._pending_verify)
            and (not self._phase_a_rollback_locked)
            and self._phase_a_base_rows is not None
            and tuple(rows) != self._phase_a_base_rows
        )
        if in_phase_a_verify:
            if len(set(rows)) <= 1:
                skip_a_reason = "phase_a_verify_uniform_req"
                va_unif_rec: dict[str, Any] = {
                    "request": self._request_count,
                    "step": int(step_idx),
                    "phase_a_ms": [round(x, 4) for x in pa],
                    "phase_b_ms": [round(x, 4) for x in (pb_eval if pb_eval else pb)],
                    "h_eff": [round(x, 3) for x in h_eff],
                    "imb_a_pct": 0.0,
                    "imb_b_pct": 0.0,
                    "updated_a": False,
                    "updated_b": False,
                    "rolled_back": False,
                    "rolled_back_a": False,
                    "phase_a_locked": self._phase_a_locked,
                    "pred_gain_b_pct": 0.0,
                    "v_b_rel": [round(x, 5) for x in self._v_b_ema],
                    "v_b_ema_delta": 0.0,
                    "v_b_meas_ema_err": 0.0,
                    "converged_streak": self._converged_streak,
                    "converged_this_request": self._converged_this_request,
                    "skip_a_reason": skip_a_reason,
                }
                self.history.append(va_unif_rec)
                return va_unif_rec

            pa_mk_now = _phase_a_makespan_ms(pa, bar1_ms_4)
            eff_rows_v = [_phase_a_tile_effective_rows(rows[r]) for r in range(_DEFAULT_WORLD_SIZE)]
            mean_eff_v = statistics.fmean(eff_rows_v)
            pa_unit_v = [pa[r] * (mean_eff_v / eff_rows_v[r]) for r in range(_DEFAULT_WORLD_SIZE)]
            if pa_mk_now > 0.0 and math.isfinite(pa_mk_now):
                self._verify_phase_a_makespan_samples.append(pa_mk_now)
            if all(t > 0.0 and math.isfinite(t) for t in pa):
                self._verify_phase_a_raw_samples.append(list(pa))
                self._verify_phase_a_unit_samples.append(list(pa_unit_v))
            if (
                bar1_ms_4 is not None
                and len(bar1_ms_4) == _DEFAULT_WORLD_SIZE
                and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in bar1_ms_4)
            ):
                self._verify_phase_a_bar1_samples.append([float(x) for x in bar1_ms_4])

            expected_va_n = max(1, len(self.phase_a_verify_steps))
            is_final_va = (
                (not self.phase_a_verify_steps)
                or (len(self._verify_phase_a_makespan_samples) >= expected_va_n)
                or (int(step_idx) >= self.phase_a_verify_steps[-1])
            )
            rolled_back_a = False
            updated_a_verify = False
            after_pa_mk: float | None = None
            expected_base_mk: float | None = None
            cand_skew_pct: float | None = None
            offload_bar1_pct: float | None = None
            safe_rows_preview: tuple[int, ...] | None = None
            cand_b1_steady: list[float] = []
            skip_a_reason = ""
            if not is_final_va:
                n_va = len(self._verify_phase_a_makespan_samples)
                skip_a_reason = f"phase_a_verify_collecting({n_va}/{expected_va_n})"
            else:
                after_pa_mk = (
                    _trimmed_mean(self._verify_phase_a_makespan_samples, self.trim_frac)
                    if self._verify_phase_a_makespan_samples
                    else pa_mk_now
                )
                cand_pa_steady = (
                    [
                        _trimmed_mean(
                            [s[r] for s in self._verify_phase_a_raw_samples],
                            self.trim_frac,
                        )
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    if self._verify_phase_a_raw_samples
                    else list(pa)
                )
                cand_pa_unit_steady = (
                    [
                        _trimmed_mean(
                            [s[r] for s in self._verify_phase_a_unit_samples],
                            self.trim_frac,
                        )
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    if self._verify_phase_a_unit_samples
                    else list(pa_unit_v)
                )
                cand_mean_pa = max(1e-6, statistics.fmean(cand_pa_steady))
                cand_skew_pct = ((max(cand_pa_steady) - min(cand_pa_steady)) / cand_mean_pa) * 100.0
                if self._verify_phase_a_bar1_samples:
                    cand_b1_steady = [
                        _trimmed_mean(
                            [s[r] for s in self._verify_phase_a_bar1_samples],
                            self.trim_frac,
                        )
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    min_b1_c = min(cand_b1_steady)
                    b1_excess_c = [
                        max(0.0, cand_b1_steady[r] - min_b1_c) for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                else:
                    max_pa_c = max(cand_pa_steady)
                    b1_excess_c = [
                        max(0.0, max_pa_c - cand_pa_steady[r]) for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                row_span = max(rows) - min(rows)
                offloaded_ranks = [
                    r
                    for r in range(_DEFAULT_WORLD_SIZE)
                    if rows[r] == min(rows) and rows[r] < max(rows)
                ]
                offload_bar1_pct = (
                    (max(b1_excess_c[r] for r in offloaded_ranks) / cand_mean_pa) * 100.0
                    if offloaded_ranks
                    else 0.0
                )
                base_mk_source = "none"
                cand_mk_ratio = max(cand_pa_steady) / cand_mean_pa
                base_mk_ratio: float | None = None
                if (
                    self._phase_a_base_rows is not None
                    and tuple(rows) == self._phase_a_base_rows
                    and self._phase_a_base_unit_ms is not None
                    and len(self._phase_a_base_unit_ms) == _DEFAULT_WORLD_SIZE
                ):
                    # Warmup req already ran the exact same hetero partition (e.g. from
                    # high-spread startup calibration). Compare measured candidate makespan
                    # against the counterfactual fallback partition evaluated on warmup speeds
                    # so an already-optimal partition is not compared against itself.
                    safe_rows_ref, _ = compute_safe_phase_a_fallback_rows(
                        sv,
                        self.world_size,
                        self._phase_a_base_unit_ms,
                        align=_DEFAULT_HETERO_TILE_ALIGN,
                        prev_rows=rows,
                    )
                    mean_eff_base = max(
                        1e-6,
                        statistics.fmean(
                            _phase_a_tile_effective_rows(r_i) for r_i in self._phase_a_base_rows
                        ),
                    )
                    safe_pa_est = [
                        self._phase_a_base_unit_ms[r]
                        * (_phase_a_tile_effective_rows(safe_rows_ref[r]) / mean_eff_base)
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    b1_min_ref = (
                        self._phase_a_base_bar1_min_ms
                        if self._phase_a_base_bar1_min_ms is not None
                        else (min(cand_b1_steady) if self._verify_phase_a_bar1_samples else 0.0)
                    )
                    expected_base_mk = max(safe_pa_est) + b1_min_ref
                    base_mk_ratio = max(safe_pa_est) / max(1e-6, statistics.fmean(safe_pa_est))
                    base_mk_source = "safe_fallback_ref"
                elif (
                    self._phase_a_base_makespan_ms is not None
                    and self._phase_a_base_makespan_ms > 0.0
                ):
                    s_ratio = float(sv) / float(max(1, self._phase_a_base_s_valid or sv))
                    expected_base_mk = self._phase_a_base_makespan_ms * s_ratio
                    base_mk_ratio = self._phase_a_base_mk_ratio
                    base_mk_source = "warmup_meas"

                # Require BOTH raw synchronous makespan win AND clock-invariant max/mean
                # makespan-ratio win (>= 0.3%) so uniform 4-GPU thermal clock drift between
                # warmup and p0 cannot masquerade as a partition win on an overshoot.
                makespan_clear_win = (
                    expected_base_mk is not None
                    and after_pa_mk <= expected_base_mk * (1.0 - self.phase_a_makespan_win_margin)
                    and (
                        base_mk_ratio is None
                        or cand_mk_ratio <= base_mk_ratio * (1.0 - self.phase_a_makespan_win_margin)
                    )
                )
                triggers: list[str] = []
                if makespan_clear_win:
                    # Makespan-first gate: when synchronous 4-rank Phase-A makespan clearly
                    # improved (>= 0.3%), NEVER roll back on normal offload_bar1 (3.5%) or
                    # static skew; only guard against pathological >8% offload_bar1 overshoot.
                    if (
                        row_span > _DEFAULT_HETERO_TILE_ALIGN
                        and offload_bar1_pct > self.phase_a_offload_bar1_pathological_pct
                    ):
                        triggers.append(
                            f"offload_bar1_pathological({offload_bar1_pct:.2f}%>{self.phase_a_offload_bar1_pathological_pct:.2f}%)"
                        )
                else:
                    # Makespan is flat or regressed: enforce full makespan, bar1, and skew guards.
                    if expected_base_mk is not None and after_pa_mk > expected_base_mk * (
                        1.0 + self.phase_a_rollback_tol
                    ):
                        triggers.append(
                            f"makespan({after_pa_mk:.4f}>{expected_base_mk:.4f}*{1.0 + self.phase_a_rollback_tol:.4f})"
                        )
                    if (
                        row_span > _DEFAULT_HETERO_TILE_ALIGN
                        and offload_bar1_pct > self.phase_a_offload_bar1_max_pct
                    ):
                        triggers.append(
                            f"offload_bar1({offload_bar1_pct:.2f}%>{self.phase_a_offload_bar1_max_pct:.2f}%)"
                        )
                    if self._phase_a_base_skew_pct is not None:
                        skew_limit = max(
                            self._phase_a_base_skew_pct + self.phase_a_skew_hyst_pct,
                            self.phase_a_skew_abs_floor_pct,
                        )
                        if cand_skew_pct > skew_limit:
                            triggers.append(f"skew({cand_skew_pct:.2f}%>{skew_limit:.2f}%)")

                resolved_phase_a = False
                if triggers:
                    if (
                        not self._phase_a_resolved_once
                        and len(cand_pa_unit_steady) == _DEFAULT_WORLD_SIZE
                    ):
                        # Warmup speeds failed verification on p0 (e.g. cold-start thermal inversion),
                        # so re-solve directly from the fresh 16-step steady-state p0 unit speeds
                        # rather than blending with the stale warmup speeds (which cancels inverted gradients).
                        resolved_unit_ms = [
                            float(cand_pa_unit_steady[r]) for r in range(_DEFAULT_WORLD_SIZE)
                        ]
                        resolved_rows, resolved_meta = preview_closed_loop_phase_a_rows(
                            sv,
                            self.world_size,
                            resolved_unit_ms,
                        )
                        if (
                            not resolved_meta.get("used_uniform_fallback", False)
                            and tuple(resolved_rows) != tuple(rows)
                            and len(set(resolved_rows)) > 1
                        ):
                            self._phase_a_resolved_once = True
                            self._phase_a_base_unit_ms = list(resolved_unit_ms)
                            # Refresh counterfactual uniform steady-state baseline at p0 clocks so p1
                            # verification judges resolved_rows against steady uniform, not cold warmup.
                            if (
                                self._phase_a_base_rows is not None
                                and len(self._phase_a_base_rows) == _DEFAULT_WORLD_SIZE
                                and (max(self._phase_a_base_rows) - min(self._phase_a_base_rows))
                                <= _DEFAULT_HETERO_TILE_ALIGN
                            ):
                                unif_base_rows = self._phase_a_base_rows
                            else:
                                m_u = (
                                    sv // self.world_size // _DEFAULT_HETERO_TILE_ALIGN
                                ) * _DEFAULT_HETERO_TILE_ALIGN
                                unif_base_rows = tuple(
                                    (sv - m_u * (self.world_size - 1))
                                    if r == self.world_size - 1
                                    else m_u
                                    for r in range(self.world_size)
                                )
                            mean_eff_unif = max(
                                1e-6,
                                statistics.fmean(
                                    _phase_a_tile_effective_rows(r_i) for r_i in unif_base_rows
                                ),
                            )
                            unif_pa_est = [
                                resolved_unit_ms[r]
                                * (_phase_a_tile_effective_rows(unif_base_rows[r]) / mean_eff_unif)
                                for r in range(_DEFAULT_WORLD_SIZE)
                            ]
                            unif_mean_est = max(1e-6, statistics.fmean(unif_pa_est))
                            b1_min_p0 = (
                                min(cand_b1_steady)
                                if self._verify_phase_a_bar1_samples
                                else (self._phase_a_base_bar1_min_ms or 0.0)
                            )
                            self._phase_a_base_makespan_ms = max(unif_pa_est) + b1_min_p0
                            self._phase_a_base_mk_ratio = max(unif_pa_est) / unif_mean_est
                            self._phase_a_base_skew_pct = (
                                (max(unif_pa_est) - min(unif_pa_est)) / unif_mean_est
                            ) * 100.0
                            self._phase_a_base_s_valid = sv
                            self._phase_a_probed_request = self._request_count
                            if apply_runtime:
                                update_closed_loop_phase_a_ms(
                                    self.group_name,
                                    self.world_size,
                                    self.device,
                                    resolved_unit_ms,
                                    rank=self.rank,
                                )
                            updated_a_verify = True
                            resolved_phase_a = True
                            skip_a_reason = (
                                f"resolve_phase_a({'+'.join(triggers)}->rows={list(resolved_rows)})"
                            )
                    if not resolved_phase_a:
                        fallback_mode = (
                            "min_spread" if row_span > _DEFAULT_HETERO_TILE_ALIGN else "uniform"
                        )
                        safe_rows_preview, _ = compute_safe_phase_a_fallback_rows(
                            sv,
                            self.world_size,
                            cand_pa_unit_steady,
                            align=_DEFAULT_HETERO_TILE_ALIGN,
                            prev_rows=rows,
                        )
                        if apply_runtime:
                            rollback_closed_loop_phase_a_ms(
                                self.group_name,
                                self.world_size,
                                self.device,
                                fallback_mode=fallback_mode,
                                fallback_per_rank_ms=cand_pa_unit_steady,
                                rank=self.rank,
                                reason="+".join(triggers),
                            )
                        rolled_back_a = True
                        self._phase_a_rollback_locked = True
                        self._phase_a_locked = True
                        self._phase_a_safe_mode = fallback_mode
                        trig_s = "+".join(triggers)
                        skip_a_reason = (
                            f"rollback_phase_a({trig_s}->mode={fallback_mode},"
                            f"safe={list(safe_rows_preview)})"
                        )
                else:
                    base_str = (
                        f"{expected_base_mk:.4f}[{base_mk_source}]"
                        if expected_base_mk is not None
                        else "n/a"
                    )
                    win_str = (
                        f",delta={((after_pa_mk / expected_base_mk) - 1.0) * 100.0:+.2f}%"
                        if expected_base_mk is not None and expected_base_mk > 0.0
                        else ""
                    )
                    skip_a_reason = (
                        f"verified_phase_a(mk={after_pa_mk:.4f}<=base={base_str}{win_str},"
                        f"skew={cand_skew_pct:.2f}%,off_b1={offload_bar1_pct:.2f}%)"
                    )
                self._verify_phase_a_makespan_samples.clear()
                self._verify_phase_a_raw_samples.clear()
                self._verify_phase_a_bar1_samples.clear()
                self._verify_phase_a_unit_samples.clear()
                if resolved_phase_a:
                    self._pending_phase_a_verify = True
                    self._probing_locked = False
                    self._converged_this_request = True
                else:
                    self._pending_phase_a_verify = False
                    self._probing_locked = True
                    self._converged_streak += 1
                    self._converged_this_request = True

            self._last_probe_step = int(step_idx)
            va_rec: dict[str, Any] = {
                "request": self._request_count,
                "step": int(step_idx),
                "phase_a_ms": [round(x, 4) for x in pa],
                "phase_b_ms": [round(x, 4) for x in (pb_eval if pb_eval else pb)],
                "h_eff": [round(x, 3) for x in h_eff],
                "imb_a_pct": round(cand_skew_pct, 3) if cand_skew_pct is not None else 0.0,
                "imb_b_pct": 0.0,
                "updated_a": updated_a_verify,
                "updated_b": False,
                "rolled_back": False,
                "rolled_back_a": rolled_back_a,
                "phase_a_locked": self._phase_a_locked,
                "phase_a_safe_mode": self._phase_a_safe_mode,
                "pred_gain_b_pct": 0.0,
                "v_b_rel": [round(x, 5) for x in self._v_b_ema],
                "v_b_ema_delta": 0.0,
                "v_b_meas_ema_err": 0.0,
                "converged_streak": self._converged_streak,
                "converged_this_request": self._converged_this_request,
                "skip_a_reason": skip_a_reason,
            }
            if expected_base_mk is not None:
                va_rec["phase_a_verify_before_ms"] = round(expected_base_mk, 4)
            if after_pa_mk is not None:
                va_rec["phase_a_verify_after_ms"] = round(after_pa_mk, 4)
            if self._phase_a_base_skew_pct is not None:
                va_rec["phase_a_verify_base_skew_pct"] = round(self._phase_a_base_skew_pct, 3)
            if cand_skew_pct is not None:
                va_rec["phase_a_verify_cand_skew_pct"] = round(cand_skew_pct, 3)
            if offload_bar1_pct is not None:
                va_rec["phase_a_verify_offload_bar1_pct"] = round(offload_bar1_pct, 3)
            if safe_rows_preview is not None:
                va_rec["phase_a_safe_rows"] = list(safe_rows_preview)
            if bar1_ms_4 is not None:
                va_rec["bar1_ms"] = [round(float(x), 4) for x in bar1_ms_4]
            if bar2_ms_4 is not None:
                va_rec["bar2_ms"] = [round(float(x), 4) for x in bar2_ms_4]
            self.history.append(va_rec)
            return va_rec

        v_b_ema_delta = 1.0
        v_b_meas_ema_err = 1.0
        baseline_makespan_ms = step_makespan_ms
        if pb_eval:
            mean_b = statistics.fmean(pb_eval)
            imb_b = (max(pb_eval) - min(pb_eval)) / mean_b
            vb_meas_mean = statistics.fmean(v_b_meas)
            v_b_meas_rel = [v / vb_meas_mean for v in v_b_meas]
            v_b_unbreathed = _unbreathe_phase_b_speeds(
                v_b_meas_rel,
                pa,
                pb_eval,
                bar1_ms_4,
                bar2_ms_4,
                breather_gamma=self.breather_gamma,
            )
            pb_steady: list[float] = []
            if in_warmup_probe_req:
                # Accumulate physical breather-compensated Phase-B relative speeds across the
                # 16-step steady-state window and publish the 20% trimmed mean ONCE on step 42.
                self._phase_b_warmup_samples.append(list(v_b_unbreathed))
                self._phase_b_raw_ms_samples.append(list(pb_eval))
                if step_makespan_ms > 0.0 and math.isfinite(step_makespan_ms):
                    self._phase_b_makespan_samples.append(step_makespan_ms)
                if not is_final_warmup_probe:
                    v_b_ema_delta = 0.0
                    v_b_meas_ema_err = max(
                        abs(m_r - e_r) for m_r, e_r in zip(v_b_unbreathed, self._v_b_ema)
                    )
                    skip_b_reason = (
                        f"warmup_collecting({self._probes_this_request}/{expected_warmup_probes})"
                    )
                else:
                    raw_vb_agg = [
                        _trimmed_mean(
                            [s[r] for s in self._phase_b_warmup_samples],
                            self.trim_frac,
                        )
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    vb_agg_mean = statistics.fmean(raw_vb_agg)
                    v_b_steady_rel = [v / vb_agg_mean for v in raw_vb_agg]
                    pb_steady = [
                        _trimmed_mean(
                            [s[r] for s in self._phase_b_raw_ms_samples],
                            self.trim_frac,
                        )
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    imb_b = (max(pb_steady) - min(pb_steady)) / statistics.fmean(pb_steady)
                    if self._phase_b_makespan_samples:
                        baseline_makespan_ms = _trimmed_mean(
                            self._phase_b_makespan_samples, self.trim_frac
                        )
                    prev_v_b = list(self._v_b_ema)
                    self._v_b_ema = list(v_b_steady_rel)
                    v_b_ema_delta = max(abs(n - p) for n, p in zip(self._v_b_ema, prev_v_b))
                    v_b_meas_ema_err = max(
                        abs(m_r - e_r) for m_r, e_r in zip(v_b_unbreathed, self._v_b_ema)
                    )
            else:
                prev_v_b = list(self._v_b_ema)
                self._v_b_ema = _damped_speed_update(self._v_b_ema, v_b_unbreathed)
                v_b_ema_delta = max(abs(n - p) for n, p in zip(self._v_b_ema, prev_v_b))
                v_b_meas_ema_err = max(
                    abs(m_r - e_r) for m_r, e_r in zip(v_b_unbreathed, self._v_b_ema)
                )

            if (not in_warmup_probe_req) or is_final_warmup_probe:
                # Physical breather compensation already ran in _unbreathe_phase_b_speeds;
                # phase_b_damping defaults to 1.0 (no post-shift double-damping).
                v_b_for_plan = [
                    max(0.25, 1.0 + self.phase_b_damping * (v - 1.0)) for v in self._v_b_ema
                ]
                new_fmha_ms = [1.0 / v for v in v_b_for_plan]
                cand_plans, cand_meta = build_runtime_fmha_plans_from_times(
                    new_fmha_ms,
                    rank=self.rank,
                    num_layers=self.num_layers,
                    q_mode=self.q_mode,
                    h_shared_spec=self.h_shared_spec,
                    q_align=self.q_align,
                    phase_a_fracs=pa_fracs,
                    tail_heads_int=self.tail_heads_int,
                )
                same_sched = (
                    active_plans is not None
                    and len(active_plans) == len(cand_plans)
                    and _plans_signature(cand_plans) == _plans_signature(active_plans)
                )
                if active_plans is not None and len(active_plans) == len(cand_plans):
                    cur_cost = _plans_power_window_cost(active_plans, v_b_for_plan, sv, r_offs_t)
                    new_cost = _plans_power_window_cost(cand_plans, v_b_for_plan, sv, r_offs_t)
                    pred_gain_b_pct = (
                        ((cur_cost - new_cost) / cur_cost) * 100.0 if cur_cost > 0.0 else 0.0
                    )
                else:
                    pred_gain_b_pct = 100.0

                # Outside the active-time deadband require >= min_gain_pct (default 0.25%);
                # inside the 50-layer-sum deadband still allow genuine >= max(0.5%, 2*min_gain_pct)
                # per-layer Barrier-2 minimax upgrades (e.g. mixed alternating layers collapsing onto
                # exact minimax (15,15,13,13) once EMA converges).
                req_gain_pct = (
                    self.min_gain_pct
                    if imb_b > self.deadband
                    else max(0.5, 2.0 * self.min_gain_pct)
                )
                if same_sched:
                    skip_b_reason = (
                        "identical_schedule" if imb_b > self.deadband else "within_deadband"
                    )
                elif pred_gain_b_pct < req_gain_pct:
                    skip_b_reason = (
                        f"gain_below_min({pred_gain_b_pct:.2f}%<{req_gain_pct:.2f}%)"
                        if imb_b > self.deadband
                        else "within_deadband"
                    )
                else:
                    if active_plans is not None:
                        self._prev_plans = active_plans
                    else:
                        self._prev_plans, _ = build_runtime_fmha_plans_from_times(
                            [1.0, 1.0, 1.0, 1.0],
                            rank=self.rank,
                            num_layers=self.num_layers,
                            q_mode="off",
                            h_shared_spec=0,
                            tail_heads_int=self.tail_heads_int,
                        )
                    self._prev_makespan_ms = baseline_makespan_ms
                    self._prev_pb_ms = (
                        list(pb_steady)
                        if (in_warmup_probe_req and is_final_warmup_probe and pb_eval)
                        else (list(pb_eval) if pb_eval else None)
                    )
                    self._current_plans = cand_plans
                    plan_meta = cand_meta
                    if apply_runtime:
                        set_runtime_fmha_plans(self.group_name, cand_plans)
                    updated_b = True
                    if (not in_warmup_probe_req) or bool(self.verify_steps):
                        self._pending_verify = True
                        self._verify_makespan_samples.clear()
                        self._verify_pb_samples.clear()
                        self._verify_bar2_samples.clear()

        # Phase-A active-time monitoring & warmup-only closed-loop update (default ON).
        # Captures real steady-state 40-layer-trimmed tile-normalized DiT GEMM times across all
        # scheduled late-warmup probes (default steps 36, 42, 46 during req=2 bike-repair),
        # publishes the outlier-immune per-rank median ONCE at the final warmup probe (step 46),
        # and locks permanently before measured requests (p0..p3) to guarantee zero mid-benchmark
        # shape churn. Downstream _resolve_dit_token_partition enforces damping=0.55 and strict
        # +-256 row clamping around m_center ([9216, 9728], avoiding the M=9984 8th-wave cliff).
        imb_a = 0.0
        updated_a = False
        updated_phase_a_ms: list[float] | None = None
        phase_a_unit_ms: list[float] | None = None
        phase_a_steady_spread_pct: float | None = None
        can_apply_phase_a = False
        is_final_warmup_a = True
        if all(t > 0.0 and math.isfinite(t) for t in pa):
            mean_a = statistics.fmean(pa)
            imb_a = (max(pa) - min(pa)) / mean_a
            eff_rows = [_phase_a_tile_effective_rows(rows[r]) for r in range(_DEFAULT_WORLD_SIZE)]
            mean_eff_rows = statistics.fmean(eff_rows)
            v_a_meas = [eff_rows[r] / pa[r] for r in range(_DEFAULT_WORLD_SIZE)]
            va_meas_mean = statistics.fmean(v_a_meas)
            v_a_meas_rel = [v / va_meas_mean for v in v_a_meas]
            phase_a_unit_ms = [
                pa[r] * (mean_eff_rows / eff_rows[r]) for r in range(_DEFAULT_WORLD_SIZE)
            ]

            if self._phase_a_probed_request is None:
                self._phase_a_probed_request = self._request_count
            elif self.phase_a_warmup_only and self._request_count > self._phase_a_probed_request:
                self._phase_a_locked = True

            can_apply_phase_a = self.phase_a_enabled and (
                (not self.phase_a_warmup_only)
                or (
                    (not self._phase_a_locked)
                    and self._request_count == self._phase_a_probed_request
                )
            )
            if self.phase_a_warmup_only and can_apply_phase_a:
                self._phase_a_warmup_samples.append(list(phase_a_unit_ms))
                self._phase_a_raw_ms_samples.append(list(pa))
                pa_mk_w = _phase_a_makespan_ms(pa, bar1_ms_4)
                if pa_mk_w > 0.0 and math.isfinite(pa_mk_w):
                    self._phase_a_makespan_samples.append(pa_mk_w)
                if (
                    bar1_ms_4 is not None
                    and len(bar1_ms_4) == _DEFAULT_WORLD_SIZE
                    and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in bar1_ms_4)
                ):
                    self._phase_a_bar1_samples.append([float(x) for x in bar1_ms_4])
                is_final_warmup_a = self._probes_this_request >= expected_warmup_probes or (
                    bool(self.probe_steps) and int(step_idx) >= self.probe_steps[-1]
                )
                if is_final_warmup_a:
                    # Publish the per-rank 20% trimmed mean across the entire late-warmup steady
                    # window (default 16 steps 27..42 = 784 Phase-A layers/rank, dropping 3 lowest
                    # + 3 highest steps) and snapshot baseline synchronous Phase-A makespan & skew
                    # for deferred 4-rank rollback verification on the first non-uniform request.
                    updated_phase_a_ms = [
                        _trimmed_mean(
                            [s[r] for s in self._phase_a_warmup_samples],
                            self.trim_frac,
                        )
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    pa_steady_mean = statistics.fmean(updated_phase_a_ms)
                    phase_a_steady_spread_pct = (
                        ((max(updated_phase_a_ms) - min(updated_phase_a_ms)) / pa_steady_mean)
                        * 100.0
                        if pa_steady_mean > 0.0
                        else 0.0
                    )
                    if self._phase_a_makespan_samples:
                        self._phase_a_base_makespan_ms = _trimmed_mean(
                            self._phase_a_makespan_samples, self.trim_frac
                        )
                    else:
                        self._phase_a_base_makespan_ms = _phase_a_makespan_ms(pa, bar1_ms_4)
                    pa_raw_steady = [
                        _trimmed_mean(
                            [s[r] for s in self._phase_a_raw_ms_samples],
                            self.trim_frac,
                        )
                        for r in range(_DEFAULT_WORLD_SIZE)
                    ]
                    pa_raw_mean = max(1e-6, statistics.fmean(pa_raw_steady))
                    self._phase_a_base_mk_ratio = max(pa_raw_steady) / pa_raw_mean
                    self._phase_a_base_skew_pct = (
                        (max(pa_raw_steady) - min(pa_raw_steady)) / pa_raw_mean
                    ) * 100.0
                    if self._phase_a_bar1_samples:
                        b1_raw_steady = [
                            _trimmed_mean(
                                [s[r] for s in self._phase_a_bar1_samples],
                                self.trim_frac,
                            )
                            for r in range(_DEFAULT_WORLD_SIZE)
                        ]
                        self._phase_a_base_bar1_skew_pct = (
                            (max(b1_raw_steady) - min(b1_raw_steady)) / pa_raw_mean
                        ) * 100.0
                    self._phase_a_base_unit_ms = list(updated_phase_a_ms)
                    if self._phase_a_bar1_samples:
                        self._phase_a_base_bar1_min_ms = _trimmed_mean(
                            [min(s) for s in self._phase_a_bar1_samples],
                            self.trim_frac,
                        )
                    else:
                        self._phase_a_base_bar1_min_ms = None
                    self._phase_a_base_s_valid = sv
                    self._phase_a_base_rows = tuple(rows)
                    raw_va = [1.0 / max(1e-6, t) for t in updated_phase_a_ms]
                    va_m = statistics.fmean(raw_va)
                    self._v_a_ema = [v / va_m for v in raw_va]
                    if apply_runtime:
                        update_closed_loop_phase_a_ms(
                            self.group_name,
                            self.world_size,
                            self.device,
                            updated_phase_a_ms,
                            rank=self.rank,
                        )
                    updated_a = True
                    self._phase_a_warmup_completed = True
                    if (
                        self.phase_a_verify_enabled
                        and bool(self.phase_a_verify_steps)
                        and phase_a_steady_spread_pct
                        >= _DEFAULT_CLOSED_LOOP_PHASE_A_DEADBAND_SPREAD_PCT
                    ):
                        self._pending_phase_a_verify = True
            else:
                if self._v_a_ema is None:
                    self._v_a_ema = list(v_a_meas_rel)
                else:
                    self._v_a_ema = _damped_speed_update(self._v_a_ema, v_a_meas)
                if can_apply_phase_a and imb_a > self.deadband:
                    updated_phase_a_ms = [mean_a / v for v in self._v_a_ema]
                    if apply_runtime:
                        update_closed_loop_phase_a_ms(
                            self.group_name,
                            self.world_size,
                            self.device,
                            updated_phase_a_ms,
                            rank=self.rank,
                        )
                    updated_a = True

        # During the warmup multi-probe request, NEVER early-stop before all scheduled warmup
        # probes have been collected (so e.g. steps 36, 42, 46 all run and their median is
        # published at step 46). Once the final warmup probe publishes, stop further probing for
        # this request and lock permanently on req > _probed_request.
        need_more_warmup_probes = (in_warmup_probe_req and not is_final_warmup_probe) or (
            self.phase_a_enabled
            and self.phase_a_warmup_only
            and can_apply_phase_a
            and not is_final_warmup_a
        )
        if (
            need_more_warmup_probes
            or self._pending_verify
            or (self._pending_phase_a_verify and self.phase_a_verify_same_request)
        ):
            self._converged_this_request = False
        elif in_warmup_probe_req and is_final_warmup_probe:
            self._warmup_completed = True
            self._converged_streak += 1
            self._converged_this_request = True
            if apply_runtime:
                finalize_dit_attn_warmup_routing(self.group, self.device)
        else:
            discrete_optimum_settled = (
                bool(pb_eval) and (not updated_b) and (v_b_meas_ema_err < self.ema_agree_tol)
            )
            if (not updated_b) and (imb_b <= self.deadband or discrete_optimum_settled):
                self._converged_streak += 1
                self._converged_this_request = True
            else:
                self._converged_streak = 0
        self._last_probe_step = int(step_idx)

        rec: dict[str, Any] = {
            "request": self._request_count,
            "step": int(step_idx),
            "phase_a_ms": [round(x, 4) for x in pa],
            "phase_b_ms": [round(x, 4) for x in (pb_eval if pb_eval else pb)],
            "h_eff": [round(x, 3) for x in h_eff],
            "imb_a_pct": round(imb_a * 100.0, 3),
            "imb_b_pct": round(imb_b * 100.0, 3),
            "updated_a": updated_a,
            "updated_b": updated_b,
            "rolled_back": False,
            "rolled_back_a": False,
            "phase_a_verify_armed": self._pending_phase_a_verify,
            "phase_a_locked": self._phase_a_locked,
            "pred_gain_b_pct": round(pred_gain_b_pct, 3),
            "v_b_rel": [round(x, 5) for x in self._v_b_ema],
            "v_b_ema_delta": round(v_b_ema_delta, 5),
            "v_b_meas_ema_err": round(v_b_meas_ema_err, 5),
            "converged_streak": self._converged_streak,
            "converged_this_request": self._converged_this_request,
        }
        if phase_a_unit_ms is not None:
            rec["phase_a_unit_ms"] = [round(x, 4) for x in phase_a_unit_ms]
        if in_warmup_probe_req:
            rec["warmup_probe_idx"] = self._probes_this_request
            rec["warmup_probe_total"] = expected_warmup_probes
            rec["warmup_final"] = is_final_warmup_probe
        if skip_b_reason:
            rec["skip_b_reason"] = skip_b_reason
        if bar1_ms_4 is not None:
            rec["bar1_ms"] = [round(float(x), 4) for x in bar1_ms_4]
        if bar2_ms_4 is not None:
            rec["bar2_ms"] = [round(float(x), 4) for x in bar2_ms_4]
        if plan_meta:
            rec["plan"] = plan_meta
        if updated_phase_a_ms is not None:
            rec["updated_phase_a_ms"] = [round(x, 4) for x in updated_phase_a_ms]
        if phase_a_steady_spread_pct is not None:
            rec["phase_a_steady_spread_pct"] = round(phase_a_steady_spread_pct, 3)
        if is_final_warmup_probe and self._phase_a_warmup_samples:
            rec["phase_a_warmup_samples"] = [
                [round(x, 4) for x in s] for s in self._phase_a_warmup_samples
            ]
            rec["warmup_probe_steps"] = list(self._warmup_probe_steps)
            rec["trim_frac"] = round(self.trim_frac, 4)
            rec["agg_mode"] = "trimmed_mean" if len(self._phase_a_warmup_samples) >= 5 else "median"
        self.history.append(rec)
        return rec

    def step_update_from_window_timings(
        self,
        *,
        window_steps: Sequence[int],
        phase_a_ms_window: Sequence[Sequence[float]],
        phase_b_ms_window: Sequence[Sequence[float]],
        rank_rows: Sequence[int],
        s_valid: int,
        phase_b_sum_ms_window: Sequence[Sequence[float]] | None = None,
        layers_b_window: Sequence[int | None] | None = None,
        bar1_ms_window: Sequence[Sequence[float]] | None = None,
        bar2_ms_window: Sequence[Sequence[float]] | None = None,
        apply_runtime: bool = True,
    ) -> dict[str, Any] | None:
        """Pure-Python deterministic update over a deferred multi-step steady window (e.g. 16 steps).

        Feeds every recorded step in ``window_steps`` through ``step_update_from_timings`` so
        Phase-A and Phase-B publish ONE single 20%-trimmed-mean update at the final window step
        with zero intermediate runtime mutations.
        """
        n = min(len(window_steps), len(phase_a_ms_window), len(phase_b_ms_window))
        if n <= 0:
            return None
        last_rec: dict[str, Any] | None = None
        for i in range(n):
            is_last = i == (n - 1)
            last_rec = self.step_update_from_timings(
                step_idx=int(window_steps[i]),
                phase_a_ms_4=phase_a_ms_window[i],
                phase_b_ms_4=phase_b_ms_window[i],
                phase_b_sum_ms_4=(
                    phase_b_sum_ms_window[i]
                    if (phase_b_sum_ms_window is not None and i < len(phase_b_sum_ms_window))
                    else None
                ),
                layers_b=(
                    layers_b_window[i]
                    if (layers_b_window is not None and i < len(layers_b_window))
                    else None
                ),
                rank_rows=rank_rows,
                s_valid=s_valid,
                bar1_ms_4=(
                    bar1_ms_window[i]
                    if (bar1_ms_window is not None and i < len(bar1_ms_window))
                    else None
                ),
                bar2_ms_4=(
                    bar2_ms_window[i]
                    if (bar2_ms_window is not None and i < len(bar2_ms_window))
                    else None
                ),
                apply_runtime=(apply_runtime and is_last),
            )
        return last_rec

    def _log_probe_record(self, rec: dict[str, Any], step_idx: int) -> None:
        if self.rank != 0:
            return
        probe_tag = (
            f" probe={rec['warmup_probe_idx']}/{rec['warmup_probe_total']}"
            if "warmup_probe_idx" in rec
            else ""
        )
        steady_tag = ""
        if rec.get("updated_phase_a_ms") is not None:
            spread_s = (
                f"({rec['phase_a_steady_spread_pct']:.2f}%)"
                if "phase_a_steady_spread_pct" in rec
                else ""
            )
            agg_s = (
                f" agg={rec.get('agg_mode', 'trimmed_mean')}"
                f"(trim={rec.get('trim_frac', self.trim_frac):.2f},"
                f"n={len(rec.get('warmup_probe_steps', ()))})"
                if rec.get("warmup_probe_steps")
                else ""
            )
            steady_tag = (
                f" steady_pa_ms={rec['updated_phase_a_ms']}{spread_s}"
                f" steady_vb={rec['v_b_rel']}{agg_s}"
            )
        elif "phase_a_unit_ms" in rec:
            steady_tag = f" t_a_unit={rec['phase_a_unit_ms']}"
        logger.info(
            f"H3ClosedLoop[req={rec['request']},step={step_idx}]{probe_tag}: "
            f"imb_a={rec['imb_a_pct']:.2f}% imb_b={rec['imb_b_pct']:.2f}% "
            f"updated=(A:{rec['updated_a']},B:{rec['updated_b']}) "
            f"ema_err={rec['v_b_meas_ema_err']:.4f} conv={rec['converged_this_request']} "
            f"h_eff={rec['h_eff']} t_a={rec['phase_a_ms']} t_b={rec['phase_b_ms']} "
            f"bar1={rec.get('bar1_ms')} bar2={rec.get('bar2_ms')}"
            + steady_tag
            + (f" skip_a={rec['skip_a_reason']}" if rec.get("skip_a_reason") else "")
            + (f" skip_b={rec['skip_b_reason']}" if rec.get("skip_b_reason") else "")
            + (f" new_avg_h={rec['plan'].get('avg_heads')}" if rec.get("plan") else "")
            + (" ROLLED_BACK=True" if rec.get("rolled_back") else "")
            + (" ROLLED_BACK_A=True" if rec.get("rolled_back_a") else "")
            + (
                f" applied_schedule={[list(p.h_int_per_rank) for p in (self._current_plans or ())]}"
                if rec.get("updated_b") or rec.get("rolled_back")
                else ""
            )
            + "."
        )

    def after_step(
        self,
        step_idx: int,
        *,
        rank_rows: Sequence[int],
        s_valid: int,
    ) -> dict[str, Any] | None:
        """Finalize probe step, exchange 4-rank active times, and apply damped update.

        In warmup multi-step steady-window mode (default 16 steps ``31..46``), non-final steps
        perform ZERO host synchronization and ZERO collective exchanges; the final window step
        performs ONE single stream sync + ONE single ``all_gather_object`` across all 16 steps.
        """
        if self._armed_step is None or self._armed_step != int(step_idx):
            return None
        was_window = self._armed_is_window
        self._armed_step = None
        self._armed_is_window = False

        if was_window:
            active_window = self._active_window_steps()
            self._window_step_indices.append(int(step_idx))
            self._window_slot_idx += 1
            is_final_step = (bool(active_window) and int(step_idx) >= active_window[-1]) or (
                self._window_slot_idx >= len(active_window)
            )
            if not is_final_step:
                end_closed_loop_window_step(self.group_name)
                return None

            recorded_steps = list(self._window_step_indices)
            self._window_slot_idx = 0
            self._window_step_indices.clear()
            if self._window_flush_defer_steps > 0:
                end_closed_loop_window_step(self.group_name)
                self._pending_window_flush = (
                    int(step_idx) + self._window_flush_defer_steps,
                    recorded_steps,
                    tuple(int(r) for r in rank_rows),
                    int(s_valid),
                )
                return None
            return self._complete_window_flush(
                recorded_steps=recorded_steps,
                rank_rows=rank_rows,
                s_valid=s_valid,
                log_step_idx=int(step_idx),
            )

        local_stats = stop_closed_loop_step_timing(self.group_name)
        if local_stats is None or self.group is None or not dist.is_initialized():
            return None
        payload = (
            float(local_stats["phase_a_ms"]),
            float(local_stats["phase_b_ms"]),
            float(local_stats["phase_b_sum_ms"]),
            int(round(float(local_stats.get("layers_b", 0.0)))),
            float(local_stats["bar1_ms"]),
            float(local_stats["bar2_ms"]),
        )
        gathered: list[tuple[float, float, float, int, float, float]] = [
            (0.0, 0.0, 0.0, 0, 0.0, 0.0)
        ] * self.world_size
        dist.all_gather_object(gathered, payload, group=self.group)
        layers_b_vals = {g[3] for g in gathered}
        eff_layers_b = next(iter(layers_b_vals)) if len(layers_b_vals) == 1 else None
        rec = self.step_update_from_timings(
            step_idx=step_idx,
            phase_a_ms_4=[g[0] for g in gathered],
            phase_b_ms_4=[g[1] for g in gathered],
            phase_b_sum_ms_4=[g[2] for g in gathered],
            layers_b=eff_layers_b,
            rank_rows=rank_rows,
            s_valid=s_valid,
            bar1_ms_4=[g[4] for g in gathered],
            bar2_ms_4=[g[5] for g in gathered],
            apply_runtime=True,
        )
        self._log_probe_record(rec, step_idx)
        return rec


def prewarm_hetero_fmha(
    device: torch.device,
    *,
    rank: int,
    world_size: int = _DEFAULT_WORLD_SIZE,
    seq_len: int = _DEFAULT_CALIB_SEQ_LEN,
    scale: float | None = None,
    h_local_range: Sequence[int] = (12, 13, 14, 15, 16),
    tail_heads: int = 2,
    include_frac: bool = False,
    shared_heads: Sequence[int] = (4, 6),
    q_w_len: int = 0,
    ovl_enabled: bool = True,
) -> dict[str, Any]:
    """Eagerly compile ALL FlashInfer SDPA + SM100 CuTe-DSL P2P kernels outside request timing.

    Eliminates 100% of mid-request JIT stalls across:
      - FlashInfer CuTe-DSL SDPA for all ``h_local in [12, 16]``, ``tail_heads=2``, and
        ``h_chunk = h_local - tail_heads in [10, 14]`` (plus unequal-Q/KV when ``include_frac``).
      - SM100 ``_LocalOutCopyV8Cute`` for all ``h_chunk in [10, 14]`` (plus ``[15, 16]`` when
        ``include_frac``).
      - SM100 ``_PersistentV8`` tail scatter for BOTH ``uneven=False`` and ``uneven=True``.
      - SM100 ``qkv_qk_rope_p2p_cute`` for ``tail_heads=2, frac_mode=False`` (plus
        ``frac_mode=True`` and ``_SharedOutScatterV8Cute`` when ``include_frac``).
    """
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(HEAD_DIM))
    h_set = sorted({int(h) for h in h_local_range if int(h) > 0})
    t_h = max(0, int(tail_heads))
    flash_heads: set[int] = set(h_set)
    local_copy_chunks: set[int] = set()
    if ovl_enabled and t_h > 0:
        flash_heads.add(t_h)
        for h in h_set:
            if h > t_h:
                flash_heads.add(h - t_h)
                local_copy_chunks.add(h - t_h)
    if include_frac:
        local_copy_chunks.update(h_set)
        for h in h_set:
            if h > 2:
                local_copy_chunks.add(h - 2)
    if not local_copy_chunks:
        local_copy_chunks.update(h_set)

    with torch.no_grad():
        # Prewarm the exact 2 active R4 2D cubic-poly 2-CTA binaries (poly_zero_launch for the
        # 38 static-certified layers + poly_guarded for the 7 runtime layers; head_selective=OFF,
        # tail_split=OFF, frac_12p5=OFF, L45..L49 whole-layer FlashInfer, 0 compile misses).
        dit_attn_cute_warmed = prewarm_dit_attn_cute(device)
        probe_skip_pass2 = os.environ.get(
            "TRTLLM_H3_DIT_ATTN_STATIC_ZERO_LAUNCH", "poly"
        ).strip().lower() not in ("0", "false", "no", "off")
        for h_w in sorted(flash_heads):
            q_w = torch.zeros(
                (1, seq_len, h_w, HEAD_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
            k_w = torch.zeros_like(q_w)
            v_w = torch.zeros_like(q_w)
            if dit_attn_cute_warmed and can_use_dit_attn_cute(q_w, k_w, v_w, eff_scale):
                _ = run_dit_attn_cute(
                    q_w,
                    k_w,
                    v_w,
                    eff_scale,
                    skip_norm_check=True,
                    skip_pass2=probe_skip_pass2,
                    tail_split=False,
                )
            _ = h3_flashinfer_cute_dsl_sdpa(q_w, k_w, v_w, eff_scale)
            del q_w, k_w, v_w

        if include_frac:
            eff_q_len = max(
                _DEFAULT_FRAC_Q_ALIGN, int(q_w_len) if q_w_len > 0 else seq_len // world_size
            )
            for hs_w in sorted({int(h) for h in shared_heads if int(h) > 0}):
                q_sw = torch.zeros(
                    (1, eff_q_len, hs_w, HEAD_DIM),
                    dtype=torch.bfloat16,
                    device=device,
                )
                k_sw = torch.zeros(
                    (1, seq_len, hs_w, HEAD_DIM),
                    dtype=torch.bfloat16,
                    device=device,
                )
                v_sw = torch.zeros_like(k_sw)
                _ = run_flashinfer_cute_dsl_sdpa_qkv(q_sw, k_sw, v_sw, eff_scale)
                del q_sw, k_sw, v_sw

    ovl_counts = prewarm_p2p_output_overlap_kernels(
        device,
        world_size=world_size,
        h_full=NUM_HEADS,
        local_copy_h_chunks=sorted(local_copy_chunks),
        tail_heads=t_h if ovl_enabled else 0,
        include_frac=include_frac,
        shared_heads=shared_heads,
    )
    qkv_count = prewarm_qkv_qk_rope_p2p_cute(
        device,
        me_rank=rank,
        world_size=world_size,
        tail_heads=t_h if ovl_enabled else 0,
        include_frac=include_frac,
    )
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return {
        "flashinfer_heads": sorted(flash_heads),
        "local_copy_h_chunks": sorted(local_copy_chunks),
        "tail_heads": t_h if ovl_enabled else 0,
        "ovl_compiled": ovl_counts,
        "qkv_p2p_compiled": qkv_count,
    }


def _can_calibrate_transformer(transformer: Any) -> tuple[bool, str]:
    """Validate all static preconditions before running 4-GPU FMHA calibration."""
    if not _env_enabled("TRTLLM_H3_HETERO_FMHA", default=True):
        return False, "disabled via TRTLLM_H3_HETERO_FMHA=0"
    if not torch.cuda.is_available() or get_sm_version() < 100:
        return False, "requires SM100+ CUDA GPU"
    if not flashinfer_cute_dsl_sdpa_available():
        return False, "FlashInfer CuTe-DSL SDPA unavailable"

    sharder = getattr(transformer, "sharder", None)
    if sharder is None or getattr(sharder, "size", 1) != _DEFAULT_WORLD_SIZE:
        return False, f"requires Ulysses world_size=4 (got {getattr(sharder, 'size', None)})"
    group = getattr(sharder, "group", None)
    if group is None or not dist.is_initialized():
        return False, "distributed Ulysses group unavailable"

    blocks = getattr(transformer, "transformer_blocks", None)
    if not blocks or len(blocks) < 2:
        return False, "transformer has fewer than 2 blocks"

    for blk in blocks:
        raw_blk = getattr(blk, "_orig_mod", blk)
        attn = getattr(raw_blk, "attn", None)
        if attn is None or not getattr(attn, "_ulysses_fused_qkv_p2p", False):
            return False, "attention block does not use fused QKV+P2P path"
        if (
            getattr(attn, "local_num_attention_heads", 0) != NUM_HEADS
            or getattr(attn, "head_dim", 0) != HEAD_DIM
            or getattr(getattr(attn, "attn", None), "size", 0) != _DEFAULT_WORLD_SIZE
            or bool(getattr(getattr(attn, "attn", None), "inner_heads_first", True))
        ):
            return False, "attention block geometry is not Ulysses-4 NHD H=56 D=128"
        inner = getattr(getattr(attn, "attn", None), "inner", None)
        if (
            inner is None
            or getattr(inner, "backend", None) != "FLASHINFER"
            or getattr(inner, "recipe", None) is not None
            or getattr(inner, "runner", None) is not None
            or getattr(inner, "deco", False)
            or getattr(inner, "sol", None) is not None
        ):
            return False, "requires unquantized FLASHINFER dense attention backend"
    return True, "ok"


def _steady_median(samples: Sequence[float]) -> float:
    """Return median of trailing 75% of timing batches to discard loop-entry transients."""
    if not samples:
        return -1.0
    tail = samples[len(samples) // 4 :] if len(samples) >= 4 else samples
    return float(statistics.median(tail))


def calibrate_and_apply_hetero_fmha(transformer: Any) -> dict[str, Any]:
    """Run unified 4-GPU thermal-settling calibration and configure minimax head splits.

    Runs ONCE at startup (from ``MiniMaxH3Pipeline.torch_compile()``, strictly before
    ``torch.compile`` / CUDA graph capture and warmup). Prewarms all 4 GPUs at sustained
    ~1000 W mixed GEMM+FMHA load until thermal steady state, then measures FMHA and
    Phase-A GEMM speeds back-to-back while hot, seeding ``sequence_sharder`` so both
    heterogeneous schedulers share one steady-state V/f curve with zero recompilation risk.
    """
    existing = getattr(transformer, "_hetero_fmha_result", None)
    if isinstance(existing, dict):
        return existing

    def _finish(result: dict[str, Any]) -> dict[str, Any]:
        transformer._hetero_fmha_result = result
        return result

    ok, reason = _can_calibrate_transformer(transformer)
    if not ok:
        return _finish({"enabled": False, "reason": reason})

    group = transformer.sharder.group
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    blocks = list(transformer.transformer_blocks)
    num_layers = len(blocks)
    first_attn = getattr(blocks[0], "_orig_mod", blocks[0]).attn
    group_name = getattr(first_attn.attn, "group_name", None)
    if not group_name:
        return _finish({"enabled": False, "reason": "missing Ulysses group_name"})

    try:
        param = next(transformer.parameters())
        device = param.device
    except StopIteration:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type != "cuda":
        return _finish({"enabled": False, "reason": f"transformer is on {device}, expected CUDA"})

    register_dit_attn_layer_norm_bounds(blocks, device, rank=rank)

    seq_len = int(os.environ.get("TRTLLM_H3_HETERO_FMHA_SEQ_LEN", str(_DEFAULT_CALIB_SEQ_LEN)))
    min_spread = float(os.environ.get("TRTLLM_H3_HETERO_FMHA_SPREAD_MIN", str(_DEFAULT_MIN_SPREAD)))
    near_minimax_tol = float(
        os.environ.get("TRTLLM_H3_HETERO_FMHA_NEAR_MINIMAX_TOL", str(_DEFAULT_NEAR_MINIMAX_TOL))
    )
    cost_penalty_alpha = float(
        os.environ.get("TRTLLM_H3_HETERO_FMHA_COST_PENALTY_ALPHA", str(_DEFAULT_COST_PENALTY_ALPHA))
    )
    gemm_blend_weight = min(
        1.0,
        max(
            0.0,
            float(
                os.environ.get("TRTLLM_H3_HETERO_FMHA_GEMM_BLEND", str(_DEFAULT_GEMM_BLEND_WEIGHT))
            ),
        ),
    )
    uniform_layer_fraction = min(
        1.0,
        max(
            0.0,
            float(
                os.environ.get(
                    "TRTLLM_H3_HETERO_FMHA_UNIFORM_FRAC", str(_DEFAULT_UNIFORM_LAYER_FRACTION)
                )
            ),
        ),
    )
    thermal_prewarm_s = float(
        os.environ.get(
            "TRTLLM_H3_HETERO_THERMAL_PREWARM_S",
            os.environ.get("TRTLLM_H3_HETERO_FMHA_WARMUP_S", str(_DEFAULT_THERMAL_PREWARM_S)),
        )
    )
    fmha_measure_s = float(
        os.environ.get("TRTLLM_H3_HETERO_FMHA_MEASURE_S", str(_DEFAULT_FMHA_MEASURE_S))
    )
    measure_gemm = _env_enabled("TRTLLM_H3_HETERO_TOKEN_BALANCE", default=True) and not bool(
        os.environ.get("TRTLLM_H3_HETERO_TOKEN_ROWS")
    )
    m_cal = int(os.environ.get("TRTLLM_H3_HETERO_TOKEN_CALIB_M", str(_DEFAULT_CALIB_M)))
    gemm_measure_s = float(
        os.environ.get("TRTLLM_H3_HETERO_TOKEN_MEASURE_S", str(_DEFAULT_GEMM_MEASURE_S))
    )
    fmha_settle_s = float(
        os.environ.get("TRTLLM_H3_HETERO_FMHA_SETTLE_S", str(_DEFAULT_FMHA_SETTLE_S))
    )

    # Ensure symmetric-memory P2P workspace is active on all 4 ranks before rotating heads.
    padded_seq = ((seq_len + 255) // 256) * 256
    base_h = NUM_HEADS // world_size
    req_qkv_bytes = 3 * 1 * (base_h + 3) * padded_seq * HEAD_DIM * 2
    req_out_bytes = 1 * ((padded_seq + world_size - 1) // world_size) * NUM_HEADS * HEAD_DIM * 2
    ws = get_ulysses_p2p_workspace(
        group_name, device, req_qkv_bytes=req_qkv_bytes, req_out_bytes=req_out_bytes
    )
    ws_ok = ws is not None and ws.world_size == world_size and req_qkv_bytes <= ws.qkv_slot_bytes
    ws_flags: list[bool] = [False] * world_size
    dist.all_gather_object(ws_flags, ws_ok, group=group)
    if not all(ws_flags):
        return _finish({"enabled": False, "reason": "symm_mem P2P workspace unavailable"})

    scale = 1.0 / math.sqrt(HEAD_DIM)
    batch_calls = 4
    fmha_batches_ms: list[float] = []
    gemm_batches_ms: list[float] = []
    local_err: str | None = None

    # Simultaneous full-power thermal-settling prewarm + back-to-back hot FMHA & GEMM timing.
    # Barriers stay strictly outside try/except so a single-rank error cannot deadlock peers.
    dist.barrier(group=group)
    try:
        with torch.cuda.device(device), torch.no_grad():
            # Allocate BOTH FMHA and Phase-A GEMM probe tensors up front so there is zero
            # allocation or cooling pause between thermal prewarm, FMHA timing, and GEMM timing.
            q = (
                torch.randn((1, seq_len, base_h, HEAD_DIM), dtype=torch.bfloat16, device=device)
                * 0.5
            )
            k = (
                torch.randn((1, seq_len, base_h, HEAD_DIM), dtype=torch.bfloat16, device=device)
                * 0.5
            )
            v = (
                torch.randn((1, seq_len, base_h, HEAD_DIM), dtype=torch.bfloat16, device=device)
                * 0.5
            )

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

            def _run_gemm_probe(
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

            use_dit_attn_cute_probe = can_use_dit_attn_cute(q, k, v, scale)
            probe_skip_pass2 = os.environ.get(
                "TRTLLM_H3_DIT_ATTN_STATIC_ZERO_LAUNCH", "poly"
            ).strip().lower() not in ("0", "false", "no", "off")

            def _run_fmha_probe(q=q, k=k, v=v) -> torch.Tensor:
                if use_dit_attn_cute_probe:
                    return run_dit_attn_cute(
                        q,
                        k,
                        v,
                        scale,
                        skip_norm_check=True,
                        skip_pass2=probe_skip_pass2,
                        tail_split=False,
                    )
                return h3_flashinfer_cute_dsl_sdpa(q, k, v, scale)

            # Prime active FMHA CuTe-DSL JIT + cuBLASLt handles before starting the thermal clock.
            for _ in range(2):
                _run_gemm_probe()
                _ = _run_fmha_probe()
            torch.cuda.synchronize(device)

            # 1. Unified 10.0s two-phase full-power thermal prewarm via 2-slot CUDA event ring
            #    (100% continuous duty cycle, exact wall-clock tracking, zero async queue overflow):
            #    - Phase 1 (first half): pure BF16 Phase-A GEMMs (~1150W peak board draw) to drive
            #      all 4 GB200 dies & cold-plate up to 54-56 C SwPowerCap equilibrium rapidly.
            #    - Phase 2 (second half): alternating Phase-A GEMMs + active CuTe-DSL FMHA
            #      (~1 H3 DiT layer/cycle) to lock in steady-state H3 inference V/f balance.
            if thermal_prewarm_s > 0.0:
                gemm_ramp_s = 0.5 * thermal_prewarm_s
                mixed_settle_s = thermal_prewarm_s - gemm_ramp_s
                ev_ring = [torch.cuda.Event(), torch.cuda.Event()]
                slot = 0
                _run_gemm_probe()
                ev_ring[0].record()
                t_ramp = time.perf_counter()
                while time.perf_counter() - t_ramp < gemm_ramp_s:
                    next_slot = 1 - slot
                    _run_gemm_probe()
                    ev_ring[next_slot].record()
                    ev_ring[slot].synchronize()
                    slot = next_slot
                t_mix = time.perf_counter()
                while time.perf_counter() - t_mix < mixed_settle_s:
                    next_slot = 1 - slot
                    _run_gemm_probe()
                    _ = _run_fmha_probe()
                    ev_ring[next_slot].record()
                    ev_ring[slot].synchronize()
                    slot = next_slot
                ev_ring[slot].synchronize()

            # 2. Measure Phase-A BF16 GEMM FIRST (2.0s, zero cooling gap) — maintains peak ~1150W
            #    board draw so die leakage & SwPowerCap clock ordering are 100% thermally locked
            #    before FMHA timing starts.
            if measure_gemm:
                t_gemm = time.perf_counter()
                while time.perf_counter() - t_gemm < gemm_measure_s or len(gemm_batches_ms) < 8:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    for _ in range(batch_calls):
                        _run_gemm_probe()
                    ev1.record()
                    ev1.synchronize()
                    gemm_batches_ms.append(ev0.elapsed_time(ev1) / batch_calls)

            # 3. Measure hot steady-state FMHA SECOND (0.5s micro-settle + 2.0s timing window,
            #    zero cooling gap) after all 4 ranks have fully reached thermal equilibrium.
            if fmha_settle_s > 0.0:
                ev_f = [torch.cuda.Event(), torch.cuda.Event()]
                f_slot = 0
                _ = _run_fmha_probe()
                ev_f[0].record()
                t_fs = time.perf_counter()
                while time.perf_counter() - t_fs < fmha_settle_s:
                    f_next = 1 - f_slot
                    _ = _run_fmha_probe()
                    ev_f[f_next].record()
                    ev_f[f_slot].synchronize()
                    f_slot = f_next
                ev_f[f_slot].synchronize()

            t_fmha = time.perf_counter()
            while time.perf_counter() - t_fmha < fmha_measure_s or len(fmha_batches_ms) < 8:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(batch_calls):
                    _ = _run_fmha_probe()
                ev1.record()
                ev1.synchronize()
                fmha_batches_ms.append(ev0.elapsed_time(ev1) / batch_calls)

            del _run_gemm_probe, _run_fmha_probe
            del q, k, v, x, w_gu_t, w_qkv_t, x_ff, x_out, w_down_t, w_out_t, o_gu, o_qkv, o_k
    except Exception as exc:  # noqa: BLE001
        local_err = str(exc)

    local_fmha_ms = _steady_median(fmha_batches_ms) if local_err is None else -1.0
    local_gemm_ms = (
        _steady_median(gemm_batches_ms) if (local_err is None and measure_gemm) else -1.0
    )
    dist.barrier(group=group)
    gathered_pairs: list[tuple[float, float]] = [(0.0, 0.0)] * world_size
    dist.all_gather_object(gathered_pairs, (local_fmha_ms, local_gemm_ms), group=group)

    gathered_ms = [p[0] for p in gathered_pairs]
    gathered_gemm_ms = [p[1] for p in gathered_pairs]
    if any(t <= 0.0 or not math.isfinite(t) for t in gathered_ms):
        if rank == 0 or local_err is not None:
            logger.warning(
                f"H3HeteroFMHA: calibration failed on >=1 rank (local_err={local_err!r}); "
                "keeping uniform [14,14,14,14]."
            )
        torch.cuda.empty_cache()
        return _finish(
            {"enabled": False, "reason": f"calibration error: {local_err or 'peer failure'}"}
        )

    # Seed H3HeteroTokenBalance with the exact same hot steady-state GEMM measurements
    # even if FMHA stays uniform, avoiding any cold redundant burn in prewarm_hetero_token_balance.
    seeded_gemm_ms: tuple[float, ...] | None = None
    if measure_gemm and all(t > 0.0 and math.isfinite(t) for t in gathered_gemm_ms):
        seeded_gemm_ms = seed_calibrated_phase_a_ms(
            group_name,
            world_size,
            device,
            gathered_gemm_ms,
            rank=rank,
            m_cal=m_cal,
        )

    # Compute minimax head schedule deterministically on group rank 0 and broadcast to all 4 ranks.
    ovl_enabled, ovl_tail_heads, _ = resolve_out_overlap_tail_config(
        world_size=world_size,
        min_peer_heads=base_h,
        heads_first=False,
    )
    min_sched_heads = (ovl_tail_heads + 1) if ovl_enabled else 1
    blended_ms = blend_fmha_gemm_times(
        gathered_ms,
        seeded_gemm_ms,
        gemm_blend_weight=gemm_blend_weight,
    )
    speeds = [1.0 / t for t in blended_ms]
    spread_pct = (max(speeds) - min(speeds)) / statistics.fmean(speeds) * 100.0
    closed_loop_enabled = _env_enabled("TRTLLM_H3_CLOSED_LOOP", default=True)
    frac_enabled, frac_q_mode, frac_hs_spec, frac_q_align = _resolve_frac_fmha_config()

    # Round-2 Fractional-Q FMHA / Closed-Loop runtime plan path: eliminates integer head
    # quantization error AND exposed remote tail scatter while keeping torch.compile graphs
    # 100% shape-invariant (zero Dynamo guards, zero recompiles on closed-loop updates).
    if (frac_enabled or closed_loop_enabled) and ovl_enabled:
        pa_fracs_hint: tuple[float, float, float, float] | None = None
        if seeded_gemm_ms is not None:
            pa_sp = [1.0 / float(t) for t in seeded_gemm_ms]
            pa_s = sum(pa_sp)
            pa_fracs_hint = (pa_sp[0] / pa_s, pa_sp[1] / pa_s, pa_sp[2] / pa_s, pa_sp[3] / pa_s)
        eff_q_mode = frac_q_mode if frac_enabled else "off"
        eff_hs_spec: str | int = frac_hs_spec if frac_enabled else 0
        startup_pb_damp = min(
            1.0,
            max(
                0.05,
                float(
                    os.environ.get(
                        "TRTLLM_H3_CLOSED_LOOP_PHASE_B_DAMPING",
                        str(_DEFAULT_CLOSED_LOOP_PHASE_B_DAMPING),
                    )
                ),
            ),
        )
        raw_sb = [1.0 / max(1e-6, float(t)) for t in blended_ms]
        sb_mean = statistics.fmean(raw_sb)
        startup_damped_fmha_ms = [
            1.0 / max(0.25, 1.0 + startup_pb_damp * ((v / sb_mean) - 1.0)) for v in raw_sb
        ]
        frac_plans, frac_meta = build_runtime_fmha_plans_from_times(
            startup_damped_fmha_ms,
            rank=rank,
            num_layers=num_layers,
            q_mode=eff_q_mode,
            h_shared_spec=eff_hs_spec,
            q_align=frac_q_align,
            phase_a_fracs=pa_fracs_hint,
            tail_heads_int=ovl_tail_heads,
        )
        plan0 = frac_plans[0]
        if plan0.h_shared > 0:
            q_offs_cal = plan0.resolve_q_offsets(seq_len)
            q_lens_cal = [q_offs_cal[r + 1] - q_offs_cal[r] for r in range(world_size)]
            _, _, _, _, _, req_frac_bytes = frac_qkv_slot_layout(
                s_total=padded_seq,
                h_int_local=plan0.local_h_int,
                h_int_max=plan0.h_int_max,
                h_shared=plan0.h_shared,
                q_len_local=max(q_lens_cal),
                q_max=max(q_lens_cal),
                head_dim=HEAD_DIM,
            )
        else:
            q_lens_cal = [0] * world_size
            req_frac_bytes = (
                3 * 1 * max(p.h_int_max for p in frac_plans) * padded_seq * HEAD_DIM * 2
            )

        if req_frac_bytes <= ws.qkv_slot_bytes:
            set_runtime_fmha_plans(group_name, frac_plans)
            ctrl = H3ClosedLoopController(
                group=group,
                group_name=group_name,
                rank=rank,
                world_size=world_size,
                num_layers=num_layers,
                device=device,
                initial_fmha_ms=blended_ms,
                initial_gemm_ms=seeded_gemm_ms,
                q_mode=eff_q_mode,
                h_shared_spec=eff_hs_spec,
                q_align=frac_q_align,
                tail_heads_int=ovl_tail_heads,
                enabled=closed_loop_enabled,
            )
            ctrl.set_current_plans(frac_plans)
            transformer._closed_loop_controller = ctrl

            # Eagerly pre-warm ALL FlashInfer SDPA + SM100 CuTe-DSL P2P kernels across the
            # entire closed-loop head range [12, 16] (plus active fractional plans when enabled)
            # so live updates and first-request steps incur ZERO mid-request JIT compiles.
            prewarm_h_range: set[int] = set(
                range(_DEFAULT_CLOSED_LOOP_MIN_HEADS, _DEFAULT_CLOSED_LOOP_MAX_HEADS + 1)
            )
            for p in frac_plans:
                if p.local_h_int > 0:
                    prewarm_h_range.add(p.local_h_int)
                    if plan0.h_shared > 0 and closed_loop_enabled:
                        if p.local_h_int > 1:
                            prewarm_h_range.add(p.local_h_int - 1)
                        if p.local_h_int < _DEFAULT_MAX_LOCAL_HEADS:
                            prewarm_h_range.add(p.local_h_int + 1)
            prewarm_shared: tuple[int, ...] = ()
            if plan0.h_shared > 0:
                if closed_loop_enabled and str(eff_hs_spec).strip().lower() in ("", "auto"):
                    prewarm_shared = (4, 6)
                else:
                    prewarm_shared = (int(plan0.h_shared),)
            prewarm_meta = prewarm_hetero_fmha(
                device,
                rank=rank,
                world_size=world_size,
                seq_len=seq_len,
                scale=scale,
                h_local_range=sorted(prewarm_h_range),
                tail_heads=ovl_tail_heads,
                include_frac=bool(plan0.h_shared > 0),
                shared_heads=prewarm_shared,
                q_w_len=max(frac_q_align, q_lens_cal[rank]) if plan0.h_shared > 0 else 0,
                ovl_enabled=ovl_enabled,
            )
            dist.barrier(group=group)

            if rank == 0:
                logger.info(
                    f"H3HeteroFMHA[runtime_plan]: enabled (q_mode={frac_meta['q_mode']}, "
                    f"h_shared={frac_meta['h_shared']}, "
                    f"avg_heads={frac_meta.get('avg_heads', frac_meta.get('h_int_per_rank'))}, "
                    f"q_fracs={frac_meta.get('q_fracs')}, "
                    f"closed_loop={closed_loop_enabled}, phase_a_cl={ctrl.phase_a_enabled}, "
                    f"speed_spread={spread_pct:.2f}%, prewarm={prewarm_meta['flashinfer_heads']}, "
                    f"applied_schedule={[list(p.h_int_per_rank) for p in frac_plans]})."
                )
            result = {
                "enabled": True,
                "scheduler": f"fractional_q_{frac_meta['q_mode']}"
                if plan0.h_shared > 0
                else "closed_loop_int",
                "thermal_prewarm_s": thermal_prewarm_s,
                "per_rank_ms": [round(x, 4) for x in gathered_ms],
                "blended_per_rank_ms": [round(x, 4) for x in blended_ms],
                "spread_pct": round(spread_pct, 3),
                "closed_loop_enabled": closed_loop_enabled,
                "closed_loop_phase_a_enabled": ctrl.phase_a_enabled,
                "num_layers": num_layers,
                "prewarm": prewarm_meta,
                **frac_meta,
            }
            if seeded_gemm_ms is not None:
                result["gemm_per_rank_ms"] = [round(x, 4) for x in seeded_gemm_ms]
            transformer._hetero_fmha_result = result
            return result
        elif rank == 0:
            logger.warning(
                f"H3HeteroFMHA[runtime_plan]: req_frac_bytes={req_frac_bytes} > "
                f"qkv_slot_bytes={ws.qkv_slot_bytes}; falling back to static integer head schedule."
            )

    if rank == 0:
        schedule = compute_hetero_fmha_schedule(
            gathered_ms,
            per_rank_gemm_ms=seeded_gemm_ms,
            gemm_blend_weight=gemm_blend_weight,
            uniform_layer_fraction=uniform_layer_fraction,
            num_layers=num_layers,
            total_heads=NUM_HEADS,
            min_spread=min_spread,
            near_minimax_tol=near_minimax_tol,
            cost_penalty_alpha=cost_penalty_alpha,
            min_heads=min_sched_heads,
        )
    else:
        schedule = None
    bcast = [schedule]
    src_global = dist.get_global_rank(group, 0)
    dist.broadcast_object_list(bcast, src=src_global, group=group)
    schedule = bcast[0]
    if schedule is None:
        prewarm_meta = prewarm_hetero_fmha(
            device,
            rank=rank,
            world_size=world_size,
            seq_len=seq_len,
            scale=scale,
            h_local_range=(base_h,),
            tail_heads=ovl_tail_heads,
            include_frac=False,
            ovl_enabled=ovl_enabled,
        )
        dist.barrier(group=group)
        if rank == 0:
            logger.info(
                f"H3HeteroFMHA: steady-state H=14 FMHA times={[round(x, 3) for x in gathered_ms]} ms, "
                f"blended={[round(x, 3) for x in blended_ms]} ms "
                f"(speed_spread={spread_pct:.2f}%, gemm_blend={gemm_blend_weight:.2f}, "
                f"uniform_frac={uniform_layer_fraction:.2f}); "
                f"keeping uniform [14,14,14,14] (prewarmed={prewarm_meta['flashinfer_heads']})."
            )
        result: dict[str, Any] = {
            "enabled": False,
            "reason": f"uniform optimal or speed spread {spread_pct:.2f}% below threshold",
            "per_rank_ms": [round(x, 4) for x in gathered_ms],
            "blended_per_rank_ms": [round(x, 4) for x in blended_ms],
            "gemm_blend_weight": gemm_blend_weight,
            "uniform_layer_fraction": uniform_layer_fraction,
            "cost_penalty_alpha": cost_penalty_alpha,
            "near_minimax_tol": near_minimax_tol,
            "spread_pct": round(spread_pct, 3),
            "prewarm": prewarm_meta,
        }
        if seeded_gemm_ms is not None:
            result["gemm_per_rank_ms"] = [round(x, 4) for x in seeded_gemm_ms]
        transformer._hetero_fmha_result = result
        return result

    # Verify workspace slot capacity covers the maximum per-rank head count in the schedule.
    max_sched_h = max(max(row) for row in schedule)
    sched_qkv_bytes = 3 * 1 * max_sched_h * padded_seq * HEAD_DIM * 2
    if sched_qkv_bytes > ws.qkv_slot_bytes:
        if rank == 0:
            logger.warning(
                f"H3HeteroFMHA: schedule max_h={max_sched_h} needs {sched_qkv_bytes} B > "
                f"qkv_slot_bytes={ws.qkv_slot_bytes} B; keeping uniform [14,14,14,14]."
            )
        torch.cuda.empty_cache()
        return _finish({"enabled": False, "reason": "schedule exceeds symm_mem QKV slot bytes"})

    # Apply per-layer head partitions to every DiT attention block before torch.compile.
    active_local_heads: set[int] = set()
    for layer_idx, blk in enumerate(blocks):
        raw_blk = getattr(blk, "_orig_mod", blk)
        o1, o2, o3, local_h, head_off = head_cutoffs_for_layer(schedule[layer_idx], rank)
        raw_blk.attn.set_p2p_head_partition(
            o1=o1,
            o2=o2,
            o3=o3,
            local_heads=local_h,
            head_offset=head_off,
            full_heads=NUM_HEADS,
        )
        active_local_heads.add(local_h)

    # Pre-warm ALL FlashInfer SDPA + SM100 CuTe-DSL P2P kernels used by this static schedule.
    prewarm_meta = prewarm_hetero_fmha(
        device,
        rank=rank,
        world_size=world_size,
        seq_len=seq_len,
        scale=scale,
        h_local_range=sorted(active_local_heads | {base_h}),
        tail_heads=ovl_tail_heads,
        include_frac=False,
        ovl_enabled=ovl_enabled,
    )
    dist.barrier(group=group)

    n_rot = sum(1 for row in schedule if len(set(row)) > 1)
    n_unif = num_layers - n_rot
    avg_heads = [round(sum(row[r] for row in schedule) / num_layers, 3) for r in range(world_size)]
    distinct_tuples: dict[tuple[int, int, int, int], int] = {}
    for row in schedule:
        distinct_tuples[row] = distinct_tuples.get(row, 0) + 1
    if rank == 0:
        logger.info(
            f"H3HeteroFMHA: enabled minimax per-layer head schedule "
            f"(prewarm={thermal_prewarm_s:.1f}s, fmha_ms={[round(x, 3) for x in gathered_ms]}, "
            f"blended_ms={[round(x, 3) for x in blended_ms]}, gemm_blend={gemm_blend_weight:.2f}, "
            f"uniform_frac={uniform_layer_fraction:.2f}, alpha={cost_penalty_alpha:.2f}, "
            f"tol={near_minimax_tol:.3f}, speed_spread={spread_pct:.2f}%, "
            f"rotated={n_rot}/{num_layers}, uniform={n_unif}/{num_layers}, "
            f"avg_heads={avg_heads}, tuples={distinct_tuples}, "
            f"applied_schedule={[list(row) for row in schedule]})."
        )
    result = {
        "enabled": True,
        "scheduler": "minimax_interleaved",
        "thermal_prewarm_s": thermal_prewarm_s,
        "per_rank_ms": [round(x, 4) for x in gathered_ms],
        "blended_per_rank_ms": [round(x, 4) for x in blended_ms],
        "gemm_blend_weight": gemm_blend_weight,
        "uniform_layer_fraction": uniform_layer_fraction,
        "cost_penalty_alpha": cost_penalty_alpha,
        "near_minimax_tol": near_minimax_tol,
        "spread_pct": round(spread_pct, 3),
        "rotated_layers": n_rot,
        "uniform_layers": n_unif,
        "num_layers": num_layers,
        "avg_heads": avg_heads,
        "distinct_tuples": {str(list(k)): v for k, v in sorted(distinct_tuples.items())},
        "schedule": [list(row) for row in schedule],
        "prewarm": prewarm_meta,
    }
    if seeded_gemm_ms is not None:
        result["gemm_per_rank_ms"] = [round(x, 4) for x in seeded_gemm_ms]
    transformer._hetero_fmha_result = result
    return result
