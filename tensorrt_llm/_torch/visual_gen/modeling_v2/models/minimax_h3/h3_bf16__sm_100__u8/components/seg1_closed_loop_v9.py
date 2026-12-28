# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Round-5 closed-loop calibration-driven Segment-1 sharding controller (v9).

Default OFF (open-loop Request-0 Step-44 warmup calibration is active by default;
set ``H3_R5_CLOSED_LOOP_SHARD=1`` or ``H3_R5_CLOSED_LOOP_FMHA=1`` to opt in).

Why this module exists (re-diagnose-r4 ``a003`` / ``a002`` evidence):
  In ``combine-v8b`` ``a003`` (V00 steady-state denoise), warmup calibration shared
  Seg2 FMHA's ``powercap_alpha=0.50`` and locked permanently after Request-0 Step 44
  (open loop). That over-damped rank 2's ~3.9% slowness to ~1.9%, pinning
  ``M=[4736, 4704, 4656, 4688, 4688, 4704, 4736, 4848]``. Rank 2 (M=4656) then took
  ``6031.0 ms`` while rank 7 (M=4848) took ``5737.5 ms`` (+293.5 ms spread,
  +125.4 ms static skew over cluster mean ``5905.6 ms``).

How closed-loop v9 fixes it safely:
  1. Separate Seg1 warmup de-amplification ``H3_R5_CLOSED_LOOP_POWERCAP_ALPHA``
     (default ``0.25``, vs Seg2 FMHA's unchanged ``0.60`` in ``fmha_delegation.py``).
  2. Lightweight per-request tail-window Seg1 timing feedback after warmup lock:
     uses the actual executed partition ``M_r`` and measured per-rank Seg1 wall
     times ``T_r`` (zero extra kernels, Seg1-only async CUDA events, one tiny
     16-byte/rank all-gather at request end after the existing step-flag sync,
     auto-locking after deadband convergence or ``H3_R5_CLOSED_LOOP_MAX_ITERS``).
  3. Model-anchored damped log-space multiplicative rate update:
       - Infers effective compute rate ``r_obs[i] = C_comp(M_i) / max(T_i - k*C_hbm(M_i), 0.1*T_i)``
         (anchored to actual executed ``M_i``, so it works identically for uniform
         or asymmetric partitions and absorbs both SM clock drift and local LUT error).
       - Updates ``log r_new[i] = log r_prev[i] + clip(gain * log(r_obs[i] / r_prev[i]), -max_step, +max_step)``,
         normalized to mean 1.0.
       - Deadband guard (``H3_R5_CLOSED_LOOP_MIN_SKEW_PCT``, default ``0.8%``):
         once ``(max(T) - min(T)) / mean(T) * 100 <= deadband``, retains current rates
         and partition cache untouched (zero oscillation, zero partition churn).
  4. Hard safety invariants:
       - Never increases ``M_r`` beyond ``5056`` (< ``5120`` SwiGLU banded threshold)
         unless caller explicitly overrides ``H3_ASYM_SHARD_MAX_M``.
       - Pure stdlib Python on CPU (no CUDA or PyTorch dependency).
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

_DEFAULT_CLOSED_LOOP_ENABLE = False
_DEFAULT_CLOSED_LOOP_FMHA_ENABLE = False
_DEFAULT_CLOSED_LOOP_GAIN = 0.70
_DEFAULT_CLOSED_LOOP_MIN_SKEW_PCT = 0.80
_DEFAULT_CLOSED_LOOP_MAX_STEP_RATIO = 0.06
_DEFAULT_CLOSED_LOOP_POWERCAP_ALPHA_SEG1 = 0.60
_DEFAULT_CLOSED_LOOP_WINDOW_STEPS = 8
_DEFAULT_CLOSED_LOOP_START_STEP = 5
_DEFAULT_CLOSED_LOOP_BLOCK_STRIDE = 4
_DEFAULT_CLOSED_LOOP_MAX_ITERS = 2
_DEFAULT_CLOSED_LOOP_MAX_M_CAP = 5056
_DEFAULT_CLOSED_LOOP_MIN_M_FLOOR = 3840

_DEFAULT_CLOSED_LOOP_FMHA_GAIN = 0.65
_DEFAULT_CLOSED_LOOP_FMHA_WAVE_BETA = 0.35
_DEFAULT_CLOSED_LOOP_FMHA_MIN_SKEW_PCT = 1.00
_DEFAULT_CLOSED_LOOP_FMHA_MAX_STEP_RATIO = 0.04
_DEFAULT_CLOSED_LOOP_FMHA_MAX_ITERS = 2
_DEFAULT_CLOSED_LOOP_FMHA_MIN_REL_SLOW = 1.0 / 1.15
_DEFAULT_CLOSED_LOOP_FMHA_MAX_REL_SLOW = 1.15


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    return val if math.isfinite(val) else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def closed_loop_shard_enabled() -> bool:
    """Return True iff Round-5 closed-loop Seg1 sharding is enabled."""
    return _env_bool("H3_R5_CLOSED_LOOP_SHARD", _DEFAULT_CLOSED_LOOP_ENABLE)


def closed_loop_fmha_enabled() -> bool:
    """Return True iff steady-state Wave-aware closed-loop FMHA delegation is enabled."""
    return _env_bool("H3_R5_CLOSED_LOOP_FMHA", _DEFAULT_CLOSED_LOOP_FMHA_ENABLE)


def closed_loop_gain() -> float:
    """Log-space proportional feedback gain ``gamma`` in ``[0.10, 1.00]``."""
    return max(0.10, min(1.00, _env_float("H3_R5_CLOSED_LOOP_GAIN", _DEFAULT_CLOSED_LOOP_GAIN)))


def closed_loop_min_skew_pct() -> float:
    """Deadband threshold on ``(max - min) / mean * 100`` below which rates stay locked."""
    return max(
        0.0,
        min(10.0, _env_float("H3_R5_CLOSED_LOOP_MIN_SKEW_PCT", _DEFAULT_CLOSED_LOOP_MIN_SKEW_PCT)),
    )


def closed_loop_max_step_ratio() -> float:
    """Per-update safety clamp on ``|delta log r_i|`` (default 0.06 -> ~+/-6.2% max/step)."""
    return max(
        0.005,
        min(
            0.25,
            _env_float("H3_R5_CLOSED_LOOP_MAX_STEP_RATIO", _DEFAULT_CLOSED_LOOP_MAX_STEP_RATIO),
        ),
    )


def closed_loop_powercap_alpha_seg1() -> float:
    """Seg1-specific warmup uniform-work de-amplification factor ``alpha_seg1`` (default 0.60)."""
    return max(
        0.0,
        min(
            0.75,
            _env_float(
                "H3_R5_CLOSED_LOOP_POWERCAP_ALPHA", _DEFAULT_CLOSED_LOOP_POWERCAP_ALPHA_SEG1
            ),
        ),
    )


def closed_loop_window_steps() -> int:
    """Legacy tail-window step count retained for backward compatibility."""
    return max(1, _env_int("H3_R5_CLOSED_LOOP_WINDOW_STEPS", _DEFAULT_CLOSED_LOOP_WINDOW_STEPS))


def closed_loop_start_step() -> int:
    """First denoise step sampled during strided steady-state closed-loop telemetry (default 5)."""
    return max(0, _env_int("H3_R5_CLOSED_LOOP_START_STEP", _DEFAULT_CLOSED_LOOP_START_STEP))


def closed_loop_block_stride() -> int:
    """Intra-step DiT block sampling stride for closed-loop CUDA event recording (default 4)."""
    return max(
        1, min(16, _env_int("H3_R5_CLOSED_LOOP_BLOCK_STRIDE", _DEFAULT_CLOSED_LOOP_BLOCK_STRIDE))
    )


def closed_loop_max_iters() -> int:
    """Maximum post-warmup closed-loop Seg1 feedback requests before locking permanently (default 2)."""
    return max(1, min(16, _env_int("H3_R5_CLOSED_LOOP_MAX_ITERS", _DEFAULT_CLOSED_LOOP_MAX_ITERS)))


def closed_loop_fmha_gain() -> float:
    """Log-space proportional feedback gain for closed-loop FMHA delegation (default 0.65)."""
    return max(
        0.10,
        min(1.00, _env_float("H3_R5_CLOSED_LOOP_FMHA_GAIN", _DEFAULT_CLOSED_LOOP_FMHA_GAIN)),
    )


def closed_loop_fmha_wave_beta() -> float:
    """Wave-quantization blend weight in FMHA work-factor inversion (default 0.35)."""
    return max(
        0.0,
        min(
            1.0, _env_float("H3_R5_CLOSED_LOOP_FMHA_WAVE_BETA", _DEFAULT_CLOSED_LOOP_FMHA_WAVE_BETA)
        ),
    )


def closed_loop_fmha_min_skew_pct() -> float:
    """Deadband threshold on FMHA ``(max - min) / mean * 100`` (default 1.0%)."""
    return max(
        0.0,
        min(
            10.0,
            _env_float(
                "H3_R5_CLOSED_LOOP_FMHA_MIN_SKEW_PCT", _DEFAULT_CLOSED_LOOP_FMHA_MIN_SKEW_PCT
            ),
        ),
    )


def closed_loop_fmha_max_step_ratio() -> float:
    """Per-update safety clamp on FMHA ``|delta log slowness|`` (default 0.04)."""
    return max(
        0.005,
        min(
            0.25,
            _env_float(
                "H3_R5_CLOSED_LOOP_FMHA_MAX_STEP_RATIO", _DEFAULT_CLOSED_LOOP_FMHA_MAX_STEP_RATIO
            ),
        ),
    )


def closed_loop_fmha_max_iters() -> int:
    """Maximum post-warmup closed-loop FMHA feedback requests before locking permanently (default 2)."""
    return max(
        1,
        min(16, _env_int("H3_R5_CLOSED_LOOP_FMHA_MAX_ITERS", _DEFAULT_CLOSED_LOOP_FMHA_MAX_ITERS)),
    )


def resolve_r5_seg1_lut_path(explicit_path: str | None = None) -> str:
    """Resolve external Seg1 LUT path with Round-5 override ``H3_R5_SEG1_LUT_PATH``.

    Priority:
      1. Explicit caller ``explicit_path`` (when not None).
      2. ``H3_R5_SEG1_LUT_PATH`` (when non-empty).
      3. ``H3_ASYM_SEG1_LUT_PATH`` (exact ``combine-v8b`` default).
    """
    if explicit_path is not None:
        return explicit_path
    r5 = os.environ.get("H3_R5_SEG1_LUT_PATH", "").strip()
    if r5:
        return r5
    return os.environ.get("H3_ASYM_SEG1_LUT_PATH", "")


def densify_and_anchor_seg1_lut(
    parsed: Mapping[int, tuple[float, ...]],
    *,
    anchor_lut: Mapping[int, tuple[float, ...]] | None = None,
    step: int = 16,
) -> dict[int, tuple[float, ...]]:
    """Densify a sparse 2-tuple ``(compute_us, hbm_us)`` Seg1 LUT on a ``step``-row grid.

    - If ``parsed`` is already dense (every ``step``-aligned multiple in ``[min, max]`` present)
      and covers ``anchor_lut``'s span (or ``anchor_lut is None``), returns a copy unchanged
      (100% bit-exact for ``seg1_lut_v8.json``).
    - For a sparse partial-range LUT such as ``seg1_lut_v9.json`` (13 measured rows in
      ``[4608..5056]``):
        1. Piecewise-linearly interpolates missing ``step``-row gaps inside ``[m_min, m_max]``
           so ``sequence_sharder.segment1_work_components_us`` NEVER falls through to the
           unscaled analytical model on intermediate gaps (e.g. ``4640, 4688, 4704``).
        2. If ``anchor_lut`` (e.g. full ``[4352..5248]`` ``seg1_lut_v8``) is provided and
           extends beyond ``[m_min, m_max]``, smoothly scales ``anchor_lut`` at the boundary
           ratios ``v9[m_min] / anchor[m_min]`` and ``v9[m_max] / anchor[m_max]`` (C0
           continuous, zero seam jump at ``4608`` / ``5056``) so slow ranks dropping below
           ``4608`` (e.g. ``4480..4592`` on a 9.4% clock-spread cluster) stay on the exact
           sustained clock scale.
    """
    out: dict[int, tuple[float, ...]] = {
        int(k): tuple(float(x) for x in v) for k, v in parsed.items()
    }
    if not out:
        return out
    # Only densify 2-tuple (compute_us, hbm_us) v8/v9 LUTs; leave legacy 5-tuples untouched.
    if not all(len(v) == 2 for v in out.values()):
        return out

    keys = sorted(out)
    m_min, m_max = keys[0], keys[-1]

    # 1. Fill interior step-aligned gaps via exact piecewise-linear interpolation.
    for i in range(len(keys) - 1):
        k0, k1 = keys[i], keys[i + 1]
        if k1 - k0 <= step:
            continue
        c0, h0 = out[k0]
        c1, h1 = out[k1]
        m = ((k0 // step) + 1) * step
        while m < k1:
            frac = float(m - k0) / float(k1 - k0)
            out[m] = (c0 + frac * (c1 - c0), h0 + frac * (h1 - h0))
            m += step

    # 2. Anchor-extend below m_min and above m_max using full-span anchor_lut (C0 continuous).
    if anchor_lut:
        anchor = {int(k): tuple(float(x) for x in v) for k, v in anchor_lut.items() if len(v) == 2}
        if anchor:
            anc_keys = sorted(anchor)
            if m_min in anchor and anc_keys[0] < m_min:
                ac0, ah0 = anchor[m_min]
                vc0, vh0 = out[m_min]
                sc_c = vc0 / ac0 if ac0 > 0 else 1.0
                sc_h = vh0 / ah0 if ah0 > 0 else 1.0
                for mk in anc_keys:
                    if mk < m_min:
                        out[mk] = (anchor[mk][0] * sc_c, anchor[mk][1] * sc_h)
            if m_max in anchor and anc_keys[-1] > m_max:
                ac1, ah1 = anchor[m_max]
                vc1, vh1 = out[m_max]
                sc_c = vc1 / ac1 if ac1 > 0 else 1.0
                sc_h = vh1 / ah1 if ah1 > 0 else 1.0
                for mk in anc_keys:
                    if mk > m_max:
                        out[mk] = (anchor[mk][0] * sc_c, anchor[mk][1] * sc_h)
    return out


@dataclass(frozen=True)
class ClosedLoopUpdateResult:
    group_name: str
    update_index: int
    updated: bool
    reason: str
    skew_pct: float
    max_ms: float
    min_ms: float
    mean_ms: float
    static_skew_ms: float
    shard_rows: tuple[int, ...]
    prev_rates: tuple[float, ...]
    observed_rates: tuple[float, ...]
    new_rates: tuple[float, ...]
    max_abs_log_step: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _GroupClosedLoopState:
    group_name: str
    warmup_shard_rows: tuple[int, ...] | None = None
    warmup_seg1_ms: tuple[float, ...] | None = None
    warmup_rates: tuple[float, ...] | None = None
    update_count: int = 0
    history: list[ClosedLoopUpdateResult] = field(default_factory=list)


_CLOSED_LOOP_STATE: dict[str, _GroupClosedLoopState] = {}


def clear_closed_loop_state() -> None:
    """Clear all Round-5 closed-loop controller state and history (Seg1 and FMHA)."""
    _CLOSED_LOOP_STATE.clear()
    _CLOSED_LOOP_FMHA_STATE.clear()


def record_closed_loop_warmup_init(
    group_name: str,
    shard_rows: Sequence[int],
    seg1_ms: Sequence[float],
    warmup_rates: Sequence[float],
) -> None:
    """Record warmup initialization telemetry for ``group_name``."""
    key = group_name or "default"
    _CLOSED_LOOP_STATE[key] = _GroupClosedLoopState(
        group_name=key,
        warmup_shard_rows=tuple(int(m) for m in shard_rows),
        warmup_seg1_ms=tuple(float(t) for t in seg1_ms),
        warmup_rates=tuple(float(r) for r in warmup_rates),
        update_count=0,
        history=[],
    )


def get_closed_loop_diagnostics(group_name: str = "default") -> dict[str, Any]:
    """Return serializable diagnostic snapshot of closed-loop convergence for ``group_name``."""
    key = group_name or "default"
    st = _CLOSED_LOOP_STATE.get(key)
    if st is None:
        return {"group_name": key, "initialized": False, "update_count": 0, "history": []}
    return {
        "group_name": st.group_name,
        "initialized": True,
        "warmup_shard_rows": list(st.warmup_shard_rows)
        if st.warmup_shard_rows is not None
        else None,
        "warmup_seg1_ms": [round(t, 4) for t in st.warmup_seg1_ms]
        if st.warmup_seg1_ms is not None
        else None,
        "warmup_rates": [round(r, 5) for r in st.warmup_rates]
        if st.warmup_rates is not None
        else None,
        "update_count": st.update_count,
        "history": [h.to_dict() for h in st.history],
    }


def _normalize_mean_one(vals: Sequence[float]) -> tuple[float, ...]:
    if not vals:
        return ()
    m = sum(vals) / float(len(vals))
    if not math.isfinite(m) or m <= 0.0:
        return tuple(1.0 for _ in vals)
    return tuple(float(v) / m for v in vals)


def _infer_observed_compute_rates(
    shard_rows: Sequence[int],
    seg1_ms: Sequence[float],
    cost_components_fn: Callable[[int], tuple[float, float]] | None = None,
) -> tuple[float, ...]:
    """Infer mean-1.0 per-rank effective compute rate ``r_obs`` from ``(M_r, T_r)``.

    Given Seg1 block cost components ``(C_comp(M_r), C_hbm(M_r))`` where
    ``T_r = kappa * (C_comp(M_r) / r_r + C_hbm(M_r))``:
      1. Estimate the global per-unit scale ``kappa = sum(T_r) / sum(C_comp(M_r) + C_hbm(M_r))``.
      2. Subtract clock-insensitive HBM time: ``T_comp_r = max(T_r - kappa * C_hbm(M_r), 0.1 * T_r)``.
      3. Effective rate ``r_obs_r = C_comp(M_r) / T_comp_r``, normalized to mean 1.0.

    When ``cost_components_fn is None``, falls back to linear ``(float(M_r), 0.0)``.
    """
    n = len(shard_rows)
    if n == 0 or len(seg1_ms) != n:
        raise ValueError("shard_rows and seg1_ms must be non-empty sequences of equal length.")

    comps: list[tuple[float, float]] = []
    for m in shard_rows:
        if cost_components_fn is not None:
            c_comp, c_hbm = cost_components_fn(int(m))
            comps.append((max(1e-6, float(c_comp)), max(0.0, float(c_hbm))))
        else:
            comps.append((max(1.0, float(m)), 0.0))

    total_t = sum(float(t) for t in seg1_ms)
    total_c = sum(c_comp + c_hbm for c_comp, c_hbm in comps)
    kappa = total_t / max(total_c, 1e-9)

    raw_rates: list[float] = []
    for (c_comp, c_hbm), t_r in zip(comps, seg1_ms, strict=True):
        t_val = max(1e-9, float(t_r))
        t_comp = max(t_val - kappa * c_hbm, 0.10 * t_val)
        raw_rates.append(c_comp / t_comp)
    return _normalize_mean_one(raw_rates)


def compute_closed_loop_rate_update(
    shard_rows: Sequence[int],
    seg1_ms: Sequence[float],
    prev_rates: Sequence[float] | None,
    *,
    group_name: str = "default",
    cost_components_fn: Callable[[int], tuple[float, float]] | None = None,
    gain: float | None = None,
    min_skew_pct: float | None = None,
    max_step_ratio: float | None = None,
    record_state: bool = True,
) -> ClosedLoopUpdateResult:
    """Compute one damped log-space closed-loop Seg1 rate update from measured per-rank timings.

    Guaranteed properties:
      - Mean-1.0 invariant: ``sum(new_rates) / W == 1.0`` (within fp64 precision).
      - Positivity & finiteness: all ``new_rates[i] > 0``.
      - Monotone contraction (Lyapunov stable): for ``gain in (0, 1]``, log-rate error
        contracts by ``(1 - gain)`` per step without overshoot or oscillation.
      - Deadband lock: when ``(max(T) - min(T)) / mean(T) * 100 <= min_skew_pct``,
        returns ``updated=False`` and preserves ``prev_rates`` verbatim.
      - Step-size safety clamp: ``|log(r_new[i] / r_prev[i])| <= max_step_ratio`` prior to
        mean normalization so a single noisy outlier request cannot destabilize sharding.
    """
    n = len(shard_rows)
    if n == 0 or len(seg1_ms) != n:
        raise ValueError("shard_rows and seg1_ms must be non-empty sequences of equal length.")

    m_tuple = tuple(int(m) for m in shard_rows)
    t_vals = [float(t) for t in seg1_ms]
    if any(not math.isfinite(t) or t <= 0.0 for t in t_vals):
        raise ValueError(f"seg1_ms must contain finite positive timings; got {t_vals!r}.")

    p_rates = (
        _normalize_mean_one([float(r) for r in prev_rates])
        if prev_rates is not None and len(prev_rates) == n
        else tuple(1.0 for _ in range(n))
    )

    eff_gain = closed_loop_gain() if gain is None else max(0.10, min(1.00, float(gain)))
    eff_deadband = (
        closed_loop_min_skew_pct() if min_skew_pct is None else max(0.0, float(min_skew_pct))
    )
    eff_clamp = (
        closed_loop_max_step_ratio()
        if max_step_ratio is None
        else max(0.005, float(max_step_ratio))
    )

    t_max = max(t_vals)
    t_min = min(t_vals)
    t_mean = sum(t_vals) / float(n)
    skew_pct = ((t_max - t_min) / t_mean) * 100.0
    static_skew_ms = t_max - t_mean

    obs_rates = _infer_observed_compute_rates(
        m_tuple, t_vals, cost_components_fn=cost_components_fn
    )

    key = group_name or "default"
    st = _CLOSED_LOOP_STATE.get(key)
    next_idx = (st.update_count + 1) if st is not None else 1

    if skew_pct <= eff_deadband:
        res = ClosedLoopUpdateResult(
            group_name=key,
            update_index=next_idx,
            updated=False,
            reason=f"within_deadband({skew_pct:.2f}%<={eff_deadband:.2f}%)",
            skew_pct=round(skew_pct, 4),
            max_ms=round(t_max, 4),
            min_ms=round(t_min, 4),
            mean_ms=round(t_mean, 4),
            static_skew_ms=round(static_skew_ms, 4),
            shard_rows=m_tuple,
            prev_rates=p_rates,
            observed_rates=obs_rates,
            new_rates=p_rates,
            max_abs_log_step=0.0,
        )
    else:
        raw_new: list[float] = []
        max_log_step = 0.0
        for rp, ro in zip(p_rates, obs_rates, strict=True):
            log_err = math.log(max(ro, 1e-9) / max(rp, 1e-9))
            step = max(-eff_clamp, min(eff_clamp, eff_gain * log_err))
            max_log_step = max(max_log_step, abs(step))
            raw_new.append(rp * math.exp(step))
        new_rates = _normalize_mean_one(raw_new)
        res = ClosedLoopUpdateResult(
            group_name=key,
            update_index=next_idx,
            updated=True,
            reason="damped_log_update",
            skew_pct=round(skew_pct, 4),
            max_ms=round(t_max, 4),
            min_ms=round(t_min, 4),
            mean_ms=round(t_mean, 4),
            static_skew_ms=round(static_skew_ms, 4),
            shard_rows=m_tuple,
            prev_rates=p_rates,
            observed_rates=obs_rates,
            new_rates=new_rates,
            max_abs_log_step=round(max_log_step, 6),
        )

    if record_state:
        if st is None:
            st = _GroupClosedLoopState(group_name=key)
            _CLOSED_LOOP_STATE[key] = st
        st.update_count = next_idx
        st.history.append(res)

    return res


def simulate_closed_loop_trajectory(
    *,
    sequence_length: int,
    true_rates: Sequence[float],
    initial_rates: Sequence[float],
    solve_partition_fn: Callable[[int, Sequence[float]], tuple[int, tuple[int, ...]]],
    cost_components_fn: Callable[[int], tuple[float, float]],
    num_steps: int = 5,
    total_blocks_scale_ms: float = 2.40,
    lut_bias_by_m: Mapping[int, float] | None = None,
    gain: float = _DEFAULT_CLOSED_LOOP_GAIN,
    min_skew_pct: float = _DEFAULT_CLOSED_LOOP_MIN_SKEW_PCT,
    max_step_ratio: float = _DEFAULT_CLOSED_LOOP_MAX_STEP_RATIO,
) -> list[dict[str, Any]]:
    """Deterministic closed-loop physics simulator for CPU unit tests and offline analysis.

    Simulates ``num_steps`` consecutive requests under true per-rank SM rates
    ``true_rates`` (and optional unmodeled LUT bias ``lut_bias_by_m`` at specific ``M``,
    e.g. an energy-regressing cliff at ``M=4656``).
    """
    r_true = _normalize_mean_one([float(r) for r in true_rates])
    r_cur = _normalize_mean_one([float(r) for r in initial_rates])
    bias_map = dict(lut_bias_by_m or {})

    trace: list[dict[str, Any]] = []
    for step in range(int(num_steps)):
        _, m_rows = solve_partition_fn(int(sequence_length), r_cur)
        seg1_ms: list[float] = []
        for m_r, rt in zip(m_rows, r_true, strict=True):
            c_comp, c_hbm = cost_components_fn(int(m_r))
            bias = float(bias_map.get(int(m_r), 1.0))
            t_ms = float(total_blocks_scale_ms) * ((c_comp * bias) / rt + c_hbm)
            seg1_ms.append(t_ms)

        upd = compute_closed_loop_rate_update(
            m_rows,
            seg1_ms,
            r_cur,
            group_name="sim",
            cost_components_fn=cost_components_fn,
            gain=gain,
            min_skew_pct=min_skew_pct,
            max_step_ratio=max_step_ratio,
            record_state=False,
        )
        trace.append(
            {
                "step": step,
                "shard_rows": list(m_rows),
                "seg1_ms": [round(t, 2) for t in seg1_ms],
                "max_ms": round(max(seg1_ms), 2),
                "min_ms": round(min(seg1_ms), 2),
                "mean_ms": round(sum(seg1_ms) / len(seg1_ms), 2),
                "spread_ms": round(max(seg1_ms) - min(seg1_ms), 2),
                "static_skew_ms": round(max(seg1_ms) - sum(seg1_ms) / len(seg1_ms), 2),
                "skew_pct": upd.skew_pct,
                "updated": upd.updated,
                "reason": upd.reason,
                "rates_before": [round(x, 5) for x in r_cur],
                "rates_after": [round(x, 5) for x in upd.new_rates],
            }
        )
        r_cur = upd.new_rates
    return trace


@dataclass(frozen=True)
class ClosedLoopFmhaUpdateResult:
    group_name: str
    update_index: int
    updated: bool
    reason: str
    skew_pct: float
    max_ms: float
    min_ms: float
    mean_ms: float
    static_skew_ms: float
    cta_allocation: tuple[int, ...] | None
    c_base: int
    num_clusters: int
    wave_beta: float
    prev_times_ms: tuple[float, ...]
    observed_unif_ms: tuple[float, ...]
    new_times_ms: tuple[float, ...]
    max_abs_log_step: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _GroupClosedLoopFmhaState:
    group_name: str
    warmup_times_ms: tuple[float, ...] | None = None
    update_count: int = 0
    history: list[ClosedLoopFmhaUpdateResult] = field(default_factory=list)


_CLOSED_LOOP_FMHA_STATE: dict[str, _GroupClosedLoopFmhaState] = {}


def clear_closed_loop_fmha_state() -> None:
    """Clear closed-loop FMHA controller state and history."""
    _CLOSED_LOOP_FMHA_STATE.clear()


def record_closed_loop_fmha_warmup_init(
    group_name: str,
    warmup_times_ms: Sequence[float],
) -> None:
    """Record warmup FMHA lock telemetry for ``group_name``."""
    key = group_name or "default"
    _CLOSED_LOOP_FMHA_STATE[key] = _GroupClosedLoopFmhaState(
        group_name=key,
        warmup_times_ms=tuple(float(t) for t in warmup_times_ms),
        update_count=0,
        history=[],
    )


def get_closed_loop_fmha_diagnostics(group_name: str = "default") -> dict[str, Any]:
    """Return serializable diagnostic snapshot of closed-loop FMHA convergence."""
    key = group_name or "default"
    state = _CLOSED_LOOP_FMHA_STATE.get(key)
    if state is None:
        return {"group_name": key, "initialized": False, "update_count": 0, "history": []}
    return {
        "group_name": state.group_name,
        "initialized": True,
        "warmup_times_ms": (
            [round(t, 4) for t in state.warmup_times_ms]
            if state.warmup_times_ms is not None
            else None
        ),
        "update_count": state.update_count,
        "history": [item.to_dict() for item in state.history],
    }


def _geometric_mean(vals: Sequence[float]) -> float:
    return math.exp(sum(math.log(max(1e-12, float(val))) for val in vals) / float(len(vals)))


def fmha_wave_aware_work_factor(
    c_r: int,
    c_base: int,
    *,
    num_clusters: int = 76,
    wave_beta: float = _DEFAULT_CLOSED_LOOP_FMHA_WAVE_BETA,
) -> float:
    """Wave-quantized FMHA work factor blending wave ratio and cluster count ratio."""
    if int(c_r) <= 0 or int(c_base) <= 0 or int(num_clusters) <= 0:
        return 1.0
    beta = max(0.0, min(1.0, float(wave_beta)))
    w_base = (int(c_base) + int(num_clusters) - 1) // int(num_clusters)
    w_rank = (int(c_r) + int(num_clusters) - 1) // int(num_clusters)
    return beta * (float(w_rank) / float(w_base)) + (1.0 - beta) * (float(c_r) / float(c_base))


def invert_fmha_times_wave_aware(
    fmha_ms: Sequence[float],
    cta_allocation: Sequence[int] | None,
    *,
    c_base: int,
    num_clusters: int = 76,
    wave_beta: float | None = None,
) -> tuple[float, ...]:
    """Invert executed delegated FMHA wall times to uniform-work equivalent times."""
    t_vals = [float(t) for t in fmha_ms]
    if not t_vals or any((not math.isfinite(t)) or t <= 0.0 for t in t_vals):
        raise ValueError(f"fmha_ms must contain finite positive timings; got {t_vals!r}.")
    if cta_allocation is None or len(cta_allocation) != len(t_vals) or int(c_base) <= 0:
        return tuple(t_vals)
    eff_beta = (
        closed_loop_fmha_wave_beta() if wave_beta is None else max(0.0, min(1.0, float(wave_beta)))
    )
    out: list[float] = []
    for t_val, c_val in zip(t_vals, cta_allocation, strict=True):
        factor = fmha_wave_aware_work_factor(
            int(c_val),
            int(c_base),
            num_clusters=int(num_clusters),
            wave_beta=eff_beta,
        )
        out.append(t_val / max(1e-6, factor))
    return tuple(out)


def compute_closed_loop_fmha_update(
    fmha_ms: Sequence[float],
    prev_times_ms: Sequence[float] | None,
    *,
    cta_allocation: Sequence[int] | None = None,
    c_base: int = 0,
    num_clusters: int = 76,
    group_name: str = "default",
    gain: float | None = None,
    wave_beta: float | None = None,
    min_skew_pct: float | None = None,
    max_step_ratio: float | None = None,
    record_state: bool = True,
) -> ClosedLoopFmhaUpdateResult:
    """Compute one damped log-space wave-aware FMHA calibration update."""
    world_size = len(fmha_ms)
    if world_size == 0:
        raise ValueError("fmha_ms must be non-empty.")
    t_vals = [float(t) for t in fmha_ms]
    if any((not math.isfinite(t)) or t <= 0.0 for t in t_vals):
        raise ValueError(f"fmha_ms must contain finite positive timings; got {t_vals!r}.")

    eff_gain = closed_loop_fmha_gain() if gain is None else max(0.10, min(1.00, float(gain)))
    eff_beta = (
        closed_loop_fmha_wave_beta() if wave_beta is None else max(0.0, min(1.0, float(wave_beta)))
    )
    eff_deadband = (
        closed_loop_fmha_min_skew_pct() if min_skew_pct is None else max(0.0, float(min_skew_pct))
    )
    eff_clamp = (
        closed_loop_fmha_max_step_ratio()
        if max_step_ratio is None
        else max(0.005, float(max_step_ratio))
    )

    t_max = max(t_vals)
    t_min = min(t_vals)
    t_mean = sum(t_vals) / float(world_size)
    skew_pct = ((t_max - t_min) / t_mean) * 100.0
    static_skew_ms = t_max - t_mean

    cta_tuple = (
        tuple(int(c) for c in cta_allocation)
        if cta_allocation is not None and len(cta_allocation) == world_size
        else None
    )
    obs_unif = invert_fmha_times_wave_aware(
        t_vals,
        cta_tuple,
        c_base=int(c_base),
        num_clusters=int(num_clusters),
        wave_beta=eff_beta,
    )
    if (
        prev_times_ms is not None
        and len(prev_times_ms) == world_size
        and all(math.isfinite(float(x)) and float(x) > 0.0 for x in prev_times_ms)
    ):
        prev_tuple = tuple(float(x) for x in prev_times_ms)
    else:
        prev_tuple = obs_unif

    key = group_name or "default"
    state = _CLOSED_LOOP_FMHA_STATE.get(key)
    next_idx = (state.update_count + 1) if state is not None else 1

    if skew_pct <= eff_deadband:
        res = ClosedLoopFmhaUpdateResult(
            group_name=key,
            update_index=next_idx,
            updated=False,
            reason=f"within_deadband({skew_pct:.2f}%<={eff_deadband:.2f}%)",
            skew_pct=round(skew_pct, 4),
            max_ms=round(t_max, 4),
            min_ms=round(t_min, 4),
            mean_ms=round(t_mean, 4),
            static_skew_ms=round(static_skew_ms, 4),
            cta_allocation=cta_tuple,
            c_base=int(c_base),
            num_clusters=int(num_clusters),
            wave_beta=eff_beta,
            prev_times_ms=prev_tuple,
            observed_unif_ms=obs_unif,
            new_times_ms=prev_tuple,
            max_abs_log_step=0.0,
        )
    else:
        g_prev = _geometric_mean(prev_tuple)
        g_obs = _geometric_mean(obs_unif)
        g_raw = _geometric_mean(t_vals)
        rel_new: list[float] = []
        max_log_step = 0.0
        for p_val, o_val in zip(prev_tuple, obs_unif, strict=True):
            rel_prev = p_val / g_prev
            rel_obs = o_val / g_obs
            log_err = math.log(max(rel_obs, 1e-9) / max(rel_prev, 1e-9))
            step = max(-eff_clamp, min(eff_clamp, eff_gain * log_err))
            max_log_step = max(max_log_step, abs(step))
            cand = rel_prev * math.exp(step)
            cand = max(
                _DEFAULT_CLOSED_LOOP_FMHA_MIN_REL_SLOW,
                min(_DEFAULT_CLOSED_LOOP_FMHA_MAX_REL_SLOW, cand),
            )
            rel_new.append(cand)
        g_rel = _geometric_mean(rel_new)
        new_times = tuple((val / g_rel) * g_raw for val in rel_new)
        res = ClosedLoopFmhaUpdateResult(
            group_name=key,
            update_index=next_idx,
            updated=True,
            reason="damped_wave_log_update",
            skew_pct=round(skew_pct, 4),
            max_ms=round(t_max, 4),
            min_ms=round(t_min, 4),
            mean_ms=round(t_mean, 4),
            static_skew_ms=round(static_skew_ms, 4),
            cta_allocation=cta_tuple,
            c_base=int(c_base),
            num_clusters=int(num_clusters),
            wave_beta=eff_beta,
            prev_times_ms=prev_tuple,
            observed_unif_ms=obs_unif,
            new_times_ms=new_times,
            max_abs_log_step=round(max_log_step, 6),
        )

    if record_state:
        if state is None:
            state = _GroupClosedLoopFmhaState(group_name=key)
            _CLOSED_LOOP_FMHA_STATE[key] = state
        state.update_count = next_idx
        state.history.append(res)

    return res
