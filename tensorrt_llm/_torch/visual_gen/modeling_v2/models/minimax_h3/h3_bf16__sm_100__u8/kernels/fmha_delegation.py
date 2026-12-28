# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossless BF16 asymmetric FMHA Q-row delegation planner & steady-state calibrator.

Under 1200W tray ``SwPowerCap`` on 8xGB200, asymmetric token sharding equalizes
token-local GEMMs and elementwise ops across ranks, while Ulysses-8 attention still
assigns a uniform ``H_loc = 7`` heads per rank. The slowest power-capped GPU (e.g.
1230 MHz vs 1342 MHz fastest) therefore paces every one of the 50 DiT attention
blocks at the post-FMHA barrier.

This module computes a deterministic, collective-identical Q-row delegation plan
that partitions boundary donor head(s) along exact Blackwell FMHA query-tile
boundaries (``FMHA_TILE_M = 256``) and offloads contiguous Q-row slices to faster
helper ranks:

- **Stage 1 (QKV + QK-Norm + RoPE + P2P)**: Zero extra Q bytes (each Q row is
  routed exclusively to its executing rank); only K and V of the delegated head(s)
  are multicast from on-chip SMEM to the donor + helper peers (~1.8% of total QKV
  bytes for 1 delegated head) before the existing Barrier 1.
- **Stage 2 (Blackwell FMHA)**: Each rank runs ONE single-call ragged FlashInfer
  CuTe-DSL FMHA (``H=1, B_eff=7..9``) over packed ``(Q_rag, K_rag, V_rag)`` directly
  in its symmetric-memory QKV slot (or optional ``two_call`` split mode).
- **Stage 3 (Output P2P)**: Non-donor ranks run the unmodified 7 KB SMEM-transpose
  CuTe-DSL scatter for their 7 native heads; donor ranks run the masked native
  CuTe-DSL scatter; helper ranks append a ~2-4 us Triton scatter for their
  delegated output slices before the existing Barrier 2.

Mathematically lossless BF16: every query row attends to the exact full KV sequence
``[0, S_valid)`` of its head with the exact same FlashInfer SM100 CuTe-DSL FMHA
kernel (``BlackwellFusedMultiHeadAttentionForward``).
"""

from __future__ import annotations

import array
import bisect
import math
import os
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ..ops.target_policy import get_target_policy

FMHA_TILE_M = 256
_DEFAULT_WORLD_SIZE = 8
_DEFAULT_NUM_HEADS = 56
_DEFAULT_HEAD_DIM = 128
_DEFAULT_MIN_SEQ_LEN = 4096
_DEFAULT_ALLOC_MODE = "linear_wave_cap"
_DEFAULT_WAVE_BETA = 0.35
_DEFAULT_WAVE_CAP = True
_DEFAULT_R5_ALLOC_MODE = "linear_wave_cap"
_DEFAULT_R5_WAVE_CAP = True
_DEFAULT_MAX_DONORS = 3
_DEFAULT_MAX_DONOR_HEADS = 1


def _policy_r5_alloc_mode() -> str:
    pol = get_target_policy().fmha_r5_alloc_mode
    return str(pol) if pol is not None else _DEFAULT_R5_ALLOC_MODE


def _policy_r5_wave_cap() -> bool:
    pol = get_target_policy().fmha_r5_wave_cap
    return bool(pol) if pol is not None else _DEFAULT_R5_WAVE_CAP


def _policy_wave_beta() -> float:
    pol = get_target_policy().fmha_wave_beta
    return float(pol) if pol is not None else _DEFAULT_WAVE_BETA


def _policy_max_donors() -> int:
    pol = get_target_policy().fmha_max_donors
    return int(pol) if pol is not None else _DEFAULT_MAX_DONORS


_DEFAULT_MIN_GAIN_FRAC = 0.005
_DEFAULT_MCAST_FRAC_PER_LINK = 0.0007  # ~2.5 us / 3.5 ms per extra K,V multicast link
_DEFAULT_CAL_SEQ = 37912
_DEFAULT_CAL_WARM_ITERS = 250
_DEFAULT_CAL_MEAS_ITERS = 50
_DEFAULT_CAL_TAIL_ITERS = 20
_K_BASE_ALIGN_TOKENS = 16  # 16 * 256 B = 4 KiB TMA-friendly alignment

# Mode 1 Copy-Engine + SM hybrid defaults (enabled by default in combine-v7a2/v7d, k=4).
# Mode 0 (ce_heads=0): exact combine-v5 Wave-7 Q-row delegated FlashInfer + SM scatter.
# Mode 1 (ce_heads=3|4|5): Wave-0 runs k_r full native heads in contiguous NHD [1, S_valid, k_r, 128]
# with 8 wide (k_r * 256 B) Copy-Engine cudaMemcpy2DAsync DMAs overlapped behind Wave-1 ragged FMHA;
# Wave-1 runs remaining (7 - k_r) native heads + helper slices with zero Wave-8 spill.
_DEFAULT_CE_HEADS = 4
_DEFAULT_CE_ADAPTIVE = True
_DEFAULT_CE_MIN_HEADS = 3  # >= 768 B DMA width; avoids narrow 256 B / 512 B CE penalties
_DEFAULT_CE_SM_SCATTER_MS = 0.095  # Full 7-head SM P2P out-scatter cost baseline on GB200
_DEFAULT_CE_VF_BONUS_MS = 0.015  # Empirical V/f headroom bonus at k=4 under 1200W SwPowerCap
_DEFAULT_CE_LAUNCH_OVERHEAD_MS = 0.008  # Second FlashInfer launch + CE event overhead

# Zero-Feedback Uniform-Work Real-Denoise Warmup Calibration defaults (combine-v7d).
# Default ON (opt-out via H3_WARMUP_CAL_ENABLE=0): skips biased synthetic startup burn, holds
# strictly uniform work on server _run_warmup and Request-0 WARMUP steps 0..44, times pure
# real-denoise FMHA over steady-state steps 15..44, applies exact SwPowerCap barrier-rest
# duty-cycle de-amplification (f_i = f_i* * d_i^(-alpha), alpha=0.60, empirically verified
# to <0.71% RMS across 4 independent 8xGB200 runs), locks once at end of step 44, pre-warms
# T_head+-1 CTA caches and SM100 CuTe-DSL out-scatter variants, and runs delegated+CE kernels
# on steps 45..49 so measured requests V00..V19 run with zero calibration overhead and zero stalls.
_DEFAULT_WARMUP_CAL_ENABLE = True
# Empirical 2-CTA GB200 1200W SwPowerCap duty-cycle exponent (d^-alpha; calibrated on combine-v9e/a003 8-rank
# traces)
_DEFAULT_WARMUP_CAL_POWERCAP_ALPHA = 0.40

# Legacy One-shot Hot Steady-State (55C SwPowerCap) Request-0 FMHA calibration defaults.
# Default OFF (opt-in via H3_FMHA_DELEG_HOT_CAL=1 when H3_WARMUP_CAL_ENABLE=0).
_DEFAULT_HOT_CAL_ENABLE = False
_DEFAULT_HOT_OUT_SCATTER_MS = (
    0.095  # Empirical Stage-3 pure out-scatter on straggler (0.094..0.100 ms)
)
_DEFAULT_HOT_MIN_STEPS = (
    20  # Guarantees recording NEVER fires on short startup warmups (e.g. 2-step)
)
_DEFAULT_HOT_START_STEP = 15  # Steady-state window [15 .. 45) on 50-step Request 0
_DEFAULT_HOT_END_STEP = 45
_DEFAULT_HOT_MIN_SAMPLES = 25
_DEFAULT_HOT_TRIM_FRAC = 0.10
_DEFAULT_HOT_MIN_REL_RATE = 0.85
_DEFAULT_HOT_MAX_REL_RATE = 1.15


@dataclass(frozen=True)
class _FmhaExecutionContext:
    """Exact CTA layout executed during the most recent FMHA call for hot-rate inversion."""

    valid_seq_len: int
    num_heads: int
    num_sms: int
    tile_m: int
    c_base: int
    cta_allocation: tuple[int, ...] | None  # None => uniform (all c_base)
    alloc_mode: str
    wave_beta: float
    per_rank_ce_heads: tuple[int, ...] = ()


_CALIBRATED_FMHA_TIMES: dict[tuple[str, int], tuple[float, ...]] = {}
_HOT_CALIBRATED_FMHA_GROUPS: set[tuple[str, int]] = set()
_WARMUP_CALIBRATED_FMHA_GROUPS: set[tuple[str, int]] = set()
_LAST_EXEC_CTX: dict[tuple[str, int], _FmhaExecutionContext] = {}
_PLAN_CACHE: dict[tuple[Any, ...], H3FmhaDelegationPlan | None] = {}
_CTA_ALLOC_CACHE: dict[tuple[Any, ...], tuple[int, ...] | None] = {}
_ACTIVE_PLANS: dict[str, H3FmhaDelegationPlan] = {}
_DEVICE_SM_COUNT: dict[int, int] = {}
_GROUP_AGREED_SM_COUNT: dict[str, int] = {}
_REQUEST_2CTA_PLAN_SCOPE: ContextVar[dict[tuple[Any, ...], H3FmhaDelegationPlan | None] | None] = (
    ContextVar("_h3_fmha_2cta_req_scope", default=None)
)


def clear_fmha_request_scope_cache() -> None:
    """Clear the active per-request 2-CTA delegation plan scope cache, if any."""
    scope = _REQUEST_2CTA_PLAN_SCOPE.get()
    if scope is not None:
        scope.clear()


@contextmanager
def fmha_delegation_request_scope():
    """Context-local cache of resolved 2-CTA delegation plans within one target request."""
    token = _REQUEST_2CTA_PLAN_SCOPE.set({})
    try:
        yield
    finally:
        _REQUEST_2CTA_PLAN_SCOPE.reset(token)


def _get_agreed_group_sm_count(
    group: dist.ProcessGroup | None,
    key_name: str,
    device: torch.device,
) -> int:
    """Return cached unanimous minimum SM count across all ranks in ``group`` (1 collective per group)."""
    cached = _GROUP_AGREED_SM_COUNT.get(key_name)
    if cached is not None:
        return cached
    if device is not None and device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        local_sms = _DEVICE_SM_COUNT.get(dev_idx)
        if local_sms is None:
            local_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
            _DEVICE_SM_COUNT[dev_idx] = local_sms
    else:
        local_sms = 152
    eff_group = group
    if eff_group is None:
        try:
            from .ulysses_p2p_scatter import _GROUPS

            eff_group = _GROUPS.get(key_name)
        except Exception:
            eff_group = None
    agreed = local_sms
    if (
        eff_group is not None
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size(eff_group) > 1
    ):
        sm_t = torch.tensor(
            [int(local_sms)],
            dtype=torch.int32,
            device=device if device is not None else torch.device("cpu"),
        )
        dist.all_reduce(sm_t, op=dist.ReduceOp.MIN, group=eff_group)
        agreed = int(sm_t.item())
    _GROUP_AGREED_SM_COUNT[key_name] = agreed
    return agreed


_HOT_FMHA_RECORDER: _HotFmhaRecorder | None = None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int, *, min_val: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    if min_val is not None and val < min_val:
        return default
    return val


def _env_float(
    name: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    if min_val is not None and val < min_val:
        return default
    if max_val is not None and val > max_val:
        return default
    return val


def fmha_delegation_enabled() -> bool:
    """Return True when asymmetric FMHA Q-row delegation is enabled by environment or active target policy."""
    return _env_bool("H3_FMHA_DELEG_ENABLE", bool(get_target_policy().default_fmha_delegation))


def fmha_delegation_ce_heads(heads_per_rank: int = 7) -> int:
    """Return requested Copy-Engine Wave-0 head count ``k`` (0 = Mode 0 SM scatter; 3..5 = Mode 1)."""
    val = _env_int(
        "H3_FMHA_DELEG_CE_HEADS",
        int(get_target_policy().default_fmha_delegation_ce_heads),
        min_val=0,
    )
    if val <= 0:
        return 0
    max_k = max(0, int(heads_per_rank) - 1)
    return min(val, max_k)


def fmha_delegation_ce_adaptive() -> bool:
    """Return True when Mode 1 selects per-rank Wave-1-safe ``k_r`` adaptively (default True)."""
    return _env_bool("H3_FMHA_DELEG_CE_ADAPTIVE", _DEFAULT_CE_ADAPTIVE)


def fmha_delegation_ce_min_heads() -> int:
    """Minimum positive ``k_r`` allowed for Copy-Engine DMA (default 3 => >= 768 B wide DMA)."""
    return _env_int("H3_FMHA_DELEG_CE_MIN_HEADS", _DEFAULT_CE_MIN_HEADS, min_val=1)


def fmha_delegation_warmup_cal_enabled() -> bool:
    """Return True when zero-feedback uniform-work Request-0 WARMUP calibration is enabled.

    Enabled by default (``True``). Opt out via ``H3_UNIFORM_WARMUP_CAL=0`` or
    ``H3_WARMUP_CAL_ENABLE=0``.
    """
    alias = os.environ.get("H3_UNIFORM_WARMUP_CAL")
    if alias is not None and alias.strip():
        return alias.strip().lower() not in ("0", "false", "no", "off")
    pol = get_target_policy()
    return _env_bool(
        "H3_WARMUP_CAL_ENABLE",
        _DEFAULT_WARMUP_CAL_ENABLE
        and bool(pol.default_fmha_delegation)
        and bool(pol.default_asym_shard),
    )


def fmha_delegation_warmup_cal_powercap_alpha() -> float:
    """Return SwPowerCap barrier-rest duty-cycle de-amplification exponent ``alpha`` (default 0.40).

    Under uniform-work denoising with fixed 1200W tray SwPowerCap, fast ranks rest at barriers
    with duty cycle ``d_i = t_i / max(t) < 1``, boosting active SM clocks as ``f_i = f_i* * d_i^(-alpha)``
    and amplifying the apparent speed spread by ``1 / (1 - alpha)``. Inverting
    ``t_eq[i] = max(t)^alpha * t[i]^(1 - alpha)`` recovers 100%-duty equilibrium rates (empirically
    refined from 0.50 -> 0.40 on ``combine-v9e/a003`` all-rank traces where 0.50 over-compressed
    the pacer-to-#2 and pacer-to-R1 gaps by 345-497 ms). Set ``H3_WARMUP_CAL_POWERCAP_ALPHA=0`` to disable.
    """
    return _env_float(
        "H3_WARMUP_CAL_POWERCAP_ALPHA",
        _DEFAULT_WARMUP_CAL_POWERCAP_ALPHA,
        min_val=0.0,
        max_val=0.75,
    )


def deamplify_powercap_uniform_times(
    times_ms: Sequence[float],
    *,
    alpha: float | None = None,
) -> tuple[float, ...]:
    """Invert uniform-work SwPowerCap barrier-rest boost to 100%-duty equilibrium times.

    Given uniform-work per-rank durations ``t_i`` (where rank ``i`` runs at duty cycle
    ``d_i = t_i / max_j(t_j)`` and boosts its active clock by ``d_i^(-alpha)``), returns
    mean-preserving equilibrium times ``t_eq[i] proportional to max(t)^alpha * t[i]^(1 - alpha)``.
    When ``alpha == 0.0``, returns ``tuple(float(t) for t in times_ms)`` unchanged.
    """
    vals = [float(t) for t in times_ms]
    if not vals:
        return ()
    if any((not math.isfinite(t)) or t <= 0.0 for t in vals):
        raise ValueError(f"times_ms must be positive and finite, got {vals}.")
    eff_alpha = (
        fmha_delegation_warmup_cal_powercap_alpha()
        if alpha is None
        else max(0.0, min(0.75, float(alpha)))
    )
    if eff_alpha <= 0.0 or len(vals) < 2:
        return tuple(vals)
    gamma = 1.0 - eff_alpha
    t_max = max(vals)
    raw_eq = [(t_max**eff_alpha) * (t**gamma) for t in vals]
    mean_orig = sum(vals) / float(len(vals))
    mean_eq = sum(raw_eq) / float(len(raw_eq))
    scale = mean_orig / mean_eq if mean_eq > 0.0 else 1.0
    return tuple(t * scale for t in raw_eq)


def fmha_delegation_hot_cal_enabled() -> bool:
    """Return True when legacy one-shot Request-0 hot steady-state FMHA calibration is enabled."""
    return _env_bool("H3_FMHA_DELEG_HOT_CAL", _DEFAULT_HOT_CAL_ENABLE)


def fmha_delegation_exec_mode() -> str:
    """Return active FMHA delegation execution mode ('ragged' or 'two_call')."""
    raw = os.environ.get("H3_FMHA_DELEG_EXEC_MODE", "ragged").strip().lower()
    return raw if raw in ("ragged", "two_call") else "ragged"


def fmha_delegation_alloc_mode() -> str:
    """Return active CTA allocation mode ('wave_beta' or 'linear_wave_cap').

    Defaults to ``'wave_beta'`` (empirically fastest on 152-SM GB200 with ``wave_beta=0.50``,
    ``max_donors=2``, and ``warm_iters=250``, outperforming ``'linear_wave_cap'`` by
    ``-17.4 ms/video`` across V00/V03/V11/V19 and ``-74.6 ms/video`` on V11). Set
    ``H3_FMHA_DELEG_ALLOC_MODE=linear_wave_cap`` to opt into strict intra-wave linear scaling.
    """
    raw = os.environ.get("H3_FMHA_DELEG_ALLOC_MODE", "").strip().lower()
    if raw in ("linear_wave_cap", "wave_beta"):
        return raw
    if os.environ.get("H3_FMHA_DELEG_WAVE_BETA", "").strip():
        return "wave_beta"
    return _DEFAULT_ALLOC_MODE


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _parse_float_list_env(name: str, expected_len: int) -> tuple[float, ...] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != expected_len:
        logger.warning(
            f"H3FmhaDelegation: ignoring {name}={raw!r} (expected {expected_len} values)."
        )
        return None
    try:
        vals = tuple(float(p) for p in parts)
    except ValueError:
        logger.warning(f"H3FmhaDelegation: ignoring non-numeric {name}={raw!r}.")
        return None
    if any(not math.isfinite(v) or v <= 0.0 for v in vals):
        logger.warning(f"H3FmhaDelegation: ignoring non-positive {name}={raw!r}.")
        return None
    return vals


def _parse_int_list_env(name: str, expected_len: int) -> tuple[int, ...] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != expected_len:
        logger.warning(
            f"H3FmhaDelegation: ignoring {name}={raw!r} (expected {expected_len} values)."
        )
        return None
    try:
        vals = tuple(int(p) for p in parts)
    except ValueError:
        logger.warning(f"H3FmhaDelegation: ignoring non-integer {name}={raw!r}.")
        return None
    if any(v < 0 for v in vals):
        logger.warning(f"H3FmhaDelegation: ignoring negative {name}={raw!r}.")
        return None
    return vals


def _rank_cost(
    t_base: float,
    c: int,
    c_base: int,
    num_sms: int,
    beta: float,
) -> float:
    """Power-cap + wave-quantized FMHA execution time model for ``c`` CTAs."""
    if c <= 0:
        return 0.0
    w_base = (c_base + num_sms - 1) // num_sms
    denom = (1.0 - beta) * float(c_base) + beta * float(w_base * num_sms)
    w = (c + num_sms - 1) // num_sms
    numerator = (1.0 - beta) * float(c) + beta * float(w * num_sms)
    return t_base * (numerator / denom)


def _max_ctas_for_target(
    t_base: float,
    t_target: float,
    c_base: int,
    num_sms: int,
    beta: float,
) -> int:
    """Exact O(1) inverse of ``_rank_cost``: largest integer ``c >= 0`` with cost <= t_target."""
    if t_target <= 0.0 or t_base <= 0.0:
        return 0
    w_base = (c_base + num_sms - 1) // num_sms
    denom = (1.0 - beta) * float(c_base) + beta * float(w_base * num_sms)
    rhs = (t_target / t_base) * denom
    if rhs <= 0.0:
        return 0
    if beta >= 1.0 - 1e-12:
        return int(math.floor(rhs / float(num_sms) + 1e-12)) * num_sms
    if beta <= 1e-12:
        return int(math.floor(rhs + 1e-12))

    w_full = int(math.floor(rhs / float(num_sms) + 1e-12))
    c_full = w_full * num_sms
    next_wave_ctas = (w_full + 1) * num_sms
    rem = rhs - beta * float(next_wave_ctas)
    if rem > 0.0:
        c_part = int(math.floor(rem / (1.0 - beta) + 1e-12))
        if c_part > c_full:
            return min(next_wave_ctas, c_part)
    return c_full


def _effective_ce_waves(
    cta_count: int,
    k_ce: int,
    *,
    t_head: int,
    num_sms: int,
) -> int:
    """Exact total SM waves executed by a rank (1-launch when ``k_ce == 0``, 2-launch ``w0 + w1`` when ``k_ce > 0``)."""
    if cta_count <= 0 or num_sms <= 0:
        return 0
    if k_ce <= 0 or t_head <= 0:
        return (cta_count + num_sms - 1) // num_sms
    w0_ctas = k_ce * t_head
    w0 = (w0_ctas + num_sms - 1) // num_sms
    w1_ctas = max(0, cta_count - w0_ctas)
    w1 = (w1_ctas + num_sms - 1) // num_sms if w1_ctas > 0 else 0
    return w0 + w1


def _rank_cost_with_waves(
    t_base: float,
    c: int,
    waves: int,
    c_base: int,
    num_sms: int,
    beta: float,
) -> float:
    """Power-cap + wave-quantized FMHA execution time model using an explicit SM wave count."""
    if c <= 0:
        return 0.0
    w_base = (c_base + num_sms - 1) // num_sms
    denom = (1.0 - beta) * float(c_base) + beta * float(w_base * num_sms)
    numerator = (1.0 - beta) * float(c) + beta * float(waves * num_sms)
    return t_base * (numerator / denom)


def ce_safe_cta_cap(
    k_ce: int,
    *,
    t_head: int,
    heads_per_rank: int,
    num_sms: int,
) -> int:
    """Maximum total CTAs on a rank running ``k_ce`` Wave-0 CE heads with zero extra SM wave.

    Guarantees ``ceil(k_ce * t_head / num_sms) + ceil((c - k_ce * t_head) / num_sms) <= w_base``,
    where ``w_base = ceil(heads_per_rank * t_head / num_sms)``.
    For 152-SM GB200 at VGX ``T_head = 149`` (``w_base = 7``, ``C_base = 1043``):
      - ``k_ce = 3`` -> ``1055`` (+12 helper CTAs, 3 + 4 = 7 waves)
      - ``k_ce = 4`` -> ``1052`` (+9  helper CTAs, 4 + 3 = 7 waves)
      - ``k_ce = 5`` -> ``1049`` (+6  helper CTAs, 5 + 2 = 7 waves)
    """
    if k_ce <= 0 or t_head <= 0 or heads_per_rank <= 0 or num_sms <= 0:
        w_base = (heads_per_rank * t_head + num_sms - 1) // max(1, num_sms)
        return w_base * num_sms
    c_base = heads_per_rank * t_head
    w_base = (c_base + num_sms - 1) // num_sms
    w0 = (k_ce * t_head + num_sms - 1) // num_sms
    w1_max = max(0, w_base - w0)
    return k_ce * t_head + w1_max * num_sms


def resolve_rank_ce_heads(
    cta_count: int,
    *,
    requested_k: int,
    t_head: int,
    heads_per_rank: int = 7,
    num_sms: int = 152,
    n_full_prefix: int | None = None,
    has_w1_tasks: bool = True,
    adaptive: bool = True,
    min_ce_heads: int = _DEFAULT_CE_MIN_HEADS,
    enforce_wave_cap: bool = True,
) -> int:
    """Resolve Wave-1-safe Copy-Engine Wave-0 head count ``k_r`` for one rank.

    Enforces ALL hardware invariants:
    1. Only 100%-full un-delegated native prefix heads ``0 .. k_r - 1`` enter Wave 0 NHD.
    2. At least one native/delegated task remains in Wave 1 (``k_r <= heads_per_rank - 1`` and
       ``has_w1_tasks``) so Wave-1 FMHA completely hides Wave-0 Copy-Engine NVLink5 DMA.
    3. Zero Wave-8 spill: ``w0_waves + w1_waves <= w_base`` when ``enforce_wave_cap=True``.
    4. Zero 6-wave donor regression (when ``adaptive=True`` and ``enforce_wave_cap=True``):
       ``w0_waves + w1_waves <= ceil(cta_count / num_sms)`` so a donor relieved into 6 SM waves
       (e.g. ``C_r <= 912``) never spills back into 7 waves just to split into 2 launches
       (uses ``k_r = 4`` at ``<= 900``, ``k_r = 3`` at ``901..903``, ``k_r = 0`` at ``904..912``
       for ``T_head = 149``).
    5. Wide DMA floor: positive ``k_r`` satisfies ``k_r >= min_ce_heads`` (default 3 => >= 768 B
       width per row) unless ``requested_k`` itself is smaller than ``min_ce_heads``.
    """
    if requested_k <= 0 or not has_w1_tasks or heads_per_rank <= 1:
        return 0
    max_prefix = (
        heads_per_rank - 1 if n_full_prefix is None else min(n_full_prefix, heads_per_rank - 1)
    )
    top_k = min(int(requested_k), max_prefix)
    if top_k <= 0:
        return 0
    eff_min = min(max(1, int(min_ce_heads)), int(requested_k))

    candidates = [top_k] if not adaptive else list(range(top_k, eff_min - 1, -1))
    if not adaptive and top_k < int(requested_k):
        return 0

    c_base = heads_per_rank * t_head
    w_base = (c_base + num_sms - 1) // max(1, num_sms)
    w_single = (cta_count + num_sms - 1) // max(1, num_sms) if cta_count > 0 else 0
    w_limit = min(w_base, w_single) if adaptive else w_base

    for kr in candidates:
        if cta_count <= kr * t_head:
            continue
        if not enforce_wave_cap:
            return kr
        w_two = _effective_ce_waves(cta_count, kr, t_head=t_head, num_sms=num_sms)
        if w_two <= w_limit:
            return kr
    return 0


def _ce_scatter_cost_ms(
    k_r: int,
    heads_per_rank: int,
    *,
    sm_full_ms: float = _DEFAULT_CE_SM_SCATTER_MS,
    vf_bonus_ms: float = _DEFAULT_CE_VF_BONUS_MS,
    launch_overhead_ms: float = _DEFAULT_CE_LAUNCH_OVERHEAD_MS,
) -> float:
    """Analytical Stage-3 scatter + CE overlap V/f cost model (ms/call) for ``k_r`` CE heads."""
    if k_r <= 0 or heads_per_rank <= 0:
        return float(sm_full_ms)
    frac_sm = float(max(0, heads_per_rank - k_r)) / float(heads_per_rank)
    return max(
        0.0,
        frac_sm * float(sm_full_ms)
        + float(launch_overhead_ms)
        - float(vf_bonus_ms) * (float(k_r) / 4.0),
    )


def _rank_total_cost_ce(
    t_base: float,
    c: int,
    *,
    c_base: int,
    t_head: int,
    heads_per_rank: int,
    num_sms: int,
    beta: float,
    req_k: int,
    adaptive: bool,
    min_ce_heads: int,
    enforce_wave_cap: bool,
    sm_full_ms: float,
    vf_bonus_ms: float,
) -> float:
    """Joint Stage-2 FMHA (exact 2-launch waves) + Stage-3 CE/SM scatter cost (ms/call) for ``c`` CTAs."""
    kr = resolve_rank_ce_heads(
        c,
        requested_k=req_k,
        t_head=t_head,
        heads_per_rank=heads_per_rank,
        num_sms=num_sms,
        adaptive=adaptive,
        min_ce_heads=min_ce_heads,
        enforce_wave_cap=enforce_wave_cap,
    )
    w_eff = _effective_ce_waves(c, kr, t_head=t_head, num_sms=num_sms)
    return _rank_cost_with_waves(t_base, c, w_eff, c_base, num_sms, beta) + _ce_scatter_cost_ms(
        kr, heads_per_rank, sm_full_ms=sm_full_ms, vf_bonus_ms=vf_bonus_ms
    )


def _max_ctas_for_target_ce(
    t_base: float,
    t_target: float,
    c_lo: int,
    c_hi: int,
    *,
    c_base: int,
    t_head: int,
    heads_per_rank: int,
    num_sms: int,
    beta: float,
    req_k: int,
    adaptive: bool,
    min_ce_heads: int,
    enforce_wave_cap: bool,
    sm_full_ms: float,
    vf_bonus_ms: float,
) -> int:
    """Exact largest ``c in [c_lo, c_hi]`` with ``_rank_total_cost_ce(..., c) <= t_target``.

    Uses exact downward scan over ``[c_lo, c_hi]`` (bounded by ``<= 180`` integer points per rank)
    so it remains 100% exact across wave-drop / adaptive-``k_r`` boundaries even when ``beta == 0``.
    """
    if c_hi <= c_lo:
        return c_lo
    for c in range(c_hi, c_lo - 1, -1):
        cost = _rank_total_cost_ce(
            t_base,
            c,
            c_base=c_base,
            t_head=t_head,
            heads_per_rank=heads_per_rank,
            num_sms=num_sms,
            beta=beta,
            req_k=req_k,
            adaptive=adaptive,
            min_ce_heads=min_ce_heads,
            enforce_wave_cap=enforce_wave_cap,
            sm_full_ms=sm_full_ms,
            vf_bonus_ms=vf_bonus_ms,
        )
        if cost <= t_target:
            return c
    return c_lo


def compute_optimal_cta_allocation(
    fmha_times_ms: tuple[float, ...],
    *,
    valid_seq_len: int,
    num_heads: int = _DEFAULT_NUM_HEADS,
    num_sms: int = 152,
    tile_m: int = FMHA_TILE_M,
    wave_beta: float | None = None,
    alloc_mode: str | None = None,
    wave_cap: bool | None = None,
    max_donors: int | None = None,
    max_donor_heads: int | None = None,
    min_gain_frac: float | None = None,
    mcast_frac_per_link: float | None = None,
    ce_heads: int = 0,
    ce_adaptive: bool | None = None,
    ce_min_heads: int | None = None,
    cost_exp: float = 1.0,
    donor_cost_exp: float = 1.0,
    extra_donor_penalty: float | None = None,
    min_donor_ctas: int | None = None,
    min_helper_ctas: int | None = None,
) -> tuple[int, ...] | None:
    """Compute exact min-max optimal per-rank FMHA CTA counts ``(C_0, ..., C_{W-1})``.

    Two cost modes are supported:
    - ``'wave_beta'`` (default, ``beta=0.50``, ``max_donors=3``, ``wave_cap=True``): blended
      wave+linear cost ``_rank_cost(..., beta=wave_beta)`` with every helper capped at
      ``w_base * num_sms`` so zero ranks spill into an extra SM wave; automatically chooses
      ``d in 1..max_donors`` minimizing makespan + multicast penalty.
    - ``'linear_wave_cap'``: exact intra-wave linear CTA scaling (``t_r * c / c_base``)
      with every helper strictly capped at ``w_base * num_sms``.

    When ``ce_heads > 0`` (Mode 1 packed-head CE/SM hybrid), jointly optimizes Stage-2 FMHA
    and Stage-3 CE/SM scatter costs under the exact Wave-1 spill guard so slow donor ranks get
    both CTA relief AND full ``k``-head CE overlap, moderate helpers stay inside ``c_ce_safe(k)``
    with zero Wave-8 spill, and super-fast helpers absorb extra CTAs up to ``w_base * num_sms``
    only when their SM-scatter finish time stays strictly below the pacing rank.

    Returns ``None`` when uniform allocation is already optimal or predicted net gain
    falls below ``min_gain_frac``.
    """
    world_size = len(fmha_times_ms)
    if world_size < 2 or num_heads % world_size != 0 or valid_seq_len <= 0 or num_sms <= 0:
        return None

    heads_per_rank = num_heads // world_size
    t_head = (valid_seq_len + tile_m - 1) // tile_m
    c_base = heads_per_rank * t_head
    c_total = world_size * c_base

    override = _parse_int_list_env("H3_FMHA_DELEG_CTA_OVERRIDE", world_size)
    if override is not None:
        if sum(override) != c_total:
            logger.warning(
                f"H3FmhaDelegation: ignoring H3_FMHA_DELEG_CTA_OVERRIDE={override} "
                f"(sum={sum(override)} != expected {c_total})."
            )
        elif any(c != c_base for c in override):
            return override
        else:
            return None

    if alloc_mode is not None:
        mode_norm = alloc_mode.strip().lower()
        eff_mode = (
            mode_norm if mode_norm in ("linear_wave_cap", "wave_beta") else _DEFAULT_ALLOC_MODE
        )
    elif wave_beta is not None:
        eff_mode = "wave_beta"
    else:
        eff_mode = fmha_delegation_alloc_mode()

    beta = (
        _env_float("H3_FMHA_DELEG_WAVE_BETA", _policy_wave_beta(), min_val=0.0, max_val=1.0)
        if wave_beta is None
        else float(wave_beta)
    )
    beta_eff = 0.0 if eff_mode == "linear_wave_cap" else beta
    w_base = (c_base + num_sms - 1) // num_sms
    c_wave_cap = w_base * num_sms
    eff_wave_cap = (
        True
        if eff_mode == "linear_wave_cap"
        else (
            _env_bool("H3_FMHA_DELEG_WAVE_CAP", _DEFAULT_WAVE_CAP)
            if wave_cap is None
            else bool(wave_cap)
        )
    )

    eff_max_donors = (
        _env_int("H3_FMHA_DELEG_MAX_DONORS", _policy_max_donors(), min_val=1)
        if max_donors is None
        else int(max_donors)
    )
    eff_max_donor_heads = (
        _env_int("H3_FMHA_DELEG_MAX_DONOR_HEADS", _DEFAULT_MAX_DONOR_HEADS, min_val=1)
        if max_donor_heads is None
        else int(max_donor_heads)
    )
    eff_min_gain = (
        _env_float("H3_FMHA_DELEG_MIN_GAIN_FRAC", _DEFAULT_MIN_GAIN_FRAC, min_val=0.0, max_val=0.5)
        if min_gain_frac is None
        else float(min_gain_frac)
    )
    eff_mcast_frac = (
        _env_float(
            "H3_FMHA_DELEG_MCAST_FRAC_PER_LINK",
            _DEFAULT_MCAST_FRAC_PER_LINK,
            min_val=0.0,
            max_val=0.05,
        )
        if mcast_frac_per_link is None
        else float(mcast_frac_per_link)
    )

    eff_max_donors = min(eff_max_donors, world_size - 1)
    eff_max_donor_heads = min(eff_max_donor_heads, heads_per_rank)
    max_donate_per_donor = eff_max_donor_heads * t_head

    eff_ce_heads = min(max(0, int(ce_heads)), max(0, heads_per_rank - 1))
    eff_ce_adaptive = fmha_delegation_ce_adaptive() if ce_adaptive is None else bool(ce_adaptive)
    eff_ce_min = (
        fmha_delegation_ce_min_heads() if ce_min_heads is None else max(1, int(ce_min_heads))
    )
    sm_full_ms = _env_float(
        "H3_FMHA_DELEG_CE_SCATTER_MS", _DEFAULT_CE_SM_SCATTER_MS, min_val=0.0, max_val=1.0
    )
    vf_bonus_ms = _env_float(
        "H3_FMHA_DELEG_CE_VF_BONUS_MS", _DEFAULT_CE_VF_BONUS_MS, min_val=0.0, max_val=0.5
    )

    mean_base = sum(fmha_times_ms) / float(world_size)
    if max(fmha_times_ms) <= 0.0:
        return None

    eff_cost_exp = max(1.0, min(3.0, float(cost_exp))) if eff_mode == "linear_wave_cap" else 1.0
    eff_donor_cost_exp = (
        max(0.5, min(3.0, float(donor_cost_exp))) if eff_mode == "linear_wave_cap" else 1.0
    )
    if eff_mode == "linear_wave_cap":
        eff_extra_donor_pen = (
            r5_deleg_extra_donor_penalty()
            if extra_donor_penalty is None
            else max(0.0, min(0.15, float(extra_donor_penalty)))
        )
        eff_min_donor_ctas = max(0, int(min_donor_ctas)) if min_donor_ctas is not None else 0
        eff_min_helper_ctas = max(0, int(min_helper_ctas)) if min_helper_ctas is not None else 0
    else:
        eff_extra_donor_pen = 0.0
        eff_min_donor_ctas = 0
        eff_min_helper_ctas = 0

    # Cache exact solved CTA allocation by T_head (NOT valid_seq_len!), since optimal CTAs depend
    # only on t_head = ceil(valid_seq_len / tile_m). Eliminates ~64 ms per-request solver stalls
    # across V00/V03/V19 (all T_head=149) and pre-warmed V11 (T_head=148).
    alloc_cache_key = (
        tuple(round(float(t), 9) for t in fmha_times_ms),
        t_head,
        num_heads,
        num_sms,
        tile_m,
        eff_mode,
        round(beta_eff, 6),
        eff_wave_cap,
        eff_max_donors,
        eff_max_donor_heads,
        round(eff_min_gain, 6),
        round(eff_mcast_frac, 6),
        eff_ce_heads,
        eff_ce_adaptive,
        eff_ce_min,
        round(sm_full_ms, 6),
        round(vf_bonus_ms, 6),
        round(eff_cost_exp, 6),
        round(eff_donor_cost_exp, 6),
        round(eff_extra_donor_pen, 6),
        eff_min_donor_ctas,
        eff_min_helper_ctas,
    )
    if alloc_cache_key in _CTA_ALLOC_CACHE:
        return _CTA_ALLOC_CACHE[alloc_cache_key]

    # Precompute exact per-rank cost LUT once over all reachable CTA counts [c_min_all .. c_max_all]
    # (~150-200 points x W ranks = ~1,500 calls vs ~150,000 inner-loop calls: >50x faster, bit-exact).
    c_min_all = max(0, c_base - max_donate_per_donor)
    c_max_all = c_wave_cap if eff_wave_cap else (c_base + eff_max_donors * max_donate_per_donor)
    if eff_ce_heads > 0:
        weff_lut = [0] * (c_max_all + 1)
        scat_lut = [0.0] * (c_max_all + 1)
        for c in range(c_min_all, c_max_all + 1):
            kr = resolve_rank_ce_heads(
                c,
                requested_k=eff_ce_heads,
                t_head=t_head,
                heads_per_rank=heads_per_rank,
                num_sms=num_sms,
                adaptive=eff_ce_adaptive,
                min_ce_heads=eff_ce_min,
                enforce_wave_cap=eff_wave_cap,
            )
            weff_lut[c] = _effective_ce_waves(c, kr, t_head=t_head, num_sms=num_sms)
            scat_lut[c] = _ce_scatter_cost_ms(
                kr, heads_per_rank, sm_full_ms=sm_full_ms, vf_bonus_ms=vf_bonus_ms
            )
        cost_lut = [[0.0] * (c_max_all + 1) for _ in range(world_size)]
        for r in range(world_size):
            tb = fmha_times_ms[r]
            row = cost_lut[r]
            for c in range(c_min_all, c_max_all + 1):
                row[c] = (
                    _rank_cost_with_waves(tb, c, weff_lut[c], c_base, num_sms, beta_eff)
                    + scat_lut[c]
                )
        base_makespan = max(cost_lut[r][c_base] for r in range(world_size))
    else:
        cost_lut = [[0.0] * (c_max_all + 1) for _ in range(world_size)]
        for r in range(world_size):
            tb = fmha_times_ms[r]
            row = cost_lut[r]
            for c in range(c_min_all, c_max_all + 1):
                if eff_mode == "linear_wave_cap" and (
                    eff_cost_exp != 1.0 or eff_donor_cost_exp != 1.0
                ):
                    # Asymmetric SwPowerCap marginal cost: helpers (c > c_base) pay superlinear
                    # exponent eff_cost_exp (>= 1.0) for active-clock droop under added load,
                    # whereas donors (c <= c_base) use eff_donor_cost_exp (default 1.0) so we do
                    # not fabricate phantom superlinear donor speedup on (c / c_base) < 1.
                    exp_c = eff_cost_exp if c > c_base else eff_donor_cost_exp
                    row[c] = tb * ((float(c) / float(c_base)) ** exp_c) if c > 0 else 0.0
                else:
                    row[c] = _rank_cost(tb, c, c_base, num_sms, beta_eff)
        base_makespan = max(fmha_times_ms)

    # Sort ranks slowest-first for donor selection.
    ranks_slowest = sorted(range(world_size), key=lambda r: (-fmha_times_ms[r], r))

    best_alloc: tuple[int, ...] | None = None
    best_phys_obj = base_makespan
    best_sel_obj = float("inf")

    for num_donors in range(1, eff_max_donors + 1):
        donors = set(ranks_slowest[:num_donors])
        # Cap total donated CTAs so helpers stay bounded (at most num_donors * eff_max_donor_heads
        # extra KV slots per helper, keeping symm_mem QKV slot compact). When wave_cap is active
        # (default), additionally cap every helper strictly at w_base * num_sms (zero wave spill!).
        # Under strict non-adaptive Mode 1 (ce_adaptive=False), additionally cap every helper at
        # ce_safe_cta_cap(eff_ce_heads) so all 8 ranks execute uniform k_r = eff_ce_heads with 0 spill.
        max_recv_per_helper = num_donors * max_donate_per_donor
        helper_cap = c_wave_cap if eff_wave_cap else (c_base + max_recv_per_helper)
        if eff_ce_heads > 0 and not eff_ce_adaptive and eff_wave_cap:
            strict_cap = ce_safe_cta_cap(
                eff_ce_heads, t_head=t_head, heads_per_rank=heads_per_rank, num_sms=num_sms
            )
            helper_cap = min(helper_cap, max(c_base, strict_cap))
        helper_hi = min(c_base + max_recv_per_helper, helper_cap)

        c_lo = [c_min_all if r in donors else c_base for r in range(world_size)]
        # Under pure-linear linear_wave_cap (eff_cost_exp <= 1.0), block ranks slower than mean
        # from receiving helper clusters. When superlinear helper cost (eff_cost_exp > 1.0) is
        # active, the smooth convex helper curve already prices borderline helpers continuously
        # without introducing a discontinuous launch-jitter step cliff at mean_base.
        if eff_mode == "linear_wave_cap" and eff_cost_exp <= 1.0:
            c_hi = [
                c_base if (r in donors or fmha_times_ms[r] > mean_base) else helper_hi
                for r in range(world_size)
            ]
        else:
            c_hi = [c_base if r in donors else helper_hi for r in range(world_size)]

        # Build monotone non-decreasing suffix-min arrays smin[r][i] = min(cost[r][c_lo+i .. c_hi])
        # so exact largest c in [c_lo, c_hi] with cost[r][c] <= t_target is O(log N) bisect_right!
        smin: list[list[float]] = []
        for r in range(world_size):
            lo, hi = c_lo[r], c_hi[r]
            n_pts = max(1, hi - lo + 1)
            arr = [0.0] * n_pts
            cur = float("inf")
            row = cost_lut[r]
            for idx in range(n_pts - 1, -1, -1):
                v = row[lo + idx]
                if v < cur:
                    cur = v
                arr[idx] = cur
            smin.append(arr)

        # Binary search exact minimum feasible makespan T*.
        lo_t = 0.0
        hi_t = base_makespan
        for _ in range(64):
            mid = 0.5 * (lo_t + hi_t)
            cap_sum = 0
            for r in range(world_size):
                pos = bisect.bisect_right(smin[r], mid)
                cap_sum += c_lo[r] if pos == 0 else (c_lo[r] + pos - 1)
            if cap_sum >= c_total:
                hi_t = mid
            else:
                lo_t = mid

        # Reconstruct integer caps at feasible hi_t (with tiny eps for float rounding).
        t_feas = hi_t * (1.0 + 1e-12)
        alloc = []
        for r in range(world_size):
            pos = bisect.bisect_right(smin[r], t_feas)
            alloc.append(c_lo[r] if pos == 0 else (c_lo[r] + pos - 1))

        if sum(alloc) < c_total:
            continue

        # Trim excess CTAs down to exact c_total. Since every rank already satisfies
        # cost(r, alloc[r]) <= t_feas and donors have alloc[r] <= c_base, trimming
        # helpers first (slowest helper first) absorbs 100% of excess without raising
        # makespan above t_feas AND eliminates marginal +1/+2 CTA multicast helper links!
        excess = sum(alloc) - c_total
        while excess > 0:
            pick = -1
            pick_key = (-1.0, -1.0, -1.0)
            for r in range(world_size):
                if alloc[r] > c_lo[r]:
                    cur_cost = cost_lut[r][alloc[r]]
                    is_helper = 1.0 if r not in donors else 0.0
                    key = (is_helper, fmha_times_ms[r], cur_cost)
                    if key > pick_key:
                        pick_key = key
                        pick = r
            if pick < 0:
                break
            alloc[pick] -= 1
            excess -= 1

        if sum(alloc) != c_total or all(c == c_base for c in alloc):
            continue

        if eff_min_helper_ctas > 1:
            prune_ok = True
            while True:
                weak_helpers = [
                    r for r in range(world_size) if 0 < (alloc[r] - c_base) < eff_min_helper_ctas
                ]
                if not weak_helpers:
                    break
                h = max(
                    weak_helpers,
                    key=lambda r: (fmha_times_ms[r], cost_lut[r][alloc[r]], r),
                )
                delta = alloc[h] - c_base
                alloc[h] = c_base
                for _ in range(delta):
                    cand_r = -1
                    cand_key = (float("inf"), float("inf"), world_size)
                    for r in range(world_size):
                        if r == h or alloc[r] >= c_hi[r]:
                            continue
                        if r not in donors and (alloc[r] + 1) < (c_base + eff_min_helper_ctas):
                            continue
                        key = (cost_lut[r][alloc[r] + 1], fmha_times_ms[r], r)
                        if key < cand_key:
                            cand_key = key
                            cand_r = r
                    if cand_r < 0:
                        prune_ok = False
                        break
                    alloc[cand_r] += 1
                if not prune_ok:
                    break
            if not prune_ok or sum(alloc) != c_total or all(c == c_base for c in alloc):
                continue

        # Count extra K,V multicast links (helper ranks with alloc[r] > c_base).
        # Upper-bounded cleanly by greedy donor-to-helper matching count.
        active_donors = [r for r in range(world_size) if alloc[r] < c_base]
        active_helpers = [r for r in range(world_size) if alloc[r] > c_base]
        if eff_min_donor_ctas > 0 and (
            not active_donors
            or any((c_base - alloc[r]) < eff_min_donor_ctas for r in active_donors)
        ):
            continue
        if eff_min_helper_ctas > 1 and any(
            (alloc[r] - c_base) < eff_min_helper_ctas for r in active_helpers
        ):
            continue
        num_mcast_links = len(active_helpers) + max(0, len(active_donors) - 1)
        makespan = max(cost_lut[r][alloc[r]] for r in range(world_size))
        phys_obj = makespan + float(num_mcast_links) * eff_mcast_frac * mean_base
        if phys_obj >= base_makespan or (base_makespan - phys_obj) < eff_min_gain * base_makespan:
            continue
        # Donor-count parsimony tie-breaker: only accept additional donor ranks (and extra
        # multicast heads) when their physical makespan reduction justifies the added donor
        # complexity; filtering out sub-threshold (< eff_min_gain) plans before comparing
        # sel_obj also ensures a non-viable d=2 plan cannot shadow a viable d=3 plan on
        # 3-straggler trays.
        sel_obj = phys_obj + float(max(0, len(active_donors) - 1)) * eff_extra_donor_pen * mean_base
        if sel_obj < best_sel_obj:
            best_sel_obj = sel_obj
            best_phys_obj = phys_obj
            best_alloc = tuple(alloc)

    result: tuple[int, ...] | None = None
    if best_alloc is not None:
        rel_gain = (base_makespan - best_phys_obj) / base_makespan
        if rel_gain >= eff_min_gain:
            result = best_alloc
    if len(_CTA_ALLOC_CACHE) >= 256:
        _CTA_ALLOC_CACHE.clear()
    _CTA_ALLOC_CACHE[alloc_cache_key] = result
    return result


@dataclass(frozen=True)
class DelegCeWave0Transfer:
    """Exact pitched 2D Copy-Engine DMA + zero-pad descriptor for one peer rank."""

    peer: int
    global_row_start: int
    peer_rows: int
    src_row_start: int
    dst_row_start: int
    active_rows: int
    pad_dst_row_start: int
    pad_rows: int
    width_bytes: int
    spitch_bytes: int
    dpitch_bytes: int
    dst_head_byte_offset: int


def plan_deleg_ce_wave0_transfers(
    *,
    rank: int,
    shard_rows: tuple[int, ...],
    valid_seq_len: int,
    ce_heads: int,
    heads_per_rank: int = 7,
    num_heads: int = _DEFAULT_NUM_HEADS,
    head_dim: int = _DEFAULT_HEAD_DIM,
    elem_bytes: int = 2,
) -> tuple[DelegCeWave0Transfer, ...]:
    """Build exact ring-swizzled Copy-Engine 2D DMA descriptors for Wave-0 NHD heads ``0..ce_heads-1``.

    Pure-CPU single source of truth shared between CUDA execution and CPU unit/simulation tests.
    Supports arbitrary asymmetric ``shard_rows`` (e.g. ``Seg1 C4`` ``max_m=5056``) and multi-peer
    trailing zero-padding when ``sum(shard_rows) > valid_seq_len``.
    """
    world_size = len(shard_rows)
    if ce_heads <= 0 or world_size <= 0:
        return ()
    if ce_heads > heads_per_rank:
        raise ValueError(f"ce_heads={ce_heads} exceeds heads_per_rank={heads_per_rank}.")

    bytes_per_head = head_dim * elem_bytes  # 256 B for BF16 D=128
    width_bytes = ce_heads * bytes_per_head  # 768 B (k=3), 1024 B (k=4), 1280 B (k=5)
    dpitch_bytes = num_heads * bytes_per_head  # 14,336 B for H=56, D=128 BF16
    dst_head_byte_offset = rank * heads_per_rank * bytes_per_head

    # Precompute peer global starts.
    offsets: list[int] = []
    cur = 0
    for m_p in shard_rows:
        offsets.append(cur)
        cur += int(m_p)

    # Ring-swizzled peer order avoids NVLink5 incast when all 8 ranks issue CE DMAs concurrently.
    ring_order = tuple((rank + 1 + step) % world_size for step in range(world_size))
    transfers: list[DelegCeWave0Transfer] = []
    for peer in ring_order:
        m_p = int(shard_rows[peer])
        g_lo = offsets[peer]
        g_hi = g_lo + m_p

        a_lo = max(g_lo, 0)
        a_hi = min(g_hi, int(valid_seq_len))
        n_active = max(0, a_hi - a_lo)
        dst_r0 = a_lo - g_lo if n_active > 0 else 0
        src_r0 = a_lo if n_active > 0 else 0

        p_lo = max(g_lo, int(valid_seq_len))
        n_pad = max(0, g_hi - p_lo)
        pad_dst_r0 = p_lo - g_lo if n_pad > 0 else n_active

        transfers.append(
            DelegCeWave0Transfer(
                peer=peer,
                global_row_start=g_lo,
                peer_rows=m_p,
                src_row_start=src_r0,
                dst_row_start=dst_r0,
                active_rows=n_active,
                pad_dst_row_start=pad_dst_r0,
                pad_rows=n_pad,
                width_bytes=width_bytes,
                spitch_bytes=width_bytes,
                dpitch_bytes=dpitch_bytes,
                dst_head_byte_offset=dst_head_byte_offset,
            )
        )
    return tuple(transfers)


@dataclass(frozen=True)
class FmhaDelegationSegment:
    """One contiguous Q-row range of a global head executed on ``exec_rank``."""

    global_head: int
    exec_rank: int
    q_lo: int
    q_hi: int
    slot_idx: int  # sequence index within exec_rank's ragged batch [0 .. B_r - 1]
    q_base_tok: int  # qo_indptr[exec_rank][slot_idx]
    k_base_tok: int  # k_base[exec_rank] + slot_idx * S_valid
    v_base_tok: int  # v_base[exec_rank] + slot_idx * S_valid

    @property
    def seqlen_q(self) -> int:
        return self.q_hi - self.q_lo


@dataclass(frozen=True)
class H3FmhaDelegationPlan:
    """Complete, collective-identical FMHA Q-row delegation plan + cached device tables."""

    world_size: int
    rank: int
    num_heads: int
    heads_per_rank: int
    head_dim: int
    valid_seq_len: int
    num_sms: int
    tile_m: int
    wave_beta: float
    exec_mode: str
    fmha_times_ms: tuple[float, ...]
    cta_allocation: tuple[int, ...]
    predicted_gain_frac: float
    # Global segments (all 56 heads, identical across ranks)
    delegated_heads: tuple[int, ...]
    num_segments: int
    # Per-rank QKV slot sizing (identical max_slot_bytes across all ranks for collective safety)
    per_rank_num_tasks: tuple[int, ...]
    per_rank_total_q: tuple[int, ...]
    per_rank_slot_bytes: tuple[int, ...]
    max_slot_bytes: int
    # Local rank's Stage 2 ragged batch metadata (Wave-1 ragged batch; equals full batch when local_ce_heads==0)
    local_num_tasks: int
    local_total_q: int
    local_k_base_tok: int
    local_v_base_tok: int
    local_max_q: int
    local_qo_indptr_cpu: torch.Tensor
    local_kv_indptr_cpu: torch.Tensor
    local_qo_indptr_gpu: torch.Tensor
    local_kv_indptr_gpu: torch.Tensor
    local_tasks: tuple[FmhaDelegationSegment, ...]
    # Local rank's Stage 1 sender routing tables (same content on all ranks, on local device)
    head_meta_dev: torch.Tensor  # int32[56 * 6]
    seg_meta_dev: torch.Tensor  # int32[N_seg * 6]
    # Local rank's Stage 3 output scatter metadata (Wave-1 native heads + helper slices)
    native_all_full: bool
    native_meta_dev: torch.Tensor  # int32[(H_loc - local_ce_heads) * 4]
    num_deleg_out: int
    deleg_out_meta_dev: torch.Tensor | None  # int32[K_r * 5] or None
    deleg_out_max_rows: int
    alloc_mode: str = _DEFAULT_ALLOC_MODE
    # Mode 1 Copy-Engine + SM hybrid metadata (all default to Mode 0 when ce_heads == 0)
    ce_heads: int = 0
    ce_adaptive: bool = _DEFAULT_CE_ADAPTIVE
    per_rank_ce_heads: tuple[int, ...] = ()
    local_ce_heads: int = 0
    local_w0_q_base_tok: int = 0
    local_w0_k_base_tok: int = 0
    local_w0_v_base_tok: int = 0
    local_w1_q_base_tok: int = 0
    local_w1_native_q_base_tok: int = 0
    # Opt-in 2-CTA CuTe-DSL ragged extensions (default-safe for all FlashInfer callers)
    q_pad_align: int = 1
    local_task_q_meta_dev: torch.Tensor | None = None  # int32[B_r * 2]: (q_base_tok, m_q)
    dit_2cta_table_all_dev: torch.Tensor | None = None  # int32[C_all * 4]
    dit_2cta_total_clusters: int = 0
    dit_2cta_table_call1_dev: torch.Tensor | None = None  # int32[C1 * 4]
    dit_2cta_table_call2_dev: torch.Tensor | None = None  # int32[C2 * 4]
    dit_2cta_call1_clusters: int = 0
    dit_2cta_call2_clusters: int = 0
    # Round-5 Direct-MNNVL P2P ragged + fused norm v2 + symbolic tail-split extensions
    head_slot_meta_dev: torch.Tensor | None = None  # int32[56] -> dst task slot (-1 if W0)
    seg_slot_meta_dev: torch.Tensor | None = None  # int32[max(1, N_seg)] -> dst task slot
    dit_2cta_p2p_table_dev: torch.Tensor | None = None  # int32[C_p2p * 7]
    dit_2cta_p2p_total_clusters: int = 0
    dit_2cta_tail_s_main: int = 0
    dit_2cta_tail_meta_dev: torch.Tensor | None = None  # int32[N_tail, 4] or None
    dit_2cta_tail_num_tasks: int = 0
    head_perm: tuple[int, ...] = ()


_INT32_ARRAY_CODE = "i" if array.array("i").itemsize == 4 else "l"
_PACKED_INT32_ALIGN_ELEMS = (
    64  # 64 * 4 = 256 bytes; satisfies CuTe-DSL assumed_align=16/32/64/128/256
)
_FMHA_DELEG_PINNED_RING_SLOTS = 4
_FMHA_DELEG_PINNED_RINGS: dict[int, tuple[list[torch.Tensor | None], int]] = {}


def _stage_packed_int32_tables(
    specs: list[tuple[list[int] | None, tuple[int, ...] | None]],
    device: torch.device,
) -> list[torch.Tensor | None]:
    packed_values = array.array(_INT32_ARRAY_CODE)
    layout_slices: list[tuple[int, int, tuple[int, ...] | None] | None] = []
    for values, target_shape in specs:
        if values is None:
            layout_slices.append(None)
            continue
        rem = len(packed_values) % _PACKED_INT32_ALIGN_ELEMS
        if rem:
            packed_values.extend([0] * (_PACKED_INT32_ALIGN_ELEMS - rem))
        offset = len(packed_values)
        packed_values.extend(values)
        layout_slices.append((offset, len(values), target_shape))
    total_len = len(packed_values)
    if total_len == 0:
        packed_dev = torch.empty(0, dtype=torch.int32, device=device)
    else:
        src_view = torch.frombuffer(packed_values, dtype=torch.int32)
        if device.type == "cuda" and torch.cuda.is_available():
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            ring_entry = _FMHA_DELEG_PINNED_RINGS.get(int(dev_idx))
            if ring_entry is None:
                ring_slots: list[torch.Tensor | None] = [None] * _FMHA_DELEG_PINNED_RING_SLOTS
                ring_cursor = 0
            else:
                ring_slots, ring_cursor = ring_entry
            slot_idx = ring_cursor % _FMHA_DELEG_PINNED_RING_SLOTS
            host_slot = ring_slots[slot_idx]
            if host_slot is None or int(host_slot.numel()) < total_len:
                host_slot = torch.empty(
                    max(4096, total_len), dtype=torch.int32, pin_memory=prefer_pinned()
                )
                ring_slots[slot_idx] = host_slot
            _FMHA_DELEG_PINNED_RINGS[int(dev_idx)] = (ring_slots, ring_cursor + 1)
            host_slice = host_slot.narrow(0, 0, total_len)
            host_slice.copy_(src_view)
            packed_dev = torch.empty(total_len, dtype=torch.int32, device=device)
            packed_dev.copy_(host_slice, non_blocking=True)
        else:
            packed_dev = src_view.clone().to(device=device)
    outputs: list[torch.Tensor | None] = []
    req_ptr_align = 256 if device.type == "cuda" else 16
    for entry in layout_slices:
        if entry is None:
            outputs.append(None)
            continue
        offset, length, target_shape = entry
        if (offset % _PACKED_INT32_ALIGN_ELEMS) != 0:
            raise RuntimeError(
                f"_stage_packed_int32_tables misaligned offset={offset} "
                f"(expected multiple of {_PACKED_INT32_ALIGN_ELEMS})"
            )
        sliced = packed_dev.narrow(0, offset, length)
        if length > 0 and (sliced.data_ptr() % req_ptr_align) != 0:
            raise RuntimeError(
                f"_stage_packed_int32_tables misaligned data_ptr=0x{sliced.data_ptr():x} "
                f"(expected {req_ptr_align}-byte alignment for device={device}, offset={offset}, len={length})"
            )
        outputs.append(sliced.view(*target_shape) if target_shape is not None else sliced)
    return outputs


def build_fmha_delegation_plan(
    *,
    rank: int,
    world_size: int = _DEFAULT_WORLD_SIZE,
    device: torch.device,
    valid_seq_len: int,
    fmha_times_ms: tuple[float, ...],
    cta_allocation: tuple[int, ...],
    num_heads: int = _DEFAULT_NUM_HEADS,
    head_dim: int = _DEFAULT_HEAD_DIM,
    num_sms: int = 152,
    tile_m: int = FMHA_TILE_M,
    wave_beta: float = _DEFAULT_WAVE_BETA,
    alloc_mode: str = _DEFAULT_ALLOC_MODE,
    exec_mode: str = "ragged",
    ce_heads: int = 0,
    ce_adaptive: bool = _DEFAULT_CE_ADAPTIVE,
    ce_min_heads: int = _DEFAULT_CE_MIN_HEADS,
    enforce_wave_cap: bool = True,
    q_pad_align: int = 1,
    ce_prefix_tasks: int = 0,
    build_2cta_tables: bool = False,
    s_main: int = 0,
    head_perm: Sequence[int] | None = None,
) -> H3FmhaDelegationPlan:
    """Build verified Stage 1/2/3 routing tables and device tensors for ``cta_allocation``.

    Supports both:
    - **Mode 0** (``ce_heads == 0``): single-call Wave-7 delegated FlashInfer + SM scatter
      (100% identical slot layout and routing to ``combine-v5``).
    - **Mode 1** (``ce_heads in 3..5``): per-rank Wave-0 NHD (``k_r`` full native heads
      ``0..k_r-1`` -> 8 wide ``k_r * 256 B`` Copy-Engine DMAs overlapped behind Wave 1) +
      Wave-1 ragged (``(7 - k_r)`` remaining native heads + helper slices -> SM scatter),
      with zero extra Stage-1 kernels, zero extra HBM copies, and zero Wave-8 spills.
    - **Round-5 Ragged Direct-MNNVL P2P** (``build_2cta_tables=True, q_pad_align=256``):
      builds 7-int/cluster Direct-MNNVL P2P tables, fused norm v2 slot maps, optional
      symbolic tail-split boundaries (``s_main``), and optional static head permutation.
    """
    assert len(fmha_times_ms) == world_size
    assert len(cta_allocation) == world_size
    assert num_heads % world_size == 0
    assert valid_seq_len > 0

    heads_per_rank = num_heads // world_size
    eff_s_main = (
        int(s_main) if (0 < int(s_main) < valid_seq_len and int(s_main) % tile_m == 0) else 0
    )
    if head_perm is not None:
        perm_tuple = tuple(int(h) for h in head_perm)
        if len(perm_tuple) != num_heads or sorted(perm_tuple) != list(range(num_heads)):
            raise ValueError(f"head_perm must be a bijection of 0..{num_heads - 1}.")
    else:
        perm_tuple = tuple(range(num_heads))
    rank_native_heads: list[list[int]] = [
        [perm_tuple[r * heads_per_rank + h_loc] for h_loc in range(heads_per_rank)]
        for r in range(world_size)
    ]
    head_owner: list[int] = [0] * num_heads
    head_local_idx: list[int] = [0] * num_heads
    for r in range(world_size):
        for h_loc, g_h in enumerate(rank_native_heads[r]):
            head_owner[g_h] = r
            head_local_idx[g_h] = h_loc

    t_head = eff_s_main // tile_m if eff_s_main > 0 else (valid_seq_len + tile_m - 1) // tile_m
    c_base = heads_per_rank * t_head
    c_total = world_size * c_base
    assert sum(cta_allocation) == c_total, f"CTA sum mismatch: {sum(cta_allocation)} != {c_total}"

    # 1. Assign contiguous tile_m-aligned Q-row slices from donors to helpers.
    #    Use slowest-helper-first best-fit single-donor-head matching so tight critical helpers
    #    receive <= 1 donor head (minimizing B_varlen, extra KV multicast copies, and empty CTAs),
    #    while any unavoidable split lands on the fastest helper rank with maximum barrier slack!
    donors = [
        (r, c_base - cta_allocation[r]) for r in range(world_size) if cta_allocation[r] < c_base
    ]
    helpers_slowest_first = [
        (r, cta_allocation[r] - c_base)
        for r in sorted(range(world_size), key=lambda r: (-fmha_times_ms[r], r))
        if cta_allocation[r] > c_base
    ]
    assert sum(d for _, d in donors) == sum(h for _, h in helpers_slowest_first)

    # First peel each donor's donated CTAs into per-head chunks (from h_loc = 6 downward so native
    # heads 0..5 stay contiguous full heads on the donor for Wave-0 CE!).
    q_plan_end = eff_s_main if eff_s_main > 0 else valid_seq_len
    donor_chunks: list[list[Any]] = []  # [g_head, donor_r, d_ctas, rem_ctas, list[(h_rank, take)]]
    for donor_r, donate_ctas in donors:
        rem_donate = donate_ctas
        for h_loc in range(heads_per_rank - 1, -1, -1):
            if rem_donate <= 0:
                break
            g_head = rank_native_heads[donor_r][h_loc]
            d_ctas = min(rem_donate, t_head)
            # Keep every non-empty partial tail segment >= 64 rows so FlashInfer CuTe-DSL
            # never sees a degenerate <64-row query tail (spill 1 CTA to the next head).
            if (
                0 < d_ctas < t_head
                and q_plan_end - d_ctas * tile_m < 64
                and d_ctas > 1
                and h_loc > 0
            ):
                d_ctas -= 1
            rem_donate -= d_ctas
            donor_chunks.append([g_head, donor_r, d_ctas, d_ctas, []])
        assert rem_donate == 0, f"Donor rank {donor_r} had {rem_donate} unallocated CTAs."

    # Assign helpers slowest-first with best-fit single-donor matching!
    for h_rank, h_need in helpers_slowest_first:
        rem_need = h_need
        used_heads: set[int] = set()
        while rem_need > 0:
            # Prefer smallest chunk with rem >= rem_need (single-donor-head exact/best fit!).
            fit_idx = -1
            fit_rem = 1 << 30
            for idx, ch in enumerate(donor_chunks):
                ch_rem = ch[3]
                if ch_rem >= rem_need and ch[0] not in used_heads and ch_rem < fit_rem:
                    fit_rem = ch_rem
                    fit_idx = idx
            if fit_idx < 0:
                # Fallback: pick largest remaining chunk to minimize split count.
                max_rem = 0
                for idx, ch in enumerate(donor_chunks):
                    ch_rem = ch[3]
                    if ch_rem > max_rem and ch[0] not in used_heads:
                        max_rem = ch_rem
                        fit_idx = idx
            assert fit_idx >= 0, "Donor chunk capacity exhausted unexpectedly."
            ch = donor_chunks[fit_idx]
            take = min(rem_need, ch[3])
            ch[3] -= take
            ch[4].append((h_rank, take))
            used_heads.add(ch[0])
            rem_need -= take

    # Materialize contiguous [q_lo, q_hi) segments per delegated head.
    head_slices: dict[int, list[tuple[int, int, int]]] = {}
    delegated_heads_list: list[int] = []
    for g_head, donor_r, d_ctas, rem_left, assigned in donor_chunks:
        assert rem_left == 0, f"Delegated head {g_head} had {rem_left} unallocated CTAs."
        # Place largest slice last so any 100%-donated tail never produces a <64-row final tile.
        assigned_ordered = sorted(assigned, key=lambda x: (x[1], x[0]))
        segs: list[tuple[int, int, int]] = []
        cta_pos = 0
        for h_rank, take in assigned_ordered:
            q_lo = cta_pos * tile_m
            q_hi = min(q_plan_end, (cta_pos + take) * tile_m)
            if q_hi > q_lo:
                segs.append((h_rank, q_lo, q_hi))
            cta_pos += take
        tail_lo = cta_pos * tile_m
        if tail_lo < q_plan_end:
            segs.append((donor_r, tail_lo, valid_seq_len))
        elif segs and segs[-1][2] < valid_seq_len:
            # 100% donated head under s_main tail split: last helper owns [s_main, valid_seq_len).
            last_r, last_lo, _ = segs[-1]
            segs[-1] = (last_r, last_lo, valid_seq_len)
        head_slices[g_head] = segs
        delegated_heads_list.append(g_head)

    delegated_heads_tuple = tuple(sorted(delegated_heads_list))
    delegated_set = set(delegated_heads_tuple)

    # Fill all non-delegated heads with their single full native segment [0, valid_seq_len).
    for g_head in range(num_heads):
        if g_head not in head_slices:
            head_slices[g_head] = [(head_owner[g_head], 0, valid_seq_len)]

    # Verify exact global partition invariant for all 56 heads!
    for g_head in range(num_heads):
        segs = head_slices[g_head]
        assert len(segs) >= 1
        seen_ranks = set()
        cursor = 0
        for exec_r, q_lo, q_hi in segs:
            assert q_lo == cursor, f"Head {g_head} gap/overlap: expected {cursor}, got {q_lo}"
            assert q_hi > q_lo and q_hi <= valid_seq_len
            assert exec_r not in seen_ranks, f"Duplicate exec_rank {exec_r} on head {g_head}"
            seen_ranks.add(exec_r)
            cursor = q_hi
        assert cursor == valid_seq_len, (
            f"Head {g_head} incomplete: ended at {cursor} != {valid_seq_len}"
        )

    # 2. Order tasks per rank: native heads 0..H_loc-1 FIRST (in ascending h_loc order,
    #    omitting any 100%-donated native head), then received delegated slices!
    rank_raw_tasks: list[list[tuple[int, int, int]]] = [[] for _ in range(world_size)]
    per_rank_full_prefix: list[int] = []
    for r in range(world_size):
        # Native heads first
        full_prefix = 0
        prefix_open = True
        for h_loc in range(heads_per_rank):
            g_head = rank_native_heads[r][h_loc]
            is_un_delegated_full = (
                g_head not in delegated_set
                and len(head_slices[g_head]) == 1
                and head_slices[g_head][0] == (r, 0, valid_seq_len)
            )
            if prefix_open and is_un_delegated_full:
                full_prefix += 1
            else:
                prefix_open = False
            for exec_r, q_lo, q_hi in head_slices[g_head]:
                if exec_r == r:
                    rank_raw_tasks[r].append((g_head, q_lo, q_hi))
        per_rank_full_prefix.append(full_prefix)
        # Delegated heads from other ranks next
        for g_head in delegated_heads_tuple:
            if head_owner[g_head] == r:
                continue
            for exec_r, q_lo, q_hi in head_slices[g_head]:
                if exec_r == r:
                    rank_raw_tasks[r].append((g_head, q_lo, q_hi))

    # 2b. Resolve per-rank Wave-0 Copy-Engine head counts k_r (all 0 in Mode 0).
    eff_req_k = min(max(0, int(ce_heads)), max(0, heads_per_rank - 1))
    per_rank_ce_heads_list: list[int] = []
    for r in range(world_size):
        # Ensure strictly >= 1 task remains in Wave 1 after removing prefix k_r full heads!
        max_k_leaving_w1 = min(per_rank_full_prefix[r], max(0, len(rank_raw_tasks[r]) - 1))
        kr = resolve_rank_ce_heads(
            cta_allocation[r],
            requested_k=eff_req_k,
            t_head=t_head,
            heads_per_rank=heads_per_rank,
            num_sms=num_sms,
            n_full_prefix=max_k_leaving_w1,
            has_w1_tasks=(len(rank_raw_tasks[r]) > 1),
            adaptive=ce_adaptive,
            min_ce_heads=ce_min_heads,
            enforce_wave_cap=enforce_wave_cap,
        )
        per_rank_ce_heads_list.append(kr)
    per_rank_ce_heads = tuple(per_rank_ce_heads_list)

    # 3. Assign exact packed QKV token offsets per rank!
    #    For ranks with k_r > 0:
    #      Wave 0 (NHD [S_valid, k_r, D]): Q_w0 at 0, K_w0 at w0_k_base, V_w0 at w0_v_base
    #      Wave 1 (Ragged H=1):            Q_w1 at w1_q_base, K_w1 at w1_k_base, V_w1 at w1_v_base
    #    For ranks with k_r == 0:
    #      w1_q_base == 0, identical to combine-v5 single-call ragged layout!
    per_rank_w1_tasks: list[list[FmhaDelegationSegment]] = []
    per_rank_w1_qo_indptr: list[list[int]] = []
    per_rank_w1_kv_indptr: list[list[int]] = []
    per_rank_w0_q_base: list[int] = []
    per_rank_w0_k_base: list[int] = []
    per_rank_w0_v_base: list[int] = []
    per_rank_w1_q_base: list[int] = []
    per_rank_w1_k_base: list[int] = []
    per_rank_w1_v_base: list[int] = []
    per_rank_w1_total_q: list[int] = []
    per_rank_w1_num_tasks: list[int] = []
    per_rank_slot_bytes: list[int] = []

    bytes_per_tok = head_dim * 2  # BF16
    # Map (g_head, exec_rank) -> Wave-1 FmhaDelegationSegment for fast table assembly.
    w1_seg_lookup: dict[tuple[int, int], FmhaDelegationSegment] = {}

    total_q_all_ranks = 0
    for r in range(world_size):
        kr = per_rank_ce_heads[r]
        raw = rank_raw_tasks[r]
        if kr > 0:
            # First kr entries of raw are guaranteed to be full native heads 0..kr-1!
            for h_i in range(kr):
                g_h, q0, q1 = raw[h_i]
                assert g_h == rank_native_heads[r][h_i] and q0 == 0 and q1 == valid_seq_len
            w0_toks = kr * valid_seq_len
            w0_q_base = 0
            w0_k_base = _align_up(w0_toks, _K_BASE_ALIGN_TOKENS)
            w0_v_base = w0_k_base + w0_toks
            w1_q_base = _align_up(w0_v_base + w0_toks, _K_BASE_ALIGN_TOKENS)
            w1_raw = raw[kr:]
            total_q_all_ranks += w0_toks
        else:
            w0_q_base = 0
            w0_k_base = 0
            w0_v_base = 0
            w1_q_base = 0
            w1_raw = raw

        # In single-call ragged mode, order short/partial tasks (delegated helper slices & partial
        # donor tail heads) BEFORE full-length native heads! FlashInfer launches grid=(T_head, 1, B)
        # along blockIdx.z: putting short tasks at z=0..n_short-1 drains all empty early-exit CTAs
        # at t=0 into all 152 idle SMs (<3 us) instead of wedging empty CTAs between real CTAs in
        # the final wave (eliminates the +450 us/block varlen Wave-8 spill observed on v7a2 R1!).
        if exec_mode not in ("two_call", "dit_2cta_ragged") and len(w1_raw) > 1:
            w1_short = [t for t in w1_raw if (t[2] - t[1]) < valid_seq_len]
            w1_full = [t for t in w1_raw if (t[2] - t[1]) == valid_seq_len]
            w1_raw = w1_short + w1_full

        eff_q_align = max(1, int(q_pad_align))
        b_r = len(w1_raw)
        assert b_r >= 1, f"Rank {r} has empty Wave-1 task list (k_r={kr}, raw={len(raw)})."
        qo = [0]
        q_bases: list[int] = []
        q_cursor = 0
        for _, q_lo, q_hi in w1_raw:
            seg_len = q_hi - q_lo
            q_bases.append(q_cursor)
            qo.append(qo[-1] + seg_len)
            q_cursor += _align_up(seg_len, eff_q_align) if eff_q_align > 1 else seg_len
        w1_total_q = q_cursor
        total_q_all_ranks += qo[-1]
        w1_k_base = _align_up(w1_q_base + w1_total_q, _K_BASE_ALIGN_TOKENS)
        w1_v_base = w1_k_base + b_r * valid_seq_len
        kv = [i * valid_seq_len for i in range(b_r + 1)]
        slot_bytes = (w1_v_base + b_r * valid_seq_len) * bytes_per_tok

        built: list[FmhaDelegationSegment] = []
        for slot_idx, (g_head, q_lo, q_hi) in enumerate(w1_raw):
            seg = FmhaDelegationSegment(
                global_head=g_head,
                exec_rank=r,
                q_lo=q_lo,
                q_hi=q_hi,
                slot_idx=slot_idx,
                q_base_tok=q_bases[slot_idx],  # Relative to Q_w1 / out_w1!
                k_base_tok=w1_k_base + slot_idx * valid_seq_len,  # Absolute in QKV slot!
                v_base_tok=w1_v_base + slot_idx * valid_seq_len,  # Absolute in QKV slot!
            )
            built.append(seg)
            w1_seg_lookup[(g_head, r)] = seg

        per_rank_w1_tasks.append(built)
        per_rank_w1_qo_indptr.append(qo)
        per_rank_w1_kv_indptr.append(kv)
        per_rank_w0_q_base.append(w0_q_base)
        per_rank_w0_k_base.append(w0_k_base)
        per_rank_w0_v_base.append(w0_v_base)
        per_rank_w1_q_base.append(w1_q_base)
        per_rank_w1_k_base.append(w1_k_base)
        per_rank_w1_v_base.append(w1_v_base)
        per_rank_w1_total_q.append(w1_total_q)
        per_rank_w1_num_tasks.append(b_r)
        per_rank_slot_bytes.append(slot_bytes)

    assert total_q_all_ranks == num_heads * valid_seq_len

    # 4. Build Stage 1 sender routing tables (identical across all ranks).
    # head_meta[h * 6 + 0..5]:
    #   - seg_count == 0 (un-delegated head): (0, row_stride, native_peer, q_base, k_base, v_base)
    #       row_stride <= 1 => HND contiguous (Wave 1);
    #       row_stride >  1 => NHD stride=k_peer (Wave 0, zero-copy [S_valid, k_peer, D])!
    #   - seg_count >= 1 (delegated head):    (seg_count, seg_start, native_peer, 0, 0, 0)
    # seg_meta[s * 6 + 0..5] = (q_lo, q_hi, dst_peer, abs_q_base - q_lo, abs_k_base, abs_v_base)
    head_meta_host: list[int] = []
    seg_meta_host: list[int] = []
    head_slot_meta_host: list[int] = []
    seg_slot_meta_host: list[int] = []
    num_segments = 0

    for g_head in range(num_heads):
        if g_head not in delegated_set:
            native_peer = head_owner[g_head]
            h_loc = head_local_idx[g_head]
            k_peer = per_rank_ce_heads[native_peer]
            if h_loc < k_peer:
                head_meta_host.extend(
                    [
                        0,
                        k_peer,
                        native_peer,
                        per_rank_w0_q_base[native_peer] + h_loc,
                        per_rank_w0_k_base[native_peer] + h_loc,
                        per_rank_w0_v_base[native_peer] + h_loc,
                    ]
                )
                head_slot_meta_host.append(-1)
            else:
                seg = w1_seg_lookup[(g_head, native_peer)]
                assert seg.q_lo == 0 and seg.q_hi == valid_seq_len
                abs_q_base = per_rank_w1_q_base[native_peer] + seg.q_base_tok
                head_meta_host.extend(
                    [0, 1, native_peer, abs_q_base, seg.k_base_tok, seg.v_base_tok]
                )
                head_slot_meta_host.append(seg.slot_idx)
        else:
            segs_raw = head_slices[g_head]
            seg_start = num_segments
            for exec_r, q_lo, q_hi in segs_raw:
                seg = w1_seg_lookup[(g_head, exec_r)]
                abs_q_base = per_rank_w1_q_base[exec_r] + seg.q_base_tok
                seg_meta_host.extend(
                    [
                        q_lo,
                        q_hi,
                        exec_r,
                        abs_q_base - q_lo,
                        seg.k_base_tok,
                        seg.v_base_tok,
                    ]
                )
                seg_slot_meta_host.append(seg.slot_idx)
                num_segments += 1
            head_meta_host.extend([len(segs_raw), seg_start, head_owner[g_head], 0, 0, 0])
            head_slot_meta_host.append(-1)

    # Ensure seg_meta_host / seg_slot_meta_host are non-empty for CuTe-DSL 1D compact binding.
    if not seg_meta_host:
        seg_meta_host = [0, 0, 0, 0, 0, 0]
    if not seg_slot_meta_host:
        seg_slot_meta_host = [0]

    # 5. Build Stage 3 local output scatter tables for ``rank`` (Wave-1 native heads + helper slices).
    local_ce = per_rank_ce_heads[rank]
    local_tasks = tuple(per_rank_w1_tasks[rank])
    native_meta_host: list[int] = []
    native_all_full = True
    first_native_seg = (
        w1_seg_lookup.get((rank_native_heads[rank][local_ce], rank))
        if local_ce < heads_per_rank
        else None
    )
    local_w1_native_q_base_tok = first_native_seg.q_base_tok if first_native_seg is not None else 0
    for i_w1, h_loc in enumerate(range(local_ce, heads_per_rank)):
        g_head = rank_native_heads[rank][h_loc]
        seg = w1_seg_lookup.get((g_head, rank))
        if seg is None:
            # 100% donated native head: empty range [S_valid, S_valid), not tail owner.
            native_all_full = False
            native_meta_host.extend([valid_seq_len, valid_seq_len, 0, 0])
        else:
            if (
                seg.q_lo != 0
                or seg.q_hi != valid_seq_len
                or seg.q_base_tok != local_w1_native_q_base_tok + i_w1 * valid_seq_len
            ):
                native_all_full = False
            is_tail = 1 if seg.q_hi == valid_seq_len else 0
            native_meta_host.extend([seg.q_lo, seg.q_hi, seg.q_base_tok - seg.q_lo, is_tail])
    if not native_all_full:
        local_w1_native_q_base_tok = 0

    deleg_out_host: list[int] = []
    num_deleg_out = 0
    deleg_out_max_rows = 0
    for seg in local_tasks:
        if head_owner[seg.global_head] == rank:
            continue
        is_tail = 1 if seg.q_hi == valid_seq_len else 0
        # 5 ints per task: (global_head, q_lo, q_hi, src_tok_base_in_out_w1, is_tail_owner)
        deleg_out_host.extend([seg.global_head, seg.q_lo, seg.q_hi, seg.q_base_tok, is_tail])
        num_deleg_out += 1
        deleg_out_max_rows = max(deleg_out_max_rows, seg.seqlen_q)

    # 6. Compute predicted net makespan gain for telemetry.
    beta_pred = 0.0 if alloc_mode == "linear_wave_cap" else wave_beta
    if eff_req_k > 0:
        sm_full_ms = _env_float(
            "H3_FMHA_DELEG_CE_SCATTER_MS", _DEFAULT_CE_SM_SCATTER_MS, min_val=0.0, max_val=1.0
        )
        vf_bonus_ms = _env_float(
            "H3_FMHA_DELEG_CE_VF_BONUS_MS", _DEFAULT_CE_VF_BONUS_MS, min_val=0.0, max_val=0.5
        )
        base_makespan = max(fmha_times_ms) + sm_full_ms
        pred_makespan = max(
            _rank_cost(fmha_times_ms[r], cta_allocation[r], c_base, num_sms, beta_pred)
            + _ce_scatter_cost_ms(
                per_rank_ce_heads[r],
                heads_per_rank,
                sm_full_ms=sm_full_ms,
                vf_bonus_ms=vf_bonus_ms,
            )
            for r in range(world_size)
        )
    else:
        base_makespan = max(fmha_times_ms)
        pred_makespan = max(
            _rank_cost(fmha_times_ms[r], cta_allocation[r], c_base, num_sms, beta_pred)
            for r in range(world_size)
        )
    pred_gain = (base_makespan - pred_makespan) / base_makespan if base_makespan > 0.0 else 0.0

    # 7. Materialize compact device tensors on ``device`` (outside inference_mode for safety).
    eff_q_align = max(1, int(q_pad_align))
    local_task_q_meta_host: list[int] = []
    for seg in local_tasks:
        local_task_q_meta_host.extend([seg.q_base_tok, seg.seqlen_q])
    table_all_host: list[int] = []
    table_c1_host: list[int] = []
    table_c2_host: list[int] = []
    p2p_table_host: list[int] = []
    p2p_total_clusters = 0
    tail_meta_rows: list[list[int]] = []
    if build_2cta_tables and eff_q_align >= 256:
        from ..ops.dit_attn_cute import r4_persistent_pass1_enabled
        from .dit_attn_cute import build_ragged_cluster_tables, build_ragged_p2p_cluster_table

        t_bases = tuple(s.q_base_tok for s in local_tasks)
        t_lens = tuple(s.seqlen_q for s in local_tasks)
        t_q_los = tuple(s.q_lo for s in local_tasks)
        t_q_his = tuple(s.q_hi for s in local_tasks)
        t_g_heads = tuple(s.global_head for s in local_tasks)
        use_lpt = r4_persistent_pass1_enabled()
        table_all_host, _ = build_ragged_cluster_tables(
            t_bases, t_lens, ce_prefix_tasks=0, lpt_sort=use_lpt
        )
        p2p_table_host, p2p_total_clusters, tail_meta_rows = build_ragged_p2p_cluster_table(
            t_bases,
            t_q_los,
            t_q_his,
            t_g_heads,
            eff_valid_seq=valid_seq_len,
            s_main=eff_s_main,
            me_rank=rank,
            world_size=world_size,
        )
        if ce_prefix_tasks > 0:
            n_clusters_cap = num_sms if exec_mode == "dit_2cta_ragged" else max(1, num_sms // 2)
            table_c1_host, table_c2_host = build_ragged_cluster_tables(
                t_bases,
                t_lens,
                ce_prefix_tasks=ce_prefix_tasks,
                num_clusters=n_clusters_cap,
                lpt_sort=use_lpt,
            )

    with torch.inference_mode(False):
        local_qo_cpu = torch.tensor(per_rank_w1_qo_indptr[rank], dtype=torch.int32, device="cpu")
        local_kv_cpu = torch.tensor(per_rank_w1_kv_indptr[rank], dtype=torch.int32, device="cpu")
        tail_meta_flat: list[int] | None = None
        tail_meta_shape: tuple[int, ...] | None = None
        if tail_meta_rows:
            tail_meta_cols = len(tail_meta_rows[0])
            tail_meta_shape = (len(tail_meta_rows), tail_meta_cols)
            tail_meta_flat = [int(item) for row in tail_meta_rows for item in row]
        (
            local_qo_gpu,
            local_kv_gpu,
            head_meta_dev,
            seg_meta_dev,
            head_slot_meta_dev,
            seg_slot_meta_dev,
            native_meta_dev,
            deleg_out_meta_dev,
            local_task_q_meta_dev,
            dit_2cta_table_all_dev,
            dit_2cta_table_call1_dev,
            dit_2cta_table_call2_dev,
            dit_2cta_p2p_table_dev,
            dit_2cta_tail_meta_dev,
        ) = _stage_packed_int32_tables(
            [
                (per_rank_w1_qo_indptr[rank], None),
                (per_rank_w1_kv_indptr[rank], None),
                (head_meta_host, None),
                (seg_meta_host, None),
                (head_slot_meta_host, None),
                (seg_slot_meta_host, None),
                (native_meta_host, None),
                (deleg_out_host if num_deleg_out > 0 else None, None),
                (local_task_q_meta_host if build_2cta_tables else None, None),
                (table_all_host if table_all_host else None, None),
                (table_c1_host if table_c1_host else None, None),
                (table_c2_host if table_c2_host else None, None),
                (p2p_table_host if p2p_table_host else None, None),
                (tail_meta_flat, tail_meta_shape),
            ],
            device,
        )
        assert local_qo_gpu is not None
        assert local_kv_gpu is not None
        assert head_meta_dev is not None
        assert seg_meta_dev is not None
        assert head_slot_meta_dev is not None
        assert seg_slot_meta_dev is not None
        assert native_meta_dev is not None

    local_max_q = max((s.seqlen_q for s in local_tasks), default=0)

    return H3FmhaDelegationPlan(
        world_size=world_size,
        rank=rank,
        num_heads=num_heads,
        heads_per_rank=heads_per_rank,
        head_dim=head_dim,
        valid_seq_len=valid_seq_len,
        num_sms=num_sms,
        tile_m=tile_m,
        wave_beta=wave_beta,
        exec_mode=exec_mode,
        fmha_times_ms=fmha_times_ms,
        cta_allocation=cta_allocation,
        predicted_gain_frac=pred_gain,
        delegated_heads=delegated_heads_tuple,
        num_segments=num_segments,
        per_rank_num_tasks=tuple(per_rank_w1_num_tasks),
        per_rank_total_q=tuple(per_rank_w1_total_q),
        per_rank_slot_bytes=tuple(per_rank_slot_bytes),
        max_slot_bytes=max(per_rank_slot_bytes),
        local_num_tasks=per_rank_w1_num_tasks[rank],
        local_total_q=per_rank_w1_total_q[rank],
        local_k_base_tok=per_rank_w1_k_base[rank],
        local_v_base_tok=per_rank_w1_v_base[rank],
        local_max_q=local_max_q,
        local_qo_indptr_cpu=local_qo_cpu,
        local_kv_indptr_cpu=local_kv_cpu,
        local_qo_indptr_gpu=local_qo_gpu,
        local_kv_indptr_gpu=local_kv_gpu,
        local_tasks=local_tasks,
        head_meta_dev=head_meta_dev,
        seg_meta_dev=seg_meta_dev,
        native_all_full=native_all_full,
        native_meta_dev=native_meta_dev,
        num_deleg_out=num_deleg_out,
        deleg_out_meta_dev=deleg_out_meta_dev,
        deleg_out_max_rows=deleg_out_max_rows,
        alloc_mode=alloc_mode,
        ce_heads=eff_req_k,
        ce_adaptive=ce_adaptive,
        per_rank_ce_heads=per_rank_ce_heads,
        local_ce_heads=local_ce,
        local_w0_q_base_tok=per_rank_w0_q_base[rank],
        local_w0_k_base_tok=per_rank_w0_k_base[rank],
        local_w0_v_base_tok=per_rank_w0_v_base[rank],
        local_w1_q_base_tok=per_rank_w1_q_base[rank],
        local_w1_native_q_base_tok=local_w1_native_q_base_tok,
        q_pad_align=eff_q_align,
        local_task_q_meta_dev=local_task_q_meta_dev,
        dit_2cta_table_all_dev=dit_2cta_table_all_dev,
        dit_2cta_total_clusters=len(table_all_host) // 4,
        dit_2cta_table_call1_dev=dit_2cta_table_call1_dev,
        dit_2cta_table_call2_dev=dit_2cta_table_call2_dev,
        dit_2cta_call1_clusters=len(table_c1_host) // 4,
        dit_2cta_call2_clusters=len(table_c2_host) // 4,
        head_slot_meta_dev=head_slot_meta_dev,
        seg_slot_meta_dev=seg_slot_meta_dev,
        dit_2cta_p2p_table_dev=dit_2cta_p2p_table_dev,
        dit_2cta_p2p_total_clusters=p2p_total_clusters,
        dit_2cta_tail_s_main=eff_s_main,
        dit_2cta_tail_meta_dev=dit_2cta_tail_meta_dev,
        dit_2cta_tail_num_tasks=len(tail_meta_rows),
        head_perm=perm_tuple if head_perm is not None else (),
    )


def is_fmha_calibrated(
    group: dist.ProcessGroup,
    *,
    group_name: str = "",
) -> bool:
    """Return True when per-rank sustained FMHA rates are already cached for ``group``."""
    world_size = dist.get_world_size(group)
    cache_key = (group_name or f"pg_{id(group)}", world_size)
    return cache_key in _CALIBRATED_FMHA_TIMES


def get_calibrated_fmha_times(
    group: dist.ProcessGroup,
    *,
    group_name: str = "",
) -> tuple[float, ...] | None:
    """Return cached per-rank sustained FMHA times (ms/call), or None if uncalibrated."""
    world_size = dist.get_world_size(group)
    cache_key = (group_name or f"pg_{id(group)}", world_size)
    return _CALIBRATED_FMHA_TIMES.get(cache_key)


def calibrate_powercap_fmha_rates(
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    group_name: str = "",
    heads_per_rank: int = 7,
    head_dim: int = _DEFAULT_HEAD_DIM,
    warm_iters: int | None = None,
    meas_iters: int | None = None,
    tail_iters: int | None = None,
    force: bool = False,
) -> tuple[float, ...]:
    """Measure steady-state per-rank FlashInfer CuTe-DSL FMHA times (ms/call) under SwPowerCap.

    All ranks launch full-size BF16 FMHA (``S=37912, H=7, D=128`` by default) simultaneously
    so the 1200W tray power cap engages identically to production denoising, with a deep
    preheat window (default 250 iters, ~0.9s), timed window, and power-tail so fast ranks
    keep tray power loaded until the slowest rank finishes. Cached once per
    ``(group_name, world_size)`` and pre-triggered during untimed WARMUP so timed videos
    pay 0.0 ms calibration overhead.
    """
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    cache_key = (group_name or f"pg_{id(group)}", world_size)
    if not force:
        cached = _CALIBRATED_FMHA_TIMES.get(cache_key)
        if cached is not None:
            return cached

    override_times = _parse_float_list_env("H3_FMHA_DELEG_CAL_TIMES_MS", world_size)
    if override_times is not None:
        _CALIBRATED_FMHA_TIMES[cache_key] = override_times
        if rank == 0:
            logger.info(f"H3FmhaDelegation: using env H3_FMHA_DELEG_CAL_TIMES_MS={override_times}")
        return override_times

    from .sdpa_flashinfer_cute import flashinfer_cute_dsl_sdpa, flashinfer_cute_dsl_sdpa_available

    cal_seq = _env_int("H3_FMHA_DELEG_CAL_SEQ", _DEFAULT_CAL_SEQ, min_val=256)
    eff_warm = (
        _env_int("H3_FMHA_DELEG_CAL_WARM_ITERS", _DEFAULT_CAL_WARM_ITERS, min_val=5)
        if warm_iters is None
        else max(5, int(warm_iters))
    )
    eff_meas = (
        _env_int("H3_FMHA_DELEG_CAL_MEAS_ITERS", _DEFAULT_CAL_MEAS_ITERS, min_val=5)
        if meas_iters is None
        else max(5, int(meas_iters))
    )
    eff_tail = (
        _env_int("H3_FMHA_DELEG_CAL_TAIL_ITERS", _DEFAULT_CAL_TAIL_ITERS, min_val=0)
        if tail_iters is None
        else max(0, int(tail_iters))
    )
    scale = head_dim**-0.5

    if not device.type == "cuda" or not flashinfer_cute_dsl_sdpa_available():
        uniform = tuple(1.0 for _ in range(world_size))
        _CALIBRATED_FMHA_TIMES[cache_key] = uniform
        return uniform

    with torch.cuda.device(device), torch.no_grad():
        gen = torch.Generator(device=device)
        gen.manual_seed(67890)
        q = torch.randn(
            (1, cal_seq, heads_per_rank, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        k = torch.randn(
            (1, cal_seq, heads_per_rank, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        v = torch.randn(
            (1, cal_seq, heads_per_rank, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        # Trigger FlashInfer CuTe-DSL JIT/plan before synchronized barrier.
        _ = flashinfer_cute_dsl_sdpa(q, k, v, scale)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        for _ in range(eff_warm):
            _ = flashinfer_cute_dsl_sdpa(q, k, v, scale)

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(eff_meas):
            _ = flashinfer_cute_dsl_sdpa(q, k, v, scale)
        ev_end.record()

        for _ in range(eff_tail):
            _ = flashinfer_cute_dsl_sdpa(q, k, v, scale)

        ev_end.synchronize()
        ms_per_call = max(float(ev_start.elapsed_time(ev_end)) / float(eff_meas), 1e-6)
        torch.cuda.synchronize(device)
        del q, k, v

        local_t = torch.tensor([ms_per_call], dtype=torch.float64, device=device)
        gathered = [torch.empty_like(local_t) for _ in range(world_size)]
        dist.all_gather(gathered, local_t, group=group)
        times_ms = tuple(float(t.item()) for t in gathered)

    _CALIBRATED_FMHA_TIMES[cache_key] = times_ms
    if rank == 0:
        t_min, t_max = min(times_ms), max(times_ms)
        spread_pct = 100.0 * (t_max - t_min) / max(t_min, 1e-6)
        t_str = ", ".join(f"r{i}={t:.3f}ms" for i, t in enumerate(times_ms))
        logger.info(
            f"H3FmhaDelegation: calibrated steady-state FMHA (S={cal_seq}, H={heads_per_rank}, "
            f"warm={eff_warm}, meas={eff_meas}, spread={spread_pct:.2f}%): {t_str}"
        )
    return times_ms


def _trimmed_mean(values: list[float], trim_frac: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    k = int(math.floor(max(0.0, min(0.45, float(trim_frac))) * n))
    core = ordered[k : n - k] if (2 * k) < n else ordered
    return sum(core) / float(len(core))


def is_fmha_warmup_calibrated(
    group: dist.ProcessGroup | None = None,
    *,
    group_name: str = "",
    world_size: int | None = None,
) -> bool:
    """Return True when zero-feedback uniform-work Request-0 WARMUP FMHA calibration has locked."""
    eff_ws = (
        world_size
        if world_size is not None
        else (dist.get_world_size(group) if group is not None else _DEFAULT_WORLD_SIZE)
    )
    key_name = group_name or (f"pg_{id(group)}" if group is not None else "default")
    return (key_name, int(eff_ws)) in _WARMUP_CALIBRATED_FMHA_GROUPS


def is_fmha_hot_calibrated(
    group: dist.ProcessGroup | None = None,
    *,
    group_name: str = "",
    world_size: int | None = None,
) -> bool:
    """Return True when one-shot Request-0 hot steady-state FMHA calibration has locked."""
    eff_ws = (
        world_size
        if world_size is not None
        else (dist.get_world_size(group) if group is not None else _DEFAULT_WORLD_SIZE)
    )
    key_name = group_name or (f"pg_{id(group)}" if group is not None else "default")
    return (key_name, int(eff_ws)) in _HOT_CALIBRATED_FMHA_GROUPS


def record_fmha_execution(
    *,
    group_name: str,
    world_size: int,
    valid_seq_len: int,
    num_heads: int = _DEFAULT_NUM_HEADS,
    num_sms: int = 152,
    tile_m: int = FMHA_TILE_M,
    plan: H3FmhaDelegationPlan | None = None,
    alloc_mode: str | None = None,
    wave_beta: float | None = None,
) -> _FmhaExecutionContext:
    """Record the exact CTA allocation executed by FMHA for bias-free Request-0 hot inversion."""
    heads_per_rank = num_heads // max(1, world_size)
    t_head = (int(valid_seq_len) + int(tile_m) - 1) // int(tile_m)
    c_base = heads_per_rank * t_head
    if plan is not None:
        tail_s_main = int(getattr(plan, "dit_2cta_tail_s_main", 0))
        eff_seq_len = tail_s_main if tail_s_main > 0 else int(plan.valid_seq_len)
        ctx = _FmhaExecutionContext(
            valid_seq_len=int(plan.valid_seq_len),
            num_heads=int(plan.num_heads),
            num_sms=int(plan.num_sms),
            tile_m=int(plan.tile_m),
            c_base=int(plan.heads_per_rank * ((eff_seq_len + plan.tile_m - 1) // plan.tile_m)),
            cta_allocation=tuple(int(c) for c in plan.cta_allocation),
            alloc_mode=str(plan.alloc_mode),
            wave_beta=float(plan.wave_beta),
            per_rank_ce_heads=tuple(int(k) for k in plan.per_rank_ce_heads),
        )
    else:
        eff_mode = fmha_delegation_alloc_mode() if alloc_mode is None else str(alloc_mode)
        eff_beta = (
            _env_float("H3_FMHA_DELEG_WAVE_BETA", _policy_wave_beta(), min_val=0.0, max_val=1.0)
            if wave_beta is None
            else float(wave_beta)
        )
        ctx = _FmhaExecutionContext(
            valid_seq_len=int(valid_seq_len),
            num_heads=int(num_heads),
            num_sms=int(num_sms),
            tile_m=int(tile_m),
            c_base=int(c_base),
            cta_allocation=None,
            alloc_mode=eff_mode,
            wave_beta=eff_beta,
            per_rank_ce_heads=(0,) * int(world_size),
        )
    cache_key = (group_name or "default", int(world_size))
    if _LAST_EXEC_CTX.get(cache_key) != ctx:
        _LAST_EXEC_CTX[cache_key] = ctx
    return ctx


def get_last_fmha_execution_context(
    *,
    group_name: str,
    world_size: int = _DEFAULT_WORLD_SIZE,
) -> _FmhaExecutionContext | None:
    """Return the most recently recorded FMHA CTA execution context for ``group_name``."""
    return _LAST_EXEC_CTX.get((group_name or "default", int(world_size)))


def invert_hot_fmha_times_ms(
    measured_ms: Sequence[float],
    *,
    cta_allocation: Sequence[int] | None = None,
    valid_seq_len: int | None = None,
    num_heads: int = _DEFAULT_NUM_HEADS,
    num_sms: int = 152,
    tile_m: int = FMHA_TILE_M,
    wave_beta: float = _DEFAULT_WAVE_BETA,
    alloc_mode: str = _DEFAULT_ALLOC_MODE,
    includes_out_scatter: bool = True,
    out_scatter_ms: float | None = None,
    per_rank_ce_heads: Sequence[int] | None = None,
    min_rel_rate: float | None = None,
    max_rel_rate: float | None = None,
) -> tuple[float, ...]:
    """Invert measured Request-0 per-rank FMHA (or Segment-2) times to uniform-CTA equivalents.

    Eliminates feedback bias when Request 0 executed under a cold-calibrated CTA delegation
    plan by:
    1. Subtracting the clock-insensitive Stage-3 pure SM out-scatter term (scaled by
       ``(H_loc - k_r) / H_loc`` when Mode 1 Copy-Engine offloaded ``k_r`` heads per rank)
       when ``includes_out_scatter=True`` (e.g. Segment-2 timings from ``H3SequenceSharder``).
    2. Dividing each rank's measured FMHA time by its exact Request-0 CTA work factor
       ``_rank_cost(1.0, cta_req0[r], c_base, num_sms, inv_beta)`` so uniform-work
       equivalent times ``t_unif[r]`` are recovered exactly (no feedback bias).
    3. Clamping normalized relative speeds to ``[min_rel_rate, max_rel_rate]`` (default
       ``[0.85, 1.15]``) while preserving the measured mean time scale.
    """
    world_size = len(measured_ms)
    if world_size == 0:
        raise ValueError("measured_ms must be non-empty.")
    if any((not math.isfinite(float(t))) or float(t) <= 0.0 for t in measured_ms):
        raise ValueError(f"measured_ms must be positive and finite, got {tuple(measured_ms)}.")

    heads_per_rank = max(1, int(num_heads) // max(1, world_size))
    if includes_out_scatter:
        eff_out_ms = (
            _env_float(
                "H3_FMHA_DELEG_HOT_OUT_SCATTER_MS",
                _DEFAULT_HOT_OUT_SCATTER_MS,
                min_val=0.0,
                max_val=1.0,
            )
            if out_scatter_ms is None
            else max(0.0, float(out_scatter_ms))
        )
        ce_vec = (
            [max(0, min(heads_per_rank, int(k))) for k in per_rank_ce_heads]
            if (per_rank_ce_heads is not None and len(per_rank_ce_heads) == world_size)
            else [0] * world_size
        )
        fmha_meas = [
            max(
                0.5 * float(t),
                float(t) - eff_out_ms * (float(heads_per_rank - ce_vec[r]) / float(heads_per_rank)),
            )
            for r, t in enumerate(measured_ms)
        ]
    else:
        fmha_meas = [float(t) for t in measured_ms]

    if cta_allocation is not None and len(cta_allocation) == world_size:
        ctas = [int(c) for c in cta_allocation]
        if valid_seq_len is not None and int(valid_seq_len) > 0 and num_heads % world_size == 0:
            heads_per_rank = num_heads // world_size
            t_head = (int(valid_seq_len) + int(tile_m) - 1) // int(tile_m)
            c_base = heads_per_rank * t_head
        else:
            c_base = max(1, sum(ctas) // world_size)
            t_head = max(1, c_base // max(1, heads_per_rank))
        ce_vec_inv = (
            [max(0, min(heads_per_rank, int(k))) for k in per_rank_ce_heads]
            if (per_rank_ce_heads is not None and len(per_rank_ce_heads) == world_size)
            else [0] * world_size
        )
        default_inv_beta = (
            0.0 if str(alloc_mode).strip().lower() == "linear_wave_cap" else float(wave_beta)
        )
        inv_beta = _env_float(
            "H3_FMHA_DELEG_HOT_INV_BETA", default_inv_beta, min_val=0.0, max_val=1.0
        )
        unif_times = []
        for r, t_r in enumerate(fmha_meas):
            w_eff = _effective_ce_waves(ctas[r], ce_vec_inv[r], t_head=t_head, num_sms=int(num_sms))
            wf = _rank_cost_with_waves(1.0, ctas[r], w_eff, c_base, int(num_sms), inv_beta)
            unif_times.append(t_r / max(wf, 1e-6))
    else:
        unif_times = fmha_meas

    lo_clamp = (
        _env_float(
            "H3_FMHA_DELEG_HOT_MIN_REL_RATE", _DEFAULT_HOT_MIN_REL_RATE, min_val=0.5, max_val=1.0
        )
        if min_rel_rate is None
        else float(min_rel_rate)
    )
    hi_clamp = (
        _env_float(
            "H3_FMHA_DELEG_HOT_MAX_REL_RATE", _DEFAULT_HOT_MAX_REL_RATE, min_val=1.0, max_val=2.0
        )
        if max_rel_rate is None
        else float(max_rel_rate)
    )
    raw_rates = [1.0 / t for t in unif_times]
    mean_rate = sum(raw_rates) / float(world_size)
    rel_rates = [max(lo_clamp, min(hi_clamp, r / mean_rate)) for r in raw_rates]
    mean_rel = sum(rel_rates) / float(world_size)
    norm_rates = [r / mean_rel for r in rel_rates]

    mean_t = sum(unif_times) / float(world_size)
    raw_t = [1.0 / r for r in norm_rates]
    scale = mean_t / (sum(raw_t) / float(world_size))
    return tuple(t * scale for t in raw_t)


def lock_warmup_calibrated_fmha_times(
    *,
    group_name: str,
    world_size: int,
    fmha_ms: Sequence[float],
    rank: int = 0,
    includes_out_scatter: bool = False,
    out_scatter_ms: float | None = None,
    min_rel_rate: float | None = None,
    max_rel_rate: float | None = None,
    powercap_alpha: float | None = None,
    force: bool = False,
) -> tuple[float, ...] | None:
    """Lock FMHA calibration times ONCE from uniform-work real-denoise WARMUP with SwPowerCap de-amplification.

    During Request-0 WARMUP steps ``15..44``, all ranks execute identical uniform single-launch
    FMHA (``C_r = C_base``, ``k_r = 0``, zero delegation, zero CE split). Under 1200W tray
    SwPowerCap, faster ranks rest at barriers (duty cycle ``d_r = t_r / max(t) < 1``) and boost
    active clocks as ``d_r^(-alpha)`` (``alpha = 0.60`` default). Applying
    ``deamplify_powercap_uniform_times`` recovers exact 100%-duty Nash equilibrium times without
    overshoot or CE starvation, locks ``_CALIBRATED_FMHA_TIMES``, and evicts stale caches so
    WARMUP steps ``45..49`` precompile the exact delegated + CE kernels.
    """
    if not fmha_delegation_enabled():
        return None
    if not force and not fmha_delegation_warmup_cal_enabled():
        return None
    if _parse_float_list_env("H3_FMHA_DELEG_CAL_TIMES_MS", world_size) is not None:
        return None
    if _parse_int_list_env("H3_FMHA_DELEG_CTA_OVERRIDE", world_size) is not None:
        return None

    key_name = group_name or "default"
    cache_key = (key_name, int(world_size))
    if not force and cache_key in _WARMUP_CALIBRATED_FMHA_GROUPS:
        return _CALIBRATED_FMHA_TIMES.get(cache_key)

    valid = (
        len(fmha_ms) == world_size
        and world_size >= 2
        and all(math.isfinite(float(t)) and float(t) > 0.0 for t in fmha_ms)
        and (max(float(t) for t in fmha_ms) / min(float(t) for t in fmha_ms)) <= 2.0
    )
    _WARMUP_CALIBRATED_FMHA_GROUPS.add(cache_key)
    _HOT_CALIBRATED_FMHA_GROUPS.add(cache_key)
    clear_fmha_request_scope_cache()
    if not valid:
        if rank == 0:
            logger.info(
                f"H3FmhaDelegation[{key_name}]: warmup uniform-work calibration skipped "
                f"(invalid fmha_ms={list(fmha_ms)})."
            )
        return _CALIBRATED_FMHA_TIMES.get(cache_key)

    eff_alpha = (
        fmha_delegation_warmup_cal_powercap_alpha()
        if powercap_alpha is None
        else max(0.0, min(0.75, float(powercap_alpha)))
    )
    # 1. Subtract clock-insensitive Stage-3 out-scatter if fallback seg2 timings were provided,
    #    then invert uniform-work SwPowerCap barrier-rest duty-cycle amplification (d_r^-alpha)
    #    to recover exact 100%-duty Nash equilibrium FMHA times!
    unif_fmha_ms = invert_hot_fmha_times_ms(
        fmha_ms,
        cta_allocation=None,
        includes_out_scatter=includes_out_scatter,
        out_scatter_ms=out_scatter_ms,
        per_rank_ce_heads=None,
        min_rel_rate=0.5,
        max_rel_rate=2.0,
    )
    deamp_ms = deamplify_powercap_uniform_times(unif_fmha_ms, alpha=eff_alpha)
    locked_ms = invert_hot_fmha_times_ms(
        deamp_ms,
        cta_allocation=None,
        includes_out_scatter=False,
        per_rank_ce_heads=None,
        min_rel_rate=min_rel_rate,
        max_rel_rate=max_rel_rate,
    )
    _CALIBRATED_FMHA_TIMES[cache_key] = locked_ms
    evicted_plans = _evict_group_plan_cache(key_name, int(world_size))
    try:
        from ..components.seg1_closed_loop_v9 import record_closed_loop_fmha_warmup_init

        record_closed_loop_fmha_warmup_init(key_name, locked_ms)
    except Exception:  # noqa: BLE001
        pass

    if rank == 0:
        raw_fmt = [round(float(t), 4) for t in fmha_ms]
        lock_fmt = [round(t, 4) for t in locked_ms]
        rates = [1.0 / t for t in locked_ms]
        mean_r = sum(rates) / float(world_size)
        rel_fmt = [round(r / mean_r, 4) for r in rates]
        src_tag = "seg2_unif" if includes_out_scatter else "direct_fmha_unif"
        logger.info(
            f"H3FmhaDelegation[{key_name}]: warmup uniform-work calibrated "
            f"(src={src_tag}, powercap_alpha={eff_alpha:.2f}, raw_ms={raw_fmt}, "
            f"locked_ms={lock_fmt}, rel_rates={rel_fmt}, evicted_plans={evicted_plans})."
        )
    return locked_ms


def prewarm_fmha_delegation_for_locked_group(
    *,
    group_name: str,
    world_size: int,
    rank: int,
    valid_seq_len: int,
    device: torch.device | None = None,
    group: dist.ProcessGroup | None = None,
    num_heads: int = _DEFAULT_NUM_HEADS,
    tile_m: int = FMHA_TILE_M,
    t_head_deltas: Sequence[int] = (-1, 0, 1),
) -> tuple[tuple[int, bool], ...]:
    """Pre-populate ``_CTA_ALLOC_CACHE`` and pre-compile SM100 OutCute kernels for ``T_head +- 1``.

    Called once during untimed Request-0 WARMUP right after Step-44 calibration lock. Eliminates:
      1. First-call CTA solver latency on timed requests with a new ``T_head`` (e.g. ``V11`` at
         ``T_head=148`` vs WARMUP ``T_head=149``).
      2. First-call CuTe-DSL JIT recompilation of ``H3UlyssesP2POutCute`` /
         ``H3UlyssesP2POutDelegNativeCute`` when a rank's adaptive ``per_rank_ce_heads`` shifts
         between adjacent ``T_head`` buckets (e.g. ``k_r: 0 -> 3`` or ``3 -> 4``).
    Also collective-locks the warmup Pass-2 block detector when R5 P2P delegation is active.
    Returns sorted ``(h_start, masked)`` variants warmed.
    """
    key_name = group_name or "default"
    cache_key = (key_name, int(world_size))
    fmha_times_ms = _CALIBRATED_FMHA_TIMES.get(cache_key)
    if (
        fmha_times_ms is None
        or int(valid_seq_len) <= 0
        or world_size < 2
        or num_heads % world_size != 0
    ):
        return ()

    heads_per_rank = num_heads // world_size
    num_sms = _get_agreed_group_sm_count(group, key_name, device)

    from ..ops.dit_attn_cute import pr24441_2cta_attn_enabled

    if r5_ragged_p2p_deleg_enabled() and pr24441_2cta_attn_enabled():
        try:
            from .dit_attn_cute import lock_warmup_pass2_active_blocks
            from .ulysses_p2p_scatter import _GROUPS

            eff_group = group if group is not None else _GROUPS.get(key_name)
            lock_warmup_pass2_active_blocks(
                group=eff_group,
                group_name=key_name,
                world_size=world_size,
                rank=rank,
                device=device,
            )
        except Exception as exc:  # noqa: BLE001
            if rank == 0:
                logger.warning(
                    f"H3FmhaDelegation[{key_name}]: warmup Pass-2 block lock failed ({exc}); "
                    f"continuing without Pass-2 bypass."
                )

        # Pre-populate 2-CTA R5 cluster allocation cache across T_head +- 1 (e.g. V11=74, V00=75)
        # and skip legacy 1-CTA H3UlyssesP2POutCute prewarm compiles (unused by R5 direct-P2P).
        num_clusters = max(1, num_sms // 2)
        tile_m_2cta = 512
        alloc_mode_raw = os.environ.get("H3_FMHA_DELEG_ALLOC_MODE", "").strip()
        r5_alloc_mode = fmha_delegation_alloc_mode() if alloc_mode_raw else _policy_r5_alloc_mode()
        wave_beta_r5 = _env_float(
            "H3_FMHA_DELEG_WAVE_BETA", _policy_wave_beta(), min_val=0.0, max_val=1.0
        )
        wave_cap_raw = os.environ.get("H3_FMHA_DELEG_WAVE_CAP", "").strip()
        r5_wave_cap = (
            _env_bool("H3_FMHA_DELEG_WAVE_CAP", _DEFAULT_WAVE_CAP)
            if wave_cap_raw
            else _policy_r5_wave_cap()
        )
        max_donors_r5 = _env_int("H3_FMHA_DELEG_MAX_DONORS", _policy_max_donors(), min_val=1)
        min_gain_r5 = _env_float(
            "H3_FMHA_DELEG_MIN_GAIN_FRAC", _DEFAULT_MIN_GAIN_FRAC, min_val=0.0, max_val=0.5
        )
        r5_cost_exp = r5_deleg_cost_exp() if r5_alloc_mode == "linear_wave_cap" else 1.0
        r5_donor_cost_exp = r5_deleg_donor_cost_exp() if r5_alloc_mode == "linear_wave_cap" else 1.0
        r5_extra_donor_pen = (
            r5_deleg_extra_donor_penalty() if r5_alloc_mode == "linear_wave_cap" else 0.0
        )
        r5_min_donor_ctas = r5_deleg_min_donor_ctas() if r5_alloc_mode == "linear_wave_cap" else 0
        r5_min_helper_ctas = r5_deleg_min_helper_ctas() if r5_alloc_mode == "linear_wave_cap" else 0
        n_deleg_ov = r5_deleg_n_clusters_override()
        base_th_2cta = (int(valid_seq_len) + tile_m_2cta - 1) // tile_m_2cta
        for delta in t_head_deltas:
            th = base_th_2cta + int(delta)
            if th < 2:
                continue
            compute_r5_wave_bounded_cluster_allocation(
                fmha_times_ms,
                valid_seq_len=th * tile_m_2cta,
                num_heads=num_heads,
                num_clusters=num_clusters,
                tile_m=tile_m_2cta,
                max_donors=max_donors_r5,
                n_deleg_override=n_deleg_ov,
                alloc_mode=r5_alloc_mode,
                wave_beta=wave_beta_r5,
                wave_cap=r5_wave_cap,
                min_gain_frac=min_gain_r5,
                cost_exp=r5_cost_exp,
                donor_cost_exp=r5_donor_cost_exp,
                extra_donor_penalty=r5_extra_donor_pen,
                min_donor_ctas=r5_min_donor_ctas,
                min_helper_ctas=r5_min_helper_ctas,
            )
        return ()

    alloc_mode = fmha_delegation_alloc_mode()
    wave_beta = _env_float("H3_FMHA_DELEG_WAVE_BETA", _policy_wave_beta(), min_val=0.0, max_val=1.0)
    wave_cap = _env_bool("H3_FMHA_DELEG_WAVE_CAP", _DEFAULT_WAVE_CAP)
    max_donors = _env_int("H3_FMHA_DELEG_MAX_DONORS", _policy_max_donors(), min_val=1)
    min_gain = _env_float(
        "H3_FMHA_DELEG_MIN_GAIN_FRAC", _DEFAULT_MIN_GAIN_FRAC, min_val=0.0, max_val=0.5
    )
    ce_heads = fmha_delegation_ce_heads()
    ce_adaptive = fmha_delegation_ce_adaptive()
    ce_min_heads = fmha_delegation_ce_min_heads()
    eff_req_k = min(max(0, int(ce_heads)), max(0, heads_per_rank - 1))

    base_t_head = (int(valid_seq_len) + int(tile_m) - 1) // int(tile_m)
    variants: set[tuple[int, bool]] = set()
    for delta in t_head_deltas:
        th = base_t_head + int(delta)
        if th < 2:
            continue
        rep_seq = th * int(tile_m)
        c_base = heads_per_rank * th
        cta_alloc = compute_optimal_cta_allocation(
            fmha_times_ms,
            valid_seq_len=rep_seq,
            num_heads=num_heads,
            num_sms=num_sms,
            tile_m=tile_m,
            wave_beta=wave_beta,
            alloc_mode=alloc_mode,
            wave_cap=wave_cap,
            max_donors=max_donors,
            min_gain_frac=min_gain,
            ce_heads=ce_heads,
            ce_adaptive=ce_adaptive,
            ce_min_heads=ce_min_heads,
        )
        if cta_alloc is None:
            if eff_req_k <= 0:
                continue
            cta_alloc = (c_base,) * world_size
        c_r = cta_alloc[rank]
        is_donor = c_r < c_base
        # Count full un-delegated prefix heads on rank (donors peel from heads_per_rank - 1 down).
        if is_donor:
            donated_heads = ((c_base - c_r) + th - 1) // th
            full_prefix = max(0, heads_per_rank - donated_heads)
        else:
            full_prefix = heads_per_rank
        kr = resolve_rank_ce_heads(
            c_r,
            requested_k=eff_req_k,
            t_head=th,
            heads_per_rank=heads_per_rank,
            num_sms=num_sms,
            n_full_prefix=min(full_prefix, max(0, heads_per_rank - 1)),
            has_w1_tasks=True,
            adaptive=ce_adaptive,
            min_ce_heads=ce_min_heads,
            enforce_wave_cap=wave_cap,
        )
        if kr < heads_per_rank:
            variants.add((kr, is_donor))

    if device is not None and device.type == "cuda" and variants:
        try:
            from .ulysses_p2p_scatter import prewarm_out_scatter_cute_variant

            for h_start, masked in sorted(variants):
                prewarm_out_scatter_cute_variant(
                    device,
                    h_start=h_start,
                    h_count=heads_per_rank - h_start,
                    masked=masked,
                )
        except Exception:  # noqa: BLE001
            pass

    return tuple(sorted(variants))


def mark_fmha_warmup_calibrated_skipped(group_name: str, world_size: int) -> None:
    """Mark warmup FMHA calibration locked/skipped so subsequent requests never block or burn."""
    key_name = group_name or "default"
    ws = max(1, int(world_size))
    cache_key = (key_name, ws)
    _WARMUP_CALIBRATED_FMHA_GROUPS.add(cache_key)
    _HOT_CALIBRATED_FMHA_GROUPS.add(cache_key)
    clear_fmha_request_scope_cache()
    # Seed safe uniform fallback times so timed V00..V19 never invoke the synthetic startup FMHA burn.
    _CALIBRATED_FMHA_TIMES.setdefault(cache_key, tuple(3.5 for _ in range(ws)))


def update_hot_calibrated_fmha_times(
    *,
    group_name: str,
    world_size: int,
    seg2_ms: Sequence[float],
    rank: int = 0,
    includes_out_scatter: bool = True,
    cta_allocation: Sequence[int] | None = None,
    valid_seq_len: int | None = None,
    num_heads: int | None = None,
    num_sms: int | None = None,
    alloc_mode: str | None = None,
    wave_beta: float | None = None,
    force: bool = False,
) -> tuple[float, ...] | None:
    """Update cached FMHA calibration times ONCE from Request-0 hot steady-state timings.

    Designed for zero-overhead invocation from ``H3SequenceSharder.finalize_hot_calibration_request``
    (reusing its existing Request-0 Segment-2 all-gather with zero extra CUDA events or syncs)
    as well as from standalone ``finalize_hot_fmha_calibration_request``.

    Evicts stale cold-calibrated plans for ``group_name`` from ``_PLAN_CACHE`` so subsequent
    timed requests (``V00..V19``) immediately resolve optimal hot steady-state CTA plans with
    zero Dynamo recompiles. Returns the uniform-CTA-equivalent hot FMHA times (ms), or ``None``
    when hot calibration is disabled/overridden or input timings fail sanity checks.
    """
    if not fmha_delegation_enabled() or not fmha_delegation_hot_cal_enabled():
        return None
    if _parse_float_list_env("H3_FMHA_DELEG_CAL_TIMES_MS", world_size) is not None:
        return None
    if _parse_int_list_env("H3_FMHA_DELEG_CTA_OVERRIDE", world_size) is not None:
        return None

    key_name = group_name or "default"
    cache_key = (key_name, int(world_size))
    if not force and cache_key in _HOT_CALIBRATED_FMHA_GROUPS:
        return _CALIBRATED_FMHA_TIMES.get(cache_key)

    valid = (
        len(seg2_ms) == world_size
        and world_size >= 2
        and all(math.isfinite(float(t)) and float(t) > 0.0 for t in seg2_ms)
        and (max(float(t) for t in seg2_ms) / min(float(t) for t in seg2_ms)) <= 2.0
    )
    # Lock collectively across all ranks so measured requests never oscillate or re-trigger.
    _HOT_CALIBRATED_FMHA_GROUPS.add(cache_key)
    clear_fmha_request_scope_cache()
    if not valid:
        if rank == 0:
            logger.warning(
                f"H3FmhaDelegation[{key_name}]: hot steady-state calibration skipped "
                f"(invalid seg2_ms={list(seg2_ms)}); retaining cold startup times."
            )
        return _CALIBRATED_FMHA_TIMES.get(cache_key)

    ctx = _LAST_EXEC_CTX.get(cache_key)
    eff_ctas = (
        tuple(int(c) for c in cta_allocation)
        if cta_allocation is not None
        else (ctx.cta_allocation if ctx is not None else None)
    )
    eff_seq = (
        int(valid_seq_len)
        if valid_seq_len is not None
        else (ctx.valid_seq_len if ctx is not None else None)
    )
    eff_heads = (
        int(num_heads)
        if num_heads is not None
        else (ctx.num_heads if ctx is not None else _DEFAULT_NUM_HEADS)
    )
    eff_sms = int(num_sms) if num_sms is not None else (ctx.num_sms if ctx is not None else 152)
    eff_mode = (
        str(alloc_mode)
        if alloc_mode is not None
        else (ctx.alloc_mode if ctx is not None else fmha_delegation_alloc_mode())
    )
    eff_beta = (
        float(wave_beta)
        if wave_beta is not None
        else (
            ctx.wave_beta
            if ctx is not None
            else _env_float(
                "H3_FMHA_DELEG_WAVE_BETA", _policy_wave_beta(), min_val=0.0, max_val=1.0
            )
        )
    )

    hot_times = invert_hot_fmha_times_ms(
        seg2_ms,
        cta_allocation=eff_ctas,
        valid_seq_len=eff_seq,
        num_heads=eff_heads,
        num_sms=eff_sms,
        tile_m=ctx.tile_m if ctx is not None else FMHA_TILE_M,
        wave_beta=eff_beta,
        alloc_mode=eff_mode,
        includes_out_scatter=includes_out_scatter,
        per_rank_ce_heads=ctx.per_rank_ce_heads if ctx is not None else None,
    )

    prior = _CALIBRATED_FMHA_TIMES.get(cache_key)
    _CALIBRATED_FMHA_TIMES[cache_key] = hot_times

    evicted_plans = _evict_group_plan_cache(key_name, int(world_size))

    if rank == 0:
        t_min, t_max = min(hot_times), max(hot_times)
        spread_pct = 100.0 * (t_max - t_min) / max(t_min, 1e-6)
        raw_fmt = [round(float(t), 4) for t in seg2_ms]
        hot_fmt = [round(t, 4) for t in hot_times]
        prior_fmt = [round(t, 4) for t in prior] if prior is not None else []
        cta_fmt = list(eff_ctas) if eff_ctas is not None else "uniform"
        logger.info(
            f"H3FmhaDelegation[{key_name}]: hot steady-state calibrated "
            f"(req0_S={eff_seq}, req0_CTAs={cta_fmt}, out_sub={includes_out_scatter}, "
            f"raw_ms={raw_fmt}, cold_ms={prior_fmt} -> hot_ms={hot_fmt}, "
            f"spread={spread_pct:.2f}%, evicted_plans={evicted_plans})."
        )
    return hot_times


def _evict_group_plan_cache(key_name: str, world_size: int) -> int:
    """Evict both legacy 1-CTA and R5 2-CTA delegation plans for ``(key_name, world_size)``."""
    eff_ws = int(world_size)
    stale_keys = [
        cache_key
        for cache_key in _PLAN_CACHE
        if (len(cache_key) >= 4 and cache_key[0] == key_name and cache_key[3] == eff_ws)
        or (
            len(cache_key) >= 5
            and cache_key[0] == "dit_2cta_r5_v10"
            and cache_key[1] == key_name
            and cache_key[4] == eff_ws
        )
    ]
    for cache_key in stale_keys:
        _PLAN_CACHE.pop(cache_key, None)
    _CTA_ALLOC_CACHE.clear()
    _ACTIVE_PLANS.pop(key_name, None)
    return len(stale_keys)


class _HotFmhaRecorder:
    """Per-rank CUDA-event FMHA timer for warmup calibration and strided closed-loop telemetry."""

    def __init__(
        self,
        *,
        group_name: str,
        world_size: int,
        device: torch.device,
        start_step: int,
        end_step: int,
        is_warmup: bool = True,
        block_stride: int = 1,
    ) -> None:
        self.group_name = group_name
        self.world_size = int(world_size)
        self.device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.start_step_idx = int(start_step)
        self.end_step_idx = int(end_step)
        self.is_warmup = bool(is_warmup)
        self.block_stride = max(1, int(block_stride))
        self._step_active = False
        self._block_counter = 0
        self._fmha_start: torch.cuda.Event | None = None
        self.fmha_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.exec_ctx: _FmhaExecutionContext | None = None

    def _matches_device(self, device: torch.device) -> bool:
        if device.type != "cuda":
            return False
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return idx == self.device_index

    def begin_step(self, step_idx: int) -> None:
        self._fmha_start = None
        self._block_counter = 0
        self._step_active = self.start_step_idx <= int(step_idx) < self.end_step_idx

    def end_step(self) -> None:
        self._step_active = False
        self._fmha_start = None

    def on_fmha_start(self, device: torch.device) -> None:
        if (
            not self._step_active
            or not self._matches_device(device)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        block_idx = self._block_counter
        self._block_counter += 1
        if self.block_stride > 1 and (block_idx % self.block_stride) != 0:
            self._fmha_start = None
            return
        try:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(torch.cuda.current_stream(device))
            self._fmha_start = ev
        except Exception:  # noqa: BLE001
            self._fmha_start = None

    def on_fmha_end(
        self,
        device: torch.device,
        ctx: _FmhaExecutionContext | None = None,
    ) -> None:
        if (
            not self._step_active
            or not self._matches_device(device)
            or torch.cuda.is_current_stream_capturing()
        ):
            self._fmha_start = None
            return
        if ctx is not None and self.exec_ctx is None:
            self.exec_ctx = ctx
        if self._fmha_start is None:
            return
        try:
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record(torch.cuda.current_stream(device))
            self.fmha_pairs.append((self._fmha_start, ev_end))
            if ctx is not None:
                self.exec_ctx = ctx
        finally:
            self._fmha_start = None

    def summarize_ms(self, trim_frac: float) -> tuple[float, int]:
        vals: list[float] = []
        for ev_s, ev_e in self.fmha_pairs:
            dt = float(ev_s.elapsed_time(ev_e))
            if dt > 0.0 and math.isfinite(dt):
                vals.append(dt)
        self.fmha_pairs.clear()
        return _trimmed_mean(vals, trim_frac), len(vals)

    def summarize_ms_nonblocking(self, trim_frac: float) -> tuple[float, int]:
        vals: list[float] = []
        for ev_s, ev_e in self.fmha_pairs:
            try:
                if not (ev_s.query() and ev_e.query()):
                    continue
                dt = float(ev_s.elapsed_time(ev_e))
                if dt > 0.0 and math.isfinite(dt):
                    vals.append(dt)
            except Exception:  # noqa: BLE001
                continue
        self.fmha_pairs.clear()
        return _trimmed_mean(vals, trim_frac), len(vals)


def hot_fmha_record_start(device: torch.device) -> None:
    """Zero-overhead inline hook before FMHA launch (no-op outside Request-0 standalone cal)."""
    rec = _HOT_FMHA_RECORDER
    if rec is not None:
        rec.on_fmha_start(device)


def hot_fmha_record_end(
    device: torch.device,
    ctx: _FmhaExecutionContext | None = None,
) -> None:
    """Zero-overhead inline hook after FMHA launch (no-op outside Request-0 standalone cal)."""
    rec = _HOT_FMHA_RECORDER
    if rec is not None:
        rec.on_fmha_end(device, ctx)


def is_warmup_fmha_step_recording(device: torch.device) -> bool:
    """Return True strictly during untimed Request-0 steady warmup calibration steps (e.g. 15..44)."""
    rec = _HOT_FMHA_RECORDER
    return rec is not None and rec.is_warmup and rec._step_active and rec._matches_device(device)


def begin_hot_fmha_calibration_request(
    group: dist.ProcessGroup | None,
    device: torch.device,
    *,
    num_steps: int,
    valid_seq_len: int | None = None,
    group_name: str = "",
    in_startup_warmup: bool = False,
    force: bool = False,
) -> bool:
    """Arm standalone direct-FMHA hot calibration for Request 0 (skipped if already calibrated).

    Only activates on full requests (``num_steps >= 20`` by default) outside startup warmup and
    never on timed requests ``V00..V19``. When ``H3SequenceSharder`` hot calibration is active,
    prefer its zero-extra-event ``update_hot_calibrated_fmha_times`` hook instead.
    """
    global _HOT_FMHA_RECORDER
    abort_hot_fmha_calibration_request()
    if (
        group is None
        or not fmha_delegation_enabled()
        or not fmha_delegation_hot_cal_enabled()
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False

    world_size = dist.get_world_size(group)
    if world_size != _DEFAULT_WORLD_SIZE:
        return False
    if _parse_float_list_env("H3_FMHA_DELEG_CAL_TIMES_MS", world_size) is not None:
        return False
    if _parse_int_list_env("H3_FMHA_DELEG_CTA_OVERRIDE", world_size) is not None:
        return False

    key_name = group_name or f"pg_{id(group)}"
    if not force and (in_startup_warmup or is_fmha_hot_calibrated(group, group_name=key_name)):
        return False
    min_seq = _env_int("H3_FMHA_DELEG_MIN_SEQ_LEN", _DEFAULT_MIN_SEQ_LEN, min_val=FMHA_TILE_M)
    if not force and valid_seq_len is not None and int(valid_seq_len) < min_seq:
        return False
    min_steps = max(1, _env_int("H3_FMHA_DELEG_HOT_MIN_STEPS", _DEFAULT_HOT_MIN_STEPS, min_val=1))
    if not force and int(num_steps) < min_steps:
        return False
    if int(num_steps) <= 0:
        return False

    start_cfg = max(0, _env_int("H3_FMHA_DELEG_HOT_START_STEP", _DEFAULT_HOT_START_STEP, min_val=0))
    end_cfg = max(1, _env_int("H3_FMHA_DELEG_HOT_END_STEP", _DEFAULT_HOT_END_STEP, min_val=1))
    if int(num_steps) == 1:
        start_step, end_step = 0, 1
    else:
        start_step = min(start_cfg, max(0, int(num_steps) // 2))
        end_step = min(max(start_step + 1, end_cfg), int(num_steps))

    _HOT_FMHA_RECORDER = _HotFmhaRecorder(
        group_name=key_name,
        world_size=world_size,
        device=device,
        start_step=start_step,
        end_step=end_step,
        is_warmup=False,
    )
    return True


def begin_hot_fmha_calibration_step(step_idx: int) -> None:
    rec = _HOT_FMHA_RECORDER
    if rec is not None:
        rec.begin_step(step_idx)


def end_hot_fmha_calibration_step() -> None:
    rec = _HOT_FMHA_RECORDER
    if rec is not None:
        rec.end_step()


def abort_hot_fmha_calibration_request() -> None:
    global _HOT_FMHA_RECORDER
    if _HOT_FMHA_RECORDER is not None:
        _HOT_FMHA_RECORDER.end_step()
        _HOT_FMHA_RECORDER = None


def arm_warmup_fmha_recorder(
    group: dist.ProcessGroup | None,
    device: torch.device,
    *,
    start_step: int,
    end_step: int,
    group_name: str = "",
) -> bool:
    """Arm direct FMHA event recorder for unified zero-feedback WARMUP calibration window."""
    global _HOT_FMHA_RECORDER
    abort_hot_fmha_calibration_request()
    if (
        group is None
        or not fmha_delegation_enabled()
        or not fmha_delegation_warmup_cal_enabled()
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    world_size = dist.get_world_size(group)
    if world_size != _DEFAULT_WORLD_SIZE:
        return False
    if _parse_float_list_env("H3_FMHA_DELEG_CAL_TIMES_MS", world_size) is not None:
        return False
    if _parse_int_list_env("H3_FMHA_DELEG_CTA_OVERRIDE", world_size) is not None:
        return False
    key_name = group_name or f"pg_{id(group)}"
    if is_fmha_warmup_calibrated(group, group_name=key_name):
        return False
    _HOT_FMHA_RECORDER = _HotFmhaRecorder(
        group_name=key_name,
        world_size=world_size,
        device=device,
        start_step=int(start_step),
        end_step=int(end_step),
    )
    try:
        from .dit_attn_cute import reset_warmup_pass2_block_hits

        reset_warmup_pass2_block_hits(device)
    except Exception:  # noqa: BLE001
        pass
    return True


def begin_warmup_fmha_step(step_idx: int) -> None:
    begin_hot_fmha_calibration_step(step_idx)


def end_warmup_fmha_step() -> None:
    end_hot_fmha_calibration_step()


def disarm_warmup_fmha_recorder() -> None:
    abort_hot_fmha_calibration_request()


def summarize_warmup_fmha_ms(trim_frac: float) -> tuple[float, int]:
    """Summarize and release direct uniform-work WARMUP FMHA timings after stream sync."""
    global _HOT_FMHA_RECORDER
    rec = _HOT_FMHA_RECORDER
    _HOT_FMHA_RECORDER = None
    if rec is None:
        return 0.0, 0
    rec.end_step()
    return rec.summarize_ms(trim_frac)


def arm_closed_loop_fmha_recorder(
    group: dist.ProcessGroup | None,
    device: torch.device,
    *,
    start_step: int,
    end_step: int,
    block_stride: int = 4,
    group_name: str = "",
) -> bool:
    """Arm strided non-warmup direct FMHA CUDA-event recorder for closed-loop telemetry."""
    global _HOT_FMHA_RECORDER
    abort_hot_fmha_calibration_request()
    if (
        group is None
        or not (fmha_delegation_enabled() or dit_attn_2cta_delegation_enabled())
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    world_size = dist.get_world_size(group)
    if world_size != _DEFAULT_WORLD_SIZE:
        return False
    if _parse_float_list_env("H3_FMHA_DELEG_CAL_TIMES_MS", world_size) is not None:
        return False
    if _parse_int_list_env("H3_FMHA_DELEG_CTA_OVERRIDE", world_size) is not None:
        return False
    key_name = group_name or f"pg_{id(group)}"
    _HOT_FMHA_RECORDER = _HotFmhaRecorder(
        group_name=key_name,
        world_size=world_size,
        device=device,
        start_step=int(start_step),
        end_step=int(end_step),
        is_warmup=False,
        block_stride=max(1, int(block_stride)),
    )
    return True


def begin_closed_loop_fmha_step(step_idx: int) -> None:
    begin_hot_fmha_calibration_step(step_idx)


def end_closed_loop_fmha_step() -> None:
    end_hot_fmha_calibration_step()


def disarm_closed_loop_fmha_recorder() -> None:
    abort_hot_fmha_calibration_request()


def summarize_closed_loop_fmha_ms_nonblocking(
    trim_frac: float,
) -> tuple[float, int, _FmhaExecutionContext | None]:
    """Summarize completed closed-loop FMHA event pairs without blocking the CUDA stream."""
    global _HOT_FMHA_RECORDER
    rec = _HOT_FMHA_RECORDER
    _HOT_FMHA_RECORDER = None
    if rec is None:
        return 0.0, 0, None
    rec.end_step()
    ms_val, n_samples = rec.summarize_ms_nonblocking(trim_frac)
    return ms_val, n_samples, rec.exec_ctx


def apply_closed_loop_fmha_times(
    *,
    group_name: str,
    world_size: int,
    fmha_ms: Sequence[float],
    rank: int = 0,
    exec_ctx: _FmhaExecutionContext | None = None,
    valid_seq_len: int | None = None,
    num_heads: int = _DEFAULT_NUM_HEADS,
    gain: float | None = None,
    wave_beta: float | None = None,
    min_skew_pct: float | None = None,
    max_step_ratio: float | None = None,
    t_head_deltas: Sequence[int] = (-1, 0, 1),
):
    """Apply one damped wave-aware closed-loop FMHA update, evict stale plans, and pre-cache T_head +- 1."""
    if not (fmha_delegation_enabled() or dit_attn_2cta_delegation_enabled()):
        return None
    if _parse_float_list_env("H3_FMHA_DELEG_CAL_TIMES_MS", world_size) is not None:
        return None
    if _parse_int_list_env("H3_FMHA_DELEG_CTA_OVERRIDE", world_size) is not None:
        return None

    from ..components.seg1_closed_loop_v9 import compute_closed_loop_fmha_update

    key_name = group_name or "default"
    cache_key = (key_name, int(world_size))
    ctx = exec_ctx or _LAST_EXEC_CTX.get(cache_key)
    prev_times = _CALIBRATED_FMHA_TIMES.get(cache_key)

    eff_seq = (
        int(ctx.valid_seq_len)
        if ctx is not None
        else (int(valid_seq_len) if valid_seq_len is not None else 0)
    )
    eff_heads = int(ctx.num_heads) if ctx is not None else int(num_heads)
    if ctx is not None:
        c_base = int(ctx.c_base)
        num_clusters = int(ctx.num_sms)
        cta_alloc = ctx.cta_allocation
    else:
        tile_m_eff = 512 if r5_ragged_p2p_deleg_enabled() else FMHA_TILE_M
        num_clusters = 76 if tile_m_eff == 512 else 152
        heads_per_rank = eff_heads // max(1, int(world_size))
        c_base = heads_per_rank * ((eff_seq + tile_m_eff - 1) // tile_m_eff) if eff_seq > 0 else 0
        cta_alloc = None

    upd = compute_closed_loop_fmha_update(
        fmha_ms,
        prev_times,
        cta_allocation=cta_alloc,
        c_base=c_base,
        num_clusters=num_clusters,
        group_name=key_name,
        gain=gain,
        wave_beta=wave_beta,
        min_skew_pct=min_skew_pct,
        max_step_ratio=max_step_ratio,
        record_state=True,
    )

    evicted_plans = 0
    if upd.updated:
        _CALIBRATED_FMHA_TIMES[cache_key] = upd.new_times_ms
        evicted_plans = _evict_group_plan_cache(key_name, int(world_size))
        if r5_ragged_p2p_deleg_enabled() and eff_seq > 0 and eff_heads % int(world_size) == 0:
            tile_m_2cta = 512
            eff_clusters = num_clusters if num_clusters <= 128 else max(1, num_clusters // 2)
            alloc_mode_raw = os.environ.get("H3_FMHA_DELEG_ALLOC_MODE", "").strip()
            r5_alloc_mode = (
                fmha_delegation_alloc_mode() if alloc_mode_raw else _policy_r5_alloc_mode()
            )
            wave_beta_r5 = _env_float(
                "H3_FMHA_DELEG_WAVE_BETA", _policy_wave_beta(), min_val=0.0, max_val=1.0
            )
            wave_cap_raw = os.environ.get("H3_FMHA_DELEG_WAVE_CAP", "").strip()
            r5_wave_cap = (
                _env_bool("H3_FMHA_DELEG_WAVE_CAP", _DEFAULT_WAVE_CAP)
                if wave_cap_raw
                else _policy_r5_wave_cap()
            )
            max_donors_r5 = _env_int("H3_FMHA_DELEG_MAX_DONORS", _policy_max_donors(), min_val=1)
            min_gain_r5 = _env_float(
                "H3_FMHA_DELEG_MIN_GAIN_FRAC", _DEFAULT_MIN_GAIN_FRAC, min_val=0.0, max_val=0.5
            )
            r5_cost_exp = r5_deleg_cost_exp() if r5_alloc_mode == "linear_wave_cap" else 1.0
            r5_donor_cost_exp = (
                r5_deleg_donor_cost_exp() if r5_alloc_mode == "linear_wave_cap" else 1.0
            )
            r5_extra_donor_pen = (
                r5_deleg_extra_donor_penalty() if r5_alloc_mode == "linear_wave_cap" else 0.0
            )
            r5_min_donor_ctas = (
                r5_deleg_min_donor_ctas() if r5_alloc_mode == "linear_wave_cap" else 0
            )
            r5_min_helper_ctas = (
                r5_deleg_min_helper_ctas() if r5_alloc_mode == "linear_wave_cap" else 0
            )
            n_deleg_ov = r5_deleg_n_clusters_override()
            base_th_2cta = (eff_seq + tile_m_2cta - 1) // tile_m_2cta
            for delta in t_head_deltas:
                th_val = base_th_2cta + int(delta)
                if th_val < 2:
                    continue
                compute_r5_wave_bounded_cluster_allocation(
                    upd.new_times_ms,
                    valid_seq_len=th_val * tile_m_2cta,
                    num_heads=eff_heads,
                    num_clusters=eff_clusters,
                    tile_m=tile_m_2cta,
                    max_donors=max_donors_r5,
                    n_deleg_override=n_deleg_ov,
                    alloc_mode=r5_alloc_mode,
                    wave_beta=wave_beta_r5,
                    wave_cap=r5_wave_cap,
                    min_gain_frac=min_gain_r5,
                    cost_exp=r5_cost_exp,
                    donor_cost_exp=r5_donor_cost_exp,
                    extra_donor_penalty=r5_extra_donor_pen,
                    min_donor_ctas=r5_min_donor_ctas,
                    min_helper_ctas=r5_min_helper_ctas,
                )
    elif cache_key not in _CALIBRATED_FMHA_TIMES:
        _CALIBRATED_FMHA_TIMES[cache_key] = upd.new_times_ms

    if rank == 0:
        logger.info(
            f"H3FmhaDelegation[{key_name}][r5-closed-loop] "
            f"upd#{upd.update_index} updated={upd.updated} ({upd.reason}) "
            f"skew={upd.skew_pct:.2f}% max={upd.max_ms:.4f}ms min={upd.min_ms:.4f}ms "
            f"CTAs={list(cta_alloc) if cta_alloc is not None else 'uniform'} "
            f"new_ms={[round(t, 4) for t in upd.new_times_ms]} evicted_plans={evicted_plans}."
        )
    return upd


def finalize_hot_fmha_calibration_request(
    group: dist.ProcessGroup | None,
    device: torch.device,
    *,
    group_name: str = "",
    min_samples: int | None = None,
) -> tuple[float, ...] | None:
    """All-gather standalone Request-0 FMHA times once, invert CTAs, and lock hot cache."""
    global _HOT_FMHA_RECORDER
    rec = _HOT_FMHA_RECORDER
    _HOT_FMHA_RECORDER = None
    if rec is None or group is None:
        return None
    rec.end_step()

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    key_name = group_name or rec.group_name or f"pg_{id(group)}"

    torch.cuda.current_stream(device).synchronize()
    trim_frac = _env_float(
        "H3_FMHA_DELEG_HOT_TRIM_FRAC", _DEFAULT_HOT_TRIM_FRAC, min_val=0.0, max_val=0.45
    )
    fmha_ms, n_samples = rec.summarize_ms(trim_frac)

    local_stats = torch.tensor([fmha_ms, float(n_samples)], dtype=torch.float64, device=device)
    gathered = torch.empty((world_size, 2), dtype=torch.float64, device=device)
    all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    all_gather_single(gathered.reshape(-1), local_stats, group=group)
    stats_cpu = gathered.cpu().tolist()

    fmha_all = [float(row[0]) for row in stats_cpu]
    n_all = [int(round(float(row[1]))) for row in stats_cpu]
    eff_min_samples = (
        max(1, _env_int("H3_FMHA_DELEG_HOT_MIN_SAMPLES", _DEFAULT_HOT_MIN_SAMPLES, min_val=1))
        if min_samples is None
        else max(1, int(min_samples))
    )
    if not all(n >= eff_min_samples for n in n_all):
        _HOT_CALIBRATED_FMHA_GROUPS.add((key_name, world_size))
        if rank == 0:
            logger.info(
                f"H3FmhaDelegation[{key_name}]: standalone hot calibration skipped "
                f"(samples={n_all}, min_samples={eff_min_samples}); retaining startup times."
            )
        return _CALIBRATED_FMHA_TIMES.get((key_name, world_size))

    ctx = rec.exec_ctx or _LAST_EXEC_CTX.get((key_name, world_size))
    return update_hot_calibrated_fmha_times(
        group_name=key_name,
        world_size=world_size,
        rank=rank,
        seg2_ms=fmha_all,
        includes_out_scatter=False,
        cta_allocation=ctx.cta_allocation if ctx is not None else None,
        valid_seq_len=ctx.valid_seq_len if ctx is not None else None,
        num_heads=ctx.num_heads if ctx is not None else _DEFAULT_NUM_HEADS,
        num_sms=ctx.num_sms if ctx is not None else 152,
        alloc_mode=ctx.alloc_mode if ctx is not None else None,
        wave_beta=ctx.wave_beta if ctx is not None else None,
    )


def resolve_fmha_delegation_plan(
    group: dist.ProcessGroup | None,
    device: torch.device,
    *,
    valid_seq_len: int,
    num_heads: int = _DEFAULT_NUM_HEADS,
    head_dim: int = _DEFAULT_HEAD_DIM,
    group_name: str = "",
) -> H3FmhaDelegationPlan | None:
    """Resolve (and cache) the active FMHA Q-row delegation / CE hybrid plan for ``valid_seq_len``.

    Supports all four control combinations cleanly:
    - ``H3_FMHA_DELEG_ENABLE=0, H3_FMHA_DELEG_CE_HEADS=0``: returns ``None`` (uniform SM).
    - ``H3_FMHA_DELEG_ENABLE=0, H3_FMHA_DELEG_CE_HEADS=k``: uniform-CTA packed-head ``(k, 7-k)``
      Copy-Engine/SM hybrid with zero extra HBM copies and zero calibration overhead.
    - ``H3_FMHA_DELEG_ENABLE=1, H3_FMHA_DELEG_CE_HEADS=0`` (Mode 0): Wave-7 Q-row delegated
      FlashInfer + SM scatter (exact ``combine-v5`` attention).
    - ``H3_FMHA_DELEG_ENABLE=1, H3_FMHA_DELEG_CE_HEADS=k`` (Mode 1): Wave-7 Q-row delegated
      FlashInfer + packed-head ``(k_r, 7-k_r)`` Copy-Engine/SM hybrid (falls back smoothly to
      uniform ``(k, 7-k)`` CE hybrid on balanced silicon nodes).

    When invoked on short warmup sequences (``valid_seq_len < min_seq``, e.g. WARMUP
    ``S=1428``) before calibration has run, pre-triggers the one-time VGX-shape
    ``SwPowerCap`` FMHA calibration (``S=37912, H=7, D=128``) once during untimed WARMUP
    and returns ``None``, ensuring 0.0 ms calibration overhead on timed prompts ``V00..V19``.
    """
    deleg_on = fmha_delegation_enabled()
    if group is None or not device.type == "cuda":
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if (
        world_size != _DEFAULT_WORLD_SIZE
        or num_heads != _DEFAULT_NUM_HEADS
        or head_dim != _DEFAULT_HEAD_DIM
    ):
        return None

    heads_per_rank = num_heads // world_size
    ce_heads = fmha_delegation_ce_heads(heads_per_rank)
    if not deleg_on and ce_heads <= 0:
        return None

    key_name = group_name or f"pg_{id(group)}"
    cta_override = os.environ.get("H3_FMHA_DELEG_CTA_OVERRIDE", "").strip()
    cal_override = os.environ.get("H3_FMHA_DELEG_CAL_TIMES_MS", "").strip()
    warmup_cal_pending = (
        deleg_on
        and fmha_delegation_warmup_cal_enabled()
        and not is_fmha_warmup_calibrated(group, group_name=key_name)
        and not cal_override
        and not cta_override
    )
    min_seq = _env_int("H3_FMHA_DELEG_MIN_SEQ_LEN", _DEFAULT_MIN_SEQ_LEN, min_val=FMHA_TILE_M)
    if valid_seq_len < min_seq:
        if (
            deleg_on
            and not warmup_cal_pending
            and not is_fmha_calibrated(group, group_name=key_name)
            and not torch.cuda.is_current_stream_capturing()
        ):
            calibrate_powercap_fmha_rates(
                group,
                device,
                group_name=key_name,
                heads_per_rank=heads_per_rank,
                head_dim=head_dim,
            )
        return None

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    num_sms = _get_agreed_group_sm_count(group, key_name, device)
    alloc_mode = fmha_delegation_alloc_mode()
    wave_beta = _env_float("H3_FMHA_DELEG_WAVE_BETA", _policy_wave_beta(), min_val=0.0, max_val=1.0)
    wave_cap = (
        True
        if alloc_mode == "linear_wave_cap"
        else _env_bool("H3_FMHA_DELEG_WAVE_CAP", _DEFAULT_WAVE_CAP)
    )
    if warmup_cal_pending:
        # Zero-feedback uniform-work WARMUP phase (steps 0..44): keep all ranks on identical
        # single-launch uniform FlashInfer FMHA (C_r = C_base, k_r = 0) without running synthetic
        # startup benchmarks or poisoning _PLAN_CACHE; step 44 locks real-denoise times and
        # steps 45..49 immediately precompile the delegated + CE kernels.
        record_fmha_execution(
            group_name=key_name,
            world_size=world_size,
            valid_seq_len=valid_seq_len,
            num_heads=num_heads,
            num_sms=num_sms,
            plan=None,
            alloc_mode=alloc_mode,
            wave_beta=wave_beta,
        )
        return None
    max_donors = _env_int("H3_FMHA_DELEG_MAX_DONORS", _policy_max_donors(), min_val=1)
    min_gain = _env_float(
        "H3_FMHA_DELEG_MIN_GAIN_FRAC", _DEFAULT_MIN_GAIN_FRAC, min_val=0.0, max_val=0.5
    )
    exec_mode = fmha_delegation_exec_mode()
    ce_adaptive = fmha_delegation_ce_adaptive()
    ce_min_heads = fmha_delegation_ce_min_heads()
    cache_key = (
        key_name,
        dev_idx,
        rank,
        world_size,
        int(valid_seq_len),
        num_heads,
        head_dim,
        num_sms,
        deleg_on,
        alloc_mode,
        round(wave_beta, 6),
        wave_cap,
        max_donors,
        round(min_gain, 6),
        exec_mode,
        ce_heads,
        ce_adaptive,
        ce_min_heads,
        cta_override,
        cal_override,
    )
    if cache_key in _PLAN_CACHE:
        cached_plan = _PLAN_CACHE[cache_key]
        record_fmha_execution(
            group_name=key_name,
            world_size=world_size,
            valid_seq_len=valid_seq_len,
            num_heads=num_heads,
            num_sms=num_sms,
            plan=cached_plan,
            alloc_mode=alloc_mode,
            wave_beta=wave_beta,
        )
        return cached_plan
    if torch.cuda.is_current_stream_capturing():
        return None

    t_head = (valid_seq_len + FMHA_TILE_M - 1) // FMHA_TILE_M
    c_base = heads_per_rank * t_head

    if deleg_on:
        fmha_times_ms = calibrate_powercap_fmha_rates(
            group,
            device,
            group_name=key_name,
            heads_per_rank=heads_per_rank,
            head_dim=head_dim,
        )
        cta_alloc = compute_optimal_cta_allocation(
            fmha_times_ms,
            valid_seq_len=valid_seq_len,
            num_heads=num_heads,
            num_sms=num_sms,
            tile_m=FMHA_TILE_M,
            wave_beta=wave_beta,
            alloc_mode=alloc_mode,
            wave_cap=wave_cap,
            max_donors=max_donors,
            min_gain_frac=min_gain,
            ce_heads=ce_heads,
            ce_adaptive=ce_adaptive,
            ce_min_heads=ce_min_heads,
        )
        cal_src = (
            "warmup_unif"
            if is_fmha_warmup_calibrated(group, group_name=key_name)
            else ("hot" if is_fmha_hot_calibrated(group, group_name=key_name) else "cold")
        )
    else:
        fmha_times_ms = tuple(1.0 for _ in range(world_size))
        cta_alloc = None
        cal_src = "uniform_ce"

    if cta_alloc is None:
        if ce_heads > 0:
            # Uniform CTAs with packed-head (k, 7-k) Copy-Engine overlap (zero extra HBM copies).
            cta_alloc = (c_base,) * world_size
        else:
            _PLAN_CACHE[cache_key] = None
            record_fmha_execution(
                group_name=key_name,
                world_size=world_size,
                valid_seq_len=valid_seq_len,
                num_heads=num_heads,
                num_sms=num_sms,
                plan=None,
                alloc_mode=alloc_mode,
                wave_beta=wave_beta,
            )
            if rank == 0:
                logger.info(
                    f"H3FmhaDelegation: S={valid_seq_len} stays uniform "
                    f"(cal={cal_src}, alloc_mode={alloc_mode}, max_donors={max_donors}, "
                    f"spread below threshold or no wave/FLOP win on {num_sms} SMs)."
                )
            return None

    plan = build_fmha_delegation_plan(
        rank=rank,
        world_size=world_size,
        device=device,
        valid_seq_len=valid_seq_len,
        fmha_times_ms=fmha_times_ms,
        cta_allocation=cta_alloc,
        num_heads=num_heads,
        head_dim=head_dim,
        num_sms=num_sms,
        tile_m=FMHA_TILE_M,
        wave_beta=wave_beta,
        alloc_mode=alloc_mode,
        exec_mode=exec_mode,
        ce_heads=ce_heads,
        ce_adaptive=ce_adaptive,
        ce_min_heads=ce_min_heads,
        enforce_wave_cap=wave_cap,
    )
    _PLAN_CACHE[cache_key] = plan
    record_fmha_execution(
        group_name=key_name,
        world_size=world_size,
        valid_seq_len=valid_seq_len,
        num_heads=num_heads,
        num_sms=num_sms,
        plan=plan,
    )
    if rank == 0:
        waves = tuple(
            _effective_ce_waves(c, kr, t_head=t_head, num_sms=num_sms)
            for c, kr in zip(cta_alloc, plan.per_rank_ce_heads, strict=True)
        )
        logger.info(
            f"H3FmhaDelegation: S={valid_seq_len} (cal={cal_src}, T_head={t_head}, C_base={c_base}, "
            f"SMs={num_sms}, alloc_mode={alloc_mode}, beta={wave_beta:.2f}, wave_cap={wave_cap}, "
            f"max_donors={max_donors}, exec={exec_mode}, ce_k={ce_heads}, "
            f"ce_adaptive={ce_adaptive}, per_rank_ce={plan.per_rank_ce_heads}) -> "
            f"CTAs={cta_alloc}, waves={waves}, deleg_heads={plan.delegated_heads}, "
            f"max_slot={plan.max_slot_bytes / (1024 * 1024):.1f}MiB, "
            f"pred_gain={100.0 * plan.predicted_gain_frac:.2f}%."
        )
    return plan


def set_active_fmha_delegation_plan(
    group_name: str | None,
    plan: H3FmhaDelegationPlan | None,
) -> H3FmhaDelegationPlan | None:
    """Publish active FMHA delegation plan out-of-band (zero Dynamo guard impact)."""
    if not group_name:
        return None
    prev = _ACTIVE_PLANS.get(group_name)
    if plan is None:
        _ACTIVE_PLANS.pop(group_name, None)
    else:
        _ACTIVE_PLANS[group_name] = plan
    return prev


def get_active_fmha_delegation_plan(
    group_name: str | None,
) -> H3FmhaDelegationPlan | None:
    """Return active FMHA delegation plan for ``group_name``, if any."""
    if not group_name:
        return None
    return _ACTIVE_PLANS.get(group_name)


def r5_ragged_p2p_deleg_enabled() -> bool:
    """Return True when Round-5 Wave-Bounded Direct-MNNVL P2P Delegation is enabled by environment or active target
    policy.
    """
    return _env_bool(
        "H3_R5_RAGGED_P2P_DELEG", bool(get_target_policy().default_r5_ragged_p2p_deleg)
    )


_DEFAULT_R5_COST_EXP = 1.45
_DEFAULT_R5_DONOR_COST_EXP = 1.00
_DEFAULT_EXTRA_DONOR_PENALTY_FRAC = 0.003
_DEFAULT_R5_MIN_DONOR_CTAS = 6
_DEFAULT_R5_MIN_HELPER_CTAS = 2


def r5_deleg_cost_exp() -> float:
    """Superlinear SwPowerCap marginal helper cost exponent for R5 ``linear_wave_cap`` (default 1.45).

    Applied ONLY to helpers (``C_r > C_base``), modeling power-capped active-clock elasticity
    ``f_r(C_r) ~ (C_r / C_base)^(-gamma)`` so helper wall time scales as
    ``T_eq[r] * (C_r / C_base)^p_h`` (``p_h = 1 + gamma = 1.45``). Protects tight helpers
    (e.g. R5/R7 and V11 ``T_head=74``) from SwPowerCap clock droop while unlocking unused Wave-7
    headroom on fast helpers (R0/R1/R2/R3/R6) without fabricating fake superlinear speedup on
    donors (``C_r < C_base``). Set ``H3_R5_DELEG_COST_EXP=1.0`` for linear.
    """
    pol = get_target_policy().fmha_r5_cost_exp
    default = float(pol) if pol is not None else _DEFAULT_R5_COST_EXP
    return _env_float("H3_R5_DELEG_COST_EXP", default, min_val=1.0, max_val=3.0)


def r5_deleg_donor_cost_exp() -> float:
    """Donor cost exponent for R5 ``linear_wave_cap`` when ``C_r <= C_base`` (default 1.00).

    Keeps donor relief strictly linear in donated clusters (no phantom superlinear relief from
    raising ``(C_r / C_base) < 1`` to the helper droop exponent). Override via
    ``H3_R5_DELEG_DONOR_COST_EXP``.
    """
    pol = get_target_policy().fmha_r5_donor_cost_exp
    default = float(pol) if pol is not None else _DEFAULT_R5_DONOR_COST_EXP
    return _env_float("H3_R5_DELEG_DONOR_COST_EXP", default, min_val=0.5, max_val=3.0)


def r5_deleg_extra_donor_penalty() -> float:
    """Donor-count parsimony penalty fraction per extra donor in ``linear_wave_cap`` (default 0.003).

    Applied strictly when comparing valid delegated plans (clearing ``min_gain_frac``) with
    ``d >= 2`` donors against ``d = 1`` so secondary non-pacing ranks do not steal helper cluster
    slots from the primary pacer or add extra QKV multicast heads when a single straggler paces
    the tray (eliminating the ``combine-v9e/a006`` two-donor outlier), while still selecting
    ``d = 2`` or ``d = 3`` whenever multiple ranks are genuinely pacing. Override via
    ``H3_FMHA_DELEG_EXTRA_DONOR_PENALTY``.
    """
    pol = get_target_policy().fmha_extra_donor_penalty_frac
    default = float(pol) if pol is not None else _DEFAULT_EXTRA_DONOR_PENALTY_FRAC
    return _env_float("H3_FMHA_DELEG_EXTRA_DONOR_PENALTY", default, min_val=0.0, max_val=0.15)


def r5_deleg_min_donor_ctas() -> int:
    """Minimum donated CTAs required per active donor in R5 ``linear_wave_cap`` (default 6)."""
    pol = get_target_policy().fmha_r5_min_donor_ctas
    default = int(pol) if pol is not None else 0
    return _env_int("H3_FMHA_DELEG_MIN_DONOR_CTAS", default, min_val=0)


def r5_deleg_min_helper_ctas() -> int:
    """Minimum absorbed CTAs required per active helper in R5 ``linear_wave_cap`` (default 2)."""
    pol = get_target_policy().fmha_r5_min_helper_ctas
    default = int(pol) if pol is not None else 0
    return _env_int("H3_FMHA_DELEG_MIN_HELPER_CTAS", default, min_val=0)


def r5_deleg_n_clusters_override() -> int:
    """Optional cluster-transfer count per donor-helper pair for R5 delegation sweeps (0 = auto)."""
    return _env_int("H3_R5_DELEG_N_CLUSTERS", 0, min_val=0)


def r5_head_perm_spec() -> str:
    """Optional static head-to-rank permutation spec ``H3_R5_HEAD_PERM`` (default '' = OFF)."""
    return os.environ.get("H3_R5_HEAD_PERM", "").strip()


def parse_r5_head_perm(
    spec: str | Sequence[int] | None,
    *,
    num_heads: int = _DEFAULT_NUM_HEADS,
    world_size: int = _DEFAULT_WORLD_SIZE,
) -> tuple[int, ...] | None:
    """Parse ``H3_R5_HEAD_PERM`` into a verified 56-head bijection or ``None`` (identity/disabled).

    Supported forms:
      - ``None``, ``""``, ``"0"``, ``"false"``, ``"off"``, ``"none"``, ``"identity"`` -> ``None``.
      - ``"strided"`` -> mod-``world_size`` interleaving (rank ``r`` owns ``r + world_size * k``;
        spreads any contiguous 4-head outlier cluster across 4 distinct GPUs).
      - Comma-separated list of ``num_heads`` distinct ints forming a bijection of ``0..num_heads-1``.
    """
    if spec is None:
        return None
    if not isinstance(spec, str):
        perm = tuple(int(x) for x in spec)
        if len(perm) != num_heads or sorted(perm) != list(range(num_heads)):
            raise ValueError(f"H3_R5_HEAD_PERM must be a bijection of 0..{num_heads - 1}.")
        return None if perm == tuple(range(num_heads)) else perm

    norm = spec.strip().lower()
    if not norm or norm in ("0", "false", "no", "off", "none", "identity"):
        return None
    if norm == "strided":
        if num_heads % world_size != 0:
            raise ValueError(f"num_heads={num_heads} not divisible by world_size={world_size}.")
        hpr = num_heads // world_size
        perm = tuple(r + k * world_size for r in range(world_size) for k in range(hpr))
        return perm
    parts = [p.strip() for p in norm.split(",") if p.strip()]
    if len(parts) != num_heads:
        raise ValueError(
            f"H3_R5_HEAD_PERM expected {num_heads} ints or 'strided', got {len(parts)}."
        )
    try:
        perm = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"Invalid H3_R5_HEAD_PERM integer list: {spec!r}") from exc
    if sorted(perm) != list(range(num_heads)):
        raise ValueError(f"H3_R5_HEAD_PERM must be a bijection of 0..{num_heads - 1}.")
    return None if perm == tuple(range(num_heads)) else perm


def compute_r5_wave_bounded_cluster_allocation(
    fmha_times_ms: tuple[float, ...],
    *,
    valid_seq_len: int,
    s_main: int = 0,
    num_heads: int = _DEFAULT_NUM_HEADS,
    num_clusters: int = 76,
    tile_m: int = 512,
    max_donors: int = _DEFAULT_MAX_DONORS,
    n_deleg_override: int = 0,
    alloc_mode: str | None = None,
    wave_beta: float | None = None,
    wave_cap: bool = _DEFAULT_R5_WAVE_CAP,
    min_gain_frac: float = _DEFAULT_MIN_GAIN_FRAC,
    cost_exp: float | None = None,
    donor_cost_exp: float | None = None,
    extra_donor_penalty: float | None = None,
    min_donor_ctas: int | None = None,
    min_helper_ctas: int | None = None,
) -> tuple[int, ...] | None:
    """Rank-agnostic Wave-7-bounded 2-CTA cluster allocator for ``H3_R5_RAGGED_P2P_DELEG``.

    When ``wave_cap=True`` (default), guarantees ZERO Wave-8 spill on every helper rank
    (``alloc[r] <= w_base * num_clusters``):
      - Without tail split on V00/V03/V19 (``t_head=75, c_base=525``): ``free_slots = 532 - 525 = 7``.
      - With ``H3_R5_TAIL_SPLIT=1`` or on V11 (``t_head=74, c_base=518``): ``free_slots = 532 - 518 = 14``.

    Set ``wave_cap=False`` (via ``H3_FMHA_DELEG_WAVE_CAP=0``) to permit fast helper ranks to spill
    into Wave 8 when the pacing rank's clock skew exceeds 1 wave quantization penalty.
    Never hardcodes donor/helper ranks — always sorts strictly by calibrated ``fmha_times_ms``.
    """
    world_size = len(fmha_times_ms)
    if world_size < 2 or num_heads % world_size != 0 or valid_seq_len <= 0 or num_clusters <= 0:
        return None
    eff_s_main = (
        int(s_main) if (0 < int(s_main) < valid_seq_len and int(s_main) % tile_m == 0) else 0
    )
    plan_q_len = eff_s_main if eff_s_main > 0 else valid_seq_len
    heads_per_rank = num_heads // world_size
    t_head = (plan_q_len + tile_m - 1) // tile_m
    c_base = heads_per_rank * t_head
    w_base = (c_base + num_clusters - 1) // num_clusters
    c_wave_cap = w_base * num_clusters
    free_slots = c_wave_cap - c_base

    if int(n_deleg_override) > 0:
        if wave_cap and free_slots <= 0:
            return None
        cap_move = free_slots if wave_cap else max(1, t_head - 1)
        k_move = min(int(n_deleg_override), cap_move, max(1, t_head - 1))
        order = sorted(range(world_size), key=lambda r: (-fmha_times_ms[r], r))
        d_pairs = min(max(1, int(max_donors)), world_size // 2)
        alloc = [c_base] * world_size
        moved = False
        for i in range(d_pairs):
            donor_r = order[i]
            helper_r = order[world_size - 1 - i]
            if fmha_times_ms[donor_r] > fmha_times_ms[helper_r] and alloc[donor_r] - k_move >= 1:
                alloc[donor_r] -= k_move
                alloc[helper_r] += k_move
                moved = True
        return tuple(alloc) if moved else None

    eff_mode = _policy_r5_alloc_mode() if alloc_mode is None else alloc_mode
    eff_cost_exp = (
        (r5_deleg_cost_exp() if eff_mode == "linear_wave_cap" else 1.0)
        if cost_exp is None
        else float(cost_exp)
    )
    eff_donor_cost_exp = (
        (r5_deleg_donor_cost_exp() if eff_mode == "linear_wave_cap" else 1.0)
        if donor_cost_exp is None
        else float(donor_cost_exp)
    )
    eff_extra_donor_pen = (
        (r5_deleg_extra_donor_penalty() if eff_mode == "linear_wave_cap" else 0.0)
        if extra_donor_penalty is None
        else float(extra_donor_penalty)
    )
    eff_min_donor_ctas = (
        (r5_deleg_min_donor_ctas() if eff_mode == "linear_wave_cap" else 0)
        if min_donor_ctas is None
        else max(0, int(min_donor_ctas))
    )
    eff_min_helper_ctas = (
        (r5_deleg_min_helper_ctas() if eff_mode == "linear_wave_cap" else 0)
        if min_helper_ctas is None
        else max(0, int(min_helper_ctas))
    )
    return compute_optimal_cta_allocation(
        fmha_times_ms,
        valid_seq_len=plan_q_len,
        num_heads=num_heads,
        num_sms=num_clusters,
        tile_m=tile_m,
        wave_beta=wave_beta,
        alloc_mode=eff_mode,
        wave_cap=bool(wave_cap),
        max_donors=max_donors,
        min_gain_frac=min_gain_frac,
        ce_heads=0,
        cost_exp=eff_cost_exp,
        donor_cost_exp=eff_donor_cost_exp,
        extra_donor_penalty=eff_extra_donor_pen,
        min_donor_ctas=eff_min_donor_ctas,
        min_helper_ctas=eff_min_helper_ctas,
    )


def dit_attn_2cta_delegation_enabled() -> bool:
    """Return True when 2-CTA ragged delegation or R5 direct-P2P delegation/perm is opted in."""
    if r5_ragged_p2p_deleg_enabled():
        return True
    if parse_r5_head_perm(r5_head_perm_spec()) is not None:
        return True
    if not fmha_delegation_enabled():
        return False
    return _env_bool("H3_PR24441_DELEG_ENABLE", False)


def dit_attn_2cta_deleg_ce_overlap_enabled() -> bool:
    """Return True to use Option-Z 5+2 CE overlap inside delegated 2-CTA (default False)."""
    return _env_bool("H3_PR24441_DELEG_CE_OVERLAP", False)


def resolve_dit_attn_2cta_delegation_plan(
    group: dist.ProcessGroup | None,
    device: torch.device,
    *,
    valid_seq_len: int,
    num_heads: int = _DEFAULT_NUM_HEADS,
    head_dim: int = _DEFAULT_HEAD_DIM,
    group_name: str = "",
    ce_tail_heads: int = 2,
    s_main: int = -1,
) -> H3FmhaDelegationPlan | None:
    """Opt-in 2-CTA ``CLUSTER_M=512`` ragged / R5 Direct-MNNVL P2P delegation plan."""
    if group is None or device.type != "cuda":
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    req_scope = _REQUEST_2CTA_PLAN_SCOPE.get()
    req_key = None
    if req_scope is not None:
        req_key = (
            group_name or f"pg_{id(group)}",
            int(valid_seq_len),
            int(num_heads),
            int(head_dim),
            int(ce_tail_heads),
            int(s_main),
            get_target_policy(),
        )
        if req_key in req_scope:
            return req_scope[req_key]
    if not dit_attn_2cta_delegation_enabled():
        if req_scope is not None and req_key is not None:
            req_scope[req_key] = None
        return None
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if (
        world_size != _DEFAULT_WORLD_SIZE
        or num_heads != _DEFAULT_NUM_HEADS
        or head_dim != _DEFAULT_HEAD_DIM
    ):
        return None
    key_name = group_name or f"pg_{id(group)}"
    min_seq = _env_int("H3_FMHA_DELEG_MIN_SEQ_LEN", _DEFAULT_MIN_SEQ_LEN, min_val=512)
    if valid_seq_len < min_seq:
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    num_sms = _get_agreed_group_sm_count(group, key_name, device)
    num_clusters = max(1, num_sms // 2)
    tile_m_2cta = 512

    r5_p2p = r5_ragged_p2p_deleg_enabled()
    n_deleg_ov = r5_deleg_n_clusters_override() if r5_p2p else 0
    perm_spec = r5_head_perm_spec()
    head_perm = parse_r5_head_perm(perm_spec, num_heads=num_heads, world_size=world_size)

    if s_main < 0:
        from .dit_attn_tail_p2p_triton import r5_tail_split_main_rows, tail_p2p_triton_available

        eff_s_main = (
            r5_tail_split_main_rows(
                valid_seq_len,
                valid_seq_len,
                heads=num_heads // world_size,
                num_sms=num_sms,
            )
            if ((r5_p2p or head_perm is not None) and tail_p2p_triton_available())
            else 0
        )
    else:
        eff_s_main = (
            int(s_main)
            if (0 < int(s_main) < valid_seq_len and int(s_main) % tile_m_2cta == 0)
            else 0
        )

    alloc_mode_raw = os.environ.get("H3_FMHA_DELEG_ALLOC_MODE", "").strip()
    if alloc_mode_raw:
        alloc_mode = fmha_delegation_alloc_mode()
    else:
        alloc_mode = _policy_r5_alloc_mode() if r5_p2p else fmha_delegation_alloc_mode()
    wave_beta = _env_float("H3_FMHA_DELEG_WAVE_BETA", _policy_wave_beta(), min_val=0.0, max_val=1.0)
    wave_cap_raw = os.environ.get("H3_FMHA_DELEG_WAVE_CAP", "").strip()
    if wave_cap_raw:
        wave_cap = _env_bool("H3_FMHA_DELEG_WAVE_CAP", _DEFAULT_WAVE_CAP)
    else:
        wave_cap = (
            _policy_r5_wave_cap()
            if (r5_p2p or alloc_mode == "linear_wave_cap")
            else _DEFAULT_WAVE_CAP
        )
    max_donors = _env_int("H3_FMHA_DELEG_MAX_DONORS", _policy_max_donors(), min_val=1)
    min_gain = _env_float(
        "H3_FMHA_DELEG_MIN_GAIN_FRAC", _DEFAULT_MIN_GAIN_FRAC, min_val=0.0, max_val=0.5
    )
    r5_cost_exp = r5_deleg_cost_exp() if (r5_p2p and alloc_mode == "linear_wave_cap") else 1.0
    r5_donor_cost_exp = (
        r5_deleg_donor_cost_exp() if (r5_p2p and alloc_mode == "linear_wave_cap") else 1.0
    )
    r5_extra_donor_pen = (
        r5_deleg_extra_donor_penalty() if (r5_p2p and alloc_mode == "linear_wave_cap") else 0.0
    )
    r5_min_donor_ctas = (
        r5_deleg_min_donor_ctas() if (r5_p2p and alloc_mode == "linear_wave_cap") else 0
    )
    r5_min_helper_ctas = (
        r5_deleg_min_helper_ctas() if (r5_p2p and alloc_mode == "linear_wave_cap") else 0
    )
    cta_override = os.environ.get("H3_FMHA_DELEG_CTA_OVERRIDE", "").strip()
    cal_override = os.environ.get("H3_FMHA_DELEG_CAL_TIMES_MS", "").strip()
    heads_per_rank = num_heads // world_size
    ce_prefix = max(0, heads_per_rank - max(1, int(ce_tail_heads)))
    cache_key = (
        "dit_2cta_r5_v10",
        key_name,
        dev_idx,
        rank,
        world_size,
        int(valid_seq_len),
        int(eff_s_main),
        num_heads,
        head_dim,
        num_clusters,
        r5_p2p,
        n_deleg_ov,
        perm_spec,
        alloc_mode,
        round(wave_beta, 6),
        wave_cap,
        max_donors,
        round(min_gain, 6),
        round(r5_cost_exp, 6),
        round(r5_donor_cost_exp, 6),
        round(r5_extra_donor_pen, 6),
        r5_min_donor_ctas,
        r5_min_helper_ctas,
        ce_prefix,
        cta_override,
        cal_override,
    )
    if cache_key in _PLAN_CACHE:
        cached_res = _PLAN_CACHE[cache_key]
        if req_scope is not None and req_key is not None:
            req_scope[req_key] = cached_res
        return cached_res
    if torch.cuda.is_current_stream_capturing():
        return None
    times_ms = _CALIBRATED_FMHA_TIMES.get((key_name, world_size))
    if times_ms is None:
        override_t = _parse_float_list_env("H3_FMHA_DELEG_CAL_TIMES_MS", world_size)
        if override_t is not None:
            times_ms = override_t
        elif (
            head_perm is not None and not r5_p2p and not _env_bool("H3_PR24441_DELEG_ENABLE", False)
        ):
            # Pure static head-to-rank permutation works on step 0 without clock calibration.
            times_ms = tuple(1.0 for _ in range(world_size))
        else:
            if req_scope is not None and req_key is not None:
                req_scope[req_key] = None
            return None

    # Belt-and-suspenders: ensure warmup Pass-2 detector is collective-locked even if
    # prewarm_fmha_delegation_for_locked_group was bypassed (idempotent once already locked).
    if r5_p2p and is_fmha_warmup_calibrated(group, group_name=key_name):
        try:
            from .dit_attn_cute import is_warmup_pass2_locked, lock_warmup_pass2_active_blocks

            if not is_warmup_pass2_locked(key_name, world_size):
                lock_warmup_pass2_active_blocks(
                    group=group,
                    group_name=key_name,
                    world_size=world_size,
                    rank=rank,
                    device=device,
                )
        except Exception as exc:  # noqa: BLE001
            if rank == 0:
                logger.warning(
                    f"H3FmhaDelegation[{key_name}]: fallback Pass-2 block lock failed ({exc})."
                )

    plan_q_len = eff_s_main if eff_s_main > 0 else valid_seq_len
    t_head = (plan_q_len + tile_m_2cta - 1) // tile_m_2cta
    c_base = heads_per_rank * t_head

    if r5_p2p:
        cluster_alloc = compute_r5_wave_bounded_cluster_allocation(
            times_ms,
            valid_seq_len=valid_seq_len,
            s_main=eff_s_main,
            num_heads=num_heads,
            num_clusters=num_clusters,
            tile_m=tile_m_2cta,
            max_donors=max_donors,
            n_deleg_override=n_deleg_ov,
            alloc_mode=alloc_mode,
            wave_beta=wave_beta,
            wave_cap=wave_cap,
            min_gain_frac=min_gain,
            cost_exp=r5_cost_exp,
            donor_cost_exp=r5_donor_cost_exp,
            extra_donor_penalty=r5_extra_donor_pen,
            min_donor_ctas=r5_min_donor_ctas,
            min_helper_ctas=r5_min_helper_ctas,
        )
    elif _env_bool("H3_PR24441_DELEG_ENABLE", False):
        cluster_alloc = compute_optimal_cta_allocation(
            times_ms,
            valid_seq_len=plan_q_len,
            num_heads=num_heads,
            num_sms=num_clusters,
            tile_m=tile_m_2cta,
            wave_beta=wave_beta,
            alloc_mode=alloc_mode,
            wave_cap=wave_cap,
            max_donors=max_donors,
            min_gain_frac=min_gain,
            ce_heads=0,
        )
    else:
        cluster_alloc = None

    if cluster_alloc is None:
        if head_perm is not None:
            cluster_alloc = (c_base,) * world_size
        else:
            _PLAN_CACHE[cache_key] = None
            return None

    plan = build_fmha_delegation_plan(
        rank=rank,
        world_size=world_size,
        device=device,
        valid_seq_len=valid_seq_len,
        fmha_times_ms=times_ms,
        cta_allocation=cluster_alloc,
        num_heads=num_heads,
        head_dim=head_dim,
        num_sms=num_clusters,
        tile_m=tile_m_2cta,
        wave_beta=wave_beta,
        alloc_mode=alloc_mode,
        exec_mode="dit_2cta_ragged_p2p" if (r5_p2p or head_perm is not None) else "dit_2cta_ragged",
        ce_heads=0,
        q_pad_align=256,
        ce_prefix_tasks=ce_prefix,
        build_2cta_tables=True,
        s_main=eff_s_main,
        head_perm=head_perm,
    )
    _PLAN_CACHE[cache_key] = plan
    if rank == 0:
        deltas = tuple(c - c_base for c in cluster_alloc)
        bypass_blocks: list[int] = []
        try:
            from .dit_attn_cute import get_warmup_pass2_active_blocks

            bypass_blocks = sorted(get_warmup_pass2_active_blocks(key_name, world_size))
        except Exception:  # noqa: BLE001
            pass
        logger.info(
            f"H3FmhaDelegation[{key_name}][r5_p2p]: S={valid_seq_len} "
            f"(T_head={t_head}, C_base={c_base}, clusters={num_clusters}, "
            f"alloc_mode={alloc_mode}, cost_exp={r5_cost_exp:.2f}/{r5_donor_cost_exp:.2f}, "
            f"extra_donor_pen={r5_extra_donor_pen:.3f}, wave_cap={wave_cap}, "
            f"max_donors={max_donors}) -> "
            f"CTAs={cluster_alloc}, deltas={deltas}, deleg_heads={plan.delegated_heads}, "
            f"pred_gain={100.0 * plan.predicted_gain_frac:.2f}%, "
            f"bypass_pass2_blocks={bypass_blocks}, min_ctas={r5_min_donor_ctas}/{r5_min_helper_ctas}."
        )
    if req_scope is not None and req_key is not None:
        req_scope[req_key] = plan
    return plan


def clear_fmha_delegation_cache() -> None:
    """Release cached FMHA delegation plans, active state, warmup/hot state, and calibration times."""
    abort_hot_fmha_calibration_request()
    _ACTIVE_PLANS.clear()
    _PLAN_CACHE.clear()
    _CTA_ALLOC_CACHE.clear()
    _CALIBRATED_FMHA_TIMES.clear()
    _WARMUP_CALIBRATED_FMHA_GROUPS.clear()
    _HOT_CALIBRATED_FMHA_GROUPS.clear()
    _LAST_EXEC_CTX.clear()
    _GROUP_AGREED_SM_COUNT.clear()
    clear_fmha_request_scope_cache()
    try:
        from ..components.seg1_closed_loop_v9 import clear_closed_loop_fmha_state

        clear_closed_loop_fmha_state()
    except Exception:  # noqa: BLE001
        pass
    try:
        from .dit_attn_cute import clear_warmup_pass2_state

        clear_warmup_pass2_state()
    except Exception:  # noqa: BLE001
        pass
