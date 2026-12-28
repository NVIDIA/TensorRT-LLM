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

import json
import math
import os
from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from tensorrt_llm.logger import logger

from ..kernels.fmha_delegation import (
    apply_closed_loop_fmha_times,
    arm_closed_loop_fmha_recorder,
    arm_warmup_fmha_recorder,
    begin_closed_loop_fmha_step,
    begin_warmup_fmha_step,
    deamplify_powercap_uniform_times,
    disarm_closed_loop_fmha_recorder,
    disarm_warmup_fmha_recorder,
    dit_attn_2cta_delegation_enabled,
    end_closed_loop_fmha_step,
    end_warmup_fmha_step,
    fmha_delegation_enabled,
    fmha_delegation_warmup_cal_enabled,
    fmha_delegation_warmup_cal_powercap_alpha,
    is_fmha_warmup_calibrated,
    lock_warmup_calibrated_fmha_times,
    mark_fmha_warmup_calibrated_skipped,
    prewarm_fmha_delegation_for_locked_group,
    summarize_closed_loop_fmha_ms_nonblocking,
    summarize_warmup_fmha_ms,
    update_hot_calibrated_fmha_times,
)
from ..kernels.ulysses_p2p_scatter import set_hot_timing_recorder
from ..ops.dit_attn_cute import pr24441_2cta_attn_enabled
from ..ops.target_policy import get_target_policy
from .dense_attention import PADDED_ATTENTION
from .seg1_closed_loop_v9 import (
    ClosedLoopUpdateResult,
    clear_closed_loop_state,
    closed_loop_block_stride,
    closed_loop_fmha_enabled,
    closed_loop_fmha_max_iters,
    closed_loop_max_iters,
    closed_loop_powercap_alpha_seg1,
    closed_loop_shard_enabled,
    closed_loop_start_step,
    compute_closed_loop_rate_update,
    densify_and_anchor_seg1_lut,
    record_closed_loop_warmup_init,
    resolve_r5_seg1_lut_path,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping

# Runtime self-calibrated asymmetric token sharding constants (BF16 Ulysses-8 DiT).
_ASYM_SEQ_PAD_ALIGN = 16  # Matches _ASYM_ALIGN_ROWS=16 (~10x less pad on V00/V03/V19)
_ASYM_ALIGN_ROWS = (
    16  # 0.34% step granularity (satisfies ulysses_p2p_out block_m=4 & cuBLAS 16-row align)
)
_ASYM_MIN_MEAN_ROWS = 1536
_ASYM_HARD_MIN_M = 1024
_ASYM_HARD_MAX_M = 8192
_ASYM_SWIGLU_BANDED_THRESHOLD = 5120  # Matches ffn_swiglu_cute_u8.BANDED_THRESHOLD
_ASYM_DEFAULT_NON_BANDED_MAX_M = (
    5056  # Safe default cap strictly < 5120 (zero banded=True JIT risk)
)
_ASYM_QKV_FULL_M_MAX = 5632  # Matches qkv_qk_rope_p2p_cute.FULL_M_MAX_SEQ_LEN (L2-resident x)
_ASYM_OUT_SLOT_MAX_M = 7021  # floor(96 MiB / (56 * 128 * 2 B)) default ulysses_p2p_out slot bound
_ASYM_DEFAULT_MIN_FRAC = 0.8135  # ceil_align(0.8135 * 4720, 16|128) == 3840
_ASYM_DEFAULT_MAX_FRAC = (
    1.1933  # floor_align(1.1933 * 4720, 16|128) == 5632 (capped <= 5056 when mean_rows < 5120)
)
_ASYM_DEFAULT_DAMPING = 0.95  # Conservatism factor for steady-state rank spread
_ASYM_DEFAULT_MIN_SPREAD = 1.015  # Stay uniform when cluster ranks are within 1.5%

# Simultaneous 100%-duty steady-state SwPowerCap calibration constants (Round 3):
# Reference M=4608 matches the critical slow-rank pacing point below the M=4608 triple cliff.
# Sustained >=2.0 s simultaneous warmup drives all 8 GB200 dies onto 1200 W SwPowerCap tray
# thermal equilibrium before the synchronized 1.5 s timed window (+0.6 s continuous power tail
# so fast ranks stay at 100% duty until the slowest rank finishes timing).
_ASYM_CAL_M = 4608
_ASYM_CAL_N = 21504
_ASYM_CAL_K = 5376
_ASYM_CAL_FFN_INTER = 14336
_ASYM_CAL_OUT_K = 7168
_ASYM_PROJ_OUT_DIM = 96
_ASYM_CAL_WORKLOAD = "seg1_chain"  # "seg1_chain" (4-GEMM H3 Seg1 mix) or "qkv" (single GEMM)
_ASYM_CAL_WARM_S = 2.0
_ASYM_CAL_MEAS_S = 1.5
_ASYM_CAL_TAIL_S = 0.6
_ASYM_CAL_PILOT_ITERS_SEG1 = 16
_ASYM_CAL_PILOT_ITERS_QKV = 64
# Legacy iteration defaults preserved for explicit H3_ASYM_SHARD_CAL_*_ITERS overrides.
_ASYM_CAL_WARM_ITERS = 400
_ASYM_CAL_MEAS_ITERS = 250
_ASYM_CAL_TAIL_ITERS = 80

# Tile-aware Segment-1 cost model constants (empirically calibrated to NVIDIA GB200 SM100
# M=4352..5120 sweep in `bench/micro_m_sweep.json` and 8x GB200 55C SwPowerCap telemetry).
# Only relative ratios across M matter for discrete minimax optimization and rate inversion.
_SEG1_REF_M = 4720.0
_SEG1_QKV_REF_US = 773.0  # qkv_qk_rope_p2p_cute: 19 M-clusters of 256 rows (~743 us c=18, ~773 us c=19, ~846 us c=20)
_SEG1_QKV_WAVE20_MIN_M = (
    4865  # Empirical SM100 wave step at c_qkv >= 20 (M > 4864: 770 us -> 847 us)
)
_SEG1_QKV_WAVE20_MULT = 1.040
# ffn_swiglu_cute_u8: 37 blocks (18x256 main + 1x128 tail -> eff_b=37.04; 898..1002 us across b=35..40)
_SEG1_SWIGLU_REF_US = 935.0
_SEG1_SWIGLU_TAIL_OVERHEAD = 0.04
_SEG1_FFN_DOWN_REF_US = 552.0  # cuBLAS 384x160: 30 M-tiles of 160 rows, 75% tile + 25% linear
_SEG1_FFN_DOWN_DEFAULT_CLIFF_PENALTY = (
    0.065  # +6.5% empirical cuBLAS heuristic spike at M%64==0 in [4416, 4800] (+36..64 us)
)
_SEG1_FFN_DOWN_DEFAULT_CLIFF_MIN_M = 4416
_SEG1_FFN_DOWN_DEFAULT_CLIFF_MAX_M = 4800
_SEG1_FFN_DOWN_DEFAULT_CLIFF_MOD = 64
# TunableOp tile_511 (256x240 2x1 2-CTA on 74 clusters): 3 waves (~272..276 us <=4800), 4 waves (~359 us >4800)
_SEG1_TO_OUT_REF_US = 276.0
_SEG1_TO_OUT_STOCK_LOW_REF_US = (
    250.0  # Stock cuBLAS to_out for M < tile_511 min (220..256 us across 4352..4608)
)
_SEG1_TO_OUT_STOCK_HIGH_REF_US = (
    282.0  # Stock cuBLAS to_out for M > tile_511 max (flat ~279..286 us across 4784..5120)
)
_SEG1_TO_OUT_DEFAULT_TILE511_MIN_M = 4624
_SEG1_TO_OUT_DEFAULT_TILE511_MAX_M = 4768
_SEG1_ADALN_REF_US = 69.8  # adaln_cute_u8 (2x per block): HBM-bound, clock-insensitive
# P2P output scatter grid enlargement cost (ulysses_p2p_out launches grid=[8, ceil(max(M_r)/4), 1]):
# Empirical GB200 cost is ~5.08 ms / 2450 blocks across +112 rows (4864 -> 4976) = 0.0185 us/row.
_SEG1_SCATTER_GRID_US_PER_ROW = 0.0185

# Colocated Round-4 active-kernel Segment-1 LUT path (`h3.seg1_lut/2`, M=4352..5248 step 16).
# Generated on GPU by `workers/sp_r4_seg1_tactics_lut/profile_seg1_lut.py` using the active
# `cublaslt_pinned_bf16` tactics + `ffn_swiglu_cute_u8` + `qkv_qk_rope_p2p_cute` + `adaln_cute_u8`.
DEFAULT_SEG1_LUT_V8_PATH: Path | None = None
DEFAULT_SEG1_LUT_V9_PATH: Path | None = None

# Empirical GB200 SM100 steady-state Segment-1 per-M cost LUT (M=4352..5120, step 16),
# extracted from Round-2 `bench/micro_m_sweep.json`.
# Tuple layout: (qkv_us, swiglu_us, ffn_down_us, to_out_stock_us, to_out_tile511_us).
# External v8 LUTs (`h3.seg1_lut/2`) may additionally store 2-tuples `(compute_us, hbm_us)`
# measured directly on the active pinned kernel chain across `[4352, 5248]`.
_SEG1_MEASURED_LUT_MIN_M = 4352
_SEG1_MEASURED_LUT_MAX_M = 5120
_SEG1_MEASURED_LUT_STEP = 16
_SEG1_MEASURED_LUT_US: dict[int, tuple[float, float, float, float, float]] = {
    4352: (685.94, 861.75, 546.12, 241.62, 282.07),  # sanitized from pre-cap cold start
    4368: (741.80, 898.83, 511.50, 232.00, 266.27),  # sanitized from pre-cap cold start
    4384: (741.80, 898.83, 515.28, 234.40, 264.76),  # sanitized from thermal ramp
    4400: (741.80, 901.40, 517.00, 236.00, 263.02),  # sanitized from thermal ramp
    4416: (772.61, 886.25, 546.57, 229.03, 273.65),
    4432: (767.90, 934.86, 567.64, 250.68, 286.65),
    4448: (750.28, 929.18, 535.63, 243.00, 283.78),
    4464: (743.27, 897.67, 522.89, 238.91, 275.69),
    4480: (739.33, 901.40, 559.73, 247.25, 274.72),
    4496: (731.29, 923.49, 519.74, 245.82, 276.26),
    4512: (761.99, 944.62, 535.58, 249.66, 286.58),
    4528: (746.87, 941.05, 511.28, 237.29, 275.92),
    4544: (741.84, 940.84, 577.77, 253.93, 288.72),
    4560: (741.68, 937.52, 516.23, 237.98, 275.34),
    4576: (739.79, 931.94, 522.58, 246.07, 276.29),
    4592: (751.10, 940.07, 528.21, 245.87, 287.11),
    4608: (726.29, 912.44, 578.24, 255.83, 278.97),
    4624: (800.90, 918.22, 569.40, 262.20, 242.23),
    4640: (780.16, 939.62, 565.25, 280.63, 267.78),
    4656: (769.90, 908.47, 554.81, 277.54, 270.91),
    4672: (773.28, 925.24, 573.06, 271.46, 278.84),
    4688: (769.98, 930.86, 541.93, 317.80, 273.59),
    4704: (781.32, 947.64, 547.66, 303.97, 271.77),
    4720: (783.13, 928.90, 560.87, 299.16, 271.07),
    4736: (794.04, 942.54, 597.25, 282.09, 273.54),
    4752: (784.20, 988.29, 551.43, 281.02, 275.03),
    4768: (773.50, 953.19, 565.92, 295.99, 271.29),
    4784: (769.48, 949.56, 554.61, 282.87, 291.21),
    4800: (759.94, 960.16, 590.55, 278.68, 289.61),
    4816: (760.63, 936.55, 552.17, 279.87, 366.55),
    4832: (768.72, 930.31, 560.57, 284.22, 367.16),
    4848: (769.54, 910.36, 581.84, 278.51, 352.83),
    4864: (769.74, 903.14, 593.93, 292.08, 367.88),
    4880: (846.77, 972.94, 605.00, 306.10, 368.77),
    4896: (858.34, 970.91, 574.84, 279.54, 355.96),
    4912: (855.27, 937.37, 626.27, 292.41, 360.51),
    4928: (842.29, 962.00, 590.34, 330.68, 348.88),
    4944: (837.02, 938.70, 594.11, 291.78, 367.78),
    4960: (837.68, 957.90, 605.14, 279.33, 354.62),
    4976: (843.88, 890.19, 602.17, 288.78, 364.14),
    4992: (867.92, 945.51, 597.66, 277.33, 359.33),
    5008: (845.41, 1002.37, 598.28, 275.26, 351.03),
    5024: (856.22, 962.00, 589.01, 282.26, 358.73),
    5040: (855.20, 985.71, 590.82, 296.29, 357.40),
    5056: (834.56, 1014.66, 575.10, 285.16, 358.25),
    5072: (855.68, 1019.83, 588.55, 276.49, 357.75),
    5088: (832.15, 1018.39, 565.87, 279.64, 346.12),
    5104: (834.20, 984.06, 610.11, 277.92, 364.14),
    5120: (
        834.56,
        950.67,
        595.10,
        276.51,
        346.22,
    ),  # qkv/swiglu sanitized from post-banded-JIT cooldown; down/out verbatim
}

# Zero-feedback uniform-work Request-0 WARMUP real-denoise calibration constants (V7c default ON).
# Steps 0..14: real-denoise 55C SwPowerCap thermal equilibrium + torch.compile on uniform work.
# Steps 15..44: 30 steps (~1,440 Seg1 / ~1,470 direct FMHA blocks) on 100% uniform work (zero bias).
# End of Step 44: one-shot lock of both sharder & FMHA plans.
# Steps 45..49: 5 untimed WARMUP steps precompile delegated + CE kernels with zero timed JIT.
_WARMUP_CAL_DEFAULT_ENABLE = True
_WARMUP_CAL_DEFAULT_MIN_STEPS = 10
_WARMUP_CAL_DEFAULT_START_STEP = 15
_WARMUP_CAL_DEFAULT_END_STEP = 45
_WARMUP_CAL_DEFAULT_PRECOMPILE_STEPS = 5
_WARMUP_CAL_DEFAULT_TRIM_FRAC = 0.10
_WARMUP_CAL_DEFAULT_MIN_SAMPLES = 25
_WARMUP_CAL_DEFAULT_FMHA_BLEND = (
    0.35  # 65% uniform Seg1 + 35% matched-alpha direct FMHA (prevents warmup r5/r1 rank flips)
)

# Legacy hot steady-state (55C SwPowerCap) Segment-1 calibration constants (opt-in via H3_ASYM_HOT_CAL=1).
_ASYM_HOT_DEFAULT_MIN_STEPS = 10
_ASYM_HOT_DEFAULT_WINDOW_STEPS = 10
_ASYM_HOT_DEFAULT_MIN_SAMPLES = 25
_ASYM_HOT_DEFAULT_TRIM_FRAC = 0.10
_ASYM_HOT_DEFAULT_FMHA_BLEND = 0.25  # 75% inverted Seg1 + 25% model-free uniform-work Seg2 (FMHA)
_ASYM_HOT_DEFAULT_MIN_REL_RATE = 0.85
_ASYM_HOT_DEFAULT_MAX_REL_RATE = 1.15
_ASYM_HOT_DEFAULT_EMA_ALPHA = 1.0  # One-shot replacement after Request 0 steady-state calibration

# Type alias for LUT entries: legacy 5-tuple or v8 direct (compute_us, hbm_us) 2-tuple.
_Seg1LutEntry = tuple[float, float] | tuple[float, float, float, float, float]

_CALIBRATED_RATES: dict[str, tuple[float, ...]] = {}
_WARMUP_CALIBRATED_GROUPS: set[str] = set()
_HOT_CALIBRATED_GROUPS: set[str] = set()
_CLOSED_LOOP_LOCKED_GROUPS: set[str] = set()
_CLOSED_LOOP_ITERS_DONE: dict[str, int] = {}
_CLOSED_LOOP_FMHA_LOCKED_GROUPS: set[str] = set()
_CLOSED_LOOP_FMHA_ITERS_DONE: dict[str, int] = {}
_CANONICAL_PINNED_M_PREWARM: tuple[int, ...] = tuple(range(4480, 5072, 16))
_LOGGED_PARTITIONS: set[tuple[str, int, tuple[int, ...]]] = set()
_SHARD_ROW_CACHE: dict[tuple[object, ...], tuple[int, tuple[int, ...]]] = {}
_EXTERNAL_SEG1_LUT_CACHE: dict[str, dict[int, _Seg1LutEntry]] = {}
_EXTERNAL_SEG1_LUT_UNMEASURED_GAPS: dict[str, frozenset[int]] = {}
_PINNED_CUBLASLT_MIN_M_CACHE: dict[str | None, int | None] = {}
_PREWARMED_SWIGLU_BANDED_DEVICES: set[int] = set()
_PREWARMED_ASYM_GEMM_SHAPES: set[tuple[int, int]] = set()
# Round-4 joint Seg2 co-design hooks (populated optionally by attention head reallocation / env).
_JOINT_SEG2_SKEW_US: dict[str, tuple[float, ...]] = {}
_SEG2_DUTY_SCALE: dict[str, tuple[float, ...]] = {}
_SEG2_HEAD_COUNTS: dict[str, tuple[int, ...]] = {}
_DEFAULT_SEG2_DUTY_COUPLING = 0.0


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _parse_env_int_set(name: str) -> frozenset[int] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    out: set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo_v, hi_v = int(lo_s.strip()), int(hi_s.strip())
            out.update(range(min(lo_v, hi_v), max(lo_v, hi_v) + 1))
        else:
            out.add(int(tok))
    return frozenset(out)


def _parse_env_float_tuple(name: str, world_size: int) -> tuple[float, ...] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != world_size:
        raise ValueError(
            f"{name}={raw!r} must provide exactly {world_size} comma-separated floats."
        )
    vals = tuple(float(p) for p in parts)
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"{name}={raw!r} values must all be finite.")
    return vals


def _parse_env_shard_override(world_size: int) -> tuple[int, ...] | None:
    raw = os.environ.get("H3_ASYM_SHARD_M", "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != world_size:
        raise ValueError(
            f"H3_ASYM_SHARD_M={raw!r} must provide exactly {world_size} comma-separated integers."
        )
    values = tuple(int(p) for p in parts)
    if any(v <= 0 for v in values):
        raise ValueError(f"H3_ASYM_SHARD_M={raw!r} values must all be positive.")
    return values


def format_shard_rows_spec(shard_rows: Sequence[int]) -> str:
    """Serialize non-uniform per-rank row counts to a compact spec string (empty if uniform)."""
    if len(set(shard_rows)) <= 1:
        return ""
    return ",".join(str(int(m)) for m in shard_rows)


def shard_offsets_from_rows(shard_rows: Sequence[int]) -> tuple[int, ...]:
    """Return prefix-sum starting global row offsets for each rank."""
    offsets: list[int] = []
    cursor = 0
    for rows in shard_rows:
        offsets.append(cursor)
        cursor += int(rows)
    return tuple(offsets)


def warmup_cal_enabled() -> bool:
    """Return True when zero-feedback uniform-work Request-0 WARMUP calibration is enabled.

    Enabled by default (``True``). Opt out via ``H3_UNIFORM_WARMUP_CAL=0`` or
    ``H3_WARMUP_CAL_ENABLE=0``.
    """
    alias = os.environ.get("H3_UNIFORM_WARMUP_CAL")
    if alias is not None and alias.strip():
        return alias.strip().lower() not in ("0", "false", "no", "off")
    return _env_bool(
        "H3_WARMUP_CAL_ENABLE",
        _WARMUP_CAL_DEFAULT_ENABLE and get_target_policy().default_asym_shard,
    )


def compute_warmup_cal_window(
    num_steps: int,
    *,
    start_step: int | None = None,
    end_step: int | None = None,
    precompile_steps: int | None = None,
) -> tuple[int, int]:
    """Return ``(start_step, end_step)`` exclusive window for zero-feedback WARMUP calibration.

    On standard 50-step H3 requests returns ``(15, 45)``:
      - steps ``0..14``: real-denoise thermal equilibrium + ``torch.compile`` on uniform work
      - steps ``15..44``: 30 steady-state steps recorded on 100% uniform work (zero bias)
      - end of step ``44``: one-shot lock of sharder & FMHA delegation caches
      - steps ``45..49``: 5 untimed steps precompiling delegated + CE kernels
    Adapts cleanly to shorter requests while always preserving ``start < end <= num_steps`` and
    at least 1 precompile tail step when ``num_steps >= 2``.
    """
    n = int(num_steps)
    if n <= 1:
        return 0, max(1, n)
    s_cfg = (
        max(0, _env_int("H3_WARMUP_CAL_START_STEP", _WARMUP_CAL_DEFAULT_START_STEP))
        if start_step is None
        else max(0, int(start_step))
    )
    e_cfg = (
        max(1, _env_int("H3_WARMUP_CAL_END_STEP", _WARMUP_CAL_DEFAULT_END_STEP))
        if end_step is None
        else max(1, int(end_step))
    )
    p_cfg = (
        max(0, _env_int("H3_WARMUP_CAL_PRECOMPILE_STEPS", _WARMUP_CAL_DEFAULT_PRECOMPILE_STEPS))
        if precompile_steps is None
        else max(0, int(precompile_steps))
    )
    if n >= e_cfg + p_cfg:
        eff_end = min(e_cfg, n)
        eff_start = min(s_cfg, max(0, eff_end - 1))
        return eff_start, eff_end
    eff_pre = min(p_cfg, max(1, n // 10)) if p_cfg > 0 else 0
    eff_end = max(1, min(e_cfg, n - eff_pre))
    eff_start = min(s_cfg, max(0, eff_end // 3))
    if eff_start >= eff_end:
        eff_start = max(0, eff_end - 1)
    return eff_start, eff_end


def _invalidate_group_partition_cache(group_name: str) -> None:
    stale_parts = [k for k in _SHARD_ROW_CACHE if k[0] == group_name]
    for k in stale_parts:
        _SHARD_ROW_CACHE.pop(k, None)
    stale_logs = [k for k in _LOGGED_PARTITIONS if k[0] == group_name]
    for k in stale_logs:
        _LOGGED_PARTITIONS.discard(k)


def set_joint_seg2_skew_us(
    group_name: str,
    offsets_us: Sequence[float] | None,
) -> None:
    """Register per-rank residual Segment-2 skew offsets (us) for joint Seg1+Seg2 sharding.

    When non-None, ``_solve_tile_aware_minimax_units`` minimizes the joint makespan
    ``max_r (T_seg1_r(M_r) + offsets_us[r]) + scatter_us(max_r M_r)``. Passing ``None`` clears
    the hook. Automatically invalidates cached partitions for ``group_name``.
    """
    key = group_name or "default"
    if offsets_us is None:
        _JOINT_SEG2_SKEW_US.pop(key, None)
    else:
        vals = tuple(float(v) for v in offsets_us)
        if not vals or any(not math.isfinite(v) for v in vals):
            raise ValueError(f"offsets_us must be non-empty finite floats, got {vals!r}.")
        _JOINT_SEG2_SKEW_US[key] = vals
    _invalidate_group_partition_cache(key)


def get_joint_seg2_skew_us(group_name: str, world_size: int) -> tuple[float, ...] | None:
    """Return active per-rank Segment-2 skew offsets (us) from runtime hook or env var."""
    key = group_name or "default"
    reg = _JOINT_SEG2_SKEW_US.get(key)
    if reg is not None and len(reg) == world_size:
        return reg
    return _parse_env_float_tuple("H3_ASYM_JOINT_SEG2_SKEW_US", world_size)


def compute_seg2_duty_scale_from_heads(
    heads_per_rank: Sequence[int],
    *,
    ref_heads: float | None = None,
    powercap_coupling: float = 0.0,
    min_scale: float = 0.90,
    max_scale: float = 1.10,
) -> tuple[float, ...]:
    """Derive normalized Seg1 effective-rate multipliers from asymmetric Seg2 head counts ``H_r``.

    Under tray ``SwPowerCap``, reallocating an FMHA head from a slow rank to a fast rank slightly
    reduces the slow rank's Seg2 duty cycle (increasing its Seg1 thermal/power headroom) and
    increases the fast rank's Seg2 duty cycle:
      ``scale_r ~ (ref_heads / H_r) ** powercap_coupling`` (normalized to unit mean).
    With ``powercap_coupling == 0.0`` (default) returns exact all-ones ``(1.0, ...)``.
    """
    if not heads_per_rank:
        raise ValueError("heads_per_rank must be non-empty.")
    h_vals = [int(h) for h in heads_per_rank]
    if any(h <= 0 for h in h_vals):
        raise ValueError(f"heads_per_rank must all be positive, got {tuple(h_vals)}.")
    coupling = max(0.0, min(1.0, float(powercap_coupling)))
    if coupling == 0.0 or len(set(h_vals)) <= 1:
        return (1.0,) * len(h_vals)
    ref = float(ref_heads) if ref_heads is not None else (sum(h_vals) / float(len(h_vals)))
    raw = [(ref / float(h)) ** coupling for h in h_vals]
    mean_raw = sum(raw) / float(len(raw))
    clamped = [max(min_scale, min(max_scale, v / mean_raw)) for v in raw]
    mean_c = sum(clamped) / float(len(clamped))
    return tuple(v / mean_c for v in clamped)


def set_seg2_head_counts(
    group_name: str,
    heads_per_rank: Sequence[int] | None,
    *,
    powercap_coupling: float | None = None,
) -> tuple[float, ...] | None:
    """Register per-rank Seg2 attention head counts ``H_r`` for Seg1/Seg2 power-cap co-design.

    Computes and caches the corresponding Seg1 duty-cycle scale vector (using
    ``H3_ASYM_SEG2_DUTY_COUPLING`` if ``powercap_coupling is None``) and invalidates cached
    partitions for ``group_name``.
    """
    key = group_name or "default"
    if heads_per_rank is None:
        _SEG2_HEAD_COUNTS.pop(key, None)
        _SEG2_DUTY_SCALE.pop(key, None)
        _invalidate_group_partition_cache(key)
        return None
    eff_coupling = (
        _env_float("H3_ASYM_SEG2_DUTY_COUPLING", _DEFAULT_SEG2_DUTY_COUPLING)
        if powercap_coupling is None
        else float(powercap_coupling)
    )
    h_tuple = tuple(int(h) for h in heads_per_rank)
    scales = compute_seg2_duty_scale_from_heads(h_tuple, powercap_coupling=eff_coupling)
    _SEG2_HEAD_COUNTS[key] = h_tuple
    _SEG2_DUTY_SCALE[key] = scales
    _invalidate_group_partition_cache(key)
    return scales


def get_seg2_duty_scale(group_name: str, world_size: int) -> tuple[float, ...] | None:
    """Return active per-rank Seg2 duty-cycle rate scale multipliers from hook or env var."""
    key = group_name or "default"
    reg = _SEG2_DUTY_SCALE.get(key)
    if reg is not None and len(reg) == world_size:
        return reg
    return _parse_env_float_tuple("H3_ASYM_SEG2_DUTY_SCALE", world_size)


def clear_calibration_cache() -> None:
    """Clear cached steady-state power-cap calibration rates, joint hooks, and solved partitions."""
    _CALIBRATED_RATES.clear()
    _WARMUP_CALIBRATED_GROUPS.clear()
    _HOT_CALIBRATED_GROUPS.clear()
    _LOGGED_PARTITIONS.clear()
    _SHARD_ROW_CACHE.clear()
    _EXTERNAL_SEG1_LUT_CACHE.clear()
    _EXTERNAL_SEG1_LUT_UNMEASURED_GAPS.clear()
    _PINNED_CUBLASLT_MIN_M_CACHE.clear()
    _JOINT_SEG2_SKEW_US.clear()
    _SEG2_DUTY_SCALE.clear()
    _SEG2_HEAD_COUNTS.clear()
    _CLOSED_LOOP_LOCKED_GROUPS.clear()
    _CLOSED_LOOP_ITERS_DONE.clear()
    _CLOSED_LOOP_FMHA_LOCKED_GROUPS.clear()
    _CLOSED_LOOP_FMHA_ITERS_DONE.clear()
    clear_closed_loop_state()


def _parse_lut_row(row: Mapping[str, object]) -> _Seg1LutEntry:
    """Parse one row from either a v8 (`h3.seg1_lut/2`) or legacy (`micro_m_sweep.json`) LUT."""
    if "compute_us" in row and "hbm_us" in row:
        return (float(row["compute_us"]), float(row["hbm_us"]))
    if "out_proj_us" in row and "down_proj_us" in row and "qkv_us" in row and "swiglu_us" in row:
        comp = (
            float(row["qkv_us"])
            + float(row["swiglu_us"])
            + float(row["down_proj_us"])
            + float(row["out_proj_us"])
        )
        if "adaln_us" in row:
            hbm = float(row["adaln_us"])
        elif "adaln_grm1_us" in row or "adaln_grm2_us" in row:
            hbm = float(row.get("adaln_grm1_us", 0.0)) + float(row.get("adaln_grm2_us", 0.0))
        else:
            hbm = _SEG1_ADALN_REF_US * (float(row["M"]) / _SEG1_REF_M)
        return (comp, hbm)
    return (
        float(row["qkv_us"]),
        float(row["swiglu_us"]),
        float(row["ffn_down_us"]),
        float(row["to_out_stock_us"]),
        float(row["to_out_tile511_us"]),
    )


def _load_external_seg1_lut(
    json_path: str,
) -> dict[int, _Seg1LutEntry] | None:
    """Load an external ``seg1_lut_v8.json`` (`h3.seg1_lut/2`) or ``micro_m_sweep.json`` LUT."""
    key = json_path.strip()
    if not key:
        return None
    cached = _EXTERNAL_SEG1_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    p = Path(key)
    if not p.is_file():
        return None
    payload = json.loads(p.read_text(encoding="utf-8"))
    rows = payload.get("rows", []) if isinstance(payload, dict) else payload
    parsed: dict[int, _Seg1LutEntry] = {}
    unmeasured_gaps: set[int] = set()
    for row in rows:
        if not isinstance(row, Mapping) or "M" not in row:
            continue
        m = int(row["M"])
        parsed[m] = _parse_lut_row(row)
        if row.get("measured") is False and row.get("source") == "piecewise_linear":
            unmeasured_gaps.add(m)
    if parsed:
        anchor_lut = None
        v8_path = get_target_policy().seg1_lut_v8_path
        if v8_path is not None and v8_path.is_file():
            try:
                if Path(key).resolve() != v8_path.resolve():
                    anchor_lut = _load_external_seg1_lut(str(v8_path))
            except Exception:  # noqa: BLE001
                anchor_lut = None
        parsed = densify_and_anchor_seg1_lut(
            parsed,
            anchor_lut=anchor_lut,
            step=_SEG1_MEASURED_LUT_STEP,
        )
        _EXTERNAL_SEG1_LUT_CACHE[key] = parsed
        _EXTERNAL_SEG1_LUT_UNMEASURED_GAPS[key] = frozenset(unmeasured_gaps)
        return parsed
    return None


def _active_unmeasured_lut_gaps(
    json_path: str | None = None,
) -> frozenset[int]:
    """Return piecewise-linear unmeasured M gaps from the active sustained LUT (e.g. 4640, 4752)."""
    path = resolve_r5_seg1_lut_path(json_path)
    if path:
        if _load_external_seg1_lut(path) is not None:
            return _EXTERNAL_SEG1_LUT_UNMEASURED_GAPS.get(path.strip(), frozenset())
    policy = get_target_policy()
    v9_path = policy.seg1_lut_v9_path
    if (
        json_path is None
        and v9_path is not None
        and _env_bool("H3_ASYM_SEG1_LUT_V9", policy.default_seg1_lut_v9)
        and v9_path.is_file()
    ):
        v9_key = str(v9_path)
        if _load_external_seg1_lut(v9_key) is not None:
            return _EXTERNAL_SEG1_LUT_UNMEASURED_GAPS.get(v9_key.strip(), frozenset())
    return frozenset()


def _pinned_cublaslt_min_m() -> int | None:
    """Return the minimum exact_m row count in the active target pinned cuBLASLt config."""
    cfg_path = get_target_policy().cublaslt_pin_config_path
    cache_key = str(cfg_path) if cfg_path is not None else None
    if cache_key in _PINNED_CUBLASLT_MIN_M_CACHE:
        return _PINNED_CUBLASLT_MIN_M_CACHE[cache_key]
    min_m: int | None = None
    if cfg_path is not None and cfg_path.is_file():
        try:
            payload = json.loads(cfg_path.read_text(encoding="utf-8"))
            projs = payload.get("projections", {}) if isinstance(payload, Mapping) else {}
            exact_mins: list[int] = []
            for proj_cfg in projs.values():
                if not isinstance(proj_cfg, Mapping):
                    continue
                exact_map = proj_cfg.get("exact_m", {})
                if isinstance(exact_map, Mapping) and exact_map:
                    exact_mins.append(min(int(row_key) for row_key in exact_map.keys()))
            if exact_mins:
                min_m = max(exact_mins)
        except Exception:  # noqa: BLE001
            min_m = None
    _PINNED_CUBLASLT_MIN_M_CACHE[cache_key] = min_m
    return min_m


def _active_measured_seg1_lut(
    json_path: str | None = None,
) -> dict[int, _Seg1LutEntry]:
    path = resolve_r5_seg1_lut_path(json_path)
    if path:
        ext = _load_external_seg1_lut(path)
        if ext is not None:
            return ext
    policy = get_target_policy()
    v9_path = policy.seg1_lut_v9_path
    if (
        json_path is None
        and v9_path is not None
        and _env_bool("H3_ASYM_SEG1_LUT_V9", policy.default_seg1_lut_v9)
        and v9_path.is_file()
    ):
        v9_lut = _load_external_seg1_lut(str(v9_path))
        if v9_lut is not None:
            return v9_lut
    v8_path = policy.seg1_lut_v8_path
    if (
        json_path is None
        and v8_path is not None
        and _env_bool("H3_ASYM_SEG1_LUT_V8", policy.default_seg1_lut_v8)
        and v8_path.is_file()
    ):
        v8_lut = _load_external_seg1_lut(str(v8_path))
        if v8_lut is not None:
            return v8_lut
    return _SEG1_MEASURED_LUT_US


def _lut_bounds(lut: Mapping[int, _Seg1LutEntry]) -> tuple[int, int]:
    if not lut:
        return _SEG1_MEASURED_LUT_MIN_M, _SEG1_MEASURED_LUT_MAX_M
    return min(lut), max(lut)


def _lut_entry_components_us(
    m: int,
    entry: _Seg1LutEntry,
    *,
    to_out_min: int,
    to_out_max: int,
    ffn_down_time_lut: Mapping[int, float] | None = None,
) -> tuple[float, float]:
    if len(entry) == 2:
        compute_us, hbm_us = entry
        return float(compute_us), float(hbm_us)
    qkv_us, swiglu_us, ffn_down_us, to_out_stock_us, to_out_tile511_us = entry
    if ffn_down_time_lut is not None and m in ffn_down_time_lut:
        ffn_down_us = float(ffn_down_time_lut[m])
    to_out_us = to_out_tile511_us if (to_out_min <= m <= to_out_max) else to_out_stock_us
    compute_us = qkv_us + swiglu_us + ffn_down_us + to_out_us
    hbm_us = _SEG1_ADALN_REF_US * (float(m) / _SEG1_REF_M)
    return compute_us, hbm_us


def get_measured_seg1_components_table(
    *,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
    ffn_down_time_lut: Mapping[int, float] | None = None,
    json_path: str | None = None,
) -> dict[int, tuple[float, float]]:
    """Return ``{M: (compute_us, hbm_us)}`` from the steady-state GB200 Segment-1 LUT."""
    to_out_min, to_out_max = _resolve_to_out_tile511_bounds(
        to_out_tile511_min_m=to_out_tile511_min_m,
        to_out_tile511_max_m=to_out_tile511_max_m,
    )
    raw = _active_measured_seg1_lut(json_path)
    return {
        m: _lut_entry_components_us(
            m,
            entry,
            to_out_min=to_out_min,
            to_out_max=to_out_max,
            ffn_down_time_lut=ffn_down_time_lut,
        )
        for m, entry in sorted(raw.items())
    }


def get_measured_seg1_cost_table(
    *,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
    ffn_down_time_lut: Mapping[int, float] | None = None,
    include_hbm: bool = True,
    json_path: str | None = None,
) -> dict[int, float]:
    """Return ``{M: total_us}`` (or compute-only us) from the steady-state GB200 Segment-1 LUT."""
    comps = get_measured_seg1_components_table(
        to_out_tile511_min_m=to_out_tile511_min_m,
        to_out_tile511_max_m=to_out_tile511_max_m,
        ffn_down_time_lut=ffn_down_time_lut,
        json_path=json_path,
    )
    return {m: (c + h if include_hbm else c) for m, (c, h) in comps.items()}


def _resolve_ffn_down_cliff_config(
    *,
    ffn_down_cliff_penalty: float | None = None,
    ffn_down_cliff_min_m: int | None = None,
    ffn_down_cliff_max_m: int | None = None,
    ffn_down_cliff_m: Sequence[int] | set[int] | frozenset[int] | None = None,
) -> tuple[float, int, int, frozenset[int] | None]:
    penalty = (
        _env_float("H3_ASYM_FFN_DOWN_CLIFF_PENALTY", _SEG1_FFN_DOWN_DEFAULT_CLIFF_PENALTY)
        if ffn_down_cliff_penalty is None
        else float(ffn_down_cliff_penalty)
    )
    penalty = max(0.0, penalty)
    cliff_exact: frozenset[int] | None
    if ffn_down_cliff_m is not None:
        cliff_exact = frozenset(int(v) for v in ffn_down_cliff_m)
    else:
        cliff_exact = _parse_env_int_set("H3_ASYM_FFN_DOWN_CLIFF_M")
    min_m = (
        _env_int("H3_ASYM_FFN_DOWN_CLIFF_MIN_M", _SEG1_FFN_DOWN_DEFAULT_CLIFF_MIN_M)
        if ffn_down_cliff_min_m is None
        else int(ffn_down_cliff_min_m)
    )
    max_m = (
        _env_int("H3_ASYM_FFN_DOWN_CLIFF_MAX_M", _SEG1_FFN_DOWN_DEFAULT_CLIFF_MAX_M)
        if ffn_down_cliff_max_m is None
        else int(ffn_down_cliff_max_m)
    )
    return penalty, min_m, max_m, cliff_exact


def _resolve_to_out_tile511_bounds(
    *,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
) -> tuple[int, int]:
    """Return active ``(min_m, max_m)`` inclusive window where ``to_out`` dispatches ``tile_511``."""
    if to_out_tile511_min_m is not None and to_out_tile511_max_m is not None:
        return int(to_out_tile511_min_m), int(to_out_tile511_max_m)
    try:
        from ..ops.linear import get_h3_to_out_tunable_row_bounds

        default_lo, default_hi = get_h3_to_out_tunable_row_bounds()
    except Exception:  # noqa: BLE001
        default_lo = _env_int("H3_TO_OUT_TUNABLE_MIN_M", _SEG1_TO_OUT_DEFAULT_TILE511_MIN_M)
        default_hi = _env_int("H3_TO_OUT_TUNABLE_MAX_M", _SEG1_TO_OUT_DEFAULT_TILE511_MAX_M)
    lo = default_lo if to_out_tile511_min_m is None else int(to_out_tile511_min_m)
    hi = default_hi if to_out_tile511_max_m is None else int(to_out_tile511_max_m)
    return lo, hi


def segment1_work_components_us(
    m: int,
    *,
    ffn_down_cliff_penalty: float | None = None,
    ffn_down_cliff_min_m: int | None = None,
    ffn_down_cliff_max_m: int | None = None,
    ffn_down_cliff_m: Sequence[int] | set[int] | frozenset[int] | None = None,
    ffn_down_time_lut: Mapping[int, float] | None = None,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
    use_measured_lut: bool | None = None,
    seg1_cost_table: Mapping[int, float | tuple[float, float]] | None = None,
) -> tuple[float, float]:
    """Return ``(compute_us, hbm_us)`` of one Segment-1 DiT block at local row count ``m``.

    When ``seg1_cost_table`` is provided or ``use_measured_lut`` is enabled (default ``True`` via
    ``H3_ASYM_MEASURED_LUT=1``), returns the empirical steady-state GB200 SM100 Segment-1 cost
    from the active measured LUT (supporting both v8 ``[4352, 5248]`` active-kernel tables and
    legacy ``[4352, 5120]`` 5-tuple tables). Outside the active LUT range or when
    ``use_measured_lut=False``, evaluates the analytical SM100 tile-and-wave model.
    """
    rows = max(1, int(m))
    to_out_min, to_out_max = _resolve_to_out_tile511_bounds(
        to_out_tile511_min_m=to_out_tile511_min_m,
        to_out_tile511_max_m=to_out_tile511_max_m,
    )

    if seg1_cost_table is not None and rows in seg1_cost_table:
        val = seg1_cost_table[rows]
        if isinstance(val, tuple):
            return float(val[0]), float(val[1])
        hbm_us = _SEG1_ADALN_REF_US * (rows / _SEG1_REF_M)
        return max(1e-6, float(val) - hbm_us), hbm_us

    eff_use_lut = (
        _env_bool("H3_ASYM_MEASURED_LUT", True)
        if use_measured_lut is None
        else bool(use_measured_lut)
    )
    if eff_use_lut:
        lut = _active_measured_seg1_lut()
        lut_min, lut_max = _lut_bounds(lut)
        if lut_min <= rows <= lut_max:
            entry = lut.get(rows)
            if entry is not None:
                return _lut_entry_components_us(
                    rows,
                    entry,
                    to_out_min=to_out_min,
                    to_out_max=to_out_max,
                    ffn_down_time_lut=ffn_down_time_lut,
                )
            m_lo = (rows // _SEG1_MEASURED_LUT_STEP) * _SEG1_MEASURED_LUT_STEP
            m_hi = m_lo + _SEG1_MEASURED_LUT_STEP
            e_lo = lut.get(m_lo)
            e_hi = lut.get(m_hi)
            if e_lo is not None and e_hi is not None:
                c_lo, h_lo = _lut_entry_components_us(
                    m_lo,
                    e_lo,
                    to_out_min=to_out_min,
                    to_out_max=to_out_max,
                    ffn_down_time_lut=ffn_down_time_lut,
                )
                c_hi, h_hi = _lut_entry_components_us(
                    m_hi,
                    e_hi,
                    to_out_min=to_out_min,
                    to_out_max=to_out_max,
                    ffn_down_time_lut=ffn_down_time_lut,
                )
                frac = float(rows - m_lo) / float(m_hi - m_lo)
                return c_lo + frac * (c_hi - c_lo), h_lo + frac * (h_hi - h_lo)

    penalty, cliff_min_m, cliff_max_m, cliff_exact = _resolve_ffn_down_cliff_config(
        ffn_down_cliff_penalty=ffn_down_cliff_penalty,
        ffn_down_cliff_min_m=ffn_down_cliff_min_m,
        ffn_down_cliff_max_m=ffn_down_cliff_max_m,
        ffn_down_cliff_m=ffn_down_cliff_m,
    )

    # 1. QKV + QK-Norm + RoPE + P2P scatter (256-row M-clusters; empirical +73 us wave jump at M>4864)
    c_qkv = (rows + 255) // 256
    qkv_us = _SEG1_QKV_REF_US * (0.90 * (c_qkv / 19.0) + 0.10 * (rows / _SEG1_REF_M))
    if rows >= _SEG1_QKV_WAVE20_MIN_M:
        qkv_us *= _SEG1_QKV_WAVE20_MULT
    if rows > _ASYM_QKV_FULL_M_MAX:
        qkv_us *= 1.18

    # 2. FFN gate+up+SwiGLU (ffn_swiglu_cute_u8)
    b_sw = (rows + 127) // 128
    main_sw = rows // 256
    tail_sw = b_sw - 2 * main_sw
    eff_b = 2.0 * main_sw + (1.0 + _SEG1_SWIGLU_TAIL_OVERHEAD) * tail_sw
    ref_eff_b = 36.0 + (1.0 + _SEG1_SWIGLU_TAIL_OVERHEAD)  # M=4720 -> 37.04
    swiglu_us = _SEG1_SWIGLU_REF_US * (eff_b / ref_eff_b)

    # 3. FFN down projection (cuBLAS BF16 GEMM; empirical M%64==0 heuristic cliff across [4416, 4800])
    if ffn_down_time_lut is not None and rows in ffn_down_time_lut:
        ffn_down_us = float(ffn_down_time_lut[rows])
    else:
        tiles_160 = (rows + 159) // 160
        ffn_down_us = _SEG1_FFN_DOWN_REF_US * (
            0.75 * (tiles_160 / 30.0) + 0.25 * (rows / _SEG1_REF_M)
        )
        cliff_mod = _env_int("H3_ASYM_FFN_DOWN_CLIFF_MOD", _SEG1_FFN_DOWN_DEFAULT_CLIFF_MOD)
        in_cliff = (
            (rows in cliff_exact)
            if cliff_exact is not None
            else (
                cliff_min_m <= rows <= cliff_max_m and (cliff_mod <= 1 or (rows % cliff_mod == 0))
            )
        )
        if in_cliff:
            ffn_down_us *= 1.0 + penalty

    # 4. Attention to_out projection:
    #    - Inside [to_out_min, to_out_max]: TunableOp tile_511 (256x240 2x1 2-CTA on 74 clusters).
    #    - Outside [to_out_min, to_out_max]: stock cuBLAS (~238..250 us below, flat ~281 us above).
    if to_out_min <= rows <= to_out_max:
        m_tiles_240 = (rows + 239) // 240
        clusters_out = 11 * m_tiles_240  # ceil((5376 / 256) / 2) = 11 2-CTA pairs along N
        waves_out = (clusters_out + 73) // 74
        to_out_us = _SEG1_TO_OUT_REF_US * (0.86 * (waves_out / 3.0) + 0.14 * (m_tiles_240 / 20.0))
    elif rows < to_out_min:
        to_out_us = _SEG1_TO_OUT_STOCK_LOW_REF_US * (rows / 4608.0)
    else:
        to_out_us = _SEG1_TO_OUT_STOCK_HIGH_REF_US * (0.85 + 0.15 * (rows / 4928.0))

    # 5. AdaLN1 + AdaLN2 (HBM-bound, clock-insensitive)
    hbm_us = _SEG1_ADALN_REF_US * (rows / _SEG1_REF_M)

    compute_us = qkv_us + swiglu_us + ffn_down_us + to_out_us
    return compute_us, hbm_us


def segment1_rank_cost_us(
    m: int,
    weight: float,
    *,
    ffn_down_cliff_penalty: float | None = None,
    ffn_down_cliff_min_m: int | None = None,
    ffn_down_cliff_max_m: int | None = None,
    ffn_down_cliff_m: Sequence[int] | set[int] | frozenset[int] | None = None,
    ffn_down_time_lut: Mapping[int, float] | None = None,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
    use_measured_lut: bool | None = None,
    seg1_cost_table: Mapping[int, float | tuple[float, float]] | None = None,
) -> float:
    """Return predicted Segment-1 block latency (us) for a rank with relative compute weight."""
    compute_us, hbm_us = segment1_work_components_us(
        m,
        ffn_down_cliff_penalty=ffn_down_cliff_penalty,
        ffn_down_cliff_min_m=ffn_down_cliff_min_m,
        ffn_down_cliff_max_m=ffn_down_cliff_max_m,
        ffn_down_cliff_m=ffn_down_cliff_m,
        ffn_down_time_lut=ffn_down_time_lut,
        to_out_tile511_min_m=to_out_tile511_min_m,
        to_out_tile511_max_m=to_out_tile511_max_m,
        use_measured_lut=use_measured_lut,
        seg1_cost_table=seg1_cost_table,
    )
    return (compute_us / max(0.1, float(weight))) + hbm_us


def infer_hot_rank_rates_from_timings(
    shard_rows: Sequence[int],
    seg1_ms: Sequence[float],
    seg2_ms: Sequence[float] | None = None,
    *,
    fmha_blend: float | None = None,
    min_rel_rate: float | None = None,
    max_rel_rate: float | None = None,
    ffn_down_cliff_penalty: float | None = None,
    ffn_down_cliff_min_m: int | None = None,
    ffn_down_cliff_max_m: int | None = None,
    ffn_down_cliff_m: Sequence[int] | set[int] | frozenset[int] | None = None,
    ffn_down_time_lut: Mapping[int, float] | None = None,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
) -> tuple[float, ...]:
    """Invert measured steady-state Segment-1 (and optional Segment-2 FMHA) timings into clock rates.

    Accounts for Request-0's per-rank tile counts and cliffs via ``segment1_work_components_us``
    so a rank that happened to land on a tile boundary or cuBLAS cliff during Request 0 is not
    misclassified as slower silicon. Optionally blends with model-free uniform-work Segment-2
    (FMHA) speed ``1 / seg2_ms`` and clamps normalized relative rates to ``[min_rel, max_rel]``.
    """
    world_size = len(shard_rows)
    if world_size == 0 or len(seg1_ms) != world_size:
        raise ValueError("shard_rows and seg1_ms must be non-empty and have equal length.")
    if any(t <= 0.0 or not math.isfinite(t) for t in seg1_ms):
        raise ValueError(f"seg1_ms must be positive and finite, got {tuple(seg1_ms)}.")

    comps = [
        segment1_work_components_us(
            int(m),
            ffn_down_cliff_penalty=ffn_down_cliff_penalty,
            ffn_down_cliff_min_m=ffn_down_cliff_min_m,
            ffn_down_cliff_max_m=ffn_down_cliff_max_m,
            ffn_down_cliff_m=ffn_down_cliff_m,
            ffn_down_time_lut=ffn_down_time_lut,
            to_out_tile511_min_m=to_out_tile511_min_m,
            to_out_tile511_max_m=to_out_tile511_max_m,
        )
        for m in shard_rows
    ]
    # Solve global scale factor alpha mapping model us -> measured ms units via fixed-point
    # refinement (converges to <1e-12 in 3 steps so rate inversion is exact on synthetic data).
    rel_s1 = [1.0] * world_size
    for _ in range(3):
        alpha = sum(
            float(t) / max(1e-6, comp / max(0.1, w) + hbm)
            for t, (comp, hbm), w in zip(seg1_ms, comps, rel_s1, strict=True)
        ) / float(world_size)
        raw_s1 = []
        for t, (comp, hbm) in zip(seg1_ms, comps, strict=True):
            t_comp = max(0.5 * float(t), float(t) - alpha * hbm)
            raw_s1.append(comp / t_comp)
        mean_s1 = sum(raw_s1) / float(world_size)
        rel_s1 = [r / mean_s1 for r in raw_s1]

    eff_blend = (
        _env_float("H3_ASYM_HOT_FMHA_BLEND", _ASYM_HOT_DEFAULT_FMHA_BLEND)
        if fmha_blend is None
        else float(fmha_blend)
    )
    eff_blend = max(0.0, min(1.0, eff_blend))
    if (
        eff_blend > 0.0
        and seg2_ms is not None
        and len(seg2_ms) == world_size
        and all(t > 0.0 and math.isfinite(t) for t in seg2_ms)
        and (sum(seg2_ms) / float(world_size)) >= 0.1 * (sum(seg1_ms) / float(world_size))
    ):
        raw_s2 = [1.0 / float(t) for t in seg2_ms]
        mean_s2 = sum(raw_s2) / float(world_size)
        rel_s2 = [r / mean_s2 for r in raw_s2]
        blended = [
            (1.0 - eff_blend) * r1 + eff_blend * r2 for r1, r2 in zip(rel_s1, rel_s2, strict=True)
        ]
    else:
        blended = rel_s1

    lo_clamp = (
        _env_float("H3_ASYM_HOT_MIN_REL_RATE", _ASYM_HOT_DEFAULT_MIN_REL_RATE)
        if min_rel_rate is None
        else float(min_rel_rate)
    )
    hi_clamp = (
        _env_float("H3_ASYM_HOT_MAX_REL_RATE", _ASYM_HOT_DEFAULT_MAX_REL_RATE)
        if max_rel_rate is None
        else float(max_rel_rate)
    )
    clamped = [max(lo_clamp, min(hi_clamp, r)) for r in blended]
    mean_c = sum(clamped) / float(world_size)
    return tuple(r / mean_c for r in clamped)


def _solve_linear_minimax_units(
    world_size: int,
    total_units: int,
    u_min: int,
    u_max: int,
    weights: list[float],
) -> list[int]:
    """Exact integer water-filling + swap polish for linear objective ``max_r (u_r / w_r)``."""
    w_sum = sum(weights)
    units = [max(u_min, min(u_max, int(total_units * (w / w_sum)))) for w in weights]

    cur_sum = sum(units)
    while cur_sum < total_units:
        best_r = min(
            (r for r in range(world_size) if units[r] < u_max),
            key=lambda r: ((units[r] + 1) / weights[r], -weights[r], r),
        )
        units[best_r] += 1
        cur_sum += 1
    while cur_sum > total_units:
        worst_r = max(
            (r for r in range(world_size) if units[r] > u_min),
            key=lambda r: (units[r] / weights[r], -weights[r], r),
        )
        units[worst_r] -= 1
        cur_sum -= 1

    for _ in range(world_size * world_size):
        hi_r = max(range(world_size), key=lambda r: units[r] / weights[r])
        if units[hi_r] <= u_min:
            break
        hi_load = units[hi_r] / weights[hi_r]
        improved = False
        best_pair: tuple[int, float] | None = None
        for lo_r in range(world_size):
            if lo_r == hi_r or units[lo_r] >= u_max:
                continue
            cand_max = max((units[hi_r] - 1) / weights[hi_r], (units[lo_r] + 1) / weights[lo_r])
            if cand_max < hi_load - 1e-12:
                if best_pair is None or cand_max < best_pair[1]:
                    best_pair = (lo_r, cand_max)
        if best_pair is not None:
            units[hi_r] -= 1
            units[best_pair[0]] += 1
            improved = True
        if not improved:
            break
    return units


def _solve_tile_aware_minimax_units(
    world_size: int,
    total_units: int,
    u_min: int,
    u_max: int,
    eff_align: int,
    weights: list[float],
    *,
    ffn_down_cliff_penalty: float | None = None,
    ffn_down_cliff_min_m: int | None = None,
    ffn_down_cliff_max_m: int | None = None,
    ffn_down_cliff_m: Sequence[int] | set[int] | frozenset[int] | None = None,
    ffn_down_time_lut: Mapping[int, float] | None = None,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
    use_measured_lut: bool | None = None,
    seg1_cost_table: Mapping[int, float | tuple[float, float]] | None = None,
    scatter_us_per_row: float | None = None,
    rank_offset_us: Sequence[float] | None = None,
    forbidden_m: Sequence[int] | set[int] | frozenset[int] | None = None,
) -> list[int]:
    """Exact global discrete minimax + scatter-grid + min-total-cost DP solver (<1 ms on CPU).

    Solves:
      ``min_{M_r} [ max_r (T_r(M_r) + rank_offset_us[r]) + scatter_grid_us(max_r M_r) ]``
    subject to ``M_r % eff_align == 0``, ``u_min * eff_align <= M_r <= u_max * eff_align``,
    ``M_r not in forbidden_m`` (when feasible), and ``sum_r M_r == total_units * eff_align``,
    with secondary tie-break minimizing ``sum_r (T_r(M_r) + rank_offset_us[r])`` so
    non-bottleneck fast ranks avoid cuBLAS cliffs and save tray power.
    """
    span = u_max - u_min
    target_offset = total_units - world_size * u_min
    if span <= 0:
        return [u_min] * world_size

    eff_scatter = (
        _env_float("H3_ASYM_SCATTER_GRID_US_PER_ROW", _SEG1_SCATTER_GRID_US_PER_ROW)
        if scatter_us_per_row is None
        else float(scatter_us_per_row)
    )
    eff_scatter = max(0.0, eff_scatter)

    if rank_offset_us is not None:
        if len(rank_offset_us) != world_size:
            raise ValueError(
                f"rank_offset_us length {len(rank_offset_us)} != world_size {world_size}."
            )
        eff_offsets = [float(v) for v in rank_offset_us]
    else:
        eff_offsets = [0.0] * world_size

    if forbidden_m is not None:
        eff_forbidden: frozenset[int] | None = frozenset(int(v) for v in forbidden_m)
        fallback_forbidden: frozenset[int] | None = None
    else:
        env_forb = _parse_env_int_set("H3_ASYM_FORBIDDEN_M")
        if env_forb is not None:
            eff_forbidden = env_forb
            fallback_forbidden = None
        elif (
            _env_bool("H3_ASYM_MEASURED_LUT", True)
            and (use_measured_lut is None or bool(use_measured_lut))
            and seg1_cost_table is None
            and _env_bool("H3_ASYM_FORBID_UNMEASURED_LUT_GAPS", True)
        ):
            gaps = _active_unmeasured_lut_gaps()
            fallback_forbidden = gaps if gaps else None
            pinned_min_m = _pinned_cublaslt_min_m()
            mean_m = (total_units * eff_align) / float(world_size)
            if (
                pinned_min_m is not None
                and mean_m >= float(pinned_min_m)
                and (u_min * eff_align) < pinned_min_m
            ):
                below_pin = frozenset(
                    (u_min + du) * eff_align
                    for du in range(span + 1)
                    if (u_min + du) * eff_align < pinned_min_m
                )
                eff_forbidden = gaps | below_pin
            else:
                eff_forbidden = fallback_forbidden
        else:
            eff_forbidden = None
            fallback_forbidden = None

    # Precompute base (compute_us, hbm_us) once per distinct M, then scale per rank.
    eff_to_out_min, eff_to_out_max = _resolve_to_out_tile511_bounds(
        to_out_tile511_min_m=to_out_tile511_min_m,
        to_out_tile511_max_m=to_out_tile511_max_m,
    )
    eff_use_lut = (
        _env_bool("H3_ASYM_MEASURED_LUT", True)
        if use_measured_lut is None
        else bool(use_measured_lut)
    )
    base_comps: list[tuple[float, float]] = []
    lut = _active_measured_seg1_lut() if (eff_use_lut and seg1_cost_table is None) else None
    for du in range(span + 1):
        m_val = (u_min + du) * eff_align
        if seg1_cost_table is not None and m_val in seg1_cost_table:
            v = seg1_cost_table[m_val]
            if isinstance(v, tuple):
                base_comps.append((float(v[0]), float(v[1])))
            else:
                h_us = _SEG1_ADALN_REF_US * (m_val / _SEG1_REF_M)
                base_comps.append((max(1e-6, float(v) - h_us), h_us))
        elif lut is not None and m_val in lut:
            base_comps.append(
                _lut_entry_components_us(
                    m_val,
                    lut[m_val],
                    to_out_min=eff_to_out_min,
                    to_out_max=eff_to_out_max,
                    ffn_down_time_lut=ffn_down_time_lut,
                )
            )
        else:
            base_comps.append(
                segment1_work_components_us(
                    m_val,
                    ffn_down_cliff_penalty=ffn_down_cliff_penalty,
                    ffn_down_cliff_min_m=ffn_down_cliff_min_m,
                    ffn_down_cliff_max_m=ffn_down_cliff_max_m,
                    ffn_down_cliff_m=ffn_down_cliff_m,
                    ffn_down_time_lut=ffn_down_time_lut,
                    to_out_tile511_min_m=eff_to_out_min,
                    to_out_tile511_max_m=eff_to_out_max,
                    use_measured_lut=eff_use_lut,
                    seg1_cost_table=seg1_cost_table,
                )
            )

    allowed_dus = list(range(span + 1))
    for cand_forb in (eff_forbidden, fallback_forbidden):
        if not cand_forb:
            continue
        filtered = [du for du in allowed_dus if ((u_min + du) * eff_align) not in cand_forb]
        if filtered:
            # Verify target_offset is reachable with filtered dus; else try fallback / all dus.
            mask_chk = (1 << (target_offset + 1)) - 1
            dp_chk = 1
            for _ in range(world_size):
                nxt_chk = 0
                for du in filtered:
                    nxt_chk |= dp_chk << du
                dp_chk = nxt_chk & mask_chk
                if dp_chk == 0:
                    break
            if bool((dp_chk >> target_offset) & 1):
                allowed_dus = filtered
                break

    allowed_du_set = set(allowed_dus)
    cost_table: list[list[float]] = []
    sorted_rank_costs: list[list[float]] = []
    sorted_rank_dus: list[list[int]] = []
    all_costs_set: set[float] = set()
    for r in range(world_size):
        inv_w = 1.0 / max(0.1, float(weights[r]))
        r_off = eff_offsets[r]
        row_costs = [c * inv_w + h + r_off for c, h in base_comps]
        cost_table.append(row_costs)
        order = sorted(allowed_dus, key=row_costs.__getitem__)
        r_sorted = [row_costs[du] for du in order]
        all_costs_set.update(r_sorted)
        sorted_rank_costs.append(r_sorted)
        sorted_rank_dus.append(order)

    mask = (1 << (target_offset + 1)) - 1
    u_ceil_mean = (total_units + world_size - 1) // world_size
    du_cap_lo = max(0, min(span, u_ceil_mean - u_min))
    ref_m = u_ceil_mean * eff_align

    def _scatter_us(du_cap: int) -> float:
        if eff_scatter <= 0.0:
            return 0.0
        extra_rows = (u_min + du_cap) * eff_align - ref_m
        return eff_scatter * extra_rows if extra_rows > 0 else 0.0

    def _can_hit_target(du_cap: int, tau: float) -> bool:
        dp = 1
        tol = tau + 1e-12
        capped = du_cap < span
        for r in range(world_size):
            k = bisect_right(sorted_rank_costs[r], tol)
            if k == 0:
                return False
            dus = sorted_rank_dus[r][:k]
            nxt = 0
            if capped:
                for du in dus:
                    if du <= du_cap:
                        nxt |= dp << du
            else:
                for du in dus:
                    nxt |= dp << du
            dp = nxt & mask
            if dp == 0:
                return False
        return bool((dp >> target_offset) & 1)

    sorted_costs = sorted(all_costs_set)
    lo, hi = 0, len(sorted_costs) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _can_hit_target(span, sorted_costs[mid]):
            hi = mid
        else:
            lo = mid + 1
    tau_min = sorted_costs[lo]
    tau_min_idx = lo

    # Tighten max(M_r) cap down as far as still feasible at tau_min (free scatter CTA reduction).
    cap_lo, cap_hi = du_cap_lo, span
    while cap_lo < cap_hi:
        cmid = (cap_lo + cap_hi) // 2
        if _can_hit_target(cmid, tau_min):
            cap_hi = cmid
        else:
            cap_lo = cmid + 1
    best_cap = cap_lo
    best_tau = tau_min
    best_obj = best_tau + _scatter_us(best_cap)

    # Check strictly smaller caps only when scatter savings can beat best_obj.
    if eff_scatter > 0.0 and best_cap > du_cap_lo:
        for du_cap in range(best_cap - 1, du_cap_lo - 1, -1):
            sc = _scatter_us(du_cap)
            tau_limit = best_obj - sc - 1e-12
            if tau_limit < tau_min - 1e-12:
                break
            if not _can_hit_target(du_cap, tau_limit):
                continue
            hi_idx = bisect_right(sorted_costs, tau_limit + 1e-12) - 1
            clo = tau_min_idx
            chi = max(clo, hi_idx)
            while clo < chi:
                cm = (clo + chi) // 2
                if _can_hit_target(du_cap, sorted_costs[cm]):
                    chi = cm
                else:
                    clo = cm + 1
            cand_tau = sorted_costs[clo]
            cand_obj = cand_tau + sc
            if cand_obj < best_obj - 1e-12:
                best_obj = cand_obj
                best_tau = cand_tau
                best_cap = du_cap

    tol = best_tau + 1e-12
    feasible_du: list[list[int]] = [
        [du for du in range(best_cap + 1) if du in allowed_du_set and cost_table[r][du] <= tol]
        for r in range(world_size)
    ]
    suf_min = [0] * (world_size + 1)
    suf_max = [0] * (world_size + 1)
    for r in range(world_size - 1, -1, -1):
        suf_min[r] = suf_min[r + 1] + feasible_du[r][0]
        suf_max[r] = suf_max[r + 1] + feasible_du[r][-1]

    dp_states: dict[int, float] = {0: 0.0}
    backptrs: list[dict[int, int]] = []
    for r in range(world_size):
        nxt_states: dict[int, float] = {}
        bp: dict[int, int] = {}
        rem_min = suf_min[r + 1]
        rem_max = suf_max[r + 1]
        row_c = cost_table[r]
        feas_r = feasible_du[r]
        for prev_s, prev_cost in dp_states.items():
            for du in feas_r:
                ns = prev_s + du
                if ns + rem_min > target_offset or ns + rem_max < target_offset:
                    continue
                cand_cost = prev_cost + row_c[du]
                old_cost = nxt_states.get(ns)
                if old_cost is None or cand_cost < old_cost - 1e-12:
                    nxt_states[ns] = cand_cost
                    bp[ns] = du
        dp_states = nxt_states
        backptrs.append(bp)

    du_sol = [0] * world_size
    cur_s = target_offset
    for r in range(world_size - 1, -1, -1):
        du = backptrs[r][cur_s]
        du_sol[r] = du
        cur_s -= du
    return [u_min + du for du in du_sol]


def solve_discrete_tile_shards(
    S_pad: int,
    rank_rates: Sequence[float],
    cost_table: Mapping[int, float | tuple[float, float]] | None = None,
    *,
    min_m: int = _SEG1_MEASURED_LUT_MIN_M,
    max_m: int = _ASYM_SWIGLU_BANDED_THRESHOLD,
    align: int = _ASYM_ALIGN_ROWS,
    damping: float | None = None,
    scatter_us_per_row: float | None = None,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
    rank_offset_us: Sequence[float] | None = None,
    seg2_duty_scale: Sequence[float] | None = None,
    forbidden_m: Sequence[int] | set[int] | frozenset[int] | None = None,
) -> tuple[int, ...]:
    """Solve exact discrete minimax + scatter-aware token sharding for padded length ``S_pad``.

    Optimizes ``max_r (T_r(M_r) + rank_offset_us[r]) + scatter_grid_us(max_r M_r)`` over
    ``M_r % align == 0``, ``min_m <= M_r <= max_m``, ``sum(M_r) == S_pad`` in ``< 1 ms`` on CPU
    using the active GB200 Segment-1 cost LUT (or a caller-supplied ``cost_table`` mapping
    ``M -> us`` or ``M -> (compute_us, hbm_us)``).
    """
    world_size = len(rank_rates)
    if world_size <= 0:
        raise ValueError("rank_rates must be non-empty.")
    if any(float(r) <= 0.0 or not math.isfinite(float(r)) for r in rank_rates):
        raise ValueError(f"All rank_rates must be positive and finite, got {tuple(rank_rates)}.")
    eff_align = max(1, int(align))
    if int(S_pad) % eff_align != 0:
        raise ValueError(f"S_pad={S_pad} must be divisible by align={eff_align}.")
    if world_size == 1:
        return (int(S_pad),)

    eff_damping = (
        _env_float("H3_ASYM_SHARD_DAMPING", _ASYM_DEFAULT_DAMPING)
        if damping is None
        else float(damping)
    )
    eff_damping = max(0.0, min(1.0, eff_damping))
    eff_duty = (
        seg2_duty_scale
        if seg2_duty_scale is not None
        else _parse_env_float_tuple("H3_ASYM_SEG2_DUTY_SCALE", world_size)
    )
    scaled_rates = [
        float(r) * (float(eff_duty[idx]) if eff_duty is not None else 1.0)
        for idx, r in enumerate(rank_rates)
    ]
    mean_rate = sum(scaled_rates) / float(world_size)
    weights = [max(0.1, 1.0 + eff_damping * ((r / mean_rate) - 1.0)) for r in scaled_rates]

    eff_offsets = (
        rank_offset_us
        if rank_offset_us is not None
        else _parse_env_float_tuple("H3_ASYM_JOINT_SEG2_SKEW_US", world_size)
    )

    total_units = int(S_pad) // eff_align
    u_min = max(1, (int(min_m) + eff_align - 1) // eff_align)
    u_max = max(u_min, int(max_m) // eff_align)
    if world_size * u_min > total_units:
        u_min = max(1, total_units // world_size)
    if world_size * u_max < total_units:
        u_max = (total_units + world_size - 1) // world_size

    units = _solve_tile_aware_minimax_units(
        world_size=world_size,
        total_units=total_units,
        u_min=u_min,
        u_max=u_max,
        eff_align=eff_align,
        weights=weights,
        to_out_tile511_min_m=to_out_tile511_min_m,
        to_out_tile511_max_m=to_out_tile511_max_m,
        use_measured_lut=True if cost_table is None else None,
        seg1_cost_table=cost_table,
        scatter_us_per_row=scatter_us_per_row,
        rank_offset_us=eff_offsets,
        forbidden_m=forbidden_m,
    )
    return tuple(u * eff_align for u in units)


def compute_asymmetric_shard_rows(
    sequence_length: int,
    rates: Sequence[float],
    *,
    align: int | None = None,
    seq_pad_align: int | None = None,
    min_m: int | None = None,
    max_m: int | None = None,
    damping: float | None = None,
    min_spread: float | None = None,
    allow_uniform_fallback: bool = True,
    tile_aware: bool | None = None,
    ffn_down_cliff_penalty: float | None = None,
    ffn_down_cliff_min_m: int | None = None,
    ffn_down_cliff_max_m: int | None = None,
    ffn_down_cliff_m: Sequence[int] | set[int] | frozenset[int] | None = None,
    ffn_down_time_lut: Mapping[int, float] | None = None,
    to_out_tile511_min_m: int | None = None,
    to_out_tile511_max_m: int | None = None,
    use_measured_lut: bool | None = None,
    seg1_cost_table: Mapping[int, float | tuple[float, float]] | None = None,
    scatter_us_per_row: float | None = None,
    rank_offset_us: Sequence[float] | None = None,
    seg2_duty_scale: Sequence[float] | None = None,
    forbidden_m: Sequence[int] | set[int] | frozenset[int] | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Compute min-max optimal ``align``-aligned per-rank token counts ``M_0..M_{W-1}``.

    When ``tile_aware`` is enabled (default ``True`` via ``H3_ASYM_TILE_SOLVER=1``) and
    ``mean_rows >= 1024``, solves the exact discrete minimax + scatter-grid + min-total-cost
    problem over the active GB200 Segment-1 cost LUT (with optional joint Seg2 skew offsets
    ``rank_offset_us``, Seg2 head-allocation duty scaling ``seg2_duty_scale``, and cliff
    exclusion ``forbidden_m``) subject to ``M_r % align == 0``, ``min_m <= M_r <= max_m``,
    and ``sum(M_r) == S_padded``. Otherwise minimizes the linear makespan ``max_r (M_r / w_r)``.
    """
    world_size = len(rates)
    if world_size <= 0:
        raise ValueError("rates must be non-empty.")
    if world_size == 1:
        return sequence_length, (sequence_length,)
    if any(r <= 0.0 for r in rates):
        raise ValueError(f"All throughput rates must be positive, got {tuple(rates)}.")

    eff_damping = (
        _env_float("H3_ASYM_SHARD_DAMPING", _ASYM_DEFAULT_DAMPING)
        if damping is None
        else float(damping)
    )
    eff_damping = max(0.0, min(1.0, eff_damping))
    eff_min_spread = (
        _env_float("H3_ASYM_SHARD_MIN_SPREAD", _ASYM_DEFAULT_MIN_SPREAD)
        if min_spread is None
        else float(min_spread)
    )

    eff_duty = (
        seg2_duty_scale
        if seg2_duty_scale is not None
        else _parse_env_float_tuple("H3_ASYM_SEG2_DUTY_SCALE", world_size)
    )
    scaled_rates = [
        float(r) * (float(eff_duty[idx]) if eff_duty is not None else 1.0)
        for idx, r in enumerate(rates)
    ]
    mean_rate = sum(scaled_rates) / float(world_size)
    weights = [max(0.1, 1.0 + eff_damping * ((r / mean_rate) - 1.0)) for r in scaled_rates]

    eff_offsets = (
        rank_offset_us
        if rank_offset_us is not None
        else _parse_env_float_tuple("H3_ASYM_JOINT_SEG2_SKEW_US", world_size)
    )
    has_joint_offset = eff_offsets is not None and (max(eff_offsets) - min(eff_offsets)) > 1e-9
    if (
        allow_uniform_fallback
        and not has_joint_offset
        and (max(weights) / min(weights)) < eff_min_spread
    ):
        padded_u = sequence_length + _padding_to_multiple(sequence_length, world_size)
        rows_u = padded_u // world_size
        return padded_u, (rows_u,) * world_size

    eff_align = max(
        1,
        _env_int("H3_ASYM_SHARD_ALIGN", _ASYM_ALIGN_ROWS) if align is None else int(align),
    )
    raw_seq_pad_align = max(
        1,
        _env_int("H3_ASYM_SHARD_SEQ_PAD_ALIGN", _ASYM_SEQ_PAD_ALIGN)
        if seq_pad_align is None
        else int(seq_pad_align),
    )
    eff_seq_pad_align = math.lcm(raw_seq_pad_align, eff_align)
    padded_seq = sequence_length + _padding_to_multiple(sequence_length, eff_seq_pad_align)
    total_units = padded_seq // eff_align
    if total_units < world_size:
        padded_u = sequence_length + _padding_to_multiple(sequence_length, world_size)
        rows_u = padded_u // world_size
        return padded_u, (rows_u,) * world_size

    mean_rows = padded_seq / float(world_size)
    if min_m is None:
        env_min = os.environ.get("H3_ASYM_SHARD_MIN_M", "").strip()
        if env_min:
            eff_min_m = int(env_min)
        else:
            frac_min = int(mean_rows * _ASYM_DEFAULT_MIN_FRAC)
            aligned_min = ((frac_min + eff_align - 1) // eff_align) * eff_align
            eff_min_m = max(_ASYM_HARD_MIN_M, aligned_min)
            # Keep default lower bound inside the calibrated LUT window when mean_rows is in
            # the H3 VGX regime (~4600..4900) so no rank drops below measured LUT support.
            if (
                _SEG1_MEASURED_LUT_MIN_M < mean_rows < _ASYM_SWIGLU_BANDED_THRESHOLD
                and eff_min_m < _SEG1_MEASURED_LUT_MIN_M
                and world_size * (_SEG1_MEASURED_LUT_MIN_M // eff_align) <= total_units
            ):
                eff_min_m = _SEG1_MEASURED_LUT_MIN_M
    else:
        eff_min_m = int(min_m)

    if max_m is None:
        env_max = os.environ.get("H3_ASYM_SHARD_MAX_M", "").strip()
        if env_max:
            eff_max_m = int(env_max)
        else:
            frac_max = int(mean_rows * _ASYM_DEFAULT_MAX_FRAC)
            aligned_max = (frac_max // eff_align) * eff_align
            eff_max_m = min(_ASYM_HARD_MAX_M, aligned_max)
            # Keep every rank within the default 96 MiB ulysses_p2p_out slot (M <= 7021)
            # whenever feasible so asymmetric sharding never forces NCCL fallback.
            if mean_rows <= _ASYM_OUT_SLOT_MAX_M:
                out_slot_max = (_ASYM_OUT_SLOT_MAX_M // eff_align) * eff_align
                if (
                    out_slot_max >= eff_min_m
                    and world_size * (out_slot_max // eff_align) >= total_units
                ):
                    eff_max_m = min(eff_max_m, out_slot_max)
            # Default cap of 5056 (strictly < ffn_swiglu_cute_u8.BANDED_THRESHOLD = 5120) when
            # mean_rows < 5120: unlocks M=4880..5056 for fast ranks while eliminating any
            # banded=True CuTe-DSL JIT transition. Set H3_ASYM_SHARD_MAX_M=5120 (or 5248) to
            # explore larger M with a calibrated v8 LUT.
            if mean_rows < _ASYM_SWIGLU_BANDED_THRESHOLD:
                non_banded_max = (_ASYM_DEFAULT_NON_BANDED_MAX_M // eff_align) * eff_align
                if (
                    non_banded_max >= eff_min_m
                    and world_size * (non_banded_max // eff_align) >= total_units
                ):
                    eff_max_m = min(eff_max_m, non_banded_max)
            elif mean_rows <= _ASYM_QKV_FULL_M_MAX:
                full_m_max = (_ASYM_QKV_FULL_M_MAX // eff_align) * eff_align
                if (
                    full_m_max >= eff_min_m
                    and world_size * (full_m_max // eff_align) >= total_units
                ):
                    eff_max_m = min(eff_max_m, full_m_max)
    else:
        eff_max_m = int(max_m)

    u_min = max(1, (eff_min_m + eff_align - 1) // eff_align)
    u_max = max(u_min, eff_max_m // eff_align)
    if world_size * u_min > total_units:
        u_min = max(1, total_units // world_size)
    if world_size * u_max < total_units:
        u_max = (total_units + world_size - 1) // world_size

    use_tile_aware = (
        _env_bool("H3_ASYM_TILE_SOLVER", True) if tile_aware is None else bool(tile_aware)
    )
    span = u_max - u_min
    if use_tile_aware and mean_rows >= _ASYM_HARD_MIN_M and world_size * max(1, span) <= 4096:
        units = _solve_tile_aware_minimax_units(
            world_size=world_size,
            total_units=total_units,
            u_min=u_min,
            u_max=u_max,
            eff_align=eff_align,
            weights=weights,
            ffn_down_cliff_penalty=ffn_down_cliff_penalty,
            ffn_down_cliff_min_m=ffn_down_cliff_min_m,
            ffn_down_cliff_max_m=ffn_down_cliff_max_m,
            ffn_down_cliff_m=ffn_down_cliff_m,
            ffn_down_time_lut=ffn_down_time_lut,
            to_out_tile511_min_m=to_out_tile511_min_m,
            to_out_tile511_max_m=to_out_tile511_max_m,
            use_measured_lut=use_measured_lut,
            seg1_cost_table=seg1_cost_table,
            scatter_us_per_row=scatter_us_per_row,
            rank_offset_us=eff_offsets,
            forbidden_m=forbidden_m,
        )
    else:
        units = _solve_linear_minimax_units(
            world_size=world_size,
            total_units=total_units,
            u_min=u_min,
            u_max=u_max,
            weights=weights,
        )

    shard_rows = tuple(u * eff_align for u in units)
    return padded_seq, shard_rows


def _trimmed_mean(values: Sequence[float], trim_frac: float) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    ordered = sorted(values)
    k = int(n * max(0.0, min(0.4, trim_frac)))
    core = ordered[k : n - k] if (2 * k) < n else ordered
    return sum(core) / float(len(core))


class _HotCalibrationRecorder:
    """Zero-overhead-when-inactive CUDA event recorder for steady-state Segment-1 & Segment-2.

    Records unbarriered intra-step spans between Ulysses P2P barriers during the late steady-state
    steps of Request 0 (warmup):
      - Segment 1 (49 spans/step): ``post-OUT-barrier(b) -> pre-QKV-barrier(b+1)`` =
        ``to_out(b) + AdaLN2(b) + SwiGLU(b) + FFN_down(b) + AdaLN1(b+1) + QKV+P2P(b+1)``.
      - Segment 2 (50 spans/step): ``post-QKV-barrier(b) -> pre-OUT-barrier(b)`` =
        ``FMHA(b) + Out_P2P(b)``.
    Zero barrier wait time is included in either measurement.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        start_step: int,
        end_step: int,
        shard_rows: tuple[int, ...] | None,
        sequence_length: int | None,
        record_seg2: bool = True,
        block_stride: int = 1,
    ) -> None:
        self.device = device
        self.record_seg2 = bool(record_seg2)
        self.block_stride = max(1, int(block_stride))
        self.device_index = (
            device.index
            if device.index is not None
            else (
                torch.cuda.current_device()
                if device.type == "cuda" and torch.cuda.is_available()
                else 0
            )
        )
        self.start_step_idx = int(start_step)
        self.end_step_idx = int(end_step)
        self.shard_rows = tuple(int(r) for r in shard_rows) if shard_rows is not None else None
        self.sequence_length = int(sequence_length) if sequence_length is not None else None
        self._step_active = False
        self._block_counter = 0
        self._seg1_start: torch.cuda.Event | None = None
        self._seg2_start: torch.cuda.Event | None = None
        self.seg1_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.seg2_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def _matches_device(self, device: torch.device) -> bool:
        if device.type != "cuda":
            return False
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return idx == self.device_index

    def begin_step(self, step_idx: int) -> None:
        self._seg1_start = None
        self._seg2_start = None
        self._block_counter = 0
        self._step_active = self.start_step_idx <= int(step_idx) < self.end_step_idx

    def end_step(self) -> None:
        self._step_active = False
        self._seg1_start = None
        self._seg2_start = None

    def on_qkv_pre_barrier(self, device: torch.device) -> None:
        if (
            not self._step_active
            or self._seg1_start is None
            or not self._matches_device(device)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        try:
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record(torch.cuda.current_stream(device))
            self.seg1_pairs.append((self._seg1_start, ev_end))
        finally:
            self._seg1_start = None

    def on_qkv_post_barrier(self, device: torch.device) -> None:
        if (
            not self.record_seg2
            or not self._step_active
            or not self._matches_device(device)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        try:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_start.record(torch.cuda.current_stream(device))
            self._seg2_start = ev_start
        except Exception:  # noqa: BLE001
            self._seg2_start = None

    def on_out_pre_barrier(self, device: torch.device) -> None:
        if (
            not self.record_seg2
            or not self._step_active
            or self._seg2_start is None
            or not self._matches_device(device)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        try:
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record(torch.cuda.current_stream(device))
            self.seg2_pairs.append((self._seg2_start, ev_end))
        finally:
            self._seg2_start = None

    def on_out_post_barrier(self, device: torch.device) -> None:
        if (
            not self._step_active
            or not self._matches_device(device)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        block_idx = self._block_counter
        self._block_counter += 1
        if self.block_stride > 1 and (block_idx % self.block_stride) != 0:
            self._seg1_start = None
            return
        try:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_start.record(torch.cuda.current_stream(device))
            self._seg1_start = ev_start
        except Exception:  # noqa: BLE001
            self._seg1_start = None

    def summarize_ms(self, trim_frac: float) -> tuple[float, float, int, int]:
        seg1_vals: list[float] = []
        for ev_s, ev_e in self.seg1_pairs:
            dt = float(ev_s.elapsed_time(ev_e))
            if dt > 0.0 and math.isfinite(dt):
                seg1_vals.append(dt)
        seg2_vals: list[float] = []
        for ev_s, ev_e in self.seg2_pairs:
            dt = float(ev_s.elapsed_time(ev_e))
            if dt > 0.0 and math.isfinite(dt):
                seg2_vals.append(dt)
        self.seg1_pairs.clear()
        self.seg2_pairs.clear()
        return (
            _trimmed_mean(seg1_vals, trim_frac),
            _trimmed_mean(seg2_vals, trim_frac),
            len(seg1_vals),
            len(seg2_vals),
        )

    def summarize_ms_nonblocking(self, trim_frac: float) -> tuple[float, float, int, int]:
        seg1_vals: list[float] = []
        for ev_s, ev_e in self.seg1_pairs:
            try:
                if not (ev_s.query() and ev_e.query()):
                    continue
                dt = float(ev_s.elapsed_time(ev_e))
                if dt > 0.0 and math.isfinite(dt):
                    seg1_vals.append(dt)
            except Exception:  # noqa: BLE001
                continue
        seg2_vals: list[float] = []
        for ev_s, ev_e in self.seg2_pairs:
            try:
                if not (ev_s.query() and ev_e.query()):
                    continue
                dt = float(ev_s.elapsed_time(ev_e))
                if dt > 0.0 and math.isfinite(dt):
                    seg2_vals.append(dt)
            except Exception:  # noqa: BLE001
                continue
        self.seg1_pairs.clear()
        self.seg2_pairs.clear()
        return (
            _trimmed_mean(seg1_vals, trim_frac),
            _trimmed_mean(seg2_vals, trim_frac),
            len(seg1_vals),
            len(seg2_vals),
        )


def _maybe_prewarm_swiglu_banded(device: torch.device, shard_rows: Sequence[int]) -> None:
    """Pre-compile ``ffn_swiglu_cute_u8`` ``banded=True`` once before measured prompts if M >= 5120."""
    if (
        not shard_rows
        or max(int(r) for r in shard_rows) < _ASYM_SWIGLU_BANDED_THRESHOLD
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if dev_idx in _PREWARMED_SWIGLU_BANDED_DEVICES:
        return
    try:
        from ..kernels import ffn_swiglu_cute_u8

        ffn_swiglu_cute_u8._get_compiled(device, True)
        _PREWARMED_SWIGLU_BANDED_DEVICES.add(dev_idx)
    except Exception:  # noqa: BLE001
        pass


def _maybe_prewarm_asymmetric_gemms(
    device: torch.device,
    m_values: Sequence[int],
    *,
    rank: int = 0,
) -> tuple[int, ...]:
    """Pre-load cuBLASLt BF16 (``down_proj``/``out_proj``) & FP32/TF32 (``proj_out``/``proj_in``) cubins for locked
    ``M_r``.
    """
    if (
        not _env_bool("H3_ASYM_SHARD_PREWARM_GEMMS", True)
        or not m_values
        or device is None
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return ()

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    to_warm = sorted(
        {
            int(m)
            for m in m_values
            if _ASYM_HARD_MIN_M <= int(m) <= _ASYM_HARD_MAX_M
            and (dev_idx, int(m)) not in _PREWARMED_ASYM_GEMM_SHAPES
        }
    )
    if not to_warm:
        return ()

    max_m = max(to_warm)
    warmed: list[int] = []
    try:
        import torch.nn.functional as F

        from ..kernels.cublaslt_pinned_bf16 import cublaslt_pinned_bf16_linear

        with torch.no_grad(), torch.cuda.device(device):
            # 1. BF16 Seg-1 projections: down_proj (14336 -> 5376) & out_proj (7168 -> 5376).
            x_bf16 = torch.zeros((max_m, _ASYM_CAL_FFN_INTER), dtype=torch.bfloat16, device=device)
            w_bf16 = torch.zeros(
                (_ASYM_CAL_K, _ASYM_CAL_FFN_INTER), dtype=torch.bfloat16, device=device
            )
            x_out_flat = x_bf16.view(-1)
            w_out = w_bf16.view(-1)[: _ASYM_CAL_K * _ASYM_CAL_OUT_K].view(
                _ASYM_CAL_K, _ASYM_CAL_OUT_K
            )
            for m in to_warm:
                _ = cublaslt_pinned_bf16_linear(x_bf16[:m], w_bf16)
                x_out_m = x_out_flat[: m * _ASYM_CAL_OUT_K].view(m, _ASYM_CAL_OUT_K)
                _ = cublaslt_pinned_bf16_linear(x_out_m, w_out)
            del x_out_flat, w_out, x_bf16, w_bf16

            # 2. FP32/TF32 video input & final output projections:
            #    proj_out: (1, m, 5376 -> 96) + bias, proj_in: (1, m, 96 -> 5376) + bias.
            x_fp32 = torch.zeros((1, max_m, _ASYM_CAL_K), dtype=torch.float32, device=device)
            w_out_fp32 = torch.zeros(
                (_ASYM_PROJ_OUT_DIM, _ASYM_CAL_K), dtype=torch.float32, device=device
            )
            b_out_fp32 = torch.zeros((_ASYM_PROJ_OUT_DIM,), dtype=torch.float32, device=device)
            x_in_fp32 = torch.zeros(
                (1, max_m, _ASYM_PROJ_OUT_DIM), dtype=torch.float32, device=device
            )
            w_in_fp32 = torch.zeros(
                (_ASYM_CAL_K, _ASYM_PROJ_OUT_DIM), dtype=torch.float32, device=device
            )
            b_in_fp32 = torch.zeros((_ASYM_CAL_K,), dtype=torch.float32, device=device)
            for m in to_warm:
                _ = F.linear(x_fp32[:, :m, :], w_out_fp32, b_out_fp32)
                _ = F.linear(x_in_fp32[:, :m, :], w_in_fp32, b_in_fp32)
            del x_fp32, w_out_fp32, b_out_fp32, x_in_fp32, w_in_fp32, b_in_fp32

        for m in to_warm:
            _PREWARMED_ASYM_GEMM_SHAPES.add((dev_idx, m))
            warmed.append(m)
        if rank == 0:
            logger.info(
                f"H3AsymShard[dev={dev_idx}]: prewarmed cuBLASLt BF16+FP32 GEMMs for locked M={warmed}."
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"H3AsymShard[dev={dev_idx}][rank={rank}]: asymmetric GEMM prewarm failed for M={to_warm}: {exc}"
        )
    return tuple(warmed)


def calibrate_powercap_gemm_rates(
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    group_name: str | None = None,
    force: bool = False,
) -> tuple[float, ...]:
    """Measure steady-state simultaneous 100%-duty SwPowerCap throughput rates at reference M=4608."""
    world_size = dist.get_world_size(group)
    if world_size <= 1:
        return (1.0,)
    cache_key = group_name or f"pg_{id(group)}"
    if not force:
        cached = _CALIBRATED_RATES.get(cache_key)
        if cached is not None and len(cached) == world_size:
            return cached

    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return (1.0,) * world_size

    m = _env_int("H3_ASYM_SHARD_CAL_M", _ASYM_CAL_M)
    n = _env_int("H3_ASYM_SHARD_CAL_N", _ASYM_CAL_N)
    k = _env_int("H3_ASYM_SHARD_CAL_K", _ASYM_CAL_K)
    workload = (
        os.environ.get("H3_ASYM_SHARD_CAL_WORKLOAD", _ASYM_CAL_WORKLOAD).strip().lower()
        or _ASYM_CAL_WORKLOAD
    )
    if workload not in ("seg1_chain", "qkv"):
        workload = _ASYM_CAL_WORKLOAD

    warm_s = max(0.05, _env_float("H3_ASYM_SHARD_CAL_WARM_S", _ASYM_CAL_WARM_S))
    meas_s = max(0.05, _env_float("H3_ASYM_SHARD_CAL_MEAS_S", _ASYM_CAL_MEAS_S))
    tail_s = max(0.0, _env_float("H3_ASYM_SHARD_CAL_TAIL_S", _ASYM_CAL_TAIL_S))
    raw_warm_iters = os.environ.get("H3_ASYM_SHARD_CAL_WARM_ITERS", "").strip()
    raw_meas_iters = os.environ.get("H3_ASYM_SHARD_CAL_MEAS_ITERS", "").strip()
    raw_tail_iters = os.environ.get("H3_ASYM_SHARD_CAL_TAIL_ITERS", "").strip()

    rank = dist.get_rank(group)
    with torch.cuda.device(device), torch.inference_mode():
        gen = torch.Generator(device=device)
        gen.manual_seed(12345)

        if workload == "seg1_chain":
            ffn_inter = _ASYM_CAL_FFN_INTER
            n_ffn_gu = 2 * ffn_inter
            k_out = _ASYM_CAL_OUT_K
            x_buf = torch.empty(
                (m * max(k, ffn_inter, k_out),), dtype=torch.bfloat16, device=device
            ).normal_(0.0, 0.02, generator=gen)
            w_buf = torch.empty(
                (k * max(n, n_ffn_gu, ffn_inter, k_out),), dtype=torch.bfloat16, device=device
            ).normal_(0.0, 0.02, generator=gen)
            y_buf = torch.empty((m * max(n, n_ffn_gu, k),), dtype=torch.bfloat16, device=device)
            gemm_ops = (
                (
                    x_buf[: m * k].view(m, k),
                    w_buf[: k * n].view(k, n),
                    y_buf[: m * n].view(m, n),
                ),
                (
                    x_buf[: m * k].view(m, k),
                    w_buf[: k * n_ffn_gu].view(k, n_ffn_gu),
                    y_buf[: m * n_ffn_gu].view(m, n_ffn_gu),
                ),
                (
                    x_buf[: m * ffn_inter].view(m, ffn_inter),
                    w_buf[: ffn_inter * k].view(ffn_inter, k),
                    y_buf[: m * k].view(m, k),
                ),
                (
                    x_buf[: m * k_out].view(m, k_out),
                    w_buf[: k_out * k].view(k_out, k),
                    y_buf[: m * k].view(m, k),
                ),
            )
            pilot_iters = _ASYM_CAL_PILOT_ITERS_SEG1
        else:
            a = torch.empty((m, k), dtype=torch.bfloat16, device=device).normal_(
                0.0, 0.02, generator=gen
            )
            b = torch.empty((k, n), dtype=torch.bfloat16, device=device).normal_(
                0.0, 0.02, generator=gen
            )
            c = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            gemm_ops = ((a, b, c),)
            pilot_iters = _ASYM_CAL_PILOT_ITERS_QKV

        for op_a, op_b, op_c in gemm_ops:
            torch.mm(op_a, op_b, out=op_c)
        torch.cuda.synchronize(device)

        if raw_warm_iters and raw_meas_iters:
            warm_iters = max(1, int(raw_warm_iters))
            meas_iters = max(1, int(raw_meas_iters))
            tail_iters = max(0, int(raw_tail_iters)) if raw_tail_iters else _ASYM_CAL_TAIL_ITERS
        else:
            ev_p0 = torch.cuda.Event(enable_timing=True)
            ev_p1 = torch.cuda.Event(enable_timing=True)
            ev_p0.record()
            for _ in range(pilot_iters):
                for op_a, op_b, op_c in gemm_ops:
                    torch.mm(op_a, op_b, out=op_c)
            ev_p1.record()
            torch.cuda.synchronize(device)
            pilot_ms = torch.tensor(
                [max(float(ev_p0.elapsed_time(ev_p1)), 1e-3)], dtype=torch.float64, device=device
            )
            dist.all_reduce(pilot_ms, op=dist.ReduceOp.MAX, group=group)
            sec_per_iter = max((float(pilot_ms.item()) / 1000.0) / float(pilot_iters), 1e-6)
            warm_iters = (
                max(1, int(raw_warm_iters))
                if raw_warm_iters
                else max(1, int(round(warm_s / sec_per_iter)))
            )
            meas_iters = (
                max(1, int(raw_meas_iters))
                if raw_meas_iters
                else max(1, int(round(meas_s / sec_per_iter)))
            )
            tail_iters = (
                max(0, int(raw_tail_iters))
                if raw_tail_iters
                else (max(1, int(round(tail_s / sec_per_iter))) if tail_s > 0.0 else 0)
            )

        dist.barrier(group=group)

        for _ in range(warm_iters):
            for op_a, op_b, op_c in gemm_ops:
                torch.mm(op_a, op_b, out=op_c)

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(meas_iters):
            for op_a, op_b, op_c in gemm_ops:
                torch.mm(op_a, op_b, out=op_c)
        ev_end.record()

        for _ in range(tail_iters):
            for op_a, op_b, op_c in gemm_ops:
                torch.mm(op_a, op_b, out=op_c)

        torch.cuda.synchronize(device)
        elapsed_ms = float(ev_start.elapsed_time(ev_end))
        del gemm_ops
        if workload == "seg1_chain":
            del x_buf, w_buf, y_buf
        else:
            del a, b, c

    local_ms = torch.tensor([max(elapsed_ms, 1e-6)], dtype=torch.float64, device=device)
    all_ms = [torch.empty_like(local_ms) for _ in range(world_size)]
    dist.all_gather(all_ms, local_ms, group=group)
    times_ms = tuple(float(t.item()) for t in all_ms)
    rates = tuple(1.0 / t for t in times_ms)
    _CALIBRATED_RATES[cache_key] = rates
    if rank == 0:
        mean_r = sum(rates) / float(world_size)
        rel = [round(r / mean_r, 4) for r in rates]
        ms_fmt = [round(t, 2) for t in times_ms]
        logger.info(
            f"H3AsymShard[{cache_key}]: calibrated {world_size} ranks "
            f"(workload={workload}, ref_M={m}, warm={warm_iters}, meas={meas_iters}, "
            f"tail={tail_iters}, times_ms={ms_fmt}, rel_rates={rel})."
        )
    return rates


def _tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return t._version
    except RuntimeError:
        return None


class H3SequenceSharder:
    """Partition padded H3 rows for the token refiner and DiT."""

    def __init__(
        self,
        mapping: "VisualGenMapping | None",
        *,
        num_attention_heads: int,
        allow_asymmetric: bool = False,
    ):
        self.allow_asymmetric = bool(allow_asymmetric)
        self._last_shard_rows: dict[int, tuple[int, ...]] = {}
        self._in_startup_warmup = False
        self._active_hot_recorder: _HotCalibrationRecorder | None = None
        self._active_warmup_cal: bool = False
        self._active_closed_loop_cal: bool = False
        self._closed_loop_need_shard: bool = False
        self._closed_loop_need_fmha: bool = False
        self._closed_loop_seq_len: int | None = None
        self._warmup_cal_need_shard: bool = False
        self._warmup_cal_need_fmha: bool = False
        if mapping is None:
            self.size, self.rank, self.group, self.group_name = 1, 0, None, None
            return
        self.size, self.rank, self.group = mapping.seq_size, mapping.seq_rank, mapping.seq_group()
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

    def _cache_key(self) -> str:
        if self.group_name:
            return self.group_name
        return f"pg_{id(self.group)}" if self.group is not None else "default"

    @contextmanager
    def startup_warmup_context(self) -> Iterator[None]:
        """Mark cold startup warmup so real-denoise WARMUP calibration waits for Request 0."""
        prev = self._in_startup_warmup
        self._in_startup_warmup = True
        try:
            yield
        finally:
            self._in_startup_warmup = prev

    def is_warmup_calibrated(self) -> bool:
        """Return True if zero-feedback uniform-work WARMUP calibration has locked for this group."""
        return self._cache_key() in _WARMUP_CALIBRATED_GROUPS

    def is_hot_calibrated(self) -> bool:
        """Return True if hot steady-state Segment-1 calibration has completed for this group."""
        return self._cache_key() in _HOT_CALIBRATED_GROUPS

    def begin_warmup_calibration_request(
        self,
        *,
        num_steps: int,
        shard_rows: tuple[int, ...] | None,
        device: torch.device,
        sequence_length: int | None = None,
        force: bool = False,
    ) -> bool:
        """Arm unified zero-feedback uniform-work Request-0 WARMUP calibration if due."""
        self.abort_hot_calibration_request()
        if self.size <= 1 or self.group is None or not warmup_cal_enabled():
            return False
        if not force and self._in_startup_warmup:
            return False
        if (
            not force
            and sequence_length is not None
            and int(sequence_length) < self.size * _ASYM_MIN_MEAN_ROWS
        ):
            return False
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        min_steps = max(1, _env_int("H3_WARMUP_CAL_MIN_STEPS", _WARMUP_CAL_DEFAULT_MIN_STEPS))
        if not force and int(num_steps) < min_steps:
            return False
        if int(num_steps) <= 0:
            return False

        cache_key = self._cache_key()
        need_shard = (
            self.allow_asymmetric
            and _env_bool("H3_ASYM_SHARD_ENABLE", get_target_policy().default_asym_shard)
            and _parse_env_shard_override(self.size) is None
            and (force or not self.is_warmup_calibrated())
        )
        need_fmha = (
            fmha_delegation_enabled()
            and fmha_delegation_warmup_cal_enabled()
            and (not pr24441_2cta_attn_enabled() or dit_attn_2cta_delegation_enabled())
            and (force or not is_fmha_warmup_calibrated(self.group, group_name=cache_key))
        )
        if not (need_shard or need_fmha):
            return False

        start_step, end_step = compute_warmup_cal_window(int(num_steps))
        rec = _HotCalibrationRecorder(
            device=device,
            start_step=start_step,
            end_step=end_step,
            shard_rows=shard_rows,
            sequence_length=sequence_length,
        )
        self._active_hot_recorder = rec
        self._active_warmup_cal = True
        self._warmup_cal_need_shard = need_shard
        self._warmup_cal_need_fmha = need_fmha
        set_hot_timing_recorder(rec)
        if need_fmha:
            arm_warmup_fmha_recorder(
                self.group,
                device,
                start_step=start_step,
                end_step=end_step,
                group_name=cache_key,
            )
        return True

    def begin_hot_calibration_request(
        self,
        *,
        num_steps: int,
        shard_rows: tuple[int, ...] | None,
        device: torch.device,
        sequence_length: int | None = None,
        force: bool = False,
    ) -> bool:
        """Arm Request-0 calibration: prefers V7c uniform-work WARMUP cal, else legacy hot cal.

        When ``H3_R5_CLOSED_LOOP_SHARD=1``, also arms lightweight tail-window Seg1 timing
        on post-warmup requests so residual rank skew is closed in 1-2 requests.
        """
        any_closed_loop = closed_loop_shard_enabled() or closed_loop_fmha_enabled()
        if warmup_cal_enabled():
            if not any_closed_loop or not self.is_warmup_calibrated():
                return self.begin_warmup_calibration_request(
                    num_steps=num_steps,
                    shard_rows=shard_rows,
                    device=device,
                    sequence_length=sequence_length,
                    force=force,
                )
            return self._begin_closed_loop_calibration_request(
                num_steps=num_steps,
                shard_rows=shard_rows,
                device=device,
                sequence_length=sequence_length,
                force=force,
            )
        if any_closed_loop:
            return self._begin_closed_loop_calibration_request(
                num_steps=num_steps,
                shard_rows=shard_rows,
                device=device,
                sequence_length=sequence_length,
                force=force,
            )
        self.abort_hot_calibration_request()
        if (
            self.size <= 1
            or not self.allow_asymmetric
            or self.group is None
            or not _env_bool("H3_ASYM_SHARD_ENABLE", get_target_policy().default_asym_shard)
            or not _env_bool("H3_ASYM_HOT_CAL", False)
            or _parse_env_shard_override(self.size) is not None
        ):
            return False
        if not force and (self._in_startup_warmup or self.is_hot_calibrated()):
            return False
        if (
            not force
            and sequence_length is not None
            and int(sequence_length) < self.size * _ASYM_MIN_MEAN_ROWS
        ):
            return False
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        min_steps = max(1, _env_int("H3_ASYM_HOT_MIN_STEPS", _ASYM_HOT_DEFAULT_MIN_STEPS))
        if not force and int(num_steps) < min_steps:
            return False
        if int(num_steps) <= 0:
            return False

        window_cfg = max(1, _env_int("H3_ASYM_HOT_WINDOW_STEPS", _ASYM_HOT_DEFAULT_WINDOW_STEPS))
        if int(num_steps) == 1:
            start_step = 0
        else:
            window = min(window_cfg, max(1, int(num_steps) // 2))
            start_step = max(0, int(num_steps) - window)

        rec = _HotCalibrationRecorder(
            device=device,
            start_step=start_step,
            end_step=int(num_steps),
            shard_rows=shard_rows,
            sequence_length=sequence_length,
        )
        self._active_hot_recorder = rec
        self._active_warmup_cal = False
        set_hot_timing_recorder(rec)
        return True

    def begin_hot_calibration_step(self, step_idx: int) -> None:
        rec = self._active_hot_recorder
        if rec is not None:
            if rec.shard_rows is None and rec.sequence_length is not None:
                last = self._last_shard_rows.get(rec.sequence_length)
                if last is not None:
                    rec.shard_rows = last
            rec.begin_step(step_idx)
        if self._active_warmup_cal and self._warmup_cal_need_fmha:
            begin_warmup_fmha_step(step_idx)
        elif self._active_closed_loop_cal and self._closed_loop_need_fmha:
            begin_closed_loop_fmha_step(step_idx)

    def end_hot_calibration_step(self) -> None:
        rec = self._active_hot_recorder
        if rec is not None:
            if rec.shard_rows is None and rec.sequence_length is not None:
                last = self._last_shard_rows.get(rec.sequence_length)
                if last is not None:
                    rec.shard_rows = last
            rec.end_step()
        if self._active_warmup_cal and self._warmup_cal_need_fmha:
            end_warmup_fmha_step()
        elif self._active_closed_loop_cal and self._closed_loop_need_fmha:
            end_closed_loop_fmha_step()

    def maybe_lock_warmup_calibration_after_step(
        self,
        step_idx: int,
        *,
        device: torch.device,
    ) -> bool:
        """Lock zero-feedback WARMUP calibration immediately after ``end_step - 1`` (Step 44)."""
        rec = self._active_hot_recorder
        if rec is None or not self._active_warmup_cal:
            return False
        if int(step_idx) != rec.end_step_idx - 1:
            return False
        self.finalize_warmup_calibration_request(device=device)
        return True

    def _begin_closed_loop_calibration_request(
        self,
        *,
        num_steps: int,
        shard_rows: tuple[int, ...] | None,
        device: torch.device,
        sequence_length: int | None = None,
        force: bool = False,
    ) -> bool:
        """Arm strided steady-state Seg1 and direct-FMHA telemetry for closed-loop balancing."""
        self.abort_hot_calibration_request()
        if self.size <= 1 or self.group is None:
            return False
        if not force and self._in_startup_warmup:
            return False
        if (
            not force
            and sequence_length is not None
            and int(sequence_length) < self.size * _ASYM_MIN_MEAN_ROWS
        ):
            return False
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        n_steps = int(num_steps)
        if n_steps <= 0:
            return False

        cache_key = self._cache_key()
        need_shard = (
            closed_loop_shard_enabled()
            and self.allow_asymmetric
            and _env_bool("H3_ASYM_SHARD_ENABLE", get_target_policy().default_asym_shard)
            and _parse_env_shard_override(self.size) is None
            and (
                force
                or (
                    cache_key not in _CLOSED_LOOP_LOCKED_GROUPS
                    and _CLOSED_LOOP_ITERS_DONE.get(cache_key, 0) < closed_loop_max_iters()
                )
            )
        )
        need_fmha = (
            closed_loop_fmha_enabled()
            and (fmha_delegation_enabled() or dit_attn_2cta_delegation_enabled())
            and (
                force
                or (
                    cache_key not in _CLOSED_LOOP_FMHA_LOCKED_GROUPS
                    and _CLOSED_LOOP_FMHA_ITERS_DONE.get(cache_key, 0)
                    < closed_loop_fmha_max_iters()
                )
            )
        )
        if not need_shard and not need_fmha:
            return False

        if n_steps == 1:
            start_step, end_step, stride = 0, 1, 1
        elif n_steps < 8:
            start_step = min(1, n_steps - 1)
            end_step = n_steps
            stride = 1
        else:
            start_step = min(closed_loop_start_step(), max(1, n_steps // 2))
            end_step = n_steps
            stride = closed_loop_block_stride()

        if need_fmha:
            need_fmha = arm_closed_loop_fmha_recorder(
                self.group,
                device,
                start_step=start_step,
                end_step=end_step,
                block_stride=stride,
                group_name=cache_key,
            )
        if not need_shard and not need_fmha:
            return False

        if need_shard:
            eff_rows = shard_rows
            if eff_rows is None and sequence_length is not None:
                eff_rows = self._last_shard_rows.get(int(sequence_length))
            rec = _HotCalibrationRecorder(
                device=device,
                start_step=start_step,
                end_step=end_step,
                shard_rows=eff_rows,
                sequence_length=sequence_length,
                record_seg2=False,
                block_stride=stride,
            )
            self._active_hot_recorder = rec
            set_hot_timing_recorder(rec)
        else:
            self._active_hot_recorder = None
            set_hot_timing_recorder(None)

        self._active_warmup_cal = False
        self._active_closed_loop_cal = True
        self._closed_loop_need_shard = need_shard
        self._closed_loop_need_fmha = need_fmha
        self._closed_loop_seq_len = int(sequence_length) if sequence_length is not None else None
        return True

    def abort_hot_calibration_request(self) -> None:
        was_warmup = self._active_warmup_cal
        was_closed_loop = self._active_closed_loop_cal
        self._active_closed_loop_cal = False
        self._closed_loop_need_shard = False
        self._closed_loop_need_fmha = False
        self._closed_loop_seq_len = None
        if self._active_hot_recorder is not None:
            self._active_hot_recorder.end_step()
            self._active_hot_recorder = None
        if was_warmup:
            disarm_warmup_fmha_recorder()
        elif was_closed_loop:
            disarm_closed_loop_fmha_recorder()
        self._active_warmup_cal = False
        self._warmup_cal_need_shard = False
        self._warmup_cal_need_fmha = False
        set_hot_timing_recorder(None)

    def _apply_warmup_calibration_stats(
        self,
        *,
        shard_rows: tuple[int, ...] | None,
        sequence_length: int | None,
        start_step_idx: int,
        end_step_idx: int,
        stats_cpu: Sequence[Sequence[float]],
        device: torch.device | None = None,
        need_shard: bool = True,
        need_fmha: bool = True,
        min_samples: int | None = None,
        fmha_blend: float | None = None,
        powercap_alpha: float | None = None,
    ) -> tuple[float, ...] | None:
        """Apply all-gathered uniform-work WARMUP statistics to lock sharder & FMHA caches."""
        cache_key = self._cache_key()
        eff_min_samples = (
            max(1, _env_int("H3_WARMUP_CAL_MIN_SAMPLES", _WARMUP_CAL_DEFAULT_MIN_SAMPLES))
            if min_samples is None
            else max(1, int(min_samples))
        )
        eff_alpha = (
            fmha_delegation_warmup_cal_powercap_alpha()
            if powercap_alpha is None
            else max(0.0, min(0.75, float(powercap_alpha)))
        )
        seg1_all = [float(row[0]) for row in stats_cpu]
        seg2_all = [float(row[1]) for row in stats_cpu]
        fmha_all = [float(row[2]) for row in stats_cpu]
        n1_all = [int(round(float(row[3]))) for row in stats_cpu]
        n2_all = [int(round(float(row[4]))) for row in stats_cpu]
        nf_all = [int(round(float(row[5]))) for row in stats_cpu]

        valid_fmha = (
            all(n >= eff_min_samples for n in nf_all)
            and all(t > 0.0 and math.isfinite(t) for t in fmha_all)
            and (max(fmha_all) / min(fmha_all)) <= 2.0
        )
        valid_s2 = (
            all(n >= eff_min_samples for n in n2_all)
            and all(t > 0.0 and math.isfinite(t) for t in seg2_all)
            and (max(seg2_all) / min(seg2_all)) <= 2.0
        )

        locked_fmha_ms: tuple[float, ...] | None = None
        if need_fmha:
            if valid_fmha:
                locked_fmha_ms = lock_warmup_calibrated_fmha_times(
                    group_name=cache_key,
                    world_size=self.size,
                    rank=self.rank,
                    fmha_ms=fmha_all,
                    includes_out_scatter=False,
                    powercap_alpha=eff_alpha,
                )
            elif valid_s2:
                locked_fmha_ms = lock_warmup_calibrated_fmha_times(
                    group_name=cache_key,
                    world_size=self.size,
                    rank=self.rank,
                    fmha_ms=seg2_all,
                    includes_out_scatter=True,
                    powercap_alpha=eff_alpha,
                )
            else:
                mark_fmha_warmup_calibrated_skipped(cache_key, self.size)
                if self.rank == 0:
                    logger.info(
                        f"H3FmhaDelegation[{cache_key}]: warmup uniform-work calibration skipped "
                        f"(fmha_samples={nf_all}, seg2_samples={n2_all}, min={eff_min_samples})."
                    )
            if locked_fmha_ms is not None and sequence_length is not None:
                try:
                    prewarm_fmha_delegation_for_locked_group(
                        group_name=cache_key,
                        world_size=self.size,
                        rank=self.rank,
                        valid_seq_len=int(sequence_length),
                        device=device,
                    )
                except Exception:  # noqa: BLE001
                    pass

        if not need_shard:
            return _CALIBRATED_RATES.get(cache_key)

        _WARMUP_CALIBRATED_GROUPS.add(cache_key)
        _HOT_CALIBRATED_GROUPS.add(cache_key)

        valid_s1 = (
            shard_rows is not None
            and len(shard_rows) == self.size
            and all(n >= eff_min_samples for n in n1_all)
            and all(t > 0.0 and math.isfinite(t) for t in seg1_all)
            and (max(seg1_all) / min(seg1_all)) <= 2.0
        )
        if not valid_s1:
            _CALIBRATED_RATES.setdefault(cache_key, tuple(1.0 for _ in range(self.size)))
            if self.rank == 0:
                logger.info(
                    f"H3AsymShard[{cache_key}]: warmup uniform-work calibration skipped "
                    f"(samples={n1_all}, min_samples={eff_min_samples}); locking uniform fallback."
                )
            return _CALIBRATED_RATES.get(cache_key)

        assert shard_rows is not None
        eff_blend = (
            _env_float("H3_WARMUP_CAL_FMHA_BLEND", _WARMUP_CAL_DEFAULT_FMHA_BLEND)
            if fmha_blend is None
            else float(fmha_blend)
        )
        if powercap_alpha is not None:
            seg1_alpha = eff_alpha
        elif closed_loop_shard_enabled():
            seg1_alpha = closed_loop_powercap_alpha_seg1()
        else:
            seg1_alpha = max(
                0.0,
                min(0.75, _env_float("H3_SEG1_WARMUP_CAL_POWERCAP_ALPHA", 0.60)),
            )
        seg1_eq = deamplify_powercap_uniform_times(seg1_all, alpha=seg1_alpha)
        # Deamplify FMHA/Seg2 at seg1_alpha for the Seg1 rate blend so eff_blend stabilizes
        # rank ordering (e.g. preventing warmup r5>r1 flips) without altering effective seg1_alpha
        # or touching FMHA delegation's own locked_fmha_ms (deamplified at fmha_alpha=eff_alpha).
        fmha_for_seg1 = (
            deamplify_powercap_uniform_times(fmha_all, alpha=seg1_alpha)
            if valid_fmha
            else (
                deamplify_powercap_uniform_times(seg2_all, alpha=seg1_alpha) if valid_s2 else None
            )
        )
        final_rates = infer_hot_rank_rates_from_timings(
            shard_rows,
            seg1_eq,
            fmha_for_seg1,
            fmha_blend=eff_blend,
        )
        _CALIBRATED_RATES[cache_key] = final_rates
        _invalidate_group_partition_cache(cache_key)
        if closed_loop_shard_enabled():
            record_closed_loop_warmup_init(cache_key, shard_rows, seg1_all, final_rates)

        if device is not None and device.type == "cuda" and sequence_length is not None:
            try:
                base_seq = int(sequence_length)
                joint_offsets = get_joint_seg2_skew_us(cache_key, self.size)
                duty_scale = get_seg2_duty_scale(cache_key, self.size)
                all_future_rows: list[int] = []
                local_m_vals: list[int] = []
                for delta in range(-160, 48, 16):
                    cand_seq = base_seq + delta
                    if cand_seq < self.size * _ASYM_MIN_MEAN_ROWS:
                        continue
                    _, f_rows = compute_asymmetric_shard_rows(
                        cand_seq,
                        final_rates,
                        rank_offset_us=joint_offsets,
                        seg2_duty_scale=duty_scale,
                    )
                    for row_val in f_rows:
                        row_int = int(row_val)
                        for neighbor_m in (row_int - 16, row_int, row_int + 16):
                            if _ASYM_HARD_MIN_M <= neighbor_m <= _ASYM_HARD_MAX_M:
                                all_future_rows.append(neighbor_m)
                    if 0 <= self.rank < len(f_rows):
                        local_row = int(f_rows[self.rank])
                        for neighbor_m in (local_row - 16, local_row, local_row + 16):
                            if _ASYM_HARD_MIN_M <= neighbor_m <= _ASYM_HARD_MAX_M:
                                local_m_vals.append(neighbor_m)
                if _env_bool(
                    "H3_R5_CLOSED_LOOP_STEP44_PREWARM_ALL",
                    get_target_policy().default_step44_prewarm_all,
                ):
                    local_m_vals.extend(_CANONICAL_PINNED_M_PREWARM)
                _maybe_prewarm_swiglu_banded(device, all_future_rows)
                _maybe_prewarm_asymmetric_gemms(device, local_m_vals, rank=self.rank)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    f"H3AsymShard[{cache_key}][rank={self.rank}]: Step-44 asymmetric prewarm failed: {exc}"
                )

        if self.rank == 0:
            s1_fmt = [round(t, 4) for t in seg1_all]
            fmha_fmt = [round(t, 4) for t in fmha_all] if valid_fmha else []
            s2_fmt = [round(t, 4) for t in seg2_all] if valid_s2 else []
            rel_fmt = [round(r, 4) for r in final_rates]
            logger.info(
                f"H3AsymShard[{cache_key}]: warmup uniform-work calibrated & locked "
                f"(steps={start_step_idx}..{end_step_idx - 1}, seg1_alpha={seg1_alpha:.2f}, "
                f"fmha_alpha={eff_alpha:.2f}, fmha_blend={eff_blend:.2f}, "
                f"seg1_n={min(n1_all)}, fmha_n={min(nf_all) if nf_all else 0}, "
                f"unif_M={list(shard_rows)}, seg1_ms={s1_fmt}, fmha_ms={fmha_fmt}, "
                f"seg2_ms={s2_fmt}, locked_rel={rel_fmt})."
            )
        return final_rates

    def finalize_warmup_calibration_request(
        self,
        *,
        device: torch.device,
        min_samples: int | None = None,
    ) -> tuple[float, ...] | None:
        """All-gather uniform-work WARMUP timings once at Step 44 and lock sharder + FMHA caches."""
        rec = self._active_hot_recorder
        need_shard = self._warmup_cal_need_shard
        need_fmha = self._warmup_cal_need_fmha
        self._active_hot_recorder = None
        self._active_warmup_cal = False
        self._warmup_cal_need_shard = False
        self._warmup_cal_need_fmha = False
        try:
            set_hot_timing_recorder(None)
            if rec is None or self.group is None:
                disarm_warmup_fmha_recorder()
                return None
            rec.end_step()
            torch.cuda.current_stream(device).synchronize()
            trim_frac = _env_float("H3_WARMUP_CAL_TRIM_FRAC", _WARMUP_CAL_DEFAULT_TRIM_FRAC)
            seg1_ms, seg2_ms, n_seg1, n_seg2 = rec.summarize_ms(trim_frac)
            fmha_ms, n_fmha = summarize_warmup_fmha_ms(trim_frac) if need_fmha else (0.0, 0)

            local_stats = torch.tensor(
                [seg1_ms, seg2_ms, fmha_ms, float(n_seg1), float(n_seg2), float(n_fmha)],
                dtype=torch.float64,
                device=device,
            )
            gathered = torch.empty((self.size, 6), dtype=torch.float64, device=device)
            all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            all_gather_single(gathered.reshape(-1), local_stats, group=self.group)
            stats_cpu = gathered.cpu().tolist()
            return self._apply_warmup_calibration_stats(
                shard_rows=rec.shard_rows,
                sequence_length=rec.sequence_length,
                start_step_idx=rec.start_step_idx,
                end_step_idx=rec.end_step_idx,
                stats_cpu=stats_cpu,
                device=device,
                need_shard=need_shard,
                need_fmha=need_fmha,
                min_samples=min_samples,
            )
        finally:
            disarm_warmup_fmha_recorder()
            set_hot_timing_recorder(None)

    def finalize_hot_calibration_request(
        self,
        *,
        device: torch.device,
        min_samples: int | None = None,
    ) -> tuple[float, ...] | None:
        """Finalize calibration at end of Request 0 (no-op if WARMUP cal already locked at Step 44)."""
        if self._active_warmup_cal:
            return self.finalize_warmup_calibration_request(device=device, min_samples=min_samples)
        if self._active_closed_loop_cal:
            return self._finalize_closed_loop_calibration_request(
                device=device, min_samples=min_samples
            )
        rec = self._active_hot_recorder
        self._active_hot_recorder = None
        try:
            set_hot_timing_recorder(None)
            if rec is None or self.group is None:
                return None
            rec.end_step()

            cache_key = self._cache_key()
            torch.cuda.current_stream(device).synchronize()
            trim_frac = _env_float("H3_ASYM_HOT_TRIM_FRAC", _ASYM_HOT_DEFAULT_TRIM_FRAC)
            seg1_ms, seg2_ms, n_seg1, n_seg2 = rec.summarize_ms(trim_frac)

            local_stats = torch.tensor(
                [seg1_ms, seg2_ms, float(n_seg1), float(n_seg2)],
                dtype=torch.float64,
                device=device,
            )
            gathered = torch.empty((self.size, 4), dtype=torch.float64, device=device)
            all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            all_gather_single(gathered.reshape(-1), local_stats, group=self.group)
            stats_cpu = gathered.cpu().tolist()

            _HOT_CALIBRATED_GROUPS.add(cache_key)

            eff_min_samples = (
                max(1, _env_int("H3_ASYM_HOT_MIN_SAMPLES", _ASYM_HOT_DEFAULT_MIN_SAMPLES))
                if min_samples is None
                else max(1, int(min_samples))
            )
            seg1_all = [float(row[0]) for row in stats_cpu]
            seg2_all = [float(row[1]) for row in stats_cpu]
            n1_all = [int(round(float(row[2]))) for row in stats_cpu]
            n2_all = [int(round(float(row[3]))) for row in stats_cpu]

            valid_s2 = (
                all(n >= eff_min_samples for n in n2_all)
                and all(t > 0.0 and math.isfinite(t) for t in seg2_all)
                and (max(seg2_all) / min(seg2_all)) <= 2.0
            )
            hot_fmha_ms = (
                update_hot_calibrated_fmha_times(
                    group_name=cache_key,
                    world_size=self.size,
                    rank=self.rank,
                    seg2_ms=seg2_all,
                    includes_out_scatter=True,
                )
                if valid_s2
                else None
            )

            valid_s1 = (
                rec.shard_rows is not None
                and len(rec.shard_rows) == self.size
                and all(n >= eff_min_samples for n in n1_all)
                and all(t > 0.0 and math.isfinite(t) for t in seg1_all)
                and (max(seg1_all) / min(seg1_all)) <= 2.0
            )
            if not valid_s1:
                if self.rank == 0:
                    logger.info(
                        f"H3AsymShard[{cache_key}]: hot steady-state calibration skipped "
                        f"(samples={n1_all}, min_samples={eff_min_samples}); retaining startup rates."
                    )
                return _CALIBRATED_RATES.get(cache_key)

            assert rec.shard_rows is not None
            hot_rates = infer_hot_rank_rates_from_timings(
                rec.shard_rows,
                seg1_all,
                hot_fmha_ms if hot_fmha_ms is not None else (seg2_all if valid_s2 else None),
            )

            ema_alpha = max(
                0.05,
                min(1.0, _env_float("H3_ASYM_HOT_EMA_ALPHA", _ASYM_HOT_DEFAULT_EMA_ALPHA)),
            )
            prior = _CALIBRATED_RATES.get(cache_key)
            if ema_alpha < 1.0 and prior is not None and len(prior) == self.size:
                mean_p = sum(prior) / float(self.size)
                rel_p = [r / mean_p for r in prior]
                blended = [
                    (1.0 - ema_alpha) * p + ema_alpha * h
                    for p, h in zip(rel_p, hot_rates, strict=True)
                ]
                mean_b = sum(blended) / float(self.size)
                final_rates = tuple(r / mean_b for r in blended)
            else:
                final_rates = hot_rates

            _CALIBRATED_RATES[cache_key] = final_rates
            _invalidate_group_partition_cache(cache_key)

            if self.rank == 0:
                s1_fmt = [round(t, 4) for t in seg1_all]
                s2_fmt = [round(t, 4) for t in seg2_all] if valid_s2 else []
                rel_fmt = [round(r, 4) for r in final_rates]
                prior_fmt = (
                    [round(r / (sum(prior) / float(self.size)), 4) for r in prior]
                    if prior is not None and len(prior) == self.size
                    else []
                )
                logger.info(
                    f"H3AsymShard[{cache_key}]: hot steady-state calibrated "
                    f"(steps={rec.start_step_idx}..{rec.end_step_idx - 1}, samples={min(n1_all)}, "
                    f"req0_M={list(rec.shard_rows)}, seg1_ms={s1_fmt}, seg2_ms={s2_fmt}, "
                    f"cold_rel={prior_fmt} -> hot_rel={rel_fmt})."
                )
            return final_rates
        finally:
            set_hot_timing_recorder(None)

    def _finalize_closed_loop_calibration_request(
        self,
        *,
        device: torch.device,
        min_samples: int | None = None,
    ) -> tuple[float, ...] | None:
        """Update per-rank Seg1 and FMHA calibration from non-blocking steady-state telemetry."""
        rec = self._active_hot_recorder
        need_shard = self._closed_loop_need_shard
        need_fmha = self._closed_loop_need_fmha
        seq_len = self._closed_loop_seq_len
        self._active_hot_recorder = None
        self._active_closed_loop_cal = False
        self._closed_loop_need_shard = False
        self._closed_loop_need_fmha = False
        self._closed_loop_seq_len = None
        try:
            set_hot_timing_recorder(None)
            if (not need_shard and not need_fmha) or self.group is None:
                if need_fmha:
                    disarm_closed_loop_fmha_recorder()
                return None

            cache_key = self._cache_key()
            trim_frac = _env_float("H3_ASYM_HOT_TRIM_FRAC", _ASYM_HOT_DEFAULT_TRIM_FRAC)

            seg1_ms, n_seg1 = 0.0, 0
            eff_shard_rows: tuple[int, ...] | None = None
            eff_seq_len = seq_len
            if need_shard and rec is not None:
                rec.end_step()
                if rec.shard_rows is None and rec.sequence_length is not None:
                    last = self._last_shard_rows.get(rec.sequence_length)
                    if last is not None:
                        rec.shard_rows = last
                eff_shard_rows = rec.shard_rows
                if eff_seq_len is None and rec.sequence_length is not None:
                    eff_seq_len = int(rec.sequence_length)
                seg1_ms, _seg2_ms, n_seg1, _n_seg2 = rec.summarize_ms_nonblocking(trim_frac)

            fmha_ms, n_fmha, fmha_ctx = (
                summarize_closed_loop_fmha_ms_nonblocking(trim_frac)
                if need_fmha
                else (0.0, 0, None)
            )

            local_stats = torch.tensor(
                [seg1_ms, float(n_seg1), fmha_ms, float(n_fmha)],
                dtype=torch.float64,
                device=device,
            )
            gathered = torch.empty((self.size, 4), dtype=torch.float64, device=device)
            all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            all_gather_single(gathered.reshape(-1), local_stats, group=self.group)
            stats_cpu = gathered.cpu().tolist()

            eff_min_samples = (
                max(1, _env_int("H3_ASYM_HOT_MIN_SAMPLES", _ASYM_HOT_DEFAULT_MIN_SAMPLES))
                if min_samples is None
                else max(1, int(min_samples))
            )
            seg1_all = [float(row[0]) for row in stats_cpu]
            n1_all = [int(round(float(row[1]))) for row in stats_cpu]
            fmha_all = [float(row[2]) for row in stats_cpu]
            nf_all = [int(round(float(row[3]))) for row in stats_cpu]

            out_rates = _CALIBRATED_RATES.get(cache_key)
            if need_shard:
                valid_s1 = (
                    eff_shard_rows is not None
                    and len(eff_shard_rows) == self.size
                    and all(count >= eff_min_samples for count in n1_all)
                    and all(val > 0.0 and math.isfinite(val) for val in seg1_all)
                    and (max(seg1_all) / min(seg1_all)) <= 2.0
                )
                if not valid_s1:
                    if self.rank == 0:
                        logger.info(
                            f"H3AsymShard[{cache_key}][r5-closed-loop]: skipped Seg1 update "
                            f"(samples={n1_all}, min_samples={eff_min_samples})."
                        )
                else:
                    assert eff_shard_rows is not None
                    upd = apply_closed_loop_seg1_feedback_from_timings(
                        cache_key,
                        eff_shard_rows,
                        seg1_all,
                    )
                    iters_done = _CLOSED_LOOP_ITERS_DONE.get(cache_key, 0) + 1
                    _CLOSED_LOOP_ITERS_DONE[cache_key] = iters_done
                    if (not upd.updated) or (iters_done >= closed_loop_max_iters()):
                        _CLOSED_LOOP_LOCKED_GROUPS.add(cache_key)
                    if (
                        upd.updated
                        and _env_bool("H3_R5_CLOSED_LOOP_PREWARM_IN_REQUEST", False)
                        and device.type == "cuda"
                        and eff_seq_len is not None
                    ):
                        try:
                            joint_offsets = get_joint_seg2_skew_us(cache_key, self.size)
                            duty_scale = get_seg2_duty_scale(cache_key, self.size)
                            _, next_rows = compute_asymmetric_shard_rows(
                                int(eff_seq_len),
                                upd.new_rates,
                                rank_offset_us=joint_offsets,
                                seg2_duty_scale=duty_scale,
                            )
                            _maybe_prewarm_swiglu_banded(device, next_rows)
                            if 0 <= self.rank < len(next_rows):
                                _maybe_prewarm_asymmetric_gemms(
                                    device, [int(next_rows[self.rank])], rank=self.rank
                                )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                f"H3AsymShard[{cache_key}][rank={self.rank}]: "
                                f"closed-loop prewarm failed: {exc}"
                            )
                    if self.rank == 0:
                        logger.info(
                            f"H3AsymShard[{cache_key}][r5-closed-loop] "
                            f"upd#{upd.update_index} updated={upd.updated} ({upd.reason}) "
                            f"skew={upd.skew_pct:.2f}% max={upd.max_ms:.2f}ms min={upd.min_ms:.2f}ms "
                            f"M={list(upd.shard_rows)} "
                            f"rates={[round(r, 4) for r in upd.new_rates]}."
                        )
                    out_rates = upd.new_rates

            if need_fmha:
                valid_fmha = (
                    all(count >= eff_min_samples for count in nf_all)
                    and all(val > 0.0 and math.isfinite(val) for val in fmha_all)
                    and (max(fmha_all) / min(fmha_all)) <= 2.0
                )
                if not valid_fmha:
                    if self.rank == 0:
                        logger.info(
                            f"H3FmhaDelegation[{cache_key}][r5-closed-loop]: skipped FMHA update "
                            f"(samples={nf_all}, min_samples={eff_min_samples})."
                        )
                else:
                    fmha_upd = apply_closed_loop_fmha_times(
                        group_name=cache_key,
                        world_size=self.size,
                        fmha_ms=fmha_all,
                        rank=self.rank,
                        exec_ctx=fmha_ctx,
                        valid_seq_len=eff_seq_len,
                    )
                    fmha_iters = _CLOSED_LOOP_FMHA_ITERS_DONE.get(cache_key, 0) + 1
                    _CLOSED_LOOP_FMHA_ITERS_DONE[cache_key] = fmha_iters
                    if (
                        fmha_upd is None
                        or (not fmha_upd.updated)
                        or (fmha_iters >= closed_loop_fmha_max_iters())
                    ):
                        _CLOSED_LOOP_FMHA_LOCKED_GROUPS.add(cache_key)

            return out_rates
        finally:
            if need_fmha:
                disarm_closed_loop_fmha_recorder()
            set_hot_timing_recorder(None)

    def resolve_partition(
        self,
        sequence_length: int,
        *,
        device: torch.device | None = None,
    ) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        """Resolve ``(padded_sequence_length, shard_rows, shard_offsets)`` for ``sequence_length``."""
        if self.size == 1:
            rows = (sequence_length,)
            self._last_shard_rows[sequence_length] = rows
            return sequence_length, rows, (0,)

        if not self.allow_asymmetric or not _env_bool(
            "H3_ASYM_SHARD_ENABLE", get_target_policy().default_asym_shard
        ):
            padded = sequence_length + _padding_to_multiple(sequence_length, self.size)
            uniform = (padded // self.size,) * self.size
            self._last_shard_rows[sequence_length] = uniform
            return padded, uniform, shard_offsets_from_rows(uniform)

        override = _parse_env_shard_override(self.size)
        if override is not None:
            override_sum = sum(override)
            if (
                override_sum >= sequence_length
                and (override_sum - sequence_length) < _ASYM_ALIGN_ROWS
            ):
                padded, shard_rows = override_sum, override
            else:
                padded, shard_rows = compute_asymmetric_shard_rows(
                    sequence_length,
                    [float(v) for v in override],
                    allow_uniform_fallback=False,
                )
        elif (
            sequence_length < self.size * _ASYM_MIN_MEAN_ROWS
            or device is None
            or device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
            or self.group is None
        ):
            padded = sequence_length + _padding_to_multiple(sequence_length, self.size)
            shard_rows = (padded // self.size,) * self.size
        elif warmup_cal_enabled() and not self.is_warmup_calibrated():
            unif_align = self.size * _ASYM_ALIGN_ROWS
            padded = sequence_length + _padding_to_multiple(sequence_length, unif_align)
            shard_rows = (padded // self.size,) * self.size
        else:
            cache_key = self._cache_key()
            rates = calibrate_powercap_gemm_rates(self.group, device, group_name=self.group_name)
            joint_offsets = get_joint_seg2_skew_us(cache_key, self.size)
            duty_scale = get_seg2_duty_scale(cache_key, self.size)
            part_key = (
                cache_key,
                sequence_length,
                rates,
                joint_offsets,
                duty_scale,
                os.environ.get("H3_ASYM_SHARD_MIN_M", ""),
                os.environ.get("H3_ASYM_SHARD_MAX_M", ""),
                os.environ.get("H3_ASYM_SHARD_DAMPING", ""),
                os.environ.get("H3_ASYM_MEASURED_LUT", ""),
                os.environ.get("H3_R5_SEG1_LUT_PATH", ""),
                os.environ.get("H3_ASYM_SEG1_LUT_PATH", ""),
                os.environ.get("H3_ASYM_SEG1_LUT_V9", ""),
                os.environ.get("H3_ASYM_SEG1_LUT_V8", ""),
                os.environ.get("H3_ASYM_FORBIDDEN_M", ""),
                os.environ.get("H3_ASYM_SCATTER_GRID_US_PER_ROW", ""),
                get_target_policy(),
            )
            cached_part = _SHARD_ROW_CACHE.get(part_key)
            if cached_part is not None:
                padded, shard_rows = cached_part
            else:
                padded, shard_rows = compute_asymmetric_shard_rows(
                    sequence_length,
                    rates,
                    rank_offset_us=joint_offsets,
                    seg2_duty_scale=duty_scale,
                )
                _SHARD_ROW_CACHE[part_key] = (padded, shard_rows)

        if device is not None:
            _maybe_prewarm_swiglu_banded(device, shard_rows)

        self._last_shard_rows[sequence_length] = shard_rows
        if self.rank == 0:
            log_key = (self.group_name or "default", sequence_length, shard_rows)
            if log_key not in _LOGGED_PARTITIONS:
                _LOGGED_PARTITIONS.add(log_key)
                mode = "uniform" if len(set(shard_rows)) <= 1 else "asymmetric"
                if self.is_warmup_calibrated():
                    src = "warmup_unif"
                elif warmup_cal_enabled():
                    src = "warmup_unif_pending"
                elif self.is_hot_calibrated():
                    src = "hot"
                else:
                    src = "steady_m4608"
                logger.info(
                    f"H3AsymShard[{log_key[0]}]: seq={sequence_length} -> S_padded={padded} "
                    f"({mode}, cal={src}, M={list(shard_rows)})."
                )
        return padded, shard_rows, shard_offsets_from_rows(shard_rows)

    def last_shard_rows(self, sequence_length: int) -> tuple[int, ...] | None:
        return self._last_shard_rows.get(sequence_length)

    def shard(
        self,
        tensor: torch.Tensor,
        dim: int,
        *,
        shard_rows: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if self.size == 1:
            return tensor
        if shard_rows is not None:
            if len(shard_rows) != self.size or sum(shard_rows) != tensor.size(dim):
                raise ValueError(
                    f"H3 shard_rows={shard_rows} does not partition dim={dim} of length "
                    f"{tensor.size(dim)} across {self.size} ranks."
                )
            row_start = sum(shard_rows[: self.rank])
            rows = shard_rows[self.rank]
            return tensor.narrow(dim, row_start, rows).contiguous()
        rows, remainder = divmod(tensor.size(dim), self.size)
        if remainder:
            raise ValueError(
                f"H3 sequence length {tensor.size(dim)} must be divisible by {self.size}."
            )
        return tensor.narrow(dim, self.rank * rows, rows).contiguous()

    def shard_rope(
        self,
        rope: tuple[torch.Tensor, torch.Tensor],
        *,
        seq_len: int,
        seq_dim: int,
        shard_rows: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 1:
            return rope
        cos, sin = rope
        if cos.size(seq_dim) != seq_len:
            raise ValueError(f"H3 RoPE has {cos.size(seq_dim)} rows, expected {seq_len}.")
        return (
            self.shard(cos, seq_dim, shard_rows=shard_rows),
            self.shard(sin, seq_dim, shard_rows=shard_rows),
        )

    def gather(
        self,
        tensor: torch.Tensor,
        dim: int,
        *,
        unpad_to: int,
        shard_rows: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if self.size == 1:
            return tensor
        tensor = tensor.contiguous()
        eff_rows = shard_rows
        if eff_rows is None and self.allow_asymmetric:
            eff_rows = self._last_shard_rows.get(unpad_to)
        if eff_rows is not None and len(set(eff_rows)) > 1:
            if len(eff_rows) != self.size:
                raise ValueError(f"H3 gather shard_rows={eff_rows} must have length {self.size}.")
            norm_dim = dim if dim >= 0 else tensor.ndim + dim
            local_m = tensor.shape[norm_dim]
            if local_m != eff_rows[self.rank]:
                raise ValueError(
                    f"H3 gather local tensor dim {norm_dim} has {local_m} rows, "
                    f"expected {eff_rows[self.rank]}."
                )
            max_m = max(eff_rows)
            if local_m < max_m:
                send_tensor = _pad_tensor_dim(tensor, norm_dim, max_m - local_m).contiguous()
            else:
                send_tensor = tensor
            gathered = send_tensor.new_empty((self.size, *send_tensor.shape))
            all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            all_gather_single(gathered.reshape(-1), send_tensor.reshape(-1), group=self.group)
            parts = [gathered[q].narrow(norm_dim, 0, m_q) for q, m_q in enumerate(eff_rows)]
            return torch.cat(parts, dim=norm_dim).narrow(norm_dim, 0, unpad_to)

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
    """Slice ``rows`` elements along ``dim`` starting at ``row_start`` with zero storage offset."""
    total = tensor.size(dim)
    valid_start = min(row_start, total)
    valid_end = min(row_start + rows, total)
    valid_count = valid_end - valid_start
    if valid_count == rows:
        return tensor.narrow(dim, valid_start, rows).clone(memory_format=torch.contiguous_format)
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
    if torch.equal(indices_cpu, torch.arange(start, start + length, dtype=indices_cpu.dtype)):
        return True, start, start + length
    return False, 0, 0


def _is_unit_ramp(values_cpu: torch.Tensor) -> tuple[bool, int]:
    length = int(values_cpu.numel())
    if length == 0:
        return True, 0
    first_val = int(values_cpu[0].item())
    last_val = int(values_cpu[-1].item())
    if last_val - first_val != length - 1:
        return False, 0
    if length <= 1 or torch.equal(
        values_cpu, torch.arange(first_val, first_val + length, dtype=values_cpu.dtype)
    ):
        return True, first_val
    return False, 0


def _partition_global_indices_fast(
    global_positions: torch.Tensor,
    shard_offsets: tuple[int, ...] | list[int],
    shard_rows: tuple[int, ...] | list[int],
    my_rank: int,
) -> tuple[
    list[int],
    list[tuple[bool, int, int]],
    list[torch.Tensor | None],
    torch.Tensor | None,
    tuple[bool, int, int],
    torch.Tensor | None,
]:
    world_size = len(shard_offsets)
    total_len = int(global_positions.numel())
    my_row_start = shard_offsets[my_rank]
    if total_len == 0:
        return (
            [0] * world_size,
            [(True, 0, 0)] * world_size,
            [None] * world_size,
            None,
            (True, 0, 0),
            None,
        )

    is_ramp, base_val = _is_unit_ramp(global_positions)
    if is_ramp:
        ramp_end = base_val + total_len
        counts: list[int] = []
        spans: list[tuple[bool, int, int]] = []
        src_indices: list[torch.Tensor | None] = []
        my_pack_span = (True, 0, 0)
        for rank_idx in range(world_size):
            q_start = shard_offsets[rank_idx]
            q_end = q_start + shard_rows[rank_idx]
            ov_start = max(base_val, q_start)
            ov_end = min(ramp_end, q_end)
            if ov_end <= ov_start:
                counts.append(0)
                spans.append((True, 0, 0))
            else:
                src_start = ov_start - base_val
                src_end = ov_end - base_val
                counts.append(src_end - src_start)
                spans.append((True, src_start, src_end))
                if rank_idx == my_rank:
                    my_pack_span = (True, ov_start - my_row_start, ov_end - my_row_start)
            src_indices.append(None)
        return counts, spans, src_indices, None, my_pack_span, None

    is_sorted = total_len <= 1 or bool((global_positions[1:] >= global_positions[:-1]).all().item())
    if is_sorted:
        starts_cpu = torch.tensor(shard_offsets, dtype=global_positions.dtype)
        ends_cpu = torch.tensor(
            [shard_offsets[idx] + shard_rows[idx] for idx in range(world_size)],
            dtype=global_positions.dtype,
        )
        lo_bounds = torch.searchsorted(global_positions, starts_cpu, side="left")
        hi_bounds = torch.searchsorted(global_positions, ends_cpu, side="left")
        counts = []
        spans = []
        src_indices = []
        my_pack_span = (True, 0, 0)
        my_pack_pos: torch.Tensor | None = None
        for rank_idx in range(world_size):
            lo_idx = int(lo_bounds[rank_idx].item())
            hi_idx = int(hi_bounds[rank_idx].item())
            count = max(0, hi_idx - lo_idx)
            counts.append(count)
            spans.append((True, 0, 0) if count == 0 else (True, lo_idx, hi_idx))
            src_indices.append(None)
            if rank_idx == my_rank and count > 0:
                pack_slice = global_positions[lo_idx:hi_idx] - my_row_start
                my_pack_span = _contiguous_span(pack_slice)
                if not my_pack_span[0]:
                    my_pack_pos = pack_slice
        return counts, spans, src_indices, None, my_pack_span, my_pack_pos

    counts = []
    spans = []
    src_indices = []
    my_src_idx = torch.empty(0, dtype=torch.long)
    for rank_idx in range(world_size):
        q_start = shard_offsets[rank_idx]
        q_end = q_start + shard_rows[rank_idx]
        matched_idx = torch.nonzero(
            (global_positions >= q_start) & (global_positions < q_end), as_tuple=False
        ).squeeze(-1)
        matched_span = _contiguous_span(matched_idx)
        counts.append(int(matched_idx.numel()))
        spans.append(matched_span)
        src_indices.append(None if matched_span[0] else matched_idx)
        if rank_idx == my_rank:
            my_src_idx = matched_idx
    my_pack_tensor = global_positions[my_src_idx] - my_row_start
    my_pack_span = _contiguous_span(my_pack_tensor)
    my_pack_pos = None if my_pack_span[0] else my_pack_tensor
    my_src_out = None if spans[my_rank][0] else my_src_idx
    return counts, spans, src_indices, my_src_out, my_pack_span, my_pack_pos


def _slice_global_indices_fast(
    global_positions: torch.Tensor,
    row_start: int,
    row_end: int,
) -> tuple[
    int,
    tuple[bool, int, int],
    torch.Tensor | None,
    tuple[bool, int, int],
    torch.Tensor | None,
]:
    total_len = int(global_positions.numel())
    if total_len == 0 or row_end <= row_start:
        return 0, (True, 0, 0), None, (True, 0, 0), None
    is_ramp, base_val = _is_unit_ramp(global_positions)
    if is_ramp:
        ov_start = max(base_val, row_start)
        ov_end = min(base_val + total_len, row_end)
        if ov_end <= ov_start:
            return 0, (True, 0, 0), None, (True, 0, 0), None
        src_start = ov_start - base_val
        src_end = ov_end - base_val
        return (
            src_end - src_start,
            (True, src_start, src_end),
            None,
            (True, ov_start - row_start, ov_end - row_start),
            None,
        )
    is_sorted = total_len <= 1 or bool((global_positions[1:] >= global_positions[:-1]).all().item())
    if is_sorted:
        lo_idx = int(torch.searchsorted(global_positions, row_start, side="left").item())
        hi_idx = int(torch.searchsorted(global_positions, row_end, side="left").item())
        if hi_idx <= lo_idx:
            return 0, (True, 0, 0), None, (True, 0, 0), None
        pack_slice = global_positions[lo_idx:hi_idx] - row_start
        pack_span = _contiguous_span(pack_slice)
        return (
            hi_idx - lo_idx,
            (True, lo_idx, hi_idx),
            None,
            pack_span,
            None if pack_span[0] else pack_slice,
        )
    src_idx = torch.nonzero(
        (global_positions >= row_start) & (global_positions < row_end), as_tuple=False
    ).squeeze(-1)
    count = int(src_idx.numel())
    if count == 0:
        return 0, (True, 0, 0), None, (True, 0, 0), None
    pack_tensor = global_positions[src_idx] - row_start
    src_span = _contiguous_span(src_idx)
    pack_span = _contiguous_span(pack_tensor)
    return (
        count,
        src_span,
        None if src_span[0] else src_idx,
        pack_span,
        None if pack_span[0] else pack_tensor,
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
        interior = False
        if has_existing_padding and (
            requires_trailing_padding or backend in ("VANILLA", "FLASHINFER")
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
        if backend == "TRTLLM" or (backend in ("VANILLA", "FLASHINFER") and not interior):
            valid_seq_len = sequence_length
            if has_existing_padding:
                valid_seq_len = (
                    valid_seq_len_if_padded
                    if valid_seq_len_if_padded is not None
                    else int((token_tags >= 0).sum().item())
                )
        else:
            with torch.inference_mode(False):
                key_padding_mask = (token_tags_for_mask >= 0).unsqueeze(0).expand(batch_size, -1)
    elif backend in ("TRTLLM", "VANILLA", "FLASHINFER") and supports_key_padding_mask:
        valid_seq_len = sequence_length
    return key_padding_mask, valid_seq_len


def shard_refiner_inputs(
    hidden_states: torch.Tensor,
    sharder: H3SequenceSharder,
    backend: str,
    supports_key_padding_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
    seq_len = hidden_states.shape[1]
    pad = _padding_to_multiple(seq_len, sharder.size)
    key_padding_mask = None
    if pad:
        if not supports_key_padding_mask:
            raise NotImplementedError(
                "Padded token-refiner sequences require key_padding_mask support; "
                f"use {PADDED_ATTENTION}."
            )
        if backend not in ("TRTLLM", "VANILLA"):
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
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor],
    torch.Tensor | None,
    int | None,
    torch.Tensor,
]:
    """Pad and shard the DiT inputs across Ulysses ranks."""
    sequence_length = token_tags.shape[0]
    padded_sequence_length, shard_rows, _ = sharder.resolve_partition(
        sequence_length, device=packed_hidden_states.device
    )
    pad = padded_sequence_length - sequence_length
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
        batch_size=packed_hidden_states.shape[0],
        backend=backend,
        supports_key_padding_mask=supports_key_padding_mask,
        requires_trailing_padding=requires_trailing_padding,
        has_existing_padding=has_existing_padding,
        valid_seq_len_if_padded=valid_seq_len_if_padded,
        has_interior_padding=has_interior_padding,
    )

    packed_hidden_states = sharder.shard(packed_hidden_states, dim=1, shard_rows=shard_rows)
    adaln_indices = sharder.shard(adaln_indices, dim=0, shard_rows=shard_rows)
    timestep_indices = sharder.shard(timestep_indices, dim=0, shard_rows=shard_rows)
    rotary_emb = sharder.shard_rope(
        rotary_emb,
        seq_len=padded_sequence_length,
        seq_dim=0,
        shard_rows=shard_rows,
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
    """Request-static plan keeping DiT latents sequence-sharded across denoise steps."""

    sharder: H3SequenceSharder
    sequence_length: int
    padded_sequence_length: int
    rows_per_rank: int
    row_start: int
    shard_rows: tuple[int, ...]
    shard_offsets: tuple[int, ...]
    shard_rows_spec: str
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
            local_video = full_gen_video[:, self.video_src_start : self.video_src_end].clone(
                memory_format=torch.contiguous_format
            )
        else:
            assert self.video_src_idx_dev is not None
            local_video = full_gen_video.index_select(1, self.video_src_idx_dev).contiguous()

        if self.num_local_audio == 0:
            local_audio = full_gen_audio.new_empty(
                (full_gen_audio.shape[0], 0, full_gen_audio.shape[-1])
            )
        elif self.audio_src_contiguous:
            local_audio = full_gen_audio[:, self.audio_src_start : self.audio_src_end].clone(
                memory_format=torch.contiguous_format
            )
        else:
            assert self.audio_src_idx_dev is not None
            local_audio = full_gen_audio.index_select(1, self.audio_src_idx_dev).contiguous()
        return local_video, local_audio

    def pack_local(
        self,
        video_embeds: torch.Tensor | None,
        audio_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """Assemble this rank's ``[B, rows_per_rank, C]`` packed hidden states."""
        if self.full_rank_video_only:
            assert video_embeds is not None
            out = video_embeds.to(self.model_dtype)
            if out.is_contiguous() and out.storage_offset() == 0:
                return out
            return out.clone(memory_format=torch.contiguous_format)
        if self.full_rank_audio_only:
            assert audio_embeds is not None
            out = audio_embeds.to(self.model_dtype)
            if out.is_contiguous() and out.storage_offset() == 0:
                return out
            return out.clone(memory_format=torch.contiguous_format)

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
                v_chunks[0].clone(memory_format=torch.contiguous_format)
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
                a_chunks[0].clone(memory_format=torch.contiguous_format)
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

    padded_sequence_length, shard_rows, shard_offsets = sharder.resolve_partition(
        sequence_length, device=device
    )
    pad = padded_sequence_length - sequence_length
    rows_per_rank = shard_rows[sharder.rank]
    row_start = shard_offsets[sharder.rank]
    row_end = row_start + rows_per_rank
    shard_rows_spec = format_shard_rows_spec(shard_rows)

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
    )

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
        for unique_ts, ts_idx in timestep_plan:
            key = (id(ts_idx), id(unique_ts))
            ts_local = _shard_zero_offset(ts_idx, 0, row_start, rows_per_rank, pad_value=0)
            full_adaln = (
                adaln_indices_i32_map.get(key) if adaln_indices_i32_map is not None else None
            )
            if full_adaln is not None:
                adaln_local = _shard_zero_offset(
                    full_adaln, 0, row_start, rows_per_rank, pad_value=0
                )
            else:
                adaln_local = (ts_local * modality_num + token_tags_nonneg_local).to(torch.int32)
            step_indices_local[key] = (
                ts_idx,
                unique_ts,
                _tensor_version(ts_idx),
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
        my_v_src_idx,
        v_pack_span,
        my_v_pack_pos,
    ) = _partition_global_indices_fast(gen_video_global, shard_offsets, shard_rows, sharder.rank)
    (
        all_rank_audio_counts,
        all_rank_audio_spans,
        all_rank_audio_src_idx_cpu,
        my_a_src_idx,
        a_pack_span,
        my_a_pack_pos,
    ) = _partition_global_indices_fast(gen_audio_global, shard_offsets, shard_rows, sharder.rank)

    if sum(all_rank_video_counts) != total_gen_video:
        raise ValueError(
            "Generated video indices fall outside [0, padded_sequence_length); cannot shard."
        )
    if sum(all_rank_audio_counts) != total_gen_audio:
        raise ValueError(
            "Generated audio indices fall outside [0, padded_sequence_length); cannot shard."
        )

    num_local_video = all_rank_video_counts[sharder.rank]
    num_local_audio = all_rank_audio_counts[sharder.rank]
    v_src_contig, v_src_start, v_src_end = all_rank_video_spans[sharder.rank]
    a_src_contig, a_src_start, a_src_end = all_rank_audio_spans[sharder.rank]
    v_src_idx_dev = None if (v_src_contig or my_v_src_idx is None) else my_v_src_idx.to(device)
    a_src_idx_dev = None if (a_src_contig or my_a_src_idx is None) else my_a_src_idx.to(device)

    v_pack_contig, v_pack_start, v_pack_end = v_pack_span
    a_pack_contig, a_pack_start, a_pack_end = a_pack_span
    v_pack_pos_dev = None if (v_pack_contig or my_v_pack_pos is None) else my_v_pack_pos.to(device)
    a_pack_pos_dev = None if (a_pack_contig or my_a_pack_pos is None) else my_a_pack_pos.to(device)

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
            matched_count, src_span, src_idx, pack_span, pack_pos = _slice_global_indices_fast(
                global_positions, row_start, row_end
            )
            if matched_count == 0:
                return
            s_contig, s0, s1 = src_span
            p_contig, p0, p1 = pack_span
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
        shard_rows=shard_rows,
        shard_offsets=shard_offsets,
        shard_rows_spec=shard_rows_spec,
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
    )


def apply_closed_loop_seg1_feedback_from_timings(
    group_name: str,
    shard_rows: Sequence[int],
    seg1_ms: Sequence[float],
    *,
    gain: float | None = None,
    min_skew_pct: float | None = None,
    max_step_ratio: float | None = None,
    lut_path: str | None = None,
) -> ClosedLoopUpdateResult:
    """Apply one Round-5 closed-loop Seg1 rate update directly to ``_CALIBRATED_RATES``.

    Updates ``_CALIBRATED_RATES[group_name]`` and invalidates ``_SHARD_ROW_CACHE`` only
    when measured residual skew exceeds the configured deadband.
    """
    key = group_name or "default"
    prev = _CALIBRATED_RATES.get(key)
    custom_table = (
        get_measured_seg1_components_table(json_path=lut_path) if lut_path is not None else None
    )

    def _cost_fn(m_val: int) -> tuple[float, float]:
        return segment1_work_components_us(m_val, seg1_cost_table=custom_table)

    upd = compute_closed_loop_rate_update(
        shard_rows,
        seg1_ms,
        prev,
        group_name=key,
        cost_components_fn=_cost_fn,
        gain=gain,
        min_skew_pct=min_skew_pct,
        max_step_ratio=max_step_ratio,
        record_state=True,
    )
    if upd.updated:
        _CALIBRATED_RATES[key] = upd.new_rates
        _invalidate_group_partition_cache(key)
    elif key not in _CALIBRATED_RATES:
        _CALIBRATED_RATES[key] = upd.new_rates
    return upd
