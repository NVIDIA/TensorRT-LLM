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

"""MiniMax-H3 spatial tiling with lossless batching and distribution of decoder tiles.

Single-rank decoding preserves Diffusers' exact per-clip temporal chunking, spatial overlap
geometry, and blending. Distributed decoding (``parallel_vae_size > 1``) shards all temporal
and spatial tiles globally across ranks in deterministic 2-wave overlapped compute/AllGather
execution with CUDA-Graph captured ViT decoder batches and single-pass tile-box-major
vectorized Triton spatial+temporal stitching.
"""

import math
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLMiniMaxH3

from tensorrt_llm.logger import logger

from ..ops.target_policy import get_target_policy
from ..ops.vae import (
    cleanup_vae_attention_caches,
    h3_vae_stitch_boxes,
    h3_vae_stitch_boxes_to_uint8,
    vae_attention_backend_name,
    vae_fast_decode_context,
    vae_rmsnorm_mode_name,
)

# Share of the memory available at decode time that the tiles of one decoder call may occupy.
TILE_DECODE_MEMORY_FRACTION = 0.75
_VAE_STITCH_LUT_CACHE_MAX = 16
_VAE_CG_CACHE_MAX = 16

_NVML_INITIALIZED: bool | None = None
_NVML_HANDLES: dict[int, object] = {}


def _env_vae_tile_rebalance_enabled() -> bool:
    """Whether runtime silicon-aware distributed Video VAE tile rebalancing is enabled."""
    raw = os.environ.get("TLLM_H3_VAE_TILE_REBALANCE")
    if raw is None or not raw.strip():
        return bool(get_target_policy().default_vae_tile_rebalance)
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_vae_rank0_output_only() -> bool:
    """Whether distributed Video VAE gathers and stitches on group rank 0 only.

    Serving (``executor.py``) and Layer 2 evaluation discard outputs on non-zero ranks.
    Set ``TLLM_H3_VAE_RANK0_OUTPUT_ONLY=0`` (or use ``rank0_output_only_context(False)``)
    when a caller explicitly requires all-rank replicated video and audio tensors.
    """
    raw = os.environ.get("TLLM_H3_VAE_RANK0_OUTPUT_ONLY")
    if raw is None or not raw.strip():
        return get_target_policy().default_vae_rank0_output_only
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_vae_tile_counts(total_tiles: int, world_size: int) -> tuple[int, ...] | None:
    """Optional explicit comma-separated per-rank tile counts via ``TLLM_H3_VAE_TILE_COUNTS``."""
    raw = os.environ.get("TLLM_H3_VAE_TILE_COUNTS", "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != world_size:
        logger.warning(
            f"Ignoring TLLM_H3_VAE_TILE_COUNTS={raw!r}: expected {world_size} entries, got {len(parts)}."
        )
        return None
    try:
        counts = tuple(int(p) for p in parts)
    except ValueError:
        logger.warning(f"Ignoring malformed TLLM_H3_VAE_TILE_COUNTS={raw!r}.")
        return None
    if any(c < 1 for c in counts) or sum(counts) != total_tiles:
        logger.warning(
            f"Ignoring invalid TLLM_H3_VAE_TILE_COUNTS={raw!r}: counts must be >= 1 and sum to {total_tiles}."
        )
        return None
    return counts


def _env_vae_max_extra_slots() -> int | None:
    """Maximum extra per-rank AllGather slots allowed above ``ceil(total_tiles / world_size)``.

    Priority:
      1. ``H3_R4_VAE_MAX_EXTRA``: non-negative integer (e.g. ``4`` -> up to 29 slots on 196 tiles /
         8 ranks), or ``unconstrained`` / ``none`` / ``inf`` / ``all`` / negative integer (returns
         ``None``, unlocking the full memory-bounded discrete minimax polytope).
      2. ``TLLM_H3_VAE_TILE_MAX_EXTRA_SLOTS``: legacy fallback (default ``1``, preserving exact
         ``combine-v7b4`` behavior when ``H3_R4_VAE_MAX_EXTRA`` is unset).
    """
    raw_r4 = os.environ.get("H3_R4_VAE_MAX_EXTRA", "").strip()
    raw = (
        raw_r4
        if raw_r4
        else os.environ.get("TLLM_H3_VAE_TILE_MAX_EXTRA_SLOTS", "unconstrained").strip()
    )
    low = raw.lower()
    if low in {"unconstrained", "none", "inf", "all", "unlimited"}:
        return None
    try:
        val = int(raw)
        return None if val < 0 else val
    except ValueError:
        return 1


def _env_vae_fixed_overhead_ms() -> float:
    """Constant per-wave fixed overhead (ms) subtracted before dividing wave time by tile count."""
    raw = os.environ.get("TLLM_H3_VAE_FIXED_OVERHEAD_MS", "0.5").strip()
    try:
        val = float(raw)
        if math.isfinite(val) and val >= 0.0:
            return val
    except ValueError:
        pass
    return 0.5


def _env_vae_min_gain_ms() -> float:
    """Minimum predicted critical-path gain (ms) required to switch off baseline tile counts."""
    raw = os.environ.get("TLLM_H3_VAE_TILE_MIN_GAIN_MS", "0.75").strip()
    try:
        val = float(raw)
        if math.isfinite(val) and val >= 0.0:
            return val
    except ValueError:
        pass
    return 0.75


def _env_vae_tile_rate_source() -> str:
    """Rate estimation source: ``measured`` (default), ``hybrid``, or ``clock``.

    Defaulting to ``measured`` eliminates NVML post-denoise boost-clock poisoning (transient
    48% clock spreads across GPUs between denoise and VAE decode) and uses exact in-context
    post-DiT steady-state decoder wave timings.
    """
    raw = os.environ.get("TLLM_H3_VAE_TILE_RATE_SOURCE", "measured").strip().lower()
    if raw in {"measured", "hybrid", "clock"}:
        return raw
    return "measured"


def _env_vae_tile_clock_weight() -> float:
    """Weight in ``[0, 1]`` placed on NVML hot SM-clock rates when ``rate_source == 'hybrid'``."""
    raw = os.environ.get("TLLM_H3_VAE_TILE_CLOCK_WEIGHT", "0.5").strip()
    try:
        val = float(raw)
        if math.isfinite(val):
            return min(1.0, max(0.0, val))
    except ValueError:
        pass
    return 0.5


def _env_vae_tile_calib_reps() -> int:
    """Total calibration wave count on ``w=0`` (1=in-context live wave [default], >=2 adds replay)."""
    raw = os.environ.get("TLLM_H3_VAE_TILE_CALIB_REPS", "1").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def _env_vae_audio_margin_ms(audio_ms: float) -> float:
    """Safety margin (ms) added to measured Audio VAE time so Audio never stalls Broadcast."""
    raw = os.environ.get("TLLM_H3_VAE_AUDIO_MARGIN_MS", "").strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and val >= 0.0:
                return val
        except ValueError:
            pass
    return max(2.0, 0.10 * max(0.0, audio_ms))


def _sample_local_sm_clock_mhz(device: torch.device) -> float:
    """Sample current NVML SM clock (MHz) for ``device``, respecting ``CUDA_VISIBLE_DEVICES``."""
    global _NVML_INITIALIZED
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    if _NVML_INITIALIZED is False:
        return 0.0
    try:
        import pynvml

        if _NVML_INITIALIZED is None:
            pynvml.nvmlInit()
            _NVML_INITIALIZED = True

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        handle = _NVML_HANDLES.get(dev_idx)
        if handle is None:
            props = torch.cuda.get_device_properties(dev_idx)
            uuid_val = getattr(props, "uuid", None)
            if uuid_val is not None:
                try:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid_val}")
                except Exception:  # noqa: BLE001
                    handle = None
            if handle is None:
                cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                if cvd:
                    entries = [e.strip() for e in cvd.split(",") if e.strip()]
                    if 0 <= dev_idx < len(entries):
                        entry = entries[dev_idx]
                        if entry.startswith("GPU-") or entry.startswith("MIG-"):
                            handle = pynvml.nvmlDeviceGetHandleByUUID(entry)
                        else:
                            handle = pynvml.nvmlDeviceGetHandleByIndex(int(entry))
            if handle is None:
                handle = pynvml.nvmlDeviceGetHandleByIndex(dev_idx)
            _NVML_HANDLES[dev_idx] = handle

        mhz = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
        return mhz if math.isfinite(mhz) and mhz >= 100.0 else 0.0
    except Exception:  # noqa: BLE001
        if _NVML_INITIALIZED is None:
            _NVML_INITIALIZED = False
        return 0.0


def _compute_effective_ms_per_tile(
    measured_ms_per_tile: Sequence[float],
    hot_sm_clocks_mhz: Sequence[float] | None = None,
    *,
    rate_source: str | None = None,
    clock_weight: float | None = None,
) -> tuple[list[float], str]:
    """Combine measured per-rank wave rates with hot NVML SM-clock rates.

    Clock-implied rates use harmonic-mean normalization so the group mean ``ms/tile`` is
    preserved exactly while anchoring single-wave calibration against steady-state ``SwPowerCap``
    inter-rank clock skew:
        ``t_clk[r] = mean(t_meas) * (harm_mean(clks) / clks[r])``
        ``t_eff[r] = (1 - w) * t_meas[r] + w * t_clk[r]`` (for ``rate_source == "hybrid"``).
    Degrades cleanly to ``measured`` whenever valid NVML clocks are unavailable.
    """
    t_meas = [float(t) for t in measured_ms_per_tile]
    world_size = len(t_meas)
    if world_size == 0 or any(not math.isfinite(t) or t <= 0.0 for t in t_meas):
        return t_meas, "measured"

    source = _env_vae_tile_rate_source() if rate_source is None else rate_source.strip().lower()
    if source not in {"measured", "hybrid", "clock"}:
        source = "measured"

    clocks_ok = (
        hot_sm_clocks_mhz is not None
        and len(hot_sm_clocks_mhz) == world_size
        and all(math.isfinite(float(c)) and float(c) >= 100.0 for c in hot_sm_clocks_mhz)
    )
    if source == "measured" or not clocks_ok:
        return t_meas, "measured"

    assert hot_sm_clocks_mhz is not None
    clks = [float(c) for c in hot_sm_clocks_mhz]
    mean_meas = sum(t_meas) / float(world_size)
    harm_clk = float(world_size) / sum(1.0 / c for c in clks)
    t_clk = [mean_meas * (harm_clk / c) for c in clks]

    if source == "clock":
        return t_clk, "clock"

    alpha = _env_vae_tile_clock_weight() if clock_weight is None else float(clock_weight)
    alpha = min(1.0, max(0.0, alpha)) if math.isfinite(alpha) else 0.5
    t_eff = [(1.0 - alpha) * tm + alpha * tc for tm, tc in zip(t_meas, t_clk)]
    return t_eff, f"hybrid(w={alpha:.2f})"


def available_device_bytes(device: torch.device) -> int:
    """Memory a decoder call can grow into: free on the device plus idle blocks the allocator holds."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def _plan_distributed_waves(slots: int, max_wave: int) -> tuple[int, ...]:
    """Pure deterministic partition of per-rank ``slots`` into waves.

    For MiniMax-H3 768x1344x124 on 8 GPUs (196 tiles -> ``slots=25``, ``max_wave=25``), this
    yields the Asymmetric Single-Wave plan ``(25,)``:
      - Ranks 1..7 execute one single ``B=25`` CUDA graph (eliminating low-occupancy ``B=4`` tail
        wave overhead and compute/AllGather SM contention for ~10.6 ms Video VAE speedup).
      - Rank 0 (audio owner) receives the ``25 - (8*25 - 196) = 21`` tiles in one single ``B=21``
        CUDA graph, finishing ~35.5 ms ahead of Ranks 1..7 and running the ~17.3 ms fused FP32
        Audio VAE 100% hidden inside its contention-free lead window.
      - Larger videos with ``slots > max_wave`` fall back to overlapped body + tail waves.
    """
    if slots <= 0:
        return ()
    max_wave = max(1, int(max_wave))
    if slots <= max_wave:
        return (slots,)
    if slots <= 4 or max_wave <= 1:
        waves: list[int] = []
        rem = slots
        while rem > 0:
            w = min(max_wave, rem)
            waves.append(w)
            rem -= w
        return tuple(waves)
    tail = min(max_wave, max(2, min(4, slots // 6)))
    rem = slots - tail
    if rem <= 0:
        return (slots,)
    n_body = (rem + max_wave - 1) // max_wave
    base, extra = divmod(rem, n_body)
    body = [base + (1 if i < extra else 0) for i in range(n_body)]
    return tuple(body + [tail])


def _assign_distributed_tiles(
    total_tiles: int,
    world_size: int,
    wave_plan: tuple[int, ...],
    audio_owner_rank: int | None = None,
) -> tuple[list[list[int]], list[tuple[int, int]], bool]:
    """Assign each global tile ``g`` to ``(owner_rank, slot)`` deterministically across all ranks.

    When ``audio_owner_rank`` is set and all ``total_tiles`` fit without increasing ``slots``:
      - Single-wave ``(25,)`` (``196`` tiles, ``8`` ranks, ``spare = 4``): ``audio_owner_rank``
        receives ``slots - spare = 21`` tiles while the other 7 ranks receive ``25`` tiles,
        giving ``audio_owner_rank`` a ~35.5 ms contention-free lead window for Audio VAE.
      - Multi-wave ``(21, 4)``: ``audio_owner_rank`` receives body-wave tiles only and zero
        tail-wave tiles.
    """
    slots = sum(wave_plan)
    if len(wave_plan) >= 2:
        body_slots = slots - wave_plan[-1]
        use_asym = (
            audio_owner_rank is not None
            and 0 <= audio_owner_rank < world_size
            and total_tiles <= (world_size - 1) * slots + body_slots
        )
    else:
        spare = world_size * slots - total_tiles
        use_asym = (
            audio_owner_rank is not None
            and 0 <= audio_owner_rank < world_size
            and 0 < spare < slots
        )
        body_slots = (slots - spare) if use_asym else slots
    owner_tiles: list[list[int]] = [[] for _ in range(world_size)]
    tile_owner_slot: list[tuple[int, int]] = [(0, 0)] * total_tiles
    g = 0
    for s in range(body_slots):
        for r in range(world_size):
            if g < total_tiles:
                owner_tiles[r].append(g)
                tile_owner_slot[g] = (r, s)
                g += 1
    tail_ranks = [r for r in range(world_size) if not (use_asym and r == audio_owner_rank)]
    for s in range(body_slots, slots):
        for r in tail_ranks:
            if g < total_tiles:
                owner_tiles[r].append(g)
                tile_owner_slot[g] = (r, s)
                g += 1
    assert g == total_tiles, f"Assigned {g} tiles, expected {total_tiles}"
    return owner_tiles, tile_owner_slot, use_asym


def _assign_distributed_tiles_by_counts(
    total_tiles: int,
    rank_tile_counts: tuple[int, ...],
) -> tuple[list[list[int]], list[tuple[int, int]]]:
    """Deterministically assign ``total_tiles`` given exact positive per-rank tile counts.

    Slot-major round-robin ordering guarantees identical tile ownership across all ranks and
    matches ``_assign_distributed_tiles`` exactly whenever ``rank_tile_counts`` equals the
    default asymmetric counts (e.g. ``(21, 25, 25, 25, 25, 25, 25, 25)``).
    """
    world_size = len(rank_tile_counts)
    if sum(rank_tile_counts) != total_tiles or any(c < 1 for c in rank_tile_counts):
        raise ValueError(
            f"Invalid rank_tile_counts={rank_tile_counts} for total_tiles={total_tiles}"
        )
    max_slots = max(rank_tile_counts)
    owner_tiles: list[list[int]] = [[] for _ in range(world_size)]
    tile_owner_slot: list[tuple[int, int]] = [(0, 0)] * total_tiles
    g = 0
    for s in range(max_slots):
        for r in range(world_size):
            if s < rank_tile_counts[r]:
                owner_tiles[r].append(g)
                tile_owner_slot[g] = (r, s)
                g += 1
    assert g == total_tiles, f"Assigned {g} tiles, expected {total_tiles}"
    return owner_tiles, tile_owner_slot


def _solve_silicon_aware_tile_counts(
    total_tiles: int,
    world_size: int,
    ms_per_tile: Sequence[float],
    baseline_counts: tuple[int, ...],
    *,
    audio_owner_rank: int | None = None,
    audio_ms: float = 0.0,
    allgather_ms: float = 0.0,
    stitch_ms: float = 0.0,
    fixed_overhead_ms: float = 0.0,
    max_slots_cap: int | None = None,
    max_extra_slots: int | None = None,
    unconstrained: bool = False,
    per_rank_max_tiles: Sequence[int] | None = None,
    audio_margin_ms: float | None = None,
    min_gain_ms: float | None = None,
) -> tuple[tuple[int, ...], float, float]:
    """Exact discrete minimax solver for silicon-aware single-wave Video VAE tile counts.

    Minimizes the affine critical-path latency to ``dist.broadcast``:
        ``max(max_r(t_fixed + n_r * t_r) + ag_per_slot * max_r(n_r) + stitch_ms,
              t_fixed + n_audio * t_audio + audio_ms + audio_margin_ms)``
    subject to ``sum_r n_r == total_tiles`` and ``1 <= n_r <= min(cap_s, mem_cap_r)``.

    For each fixed ``(cap_s, n_audio)``, greedy increment of ``argmin_r (n_r + 1) * t_r`` is
    provably globally minimax-optimal over integer partitions. Sweeping ``cap_s`` up to
    ``upper_slots`` (controlled by ``max_slots_cap``, ``unconstrained``, ``max_extra_slots``,
    or ``H3_R4_VAE_MAX_EXTRA`` / ``TLLM_H3_VAE_TILE_MAX_EXTRA_SLOTS``) guarantees monotonic
    critical-path improvement (including exact ``ag_per_slot * max_r(n_r)`` slot padding cost).

    Every rank calls this pure deterministic function on the identical all-gathered timing
    vector, guaranteeing bit-identical integer plans across all ranks with zero extra
    collectives after the one-time calibration gather.
    """
    if (
        world_size <= 1
        or total_tiles < world_size
        or len(ms_per_tile) != world_size
        or len(baseline_counts) != world_size
        or any(not math.isfinite(t) or t <= 0.0 for t in ms_per_tile)
    ):
        return baseline_counts, 0.0, 0.0

    t_list = [float(t) for t in ms_per_tile]
    eff_fixed = max(0.0, float(fixed_overhead_ms)) if math.isfinite(fixed_overhead_ms) else 0.0
    eff_min_gain = _env_vae_min_gain_ms() if min_gain_ms is None else max(0.0, float(min_gain_ms))
    baseline_slots = max(baseline_counts)
    ag_per_slot = max(0.0, float(allgather_ms)) / max(1, baseline_slots)
    eff_stitch = max(0.0, float(stitch_ms))
    has_audio = (
        audio_owner_rank is not None
        and 0 <= audio_owner_rank < world_size
        and math.isfinite(audio_ms)
        and audio_ms > 0.0
    )
    eff_audio_margin = (
        _env_vae_audio_margin_ms(audio_ms)
        if audio_margin_ms is None
        else max(0.0, float(audio_margin_ms))
    )
    audio_eff_ms = (float(audio_ms) + eff_audio_margin) if has_audio else 0.0

    max_feasible_single = total_tiles - (world_size - 1)
    if per_rank_max_tiles is not None and len(per_rank_max_tiles) == world_size:
        per_rank_caps = [
            min(
                max_feasible_single,
                max(baseline_counts[r], int(per_rank_max_tiles[r]))
                if int(per_rank_max_tiles[r]) > 0
                else max_feasible_single,
            )
            for r in range(world_size)
        ]
    else:
        per_rank_caps = [max_feasible_single] * world_size

    def _eval_paths(counts: tuple[int, ...]) -> tuple[float, float]:
        max_s = max(counts)
        vid_makespan = max(eff_fixed + counts[r] * t_list[r] for r in range(world_size))
        vid_path = vid_makespan + ag_per_slot * max_s + eff_stitch
        if has_audio:
            assert audio_owner_rank is not None
            aud_path = (
                eff_fixed + counts[audio_owner_rank] * t_list[audio_owner_rank] + audio_eff_ms
            )
            return max(vid_path, aud_path), vid_path
        return vid_path, vid_path

    def _rank_key(
        counts: tuple[int, ...], cost: float, vid_path: float
    ) -> tuple[float, int, float, int, tuple[int, ...]]:
        l1_delta = sum(abs(counts[r] - baseline_counts[r]) for r in range(world_size))
        return (round(cost, 6), max(counts), round(vid_path, 6), l1_delta, counts)

    baseline_cost, baseline_vid_path = _eval_paths(baseline_counts)
    best_counts = baseline_counts
    best_cost = baseline_cost
    best_key = _rank_key(baseline_counts, baseline_cost, baseline_vid_path)

    if max_slots_cap is not None:
        upper_slots = int(max_slots_cap)
    elif unconstrained:
        upper_slots = max_feasible_single
    elif max_extra_slots is not None:
        extra_i = int(max_extra_slots)
        upper_slots = max_feasible_single if extra_i < 0 else (baseline_slots + extra_i)
    else:
        env_extra = _env_vae_max_extra_slots()
        upper_slots = max_feasible_single if env_extra is None else (baseline_slots + env_extra)
    upper_slots = max(
        baseline_slots,
        min(max(per_rank_caps), max_feasible_single, upper_slots),
    )

    min_t = min(t_list)
    for cap_s in range(baseline_slots, upper_slots + 1):
        # Any plan that actually achieves max(counts) == cap_s pays at least
        # eff_fixed + cap_s * min_t + ag_per_slot * cap_s + eff_stitch.
        # Plans with max(counts) < cap_s were already explored at earlier cap_s.
        if (
            cap_s > baseline_slots
            and eff_fixed + cap_s * min_t + ag_per_slot * cap_s + eff_stitch > best_cost + 1e-6
        ):
            break
        eff_caps = [min(cap_s, per_rank_caps[r]) for r in range(world_size)]
        if sum(eff_caps) < total_tiles:
            continue
        if has_audio:
            assert audio_owner_rank is not None
            other_ranks = [r for r in range(world_size) if r != audio_owner_rank]
            other_cap_sum = sum(eff_caps[r] for r in other_ranks)
            n_a_min = max(1, total_tiles - other_cap_sum)
            n_a_max = min(eff_caps[audio_owner_rank], total_tiles - len(other_ranks))
            t_audio = t_list[audio_owner_rank]
            for n_a in range(n_a_min, n_a_max + 1):
                if eff_fixed + n_a * t_audio + audio_eff_ms > best_cost + 1e-6:
                    break
                counts_mut = [1] * world_size
                counts_mut[audio_owner_rank] = n_a
                rem = total_tiles - n_a - len(other_ranks)
                for _ in range(rem):
                    r_best = min(
                        (r for r in other_ranks if counts_mut[r] < eff_caps[r]),
                        key=lambda r: ((counts_mut[r] + 1) * t_list[r], r),
                    )
                    counts_mut[r_best] += 1
                cand = tuple(counts_mut)
                cand_cost, cand_vid_path = _eval_paths(cand)
                cand_key = _rank_key(cand, cand_cost, cand_vid_path)
                if cand_key < best_key:
                    best_counts, best_cost, best_key = cand, cand_cost, cand_key
        else:
            counts_mut = [1] * world_size
            rem = total_tiles - world_size
            for _ in range(rem):
                r_best = min(
                    (r for r in range(world_size) if counts_mut[r] < eff_caps[r]),
                    key=lambda r: ((counts_mut[r] + 1) * t_list[r], r),
                )
                counts_mut[r_best] += 1
            cand = tuple(counts_mut)
            cand_cost, cand_vid_path = _eval_paths(cand)
            cand_key = _rank_key(cand, cand_cost, cand_vid_path)
            if cand_key < best_key:
                best_counts, best_cost, best_key = cand, cand_cost, cand_key

    if baseline_cost - best_cost < eff_min_gain:
        return baseline_counts, baseline_cost, baseline_cost
    return best_counts, baseline_cost, best_cost


def _extract_kept_frames(
    raw: torch.Tensor, kept_ranges: tuple[tuple[int, int], ...]
) -> torch.Tensor:
    """Keep only non-pre-padding pixel frames from each decoded tile ``[B, C, T_clip, H, W]``."""
    if len(kept_ranges) == 1:
        s0, e0 = kept_ranges[0]
        return raw[:, :, s0:e0].contiguous()
    return torch.cat([raw[:, :, s:e] for s, e in kept_ranges], dim=2).contiguous()


@dataclass
class AudioOverlapState:
    """Result state recorded during one overlapped distributed Video/Audio VAE decode."""

    wave_event_recorded: bool = False


class TiledAutoencoderKLMiniMaxH3(AutoencoderKLMiniMaxH3):
    """Decode spatial tiles in batches on one rank, or distributed over a process group.

    Single rank (no group, a group of one, or fewer tiles than ranks): equal-size tiles are
    decoded several per decoder call. The ViT decoder treats batch entries independently
    (per-sample attention, per-token norms and projections), so the values match the
    reference loop over tiles. The tiles per call are bounded by
    ``max_tiles_per_decoder_call`` and, once ``calibrate_tile_decode_memory`` has measured one
    tile, by the memory available when the call is made.

    Distributed: every group member decodes the same latents; all temporal and spatial tiles
    are sharded globally across the group, executed in deterministic 2-wave CUDA-graphed
    batches overlapped with async ``all_gather_single`` over kept frames only, and
    reconstructed in a single tile-box-major vectorized Triton stitch pass. Each rank retains
    the complete output. Encoding retains the reference implementation and RNG behavior.
    """

    tile_parallel_group: dist.ProcessGroup | None = None
    # Decoder activations grow linearly with the tiles per call; this bounds them
    # independently of the free memory (used by the single-rank per-clip path).
    max_tiles_per_decoder_call: int = 16
    # Deterministic wave batch bound for the global overlapped distributed decoder path
    # (21 tiles -> M=37,737 -> 148=2x74 2CTA pairs = 100% GB200 wave fill; ~2.5 GiB activations).
    distributed_max_tiles_per_wave: int = 25
    # Peak decoder bytes per latent element of a tile, from calibrate_tile_decode_memory.
    _decode_bytes_per_latent: float | None = None
    _audio_owner_group_rank: int | None = None
    _audio_wave_done_event: torch.cuda.Event | None = None
    _audio_overlap_state: AudioOverlapState | None = None
    _uint8_pixel_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    _in_startup_warmup: bool = False
    _silicon_tile_plans: dict[tuple[int, int, int | None], tuple[int, ...]] | None = None
    _pending_tile_calib: dict | None = None
    _rank0_output_only: bool | None = None

    def is_rank0_output_only(self) -> bool:
        """Whether distributed decode gathers and stitches on group rank 0 only."""
        if self._rank0_output_only is not None:
            return bool(self._rank0_output_only)
        return _env_vae_rank0_output_only()

    @contextmanager
    def rank0_output_only_context(self, enabled: bool = True) -> Iterator[None]:
        """Explicitly enable or disable rank-0-only distributed Video VAE assembly."""
        prev = self._rank0_output_only
        self._rank0_output_only = bool(enabled)
        try:
            yield
        finally:
            self._rank0_output_only = prev

    @contextmanager
    def startup_warmup_context(self) -> Iterator[None]:
        """Mark cold startup warmup so silicon-aware tile calibration waits for steady state."""
        prev = self._in_startup_warmup
        self._in_startup_warmup = True
        try:
            yield
        finally:
            self._in_startup_warmup = prev

    def has_pending_tile_calibration(self) -> bool:
        """Whether the most recent distributed decode recorded steady-state timing events."""
        return self._pending_tile_calib is not None

    def clear_pending_tile_calibration(self) -> None:
        """Discard any pending calibration state (e.g. on error unwind)."""
        self._pending_tile_calib = None

    @contextmanager
    def uint8_output_context(
        self,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> Iterator[None]:
        """Fuse tile stitching directly into ``[B, T, H, W, 3]`` uint8 when distributed."""
        prev = self._uint8_pixel_norm
        self._uint8_pixel_norm = (pixel_mean, pixel_std)
        try:
            yield
        finally:
            self._uint8_pixel_norm = prev

    @contextmanager
    def audio_overlap_context(
        self,
        owner_group_rank: int,
        wave_done_event: torch.cuda.Event | None,
    ) -> Iterator[AudioOverlapState]:
        """Coordinate asymmetric Video VAE body-wave completion with Audio VAE overlap."""
        state = AudioOverlapState()
        prev_owner = self._audio_owner_group_rank
        prev_event = self._audio_wave_done_event
        prev_state = self._audio_overlap_state
        self._audio_owner_group_rank = owner_group_rank
        self._audio_wave_done_event = wave_done_event
        self._audio_overlap_state = state
        try:
            yield state
        finally:
            self._audio_owner_group_rank = prev_owner
            self._audio_wave_done_event = prev_event
            self._audio_overlap_state = prev_state

    def cleanup(self) -> None:
        """Release private Video VAE CUDA graphs, pool handles, capture stream, and stitch LUTs."""
        cg_cache = getattr(self, "_vae_cg_cache", None)
        if cg_cache is not None:
            cg_cache.clear()
        self._vae_cg_pool = None
        self._vae_cg_stream = None
        lut_cache = getattr(self, "_vae_stitch_box_lut_cache", None)
        if lut_cache is not None:
            lut_cache.clear()
        plans = getattr(self, "_silicon_tile_plans", None)
        if plans is not None:
            plans.clear()
        self._pending_tile_calib = None
        cleanup_vae_attention_caches()

    def configure_parallel(self, group: dist.ProcessGroup | None = None) -> None:
        """Enable tile parallelism using the loaded VAE's spatial geometry."""
        if group is None:
            self.tile_parallel_group = None
            return
        for size, overlap in (
            (self.tile_sample_min_height, self.tile_sample_min_overlap_height),
            (self.tile_sample_min_width, self.tile_sample_min_overlap_width),
        ):
            if size <= 0 or overlap <= 0 or overlap >= size:
                raise ValueError("VAE tile overlap must be positive and smaller than tile size.")
            if size % self.spatial_compression_ratio or overlap % self.spatial_compression_ratio:
                raise ValueError("VAE tile geometry must align to the spatial compression ratio.")
        self.use_tiling = True
        self.tile_parallel_group = group

    @torch.inference_mode()
    def calibrate_tile_decode_memory(self) -> None:
        """Measure the decoder's peak memory for one tile of this VAE's tile geometry.

        Decodes one zero tile of ``tile_sample_min_height x tile_sample_min_width`` pixels over
        one temporal clip under the fp16 autocast the pipeline decodes with, and keeps the peak
        bytes per latent element, input included. The decoder runs eagerly here, before any
        ``torch.compile``, so the figure is an upper bound for the compiled decoder. Resets the
        device's peak-memory statistics, so call it once after loading rather than while a
        request is being accounted. Without calibration only ``max_tiles_per_decoder_call``
        bounds a batch. Does nothing off the GPU.
        """
        device = next(self.decoder.parameters()).device
        if device.type != "cuda":
            return
        ratio = self.spatial_compression_ratio
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        tile = torch.zeros(
            (
                1,
                self.config.latent_channels,
                self.tokens_chunk_size + self.token_overlap,
                self.tile_sample_min_height // ratio,
                self.tile_sample_min_width // ratio,
            ),
            device=device,
        )
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            self.decoder(self.post_quant_conv(tile))
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - allocated
        self._decode_bytes_per_latent = peak / tile.numel()
        logger.info(
            f"MiniMax-H3 VAE decode: one {tuple(tile.shape[2:])} latent tile peaks at "
            f"{peak / 2**20:.0f} MiB, {available_device_bytes(device) / 2**30:.1f} GiB available "
            f"at load; up to {self.max_tiles_per_decoder_call} tiles per call."
        )

    def _tiles_per_decoder_call(self, tile: torch.Tensor, remaining: int) -> int:
        """Tiles for the next decoder call: the upper bound, cut to what the available memory holds.

        The count varies with the available memory and on the last chunk, so the decoder's
        batch dimension is dynamic; the compiled decoder blocks must not pin it. The fraction
        of the memory left unused covers the gathered output tiles of the distributed path.
        """
        count = min(self.max_tiles_per_decoder_call, remaining)
        if self._decode_bytes_per_latent and tile.device.type == "cuda":
            per_tile = self._decode_bytes_per_latent * tile.numel()
            budget = available_device_bytes(tile.device) * TILE_DECODE_MEMORY_FRACTION
            count = min(count, int(budget // per_tile))
        return max(1, count)

    def _group_tiles_per_decoder_call(
        self, tile: torch.Tensor, remaining: int, group: dist.ProcessGroup
    ) -> int:
        """The smallest ``_tiles_per_decoder_call`` over the group, so every rank gathers equal batches."""
        count = torch.tensor(self._tiles_per_decoder_call(tile, remaining), device=tile.device)
        dist.all_reduce(count, op=dist.ReduceOp.MIN, group=group)
        return int(count.item())

    def _tile_geometry(
        self, z: torch.Tensor
    ) -> tuple[list[tuple[int, int, int, int]], int, list[int], list[int]]:
        """Latent tile boxes (y, h, x, w) in row-major order, the column count and the overlaps."""
        ratio = self.spatial_compression_ratio
        height, width = z.shape[-2] * ratio, z.shape[-1] * ratio
        y_starts, y_lengths, y_overlaps = self._split_tiles(
            height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x_starts, x_lengths, x_overlaps = self._split_tiles(
            width, self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        tiles = [
            (y // ratio, h // ratio, x // ratio, w // ratio)
            for y, h in zip(y_starts, y_lengths)
            for x, w in zip(x_starts, x_lengths)
        ]
        return tiles, len(x_starts), y_overlaps, x_overlaps

    def _decoder_graph_key(
        self,
        batch_tiles: int,
        channels: int,
        t_clip_lat: int,
        h_lat: int,
        w_lat: int,
        dtype: torch.dtype,
        device: torch.device,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype | None,
        kept_ranges: tuple[tuple[int, int], ...],
    ) -> tuple | None:
        first_param = next(self.decoder.parameters(), None)
        if first_param is None or first_param.device != device:
            return None
        blocks = getattr(self.decoder, "transformer_blocks", None)
        first_block_id = id(blocks[0]) if blocks and len(blocks) > 0 else 0
        return (
            batch_tiles,
            channels,
            t_clip_lat,
            h_lat,
            w_lat,
            dtype,
            device,
            autocast_enabled,
            autocast_dtype,
            kept_ranges,
            int(first_param.data_ptr()),
            first_block_id,
            vae_attention_backend_name(),
            vae_rmsnorm_mode_name(),
        )

    def _ensure_decoder_graphs_captured(
        self,
        needed_batch_sizes: list[int],
        channels: int,
        t_clip_lat: int,
        h_lat: int,
        w_lat: int,
        dtype: torch.dtype,
        device: torch.device,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype | None,
        kept_ranges: tuple[tuple[int, int], ...],
    ) -> None:
        """Prewarm direct decoder (graph-off target) or capture CUDA graphs (default pipeline)."""
        if get_target_policy().default_video_vae_graph_off:
            if device.type != "cuda" or torch.is_grad_enabled() or not needed_batch_sizes:
                return
            warmed = getattr(self, "_vae_direct_warm_keys", None)
            if warmed is None:
                warmed = set()
                self._vae_direct_warm_keys = warmed
            ac_dtype = autocast_dtype if autocast_dtype is not None else torch.float16
            for b_sz in needed_batch_sizes:
                key = self._decoder_graph_key(
                    b_sz,
                    channels,
                    t_clip_lat,
                    h_lat,
                    w_lat,
                    dtype,
                    device,
                    autocast_enabled,
                    autocast_dtype,
                    kept_ranges,
                )
                if key is None or key in warmed:
                    continue
                # Preserve direct-body prewarming before asynchronous VAE waves.
                torch.cuda.synchronize(device)
                sample = torch.zeros(
                    (b_sz, channels, t_clip_lat, h_lat, w_lat), dtype=dtype, device=device
                )
                with (
                    torch.inference_mode(),
                    torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=autocast_enabled),
                    vae_fast_decode_context(True),
                ):
                    for _ in range(2):
                        _extract_kept_frames(
                            self.decoder(self.post_quant_conv(sample)), kept_ranges
                        )
                torch.cuda.synchronize(device)
                warmed.add(key)
            return
        if (
            device.type != "cuda"
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
            or not needed_batch_sizes
        ):
            return

        cache = getattr(self, "_vae_cg_cache", None)
        if cache is None:
            cache = {}
            self._vae_cg_cache = cache

        missing: list[tuple[int, tuple]] = []
        for b_sz in needed_batch_sizes:
            key = self._decoder_graph_key(
                b_sz,
                channels,
                t_clip_lat,
                h_lat,
                w_lat,
                dtype,
                device,
                autocast_enabled,
                autocast_dtype,
                kept_ranges,
            )
            if key is not None and key not in cache:
                missing.append((b_sz, key))
        if not missing:
            return

        if len(cache) + len(missing) > _VAE_CG_CACHE_MAX:
            cache.clear()

        pool = getattr(self, "_vae_cg_pool", None)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self._vae_cg_pool = pool

        capture_stream = getattr(self, "_vae_cg_stream", None)
        if capture_stream is None or capture_stream.device != device:
            capture_stream = torch.cuda.Stream(device=device)
            self._vae_cg_stream = capture_stream

        # Ensure all streams are idle during one-time warmup graph capture.
        torch.cuda.synchronize(device)

        ac_dtype = autocast_dtype if autocast_dtype is not None else torch.float16
        for b_sz, key in missing:
            try:
                static_in = torch.zeros(
                    (b_sz, channels, t_clip_lat, h_lat, w_lat),
                    dtype=dtype,
                    device=device,
                )
                with (
                    torch.inference_mode(),
                    torch.cuda.stream(capture_stream),
                    torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=autocast_enabled),
                    vae_fast_decode_context(True),
                ):
                    for _ in range(2):
                        _extract_kept_frames(
                            self.decoder(self.post_quant_conv(static_in)), kept_ranges
                        )
                capture_stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                with (
                    torch.inference_mode(),
                    torch.cuda.graph(graph, pool=pool, stream=capture_stream),
                    torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=autocast_enabled),
                    vae_fast_decode_context(True),
                ):
                    static_out = _extract_kept_frames(
                        self.decoder(self.post_quant_conv(static_in)), kept_ranges
                    )
                capture_stream.synchronize()
                cache[key] = (graph, static_in, static_out)
                logger.info(
                    f"MiniMax-H3 Video VAE: captured CUDA graph for wave batch={b_sz} "
                    f"latent={tuple(static_in.shape)} -> kept={tuple(static_out.shape)}."
                )
            except Exception as exc:
                logger.warning(
                    f"MiniMax-H3 Video VAE CUDA graph capture failed for batch={b_sz} ({exc}); "
                    "falling back to eager/compiled wave execution."
                )
                cache[key] = False

    def _run_decoder_wave(
        self,
        batch_z: torch.Tensor,
        kept_ranges: tuple[tuple[int, int], ...],
        autocast_enabled: bool,
        autocast_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        """Decode one wave directly (graph-off target) or via cached CUDA graph (default pipeline)."""
        if get_target_policy().default_video_vae_graph_off:
            with vae_fast_decode_context(True):
                return _extract_kept_frames(
                    self.decoder(self.post_quant_conv(batch_z)), kept_ranges
                )
        cache = getattr(self, "_vae_cg_cache", None)
        if cache:
            key = self._decoder_graph_key(
                int(batch_z.shape[0]),
                int(batch_z.shape[1]),
                int(batch_z.shape[2]),
                int(batch_z.shape[3]),
                int(batch_z.shape[4]),
                batch_z.dtype,
                batch_z.device,
                autocast_enabled,
                autocast_dtype,
                kept_ranges,
            )
            entry = cache.get(key) if key is not None else None
            if entry and entry is not False:
                graph, static_in, static_out = entry
                static_in.copy_(batch_z)
                graph.replay()
                return static_out
        with vae_fast_decode_context(True):
            return _extract_kept_frames(self.decoder(self.post_quant_conv(batch_z)), kept_ranges)

    def _get_stitch_box_luts(
        self,
        *,
        height: int,
        width: int,
        tile_h: int,
        tile_w: int,
        y_starts: list[int],
        y_overlaps: list[int],
        x_starts: list[int],
        x_overlaps: list[int],
        num_chunks: int,
        pad_tokens: int,
        z_frames_padded: int,
        l_main: int,
        l_ov: int,
        world_size: int,
        wave_plan: tuple[int, ...],
        audio_owner_rank: int | None,
        tile_owner_slot: list[tuple[int, int]],
        device: torch.device,
        rank_tile_counts: tuple[int, ...] | None = None,
        compact_rank0: bool = False,
    ):
        """Build and cache tile-box descriptors, temporal LUTs, and flat tile indices on ``device``."""
        cache = getattr(self, "_vae_stitch_box_lut_cache", None)
        if cache is None:
            cache = {}
            self._vae_stitch_box_lut_cache = cache

        key = (
            height,
            width,
            tile_h,
            tile_w,
            tuple(y_starts),
            tuple(y_overlaps),
            tuple(x_starts),
            tuple(x_overlaps),
            num_chunks,
            pad_tokens,
            z_frames_padded,
            l_main,
            l_ov,
            world_size,
            wave_plan,
            audio_owner_rank,
            rank_tile_counts,
            bool(compact_rank0),
            device,
        )
        entry = cache.get(key)
        if entry is not None:
            return entry

        rows = len(y_starts)
        cols = len(x_starts)
        num_spatial = rows * cols
        total_tiles = num_chunks * num_spatial

        slot_to_wave: list[tuple[int, int, int, int]] = []
        ss = 0
        for wave_idx, w_slots in enumerate(wave_plan):
            for s_off in range(w_slots):
                slot_to_wave.append((wave_idx, ss, w_slots, s_off))
            ss += w_slots

        tile_lut_host = [0] * total_tiles
        if compact_rank0:
            wave_rank_counts = [[0] * world_size for unused_wave in wave_plan]
            for owner_rank, slot in tile_owner_slot:
                wave_idx, unused_ss, unused_ws, unused_soff = slot_to_wave[slot]
                wave_rank_counts[wave_idx][owner_rank] += 1
            wave_rank_base = [[0] * world_size for unused_wave in wave_plan]
            running_offset = 0
            for wave_idx in range(len(wave_plan)):
                for peer_rank in range(world_size):
                    wave_rank_base[wave_idx][peer_rank] = running_offset
                    running_offset += wave_rank_counts[wave_idx][peer_rank]
            assert running_offset == total_tiles, (
                f"Compact rank-0 LUT offset {running_offset} != total_tiles {total_tiles}"
            )
            for tile_idx in range(total_tiles):
                owner_rank, slot = tile_owner_slot[tile_idx]
                wave_idx, unused_ss, unused_ws, s_off = slot_to_wave[slot]
                tile_lut_host[tile_idx] = wave_rank_base[wave_idx][owner_rank] + s_off
        else:
            for tile_idx in range(total_tiles):
                owner_rank, slot = tile_owner_slot[tile_idx]
                unused_wave_idx, w_ss, w_slots, s_off = slot_to_wave[slot]
                tile_lut_host[tile_idx] = w_ss * world_size + owner_rank * w_slots + s_off

        # Disjoint spatial output box descriptors (length num_spatial = rows * cols)
        box_y0: list[int] = []
        box_h: list[int] = []
        box_x0: list[int] = []
        box_w: list[int] = []
        box_y_ov: list[int] = []
        box_top_sp: list[int] = []
        box_x_ov: list[int] = []
        box_left_sp: list[int] = []
        for i in range(rows):
            y0 = y_starts[i]
            bh = (y_starts[i + 1] if i < rows - 1 else height) - y0
            y_ov_top = min(tile_h, y_overlaps[i - 1]) if i > 0 else 0
            for j in range(cols):
                x0 = x_starts[j]
                bw = (x_starts[j + 1] if j < cols - 1 else width) - x0
                x_ov_left = min(tile_w, x_overlaps[j - 1]) if j > 0 else 0
                box_y0.append(y0)
                box_h.append(bh)
                box_x0.append(x0)
                box_w.append(bw)
                box_y_ov.append(y_ov_top)
                box_top_sp.append((i - 1) * cols + j if i > 0 else -1)
                box_x_ov.append(x_ov_left)
                box_left_sp.append(i * cols + (j - 1) if j > 0 else -1)
        max_box_h = max(box_h)
        max_box_w = max(box_w)

        # Temporal LUTs
        token_drop = self.config.token_drop
        temporal_ratio = self.temporal_compression_ratio
        tokens_chunk_size = self.tokens_chunk_size
        frame_overlap = self.frame_overlap

        t_out_raw = num_chunks * l_main + (l_ov if token_drop > 0 else 0)
        if pad_tokens > 0:
            intra_tail = self.config.clip_length % temporal_ratio
            num_before = z_frames_padded - pad_tokens
            pad_frames = sum(
                intra_tail
                if intra_tail and (num_before + k) % tokens_chunk_size == 0
                else temporal_ratio
                for k in range(pad_tokens)
            )
            t_out = t_out_raw - pad_frames
        else:
            t_out = t_out_raw

        t_cb = [0] * t_out
        t_fb = [0] * t_out
        t_ca = [-1] * t_out
        t_fa = [0] * t_out
        t_w = [1.0] * t_out
        for t in range(t_out):
            c_idx, r = divmod(t, l_main)
            if c_idx < num_chunks:
                t_cb[t] = c_idx
                t_fb[t] = r
                if token_drop > 0 and c_idx > 0 and r < frame_overlap:
                    ov_len = min(l_ov, l_main, frame_overlap)
                    if r < ov_len:
                        t_ca[t] = c_idx - 1
                        t_fa[t] = l_main + r
                        t_w[t] = r / ov_len
            else:
                t_cb[t] = num_chunks - 1
                t_fb[t] = l_main + r

        def _i32(vals: list[int]) -> torch.Tensor:
            return torch.tensor(vals, dtype=torch.int32, device=device)

        def _f32(vals: list[float]) -> torch.Tensor:
            return torch.tensor(vals, dtype=torch.float32, device=device)

        entry = (
            _i32(tile_lut_host),
            (
                _i32(box_y0),
                _i32(box_h),
                _i32(box_x0),
                _i32(box_w),
                _i32(box_y_ov),
                _i32(box_top_sp),
                _i32(box_x_ov),
                _i32(box_left_sp),
            ),
            (_i32(t_cb), _i32(t_fb), _i32(t_ca), _i32(t_fa), _f32(t_w)),
            max_box_h,
            max_box_w,
        )
        if len(cache) >= _VAE_STITCH_LUT_CACHE_MAX:
            cache.clear()
        cache[key] = entry
        return entry

    def finalize_pending_tile_calibration(
        self,
        audio_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None,
        *,
        hot_sm_clock_mhz: float | None = None,
    ) -> tuple[int, ...] | None:
        """All-gather steady-state per-rank VAE timings & hot SM clocks, solve minimax counts, and pre-capture graphs.

        Runs once at the end of the first post-startup request (``warmup_runs: 1``), so all
        subsequent measured requests execute with zero extra syncs, zero graph captures,
        strictly one decoder graph replay per rank, and the clock-anchored silicon-optimal
        integer tile counts.
        """
        calib = self._pending_tile_calib
        if calib is None:
            return None
        self._pending_tile_calib = None

        device: torch.device = calib["device"]
        group: dist.ProcessGroup = calib["group"]
        world_size: int = calib["world_size"]
        rank: int = calib["rank"]
        plan_key: tuple[int, int, int | None] = calib["plan_key"]
        total_tiles: int = calib["total_tiles"]
        n_local: int = calib["n_local"]
        baseline_counts: tuple[int, ...] = calib["baseline_counts"]
        audio_owner_rank: int | None = calib["audio_owner_rank"]

        cur_stream = torch.cuda.current_stream(device)
        cur_stream.synchronize()
        audio_ms = 0.0
        if audio_events is not None:
            ev_aud_start, ev_aud_end = audio_events
            ev_aud_end.synchronize()
            audio_ms = max(0.0, float(ev_aud_start.elapsed_time(ev_aud_end)))

        live_vid_ms = float(calib["ev_vid_start"].elapsed_time(calib["ev_vid_end"]))
        ag_ms = float(calib["ev_ag_start"].elapsed_time(calib["ev_ag_end"]))
        stitch_ms = float(calib["ev_ag_end"].elapsed_time(calib["ev_stitch_end"]))

        rate_source_req = _env_vae_tile_rate_source()
        use_nvml_clocks = rate_source_req != "measured"
        clk_samples: list[float] = []
        if use_nvml_clocks:
            if (
                hot_sm_clock_mhz is not None
                and math.isfinite(hot_sm_clock_mhz)
                and hot_sm_clock_mhz >= 100.0
            ):
                clk_samples.append(float(hot_sm_clock_mhz))
            pre_clk = float(calib.get("pre_wave_clk_mhz", 0.0))
            if math.isfinite(pre_clk) and pre_clk >= 100.0:
                clk_samples.append(pre_clk)

        # Default (calib_reps=1) uses the in-context post-DiT steady-state live w=0 decoder wave
        # directly (zero extra warmup latency, zero post-idle thermal boost distortion).
        vid_ms = live_vid_ms
        sync_samples_ms: list[float] = []

        fixed_overhead_ms = _env_vae_fixed_overhead_ms()
        local_ms_per_tile = max(vid_ms - fixed_overhead_ms, 1e-3) / max(1, n_local)
        local_hot_clk_mhz = (
            float(sum(clk_samples) / len(clk_samples)) if (use_nvml_clocks and clk_samples) else 0.0
        )

        # Memory-safe per-rank tile upper bound when calibrate_tile_decode_memory has run
        # (packed into the existing single all_gather_into_tensor; 0 extra collectives).
        local_mem_cap = 0.0
        if self._decode_bytes_per_latent and device.type == "cuda":
            tile_lat_numel = (
                calib["batch"]
                * calib["c_lat"]
                * calib["t_clip_lat"]
                * calib["h_lat"]
                * calib["w_lat"]
            )
            per_tile_bytes = self._decode_bytes_per_latent * float(tile_lat_numel)
            if per_tile_bytes > 0.0:
                budget_bytes = available_device_bytes(device) * TILE_DECODE_MEMORY_FRACTION
                local_mem_cap = float(
                    max(baseline_counts[rank], int(budget_bytes // per_tile_bytes))
                )

        local_stats = torch.tensor(
            [local_ms_per_tile, ag_ms, stitch_ms, audio_ms, local_hot_clk_mhz, local_mem_cap],
            dtype=torch.float32,
            device=device,
        )
        gathered_stats = torch.empty((world_size, 6), dtype=torch.float32, device=device)
        dist.all_gather_into_tensor(gathered_stats, local_stats, group=group)
        stats_cpu = gathered_stats.cpu().tolist()

        ms_per_tile_meas = [float(row[0]) for row in stats_cpu]
        hot_clks_all = [float(row[4]) for row in stats_cpu]
        mem_caps_all = [int(row[5]) for row in stats_cpu]
        per_rank_mem_caps = mem_caps_all if any(c > 0 for c in mem_caps_all) else None

        eff_ms_per_tile, rate_mode = _compute_effective_ms_per_tile(
            ms_per_tile_meas,
            hot_clks_all if use_nvml_clocks else None,
            rate_source=rate_source_req,
        )
        rank0_only_calib = bool(calib.get("rank0_only", False))
        # The slowest producer arrives last at gather/AllGather, so min_r(ag_ms) isolates pure transfer time.
        pure_ag_ms = min(max(0.0, float(row[1])) for row in stats_cpu)
        if rank0_only_calib:
            owner_stitch_ms = max(0.0, float(stats_cpu[0][2]))
        else:
            owner_stitch_ms = (
                max(0.0, float(stats_cpu[audio_owner_rank][2]))
                if audio_owner_rank is not None and 0 <= audio_owner_rank < world_size
                else max(0.0, float(stats_cpu[0][2]))
            )
        owner_audio_ms = (
            max(0.0, float(stats_cpu[audio_owner_rank][3]))
            if audio_owner_rank is not None and 0 <= audio_owner_rank < world_size
            else 0.0
        )

        env_max_extra = _env_vae_max_extra_slots()
        optimal_counts, base_cost_ms, opt_cost_ms = _solve_silicon_aware_tile_counts(
            total_tiles=total_tiles,
            world_size=world_size,
            ms_per_tile=eff_ms_per_tile,
            baseline_counts=baseline_counts,
            audio_owner_rank=audio_owner_rank,
            audio_ms=owner_audio_ms,
            allgather_ms=pure_ag_ms,
            stitch_ms=owner_stitch_ms,
            fixed_overhead_ms=fixed_overhead_ms,
            max_extra_slots=env_max_extra,
            unconstrained=(env_max_extra is None),
            per_rank_max_tiles=per_rank_mem_caps,
        )

        plans = getattr(self, "_silicon_tile_plans", None)
        if plans is None:
            plans = {}
            self._silicon_tile_plans = plans
        plans[plan_key] = optimal_counts

        if optimal_counts != baseline_counts:
            _, new_tile_owner_slot = _assign_distributed_tiles_by_counts(
                total_tiles, optimal_counts
            )
            new_local = optimal_counts[rank]
            if new_local > 0 and new_local != n_local:
                self._ensure_decoder_graphs_captured(
                    [new_local * calib["batch"]],
                    calib["c_lat"],
                    calib["t_clip_lat"],
                    calib["h_lat"],
                    calib["w_lat"],
                    calib["z_dtype"],
                    device,
                    calib["autocast_enabled"],
                    calib["autocast_dtype"],
                    calib["kept_ranges"],
                )
            if not rank0_only_calib or rank == 0:
                self._get_stitch_box_luts(
                    height=calib["height"],
                    width=calib["width"],
                    tile_h=calib["tile_h"],
                    tile_w=calib["tile_w"],
                    y_starts=calib["y_starts"],
                    y_overlaps=calib["y_overlaps"],
                    x_starts=calib["x_starts"],
                    x_overlaps=calib["x_overlaps"],
                    num_chunks=calib["num_chunks"],
                    pad_tokens=calib["pad_tokens"],
                    z_frames_padded=calib["z_frames_padded"],
                    l_main=calib["l_main"],
                    l_ov=calib["l_ov"],
                    world_size=world_size,
                    wave_plan=(max(optimal_counts),),
                    audio_owner_rank=audio_owner_rank,
                    tile_owner_slot=new_tile_owner_slot,
                    device=device,
                    rank_tile_counts=optimal_counts,
                    compact_rank0=rank0_only_calib,
                )
            dist.barrier(group=group)

        if rank == 0:
            meas_str = ", ".join(f"{t:.3f}" for t in ms_per_tile_meas)
            max_extra_str = "unconstrained" if env_max_extra is None else str(env_max_extra)
            if rate_mode == "measured":
                logger.info(
                    f"MiniMax-H3 Video VAE silicon-aware tile rebalance (measured, "
                    f"sync_waves={len(sync_samples_ms)}, fixed={fixed_overhead_ms:.2f}ms, "
                    f"max_extra={max_extra_str}): "
                    f"ms/tile=[{meas_str}] audio={owner_audio_ms:.2f}ms ag={pure_ag_ms:.2f}ms "
                    f"stitch0={owner_stitch_ms:.2f}ms | counts {list(baseline_counts)} -> "
                    f"{list(optimal_counts)} (pred {base_cost_ms:.2f}ms -> {opt_cost_ms:.2f}ms, "
                    f"delta {opt_cost_ms - base_cost_ms:.2f}ms)"
                )
            else:
                eff_str = ", ".join(f"{t:.3f}" for t in eff_ms_per_tile)
                clk_str = ", ".join(f"{c:.0f}" for c in hot_clks_all)
                logger.info(
                    f"MiniMax-H3 Video VAE clock-aware tile rebalance ({rate_mode}, "
                    f"sync_waves={len(sync_samples_ms)}, fixed={fixed_overhead_ms:.2f}ms, "
                    f"max_extra={max_extra_str}): "
                    f"meas_ms/tile=[{meas_str}] clks_mhz=[{clk_str}] eff_ms/tile=[{eff_str}] "
                    f"audio={owner_audio_ms:.2f}ms ag={pure_ag_ms:.2f}ms stitch0={owner_stitch_ms:.2f}ms | "
                    f"counts {list(baseline_counts)} -> {list(optimal_counts)} "
                    f"(pred {base_cost_ms:.2f}ms -> {opt_cost_ms:.2f}ms, "
                    f"delta {opt_cost_ms - base_cost_ms:.2f}ms)"
                )
        return optimal_counts

    def _decode(self, z: torch.Tensor) -> torch.Tensor | None:
        """Use exact stock single-rank decode when unparallelized; global overlapped decode when distributed."""
        group = self.tile_parallel_group
        if not self.use_tiling or group is None or dist.get_world_size(group) <= 1:
            return super()._decode(z)
        return self._decode_distributed_global(z, group)

    def _decode_distributed_global(
        self, z: torch.Tensor, group: dist.ProcessGroup
    ) -> torch.Tensor | None:
        """Global temporal+spatial sharding, CUDA-graphed 2-wave overlap, and coalesced box stitch."""
        self._pending_tile_calib = None
        overlap_state = self._audio_overlap_state
        if overlap_state is not None:
            overlap_state.wave_event_recorded = False
        if z.device.type != "cuda":
            return super()._decode(z)

        tokens_chunk_size = self.tokens_chunk_size
        token_drop = self.config.token_drop
        temporal_ratio = self.temporal_compression_ratio
        chunk_num_frames = tokens_chunk_size * temporal_ratio
        frame_pre_padding = self.frame_pre_padding
        token_overlap = self.token_overlap

        num_tokens = z.shape[2] + token_drop
        pad_tokens = (-num_tokens) % tokens_chunk_size
        num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
        if num_chunks <= 0:
            return super()._decode(z)

        z_work = (
            torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
            if pad_tokens > 0
            else z
        )

        ratio = self.spatial_compression_ratio
        height, width = z_work.shape[-2] * ratio, z_work.shape[-1] * ratio
        y_starts, y_lengths, y_overlaps = self._split_tiles(
            height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x_starts, x_lengths, x_overlaps = self._split_tiles(
            width, self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        tiles = [
            (y // ratio, h // ratio, x // ratio, w // ratio)
            for y, h in zip(y_starts, y_lengths)
            for x, w in zip(x_starts, x_lengths)
        ]
        num_spatial = len(tiles)
        total_tiles = num_chunks * num_spatial
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)

        tile_shapes = {(h_l, w_l) for _, h_l, _, w_l in tiles}
        t_clip_lat = tokens_chunk_size + token_overlap
        t_clip_pix = t_clip_lat * temporal_ratio
        if (
            len(tile_shapes) != 1
            or total_tiles < world_size
            or z_work.shape[2] < (num_chunks - 1) * tokens_chunk_size + t_clip_lat
        ):
            return super()._decode(z)

        r0 = (frame_pre_padding, min(chunk_num_frames, t_clip_pix))
        l_main = r0[1] - r0[0]
        if token_drop > 0:
            r1 = (chunk_num_frames + frame_pre_padding, min(2 * chunk_num_frames, t_clip_pix))
            l_ov = r1[1] - r1[0]
            kept_ranges: tuple[tuple[int, int], ...] = (r0, r1)
        else:
            l_ov = 0
            kept_ranges = (r0,)
        if l_main <= 0 or (token_drop > 0 and l_ov <= 0):
            return super()._decode(z)

        h_lat, w_lat = next(iter(tile_shapes))
        batch, c_lat = int(z_work.shape[0]), int(z_work.shape[1])
        slots = (total_tiles + world_size - 1) // world_size

        # Pure deterministic wave plan agreed identically across all ranks (zero collectives).
        max_wave = min(self.distributed_max_tiles_per_wave, slots)
        wave_plan = _plan_distributed_waves(slots, max_wave)

        audio_owner_rank = self._audio_owner_group_rank
        owner_tiles, tile_owner_slot, use_asym = _assign_distributed_tiles(
            total_tiles, world_size, wave_plan, audio_owner_rank
        )
        effective_audio_owner = audio_owner_rank if use_asym else None
        baseline_counts = tuple(len(owner_tiles[r]) for r in range(world_size))
        plan_key = (total_tiles, world_size, effective_audio_owner)

        rank_tile_counts_key: tuple[int, ...] | None = None
        env_counts = _env_vae_tile_counts(total_tiles, world_size) if len(wave_plan) == 1 else None
        if len(wave_plan) == 1:
            custom_counts = env_counts
            if custom_counts is None and _env_vae_tile_rebalance_enabled():
                plans = getattr(self, "_silicon_tile_plans", None)
                if plans is not None:
                    custom_counts = plans.get(plan_key)
            if custom_counts is not None and custom_counts != baseline_counts:
                owner_tiles, tile_owner_slot = _assign_distributed_tiles_by_counts(
                    total_tiles, custom_counts
                )
                slots = max(custom_counts)
                wave_plan = (slots,)
                rank_tile_counts_key = custom_counts

        do_calib = (
            len(wave_plan) == 1
            and world_size >= 2
            and _env_vae_tile_rebalance_enabled()
            and env_counts is None
            and not self._in_startup_warmup
            and (self._silicon_tile_plans is None or plan_key not in self._silicon_tile_plans)
        )

        own_indices = owner_tiles[rank]

        wave_spans: list[tuple[int, int]] = []
        ss = 0
        for w_slots in wave_plan:
            wave_spans.append((ss, w_slots))
            ss += w_slots

        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else None

        # Pre-capture any missing CUDA graphs BEFORE launching any async NCCL collectives.
        needed_batch_sizes = sorted(
            {
                len(own_indices[s : s + w]) * batch
                for s, w in wave_spans
                if len(own_indices[s : s + w]) > 0
            }
        )
        self._ensure_decoder_graphs_captured(
            needed_batch_sizes,
            c_lat,
            t_clip_lat,
            h_lat,
            w_lat,
            z_work.dtype,
            z_work.device,
            autocast_enabled,
            autocast_dtype,
            kept_ranges,
        )

        rank0_only = self.is_rank0_output_only() and not getattr(self, "use_slicing", False)
        dst_rank = 0
        dst_global_rank = dist.get_global_rank(group, dst_rank) if rank0_only else 0
        peer_global_ranks = (
            [dist.get_global_rank(group, peer_rank) for peer_rank in range(world_size)]
            if rank0_only
            else []
        )
        wave_rank_counts: list[list[int]] = []
        wave_rank_offsets: list[list[int]] = []
        if rank0_only:
            running_tile_offset = 0
            for slot_start, w_slots in wave_spans:
                counts_this_wave: list[int] = []
                offsets_this_wave: list[int] = []
                for peer_rank in range(world_size):
                    peer_count = len(owner_tiles[peer_rank][slot_start : slot_start + w_slots])
                    counts_this_wave.append(peer_count)
                    offsets_this_wave.append(running_tile_offset)
                    running_tile_offset += peer_count
                wave_rank_counts.append(counts_this_wave)
                wave_rank_offsets.append(offsets_this_wave)
            assert running_tile_offset == total_tiles, (
                f"Rank-0 gather layout count {running_tile_offset} != total_tiles {total_tiles}"
            )
            if wave_rank_counts and any(tile_cnt == 0 for tile_cnt in wave_rank_counts[0]):
                dist.barrier(group=group)

        gathered_flat: torch.Tensor | None = None
        pending_comms: list[tuple[dist.Work, object]] = []
        c_out = t_kept = tile_h = tile_w = 0
        out_dtype: torch.dtype | None = None
        audio_wave_event = self._audio_wave_done_event
        all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)

        cur_stream = (
            torch.cuda.current_stream(z_work.device) if z_work.device.type == "cuda" else None
        )
        pre_wave_clk_mhz = (
            _sample_local_sm_clock_mhz(z_work.device)
            if (do_calib and _env_vae_tile_rate_source() != "measured")
            else 0.0
        )
        ev_vid_start = torch.cuda.Event(enable_timing=True) if do_calib else None
        ev_vid_end = torch.cuda.Event(enable_timing=True) if do_calib else None
        ev_ag_start = torch.cuda.Event(enable_timing=True) if do_calib else None
        ev_ag_end = torch.cuda.Event(enable_timing=True) if do_calib else None
        ev_stitch_end = torch.cuda.Event(enable_timing=True) if do_calib else None
        vid_events_recorded = False
        wave0_graph_key: tuple | None = None

        for wave_idx, (slot_start, w_slots) in enumerate(wave_spans):
            wave_own = own_indices[slot_start : slot_start + w_slots]
            n_local = len(wave_own)
            local_kept: torch.Tensor | None = None
            if n_local > 0:
                chunk_tensors = []
                for g in wave_own:
                    c_idx, sp_idx = divmod(g, num_spatial)
                    t0 = c_idx * tokens_chunk_size
                    y0, h0, x0, w0 = tiles[sp_idx]
                    chunk_tensors.append(
                        z_work[:, :, t0 : t0 + t_clip_lat, y0 : y0 + h0, x0 : x0 + w0]
                    )
                batch_z = torch.cat(chunk_tensors, dim=0)
                if do_calib and wave_idx == 0:
                    wave0_graph_key = self._decoder_graph_key(
                        int(batch_z.shape[0]),
                        int(batch_z.shape[1]),
                        int(batch_z.shape[2]),
                        int(batch_z.shape[3]),
                        int(batch_z.shape[4]),
                        batch_z.dtype,
                        batch_z.device,
                        autocast_enabled,
                        autocast_dtype,
                        kept_ranges,
                    )
                    assert ev_vid_start is not None and ev_vid_end is not None
                    ev_vid_start.record(cur_stream)
                local_kept = self._run_decoder_wave(
                    batch_z, kept_ranges, autocast_enabled, autocast_dtype
                )
                if do_calib and wave_idx == 0:
                    assert ev_vid_end is not None
                    ev_vid_end.record(cur_stream)
                    vid_events_recorded = True
                if out_dtype is None:
                    unused_batch_tiles, c_out, t_kept, tile_h, tile_w = local_kept.shape
                    out_dtype = local_kept.dtype
                if gathered_flat is None and (not rank0_only or rank == dst_rank):
                    alloc_tiles = total_tiles if rank0_only else world_size * slots
                    gathered_flat = torch.empty(
                        (alloc_tiles, batch, c_out, t_kept, tile_h, tile_w),
                        dtype=out_dtype,
                        device=z_work.device,
                    )

            if rank0_only:
                if rank == dst_rank:
                    assert gathered_flat is not None and out_dtype is not None
                    dst_offset = wave_rank_offsets[wave_idx][dst_rank]
                    if n_local > 0:
                        assert local_kept is not None
                        gathered_flat[dst_offset : dst_offset + n_local].copy_(
                            local_kept.view(n_local, batch, c_out, t_kept, tile_h, tile_w)
                        )
                    if do_calib and wave_idx == 0:
                        if not vid_events_recorded:
                            assert ev_vid_start is not None and ev_vid_end is not None
                            ev_vid_start.record(cur_stream)
                            ev_vid_end.record(cur_stream)
                            vid_events_recorded = True
                        assert ev_ag_start is not None
                        ev_ag_start.record(cur_stream)
                    p2p_ops: list[dist.P2POp] = []
                    keepalive_views: list[torch.Tensor] = []
                    for peer_rank in range(world_size):
                        if peer_rank == dst_rank:
                            continue
                        peer_count = wave_rank_counts[wave_idx][peer_rank]
                        if peer_count <= 0:
                            continue
                        peer_offset = wave_rank_offsets[wave_idx][peer_rank]
                        recv_slice = gathered_flat[peer_offset : peer_offset + peer_count]
                        keepalive_views.append(recv_slice)
                        p2p_ops.append(
                            dist.P2POp(
                                dist.irecv,
                                recv_slice,
                                peer=peer_global_ranks[peer_rank],
                                group=group,
                            )
                        )
                    if p2p_ops:
                        for p2p_work in dist.batch_isend_irecv(p2p_ops):
                            pending_comms.append((p2p_work, keepalive_views))
                else:
                    if do_calib and wave_idx == 0:
                        if not vid_events_recorded:
                            assert ev_vid_start is not None and ev_vid_end is not None
                            ev_vid_start.record(cur_stream)
                            ev_vid_end.record(cur_stream)
                            vid_events_recorded = True
                        assert ev_ag_start is not None
                        ev_ag_start.record(cur_stream)
                    if n_local > 0:
                        assert local_kept is not None
                        send_view = local_kept.contiguous().view(
                            n_local, batch, c_out, t_kept, tile_h, tile_w
                        )
                        send_ops = [
                            dist.P2POp(
                                dist.isend,
                                send_view,
                                peer=dst_global_rank,
                                group=group,
                            )
                        ]
                        for p2p_work in dist.batch_isend_irecv(send_ops):
                            pending_comms.append((p2p_work, send_view))
            else:
                assert gathered_flat is not None and out_dtype is not None
                send_buf = torch.empty(
                    (w_slots, batch, c_out, t_kept, tile_h, tile_w),
                    dtype=out_dtype,
                    device=z_work.device,
                )
                if n_local > 0:
                    assert local_kept is not None
                    send_buf[:n_local].copy_(
                        local_kept.view(n_local, batch, c_out, t_kept, tile_h, tile_w)
                    )
                if n_local < w_slots:
                    send_buf[n_local:].zero_()

                if do_calib and wave_idx == 0:
                    if not vid_events_recorded:
                        assert ev_vid_start is not None and ev_vid_end is not None
                        ev_vid_start.record(cur_stream)
                        ev_vid_end.record(cur_stream)
                        vid_events_recorded = True
                    assert ev_ag_start is not None
                    ev_ag_start.record(cur_stream)

                out_w = gathered_flat[
                    slot_start * world_size : (slot_start + w_slots) * world_size
                ].view(world_size, w_slots, batch, c_out, t_kept, tile_h, tile_w)
                work = all_gather_single(out_w, send_buf, group=group, async_op=True)
                pending_comms.append((work, send_buf))

            # On the audio-owner rank, mark the exact end of body compute so Audio VAE can start
            # cleanly on audio_stream during the tail wave with zero Video/Audio SM contention.
            if (
                effective_audio_owner is not None
                and rank == effective_audio_owner
                and audio_wave_event is not None
                and (
                    (len(wave_spans) == 1 and wave_idx == 0)
                    or (len(wave_spans) >= 2 and wave_idx == len(wave_spans) - 2)
                )
            ):
                audio_wave_event.record(cur_stream)
                if overlap_state is not None:
                    overlap_state.wave_event_recorded = True

        # Stream-order all async AllGathers ahead of the single-pass coalesced box stitch.
        for work, _ in pending_comms:
            work.wait()
        pending_comms.clear()
        if ev_ag_end is not None:
            ev_ag_end.record(cur_stream)

        result: torch.Tensor | None
        if rank0_only and rank != dst_rank:
            result = None
        else:
            assert gathered_flat is not None
            tile_lut, box_luts, t_luts, max_box_h, max_box_w = self._get_stitch_box_luts(
                height=height,
                width=width,
                tile_h=tile_h,
                tile_w=tile_w,
                y_starts=y_starts,
                y_overlaps=y_overlaps,
                x_starts=x_starts,
                x_overlaps=x_overlaps,
                num_chunks=num_chunks,
                pad_tokens=pad_tokens,
                z_frames_padded=int(z_work.shape[2]),
                l_main=l_main,
                l_ov=l_ov,
                world_size=world_size,
                wave_plan=wave_plan,
                audio_owner_rank=effective_audio_owner,
                tile_owner_slot=tile_owner_slot,
                device=z_work.device,
                rank_tile_counts=rank_tile_counts_key,
                compact_rank0=rank0_only,
            )
            pixel_norm = self._uint8_pixel_norm
            if pixel_norm is not None and h3_vae_stitch_boxes_to_uint8.can_use(
                gathered_flat, tile_lut, box_luts, t_luts
            ):
                result = h3_vae_stitch_boxes_to_uint8(
                    gathered_flat,
                    tile_lut,
                    box_luts,
                    t_luts,
                    height,
                    width,
                    max_box_h,
                    max_box_w,
                    pixel_norm[0],
                    pixel_norm[1],
                )
            elif h3_vae_stitch_boxes.can_use(gathered_flat, tile_lut, box_luts, t_luts):
                result = h3_vae_stitch_boxes(
                    gathered_flat,
                    tile_lut,
                    box_luts,
                    t_luts,
                    height,
                    width,
                    max_box_h,
                    max_box_w,
                )
            else:
                result = h3_vae_stitch_boxes.reference(
                    gathered_flat,
                    tile_lut,
                    box_luts,
                    t_luts,
                    height,
                    width,
                    max_box_h,
                    max_box_w,
                )

        if ev_stitch_end is not None:
            ev_stitch_end.record(cur_stream)
            self._pending_tile_calib = {
                "device": z_work.device,
                "group": group,
                "world_size": world_size,
                "rank": rank,
                "plan_key": plan_key,
                "total_tiles": total_tiles,
                "n_local": len(own_indices),
                "baseline_counts": baseline_counts,
                "audio_owner_rank": effective_audio_owner,
                "ev_vid_start": ev_vid_start,
                "ev_vid_end": ev_vid_end,
                "ev_ag_start": ev_ag_start,
                "ev_ag_end": ev_ag_end,
                "ev_stitch_end": ev_stitch_end,
                "graph_key": wave0_graph_key,
                "pre_wave_clk_mhz": pre_wave_clk_mhz,
                "batch": batch,
                "c_lat": c_lat,
                "t_clip_lat": t_clip_lat,
                "h_lat": h_lat,
                "w_lat": w_lat,
                "z_dtype": z_work.dtype,
                "autocast_enabled": autocast_enabled,
                "autocast_dtype": autocast_dtype,
                "kept_ranges": kept_ranges,
                "height": height,
                "width": width,
                "tile_h": tile_h,
                "tile_w": tile_w,
                "y_starts": y_starts,
                "y_overlaps": y_overlaps,
                "x_starts": x_starts,
                "x_overlaps": x_overlaps,
                "num_chunks": num_chunks,
                "pad_tokens": pad_tokens,
                "z_frames_padded": int(z_work.shape[2]),
                "l_main": l_main,
                "l_ov": l_ov,
                "rank0_only": rank0_only,
            }
            if overlap_state is None:
                self.finalize_pending_tile_calibration(audio_events=None)

        return result

    def _decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        if not self.use_tiling:
            return super()._decode_clip(z)
        tiles, columns, y_overlaps, x_overlaps = self._tile_geometry(z)
        group = self.tile_parallel_group
        world_size = 1 if group is None else dist.get_world_size(group)
        if world_size == 1 or len(tiles) < world_size:
            decoded = self._decode_tiles_batched(z, tiles)
        else:
            decoded = self._decode_tiles_distributed(z, tiles, group)
        rows = [decoded[i : i + columns] for i in range(0, len(tiles), columns)]
        return self._stitch_tiles(rows, y_overlaps, x_overlaps)

    def _decode_tiles_batched(
        self, z: torch.Tensor, tiles: list[tuple[int, int, int, int]]
    ) -> list[torch.Tensor]:
        """Decode every tile on this rank, equal-size tiles several per decoder call.

        Unequal tiles, which the splitter does not produce, get one call each.
        """
        latents = [z[..., y : y + h, x : x + w] for y, h, x, w in tiles]
        if len({tuple(t.shape) for t in latents}) != 1:
            return [self.decoder(self.post_quant_conv(t)) for t in latents]
        batch = z.shape[0]
        decoded: list[torch.Tensor] = []
        start = 0
        while start < len(latents):
            count = self._tiles_per_decoder_call(latents[0], len(latents) - start)
            chunk = torch.cat(latents[start : start + count], dim=0)
            decoded.extend(self.decoder(self.post_quant_conv(chunk)).split(batch, dim=0))
            start += count
        return decoded

    def _decode_tiles_distributed(
        self,
        z: torch.Tensor,
        tiles: list[tuple[int, int, int, int]],
        group: dist.ProcessGroup,
    ) -> list[torch.Tensor]:
        """Decode every ``world_size``-th tile on this rank in batches and gather each batch.

        Tile ``i`` belongs to rank ``i % world_size``. Ranks decode their tiles ``count`` at a
        time, with ``count`` agreed over the group once per clip, and gather after every batch,
        so the temporary communication storage is ``world_size * count`` tiles. A rank whose
        tiles run out before the others sends zeros and keeps joining the gathers, so
        non-divisible tile counts cannot hang.
        """
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        # _split_tiles gives equal-sized tiles, including the final row/column.
        own = [z[..., y : y + h, x : x + w] for y, h, x, w in tiles[rank::world_size]]
        waves = (len(tiles) + world_size - 1) // world_size
        count = self._group_tiles_per_decoder_call(own[0], waves, group)
        batch = z.shape[0]
        decoded_tiles: list[torch.Tensor] = [z.new_empty(0)] * len(tiles)
        for start in range(0, waves, count):
            chunk = own[start : start + count]
            if chunk:
                local = self.decoder(self.post_quant_conv(torch.cat(chunk, dim=0))).contiguous()
            else:
                # Every rank owns at least waves - 1 tiles, so only a last batch can be empty
                # and the previous batch has set local's tile geometry.
                local = local[:0]
            pad = (min(count, waves - start) - len(chunk)) * batch
            if pad:
                local = torch.cat([local, local.new_zeros((pad, *local.shape[1:]))], dim=0)
            gathered = [torch.empty_like(local) for _ in range(world_size)]
            dist.all_gather(gathered, local, group=group)
            for offset, received in enumerate(gathered):
                for wave, tile in enumerate(received.split(batch, dim=0), start=start):
                    index = wave * world_size + offset
                    if index < len(tiles):
                        decoded_tiles[index] = tile
        return decoded_tiles
