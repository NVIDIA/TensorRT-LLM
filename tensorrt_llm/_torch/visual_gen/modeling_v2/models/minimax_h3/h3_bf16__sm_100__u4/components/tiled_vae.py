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
and spatial tiles globally across ranks in deterministic single- or 2-wave overlapped
compute/AllGather execution with direct compiled ViT decoder batches and single-pass
tile-box-major vectorized Triton spatial+temporal stitching. This target does not construct
or replay CUDA Graphs for the video VAE.

Supports heterogeneous rank-tile balancing with post-warmup thermal closed-loop
video-decode timing and an exact integer minimax solver locked after warmup request 0.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLMiniMaxH3

from tensorrt_llm.logger import logger

from ...components.tiled_vae import (
    TILE_DECODE_MEMORY_FRACTION,
    available_device_bytes,
    estimate_distributed_vae_wave_peak_bytes,
)
from ..ops.vae import (
    cleanup_vae_attention_caches,
    cleanup_vae_rmsnorm_cute_caches,
    h3_vae_attention,
    h3_vae_stitch_boxes,
    h3_vae_stitch_boxes_to_uint8,
    vae_after_first_block_callback,
    vae_fast_decode_context,
    warmup_vae_rmsnorm_cute,
)
from ..ops.vae_linear import warmup_pinned_vae_projections

_VAE_STITCH_LUT_CACHE_MAX = 16


def resolve_vae_rank0_gather_mode() -> str:
    """Return the rank-0 VAE tile gather transport mode."""
    return "p2p"


_DEFAULT_MAX_WAVE_HEADROOM = 8
_DEFAULT_AUDIO_MS = 25.50
_DEFAULT_PRE_AUDIO_MS = 30.0
_DEFAULT_PRE_AUDIO_DAMPING = 0.5
_DEFAULT_TILE_MS = 7.80
_DEFAULT_AG_PER_SLOT_MS = 0.061
_DEFAULT_STITCH_OVERLAP_MS = 1.55
_DEFAULT_FIXED_OVERHEAD_MS = 0.0
_DEFAULT_THERMAL_MEASURE_CALL = 1
_QUACK_SWIGLU_TUNED_MIN_ROWS = 89000
_VAE_TOKENS_PER_TILE = 1797
_CALIBRATION_NOISE_DEADBAND = 0.003
_AUDIO_OWNER_SPREAD_DEADBAND = 0.015
_CALIBRATION_WARMUP_ITERS = 450
_CALIBRATION_TIMED_ITERS = 300


def _derive_thermal_per_tile_ms(
    decode_ms: Sequence[float],
    rank_counts: Sequence[int],
    *,
    fixed_overhead_ms: Sequence[float] | None = None,
    noise_deadband: float = _CALIBRATION_NOISE_DEADBAND,
) -> tuple[tuple[float, ...], float]:
    """Convert gathered per-rank CUDA-event video decode times into thermal ms/tile costs."""
    world_size = len(decode_ms)
    if world_size <= 0 or len(rank_counts) != world_size:
        raise ValueError(
            f"decode_ms (len={world_size}) and rank_counts (len={len(rank_counts)}) "
            "must be non-empty and match."
        )
    if fixed_overhead_ms is not None and len(fixed_overhead_ms) != world_size:
        raise ValueError(
            f"fixed_overhead_ms (len={len(fixed_overhead_ms)}) must match world_size={world_size}."
        )
    raw_ptm: list[float] = []
    for r in range(world_size):
        n_r = int(rank_counts[r])
        t_r = float(decode_ms[r])
        if n_r < 1 or not math.isfinite(t_r) or t_r <= 0.0:
            raise ValueError(f"Invalid thermal decode measurement on rank {r}: ms={t_r}, n={n_r}.")
        oh_r = max(0.0, float(fixed_overhead_ms[r])) if fixed_overhead_ms is not None else 0.0
        eff_t = (t_r - oh_r) if (t_r > oh_r + 1e-6) else t_r
        raw_ptm.append(eff_t / float(n_r))

    max_ptm = max(raw_ptm)
    min_ptm = min(raw_ptm)
    spread = (max_ptm - min_ptm) / max_ptm if max_ptm > 0.0 else 0.0
    if spread < float(noise_deadband):
        mean_ptm = sum(raw_ptm) / float(world_size)
        return tuple(mean_ptm for _ in range(world_size)), spread
    return tuple(raw_ptm), spread


def _evaluate_tile_schedule(
    counts: Sequence[int],
    per_tile_ms: Sequence[float],
    *,
    audio_owner_rank: int | None,
    audio_ms: float,
    allgather_ms_per_slot: float,
    stitch_overlap_ms: float,
    quack_tuned_min_rows: int = _QUACK_SWIGLU_TUNED_MIN_ROWS,
    tokens_per_tile: int = _VAE_TOKENS_PER_TILE,
    quack_high_row_scale: float = 1.0,
    fixed_overhead_ms: Sequence[float] | None = None,
) -> tuple[float, int, float, float, float]:
    slots = max(counts)
    ag_ms = slots * allgather_ms_per_slot
    decode_times = [
        (max(0.0, float(fixed_overhead_ms[r])) if fixed_overhead_ms is not None else 0.0)
        + n
        * per_tile_ms[r]
        * (quack_high_row_scale if (n * tokens_per_tile >= quack_tuned_min_rows) else 1.0)
        for r, n in enumerate(counts)
    ]
    video_done = max(decode_times) + ag_ms + stitch_overlap_ms
    if audio_owner_rank is not None and 0 <= audio_owner_rank < len(counts):
        audio_done = decode_times[audio_owner_rank] + audio_ms
    else:
        audio_done = 0.0
    makespan = max(video_done, audio_done)
    audio_exposed = max(0.0, audio_done - video_done)
    audio_margin = video_done - audio_done
    per_rank_costs = [
        max(t + ag_ms + stitch_overlap_ms, t + audio_ms)
        if (audio_owner_rank is not None and r == audio_owner_rank)
        else (t + ag_ms + stitch_overlap_ms)
        for r, t in enumerate(decode_times)
    ]
    per_rank_costs.sort(reverse=True)
    second_cost = per_rank_costs[1] if len(per_rank_costs) > 1 else per_rank_costs[0]
    return makespan, slots, audio_exposed, audio_margin, second_cost


def _solve_balanced_tile_counts(
    total_tiles: int,
    rank_speeds: Sequence[float],
    *,
    max_slots_per_rank: int,
    audio_owner_rank: int | None = None,
    tile_ms_ref: float = _DEFAULT_TILE_MS,
    audio_ms: float = _DEFAULT_AUDIO_MS,
    allgather_ms_per_slot: float = _DEFAULT_AG_PER_SLOT_MS,
    stitch_overlap_ms: float = _DEFAULT_STITCH_OVERLAP_MS,
    quack_tuned_min_rows: int = _QUACK_SWIGLU_TUNED_MIN_ROWS,
    tokens_per_tile: int = _VAE_TOKENS_PER_TILE,
    quack_high_row_scale: float = 1.0,
    per_tile_ms: Sequence[float] | None = None,
    fixed_overhead_ms: Sequence[float] | None = None,
) -> tuple[int, ...]:
    world_size = len(per_tile_ms) if per_tile_ms is not None else len(rank_speeds)
    if world_size <= 0:
        raise ValueError("rank_speeds / per_tile_ms must be non-empty.")
    if world_size == 1:
        return (total_tiles,)
    if total_tiles < world_size:
        raise ValueError(f"total_tiles ({total_tiles}) must be >= world_size ({world_size}).")

    if per_tile_ms is not None:
        ptm = [max(1e-6, float(t)) for t in per_tile_ms]
    else:
        speeds = [max(1e-6, float(s)) for s in rank_speeds]
        min_speed = min(speeds)
        ptm = [tile_ms_ref * (min_speed / s) for s in speeds]

    if fixed_overhead_ms is not None:
        if len(fixed_overhead_ms) != world_size:
            raise ValueError(
                f"fixed_overhead_ms (len={len(fixed_overhead_ms)}) must match world_size={world_size}."
            )
        oh = [max(0.0, float(v)) for v in fixed_overhead_ms]
    else:
        oh = [0.0] * world_size

    base_slots = (total_tiles + world_size - 1) // world_size
    max_feasible = total_tiles - world_size + 1
    cap_hi = max(base_slots, min(max_feasible, int(max_slots_per_rank)))
    valid_owner = (
        audio_owner_rank
        if (audio_owner_rank is not None and 0 <= audio_owner_rank < world_size)
        else None
    )

    best_key: tuple[float, int, float, float, float, tuple[int, ...]] | None = None
    best_counts: tuple[int, ...] | None = None

    for s_cap in range(base_slots, cap_hi + 1):
        ag_ms = s_cap * allgather_ms_per_slot
        costs: list[list[float]] = []
        candidates_set: set[float] = set()
        for r in range(world_size):
            r_costs = [0.0] * (s_cap + 1)
            oh_r = oh[r]
            ptm_r = ptm[r]
            for n in range(1, s_cap + 1):
                scale = (
                    quack_high_row_scale if (n * tokens_per_tile >= quack_tuned_min_rows) else 1.0
                )
                t_dec = oh_r + n * ptm_r * scale
                c = t_dec + ag_ms + stitch_overlap_ms
                if valid_owner is not None and r == valid_owner:
                    c = max(c, t_dec + audio_ms)
                r_costs[n] = c
                candidates_set.add(c)
            costs.append(r_costs)

        cand_vals = sorted(candidates_set)

        def _max_counts_for(limit: float) -> list[int] | None:
            res = [0] * world_size
            for r in range(world_size):
                best_n = 0
                r_costs = costs[r]
                for n in range(1, s_cap + 1):
                    if r_costs[n] <= limit + 1e-9:
                        best_n = n
                if best_n < 1:
                    return None
                res[r] = best_n
            return res

        lo, hi = 0, len(cand_vals) - 1
        feasible_counts: list[int] | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            trial = _max_counts_for(cand_vals[mid])
            if trial is not None and sum(trial) >= total_tiles:
                feasible_counts = trial
                hi = mid - 1
            else:
                lo = mid + 1
        if feasible_counts is None:
            continue

        counts = list(feasible_counts)
        while sum(counts) > total_tiles:
            best_dec_r = -1
            best_dec_key: tuple[float, int, float, float, float, int] | None = None
            for r in range(world_size):
                if counts[r] <= 1:
                    continue
                counts[r] -= 1
                ms, sl, a_exp, a_mgn, sec = _evaluate_tile_schedule(
                    counts,
                    ptm,
                    audio_owner_rank=valid_owner,
                    audio_ms=audio_ms,
                    allgather_ms_per_slot=allgather_ms_per_slot,
                    stitch_overlap_ms=stitch_overlap_ms,
                    quack_tuned_min_rows=quack_tuned_min_rows,
                    tokens_per_tile=tokens_per_tile,
                    quack_high_row_scale=quack_high_row_scale,
                    fixed_overhead_ms=oh,
                )
                counts[r] += 1
                key = (
                    round(ms, 6),
                    sl,
                    round(a_exp, 6),
                    round(-a_mgn, 6),
                    round(sec, 6),
                    r,
                )
                if best_dec_key is None or key < best_dec_key:
                    best_dec_key = key
                    best_dec_r = r
            if best_dec_r < 0:
                break
            counts[best_dec_r] -= 1

        if sum(counts) != total_tiles:
            continue
        ms, sl, a_exp, a_mgn, sec = _evaluate_tile_schedule(
            counts,
            ptm,
            audio_owner_rank=valid_owner,
            audio_ms=audio_ms,
            allgather_ms_per_slot=allgather_ms_per_slot,
            stitch_overlap_ms=stitch_overlap_ms,
            quack_tuned_min_rows=quack_tuned_min_rows,
            tokens_per_tile=tokens_per_tile,
            quack_high_row_scale=quack_high_row_scale,
            fixed_overhead_ms=oh,
        )
        counts_t = tuple(counts)
        eval_key = (
            round(ms, 6),
            sl,
            round(a_exp, 6),
            round(-a_mgn, 6),
            round(sec, 6),
            counts_t,
        )
        if best_key is None or eval_key < best_key:
            best_key = eval_key
            best_counts = counts_t

    assert best_counts is not None, (
        f"Failed to solve balanced tile counts for total_tiles={total_tiles}, "
        f"world_size={world_size}, max_slots_per_rank={max_slots_per_rank}"
    )
    return best_counts


def solve_minimax_tile_counts(
    total_tiles: int,
    per_tile_ms: Sequence[float],
    *,
    max_slots_per_rank: int | None = None,
    audio_owner_rank: int | None = 0,
    audio_ms: float = _DEFAULT_AUDIO_MS,
    allgather_ms_per_slot: float = _DEFAULT_AG_PER_SLOT_MS,
    stitch_overlap_ms: float = _DEFAULT_STITCH_OVERLAP_MS,
    fixed_overhead_ms: Sequence[float] | None = None,
    quack_tuned_min_rows: int = _QUACK_SWIGLU_TUNED_MIN_ROWS,
    tokens_per_tile: int = _VAE_TOKENS_PER_TILE,
    quack_high_row_scale: float = 1.0,
) -> tuple[int, ...]:
    """Solve exact integer minimax tile counts directly from measured per-rank ``per_tile_ms``."""
    world_size = len(per_tile_ms)
    if world_size <= 0:
        raise ValueError("per_tile_ms must be non-empty.")
    max_slots = total_tiles if max_slots_per_rank is None else int(max_slots_per_rank)
    return _solve_balanced_tile_counts(
        total_tiles,
        (),
        max_slots_per_rank=max_slots,
        audio_owner_rank=audio_owner_rank,
        audio_ms=audio_ms,
        allgather_ms_per_slot=allgather_ms_per_slot,
        stitch_overlap_ms=stitch_overlap_ms,
        quack_tuned_min_rows=quack_tuned_min_rows,
        tokens_per_tile=tokens_per_tile,
        quack_high_row_scale=quack_high_row_scale,
        per_tile_ms=per_tile_ms,
        fixed_overhead_ms=fixed_overhead_ms,
    )


def _plan_distributed_waves(slots: int, max_wave: int) -> tuple[int, ...]:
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


def _resolve_distributed_wave_plan(
    total_tiles: int,
    world_size: int,
    default_max_wave: int,
    audio_owner_rank: int | None,
    device: torch.device,
    *,
    total_mem_bytes: int | None = None,
    rank_counts: Sequence[int] | None = None,
    max_wave_headroom: int = 0,
) -> tuple[tuple[int, ...], int | None]:
    base_slots = (total_tiles + world_size - 1) // world_size
    if total_mem_bytes is None:
        total_mem = (
            int(torch.cuda.get_device_properties(device).total_memory)
            if device.type == "cuda"
            else 0
        )
    else:
        total_mem = int(total_mem_bytes)
    is_large_mem = total_mem >= 64 * (1024**3)
    if rank_counts is not None:
        counts = tuple(int(c) for c in rank_counts)
        if len(counts) != world_size or sum(counts) != total_tiles or any(c < 1 for c in counts):
            raise ValueError(
                f"Invalid rank_counts={counts} for world_size={world_size}, total_tiles={total_tiles}."
            )
        slots = max(counts)
        headroom = max(0, int(max_wave_headroom)) if is_large_mem else 0
        max_wave = (default_max_wave + headroom) if is_large_mem else min(default_max_wave, 25)
        return _plan_distributed_waves(slots, min(max_wave, slots)), None

    max_wave = default_max_wave if is_large_mem else min(default_max_wave, 25)

    slots = base_slots
    target_lead: int | None = None
    if audio_owner_rank is not None and world_size >= 4 and base_slots >= 12:
        desired = 4
        spare = world_size * slots - total_tiles
        if spare < desired:
            slots += (desired - spare + world_size - 1) // world_size
        target_lead = desired
    return _plan_distributed_waves(slots, min(max_wave, slots)), target_lead


def _compute_audio_event_wave_idx(
    wave_spans: list[tuple[int, int]],
    own_indices: list[int],
    rank: int,
    effective_audio_owner: int | None,
) -> int:
    if effective_audio_owner is None or rank != effective_audio_owner:
        return -1
    return max(
        (i for i, (s, w) in enumerate(wave_spans) if len(own_indices[s : s + w]) > 0),
        default=-1,
    )


def _assign_distributed_tiles(
    total_tiles: int,
    world_size: int,
    wave_plan: tuple[int, ...],
    audio_owner_rank: int | None = None,
    audio_lead_tiles: int | None = None,
    *,
    rank_counts: Sequence[int] | None = None,
) -> tuple[list[list[int]], list[tuple[int, int]], bool]:
    slots = sum(wave_plan)
    valid_owner = (
        audio_owner_rank is not None
        and 0 <= audio_owner_rank < world_size
        and audio_lead_tiles != 0
    )
    if rank_counts is not None:
        counts = tuple(int(c) for c in rank_counts)
        if len(counts) != world_size or sum(counts) != total_tiles or any(c < 0 for c in counts):
            raise ValueError(
                f"Invalid rank_counts={counts} for world_size={world_size}, total_tiles={total_tiles}."
            )
        if max(counts, default=0) > slots:
            raise ValueError(
                f"rank_counts={counts} exceeds total wave slots={slots} (wave_plan={wave_plan})."
            )
        owner_tiles: list[list[int]] = [[] for _ in range(world_size)]
        tile_owner_slot: list[tuple[int, int]] = [(0, 0)] * total_tiles
        g = 0
        for s in range(slots):
            for r in range(world_size):
                if s < counts[r]:
                    owner_tiles[r].append(g)
                    tile_owner_slot[g] = (r, s)
                    g += 1
        assert g == total_tiles, f"Assigned {g} tiles, expected {total_tiles}"
        return owner_tiles, tile_owner_slot, bool(valid_owner)

    spare = world_size * slots - total_tiles
    use_asym = False
    body_slots = slots
    if valid_owner and len(wave_plan) >= 2:
        skip_tail_slots = slots - wave_plan[-1]
        if total_tiles <= (world_size - 1) * slots + skip_tail_slots:
            use_asym = True
            body_slots = skip_tail_slots
    if valid_owner and not use_asym and 0 < spare < slots:
        eff_lead = spare if audio_lead_tiles is None else min(spare, max(0, int(audio_lead_tiles)))
        if 0 < eff_lead < slots:
            use_asym = True
            body_slots = slots - eff_lead
    owner_tiles = [[] for _ in range(world_size)]
    tile_owner_slot = [(0, 0)] * total_tiles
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


def _extract_kept_frames(
    raw: torch.Tensor, kept_ranges: tuple[tuple[int, int], ...]
) -> torch.Tensor:
    if len(kept_ranges) == 1:
        s0, e0 = kept_ranges[0]
        return raw[:, :, s0:e0].contiguous()
    return torch.cat([raw[:, :, s:e] for s, e in kept_ranges], dim=2).contiguous()


@dataclass
class AudioOverlapState:
    wave_event_recorded: bool = False


class TiledAutoencoderKLMiniMaxH3(AutoencoderKLMiniMaxH3):
    tile_parallel_group: dist.ProcessGroup | None = None
    max_tiles_per_decoder_call: int = 16
    distributed_max_tiles_per_wave: int = 50
    _decode_bytes_per_latent: float | None = None
    _audio_owner_group_rank: int | None = None
    _audio_wave_done_event: torch.cuda.Event | None = None
    _audio_overlap_state: AudioOverlapState | None = None
    _uint8_pixel_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    _rank0_only_output: bool = False
    _audio_first: bool = False
    _pre_audio_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
    _vae_measured_pre_audio_ms: float | None = None

    @contextmanager
    def uint8_output_context(
        self,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> Iterator[None]:
        prev = self._uint8_pixel_norm
        self._uint8_pixel_norm = (pixel_mean, pixel_std)
        try:
            yield
        finally:
            self._uint8_pixel_norm = prev

    @contextmanager
    def rank0_only_output_context(self, enabled: bool = True) -> Iterator[None]:
        prev = bool(getattr(self, "_rank0_only_output", False))
        self._rank0_only_output = bool(enabled)
        try:
            yield
        finally:
            self._rank0_only_output = prev

    @contextmanager
    def audio_overlap_context(
        self,
        owner_group_rank: int,
        wave_done_event: torch.cuda.Event | None,
        *,
        audio_first: bool = False,
        audio_concurrent: bool = False,
        pre_audio_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None,
        audio_launch_cb: Callable[[], None] | None = None,
    ) -> Iterator[AudioOverlapState]:
        state = AudioOverlapState()
        prev_owner = self._audio_owner_group_rank
        prev_event = self._audio_wave_done_event
        prev_state = self._audio_overlap_state
        prev_audio_first = self._audio_first
        prev_audio_concurrent = getattr(self, "_audio_concurrent", False)
        prev_pre_audio_events = self._pre_audio_events
        prev_audio_launch_cb = getattr(self, "_audio_launch_cb", None)
        self._audio_owner_group_rank = owner_group_rank
        self._audio_wave_done_event = wave_done_event
        self._audio_overlap_state = state
        self._audio_first = bool(audio_first)
        self._audio_concurrent = bool(audio_concurrent)
        self._pre_audio_events = pre_audio_events
        self._audio_launch_cb = audio_launch_cb
        try:
            yield state
        finally:
            self._audio_owner_group_rank = prev_owner
            self._audio_wave_done_event = prev_event
            self._audio_overlap_state = prev_state
            self._audio_first = prev_audio_first
            self._audio_concurrent = prev_audio_concurrent
            self._pre_audio_events = prev_pre_audio_events
            self._audio_launch_cb = prev_audio_launch_cb

    def cleanup(self, *, clear_compiled: bool = True) -> None:
        lut_cache = getattr(self, "_vae_stitch_box_lut_cache", None)
        if lut_cache is not None:
            lut_cache.clear()
        p2p_lut_cache = getattr(self, "_vae_p2p_tile_lut_cache", None)
        if p2p_lut_cache is not None:
            p2p_lut_cache.clear()
        bal_cache = getattr(self, "_vae_tile_balance_cache", None)
        if bal_cache is not None:
            bal_cache.clear()
        self._vae_calibrated_rank_speeds = None
        self._vae_thermal_per_tile_ms = None
        self._vae_thermal_locked = False
        self._vae_thermal_decode_calls = 0
        self._vae_measured_pre_audio_ms = None
        if clear_compiled:
            cleanup_vae_attention_caches()
            cleanup_vae_rmsnorm_cute_caches()

    def _get_or_calibrate_rank_speeds(
        self, group: dist.ProcessGroup, device: torch.device
    ) -> tuple[float, ...]:
        world_size = dist.get_world_size(group)
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        speeds_cache = getattr(self, "_vae_calibrated_rank_speeds", None)
        if not isinstance(speeds_cache, dict):
            speeds_cache = {}
            self._vae_calibrated_rank_speeds = speeds_cache
        speeds_key = (world_size, int(dev_idx))
        rank_speeds = speeds_cache.get(speeds_key)
        if rank_speeds is None:
            rank_speeds = self._calibrate_rank_speeds(group, device)
            speeds_cache[speeds_key] = rank_speeds
        return rank_speeds

    def resolve_audio_owner_rank(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        *,
        default_rank: int = 0,
    ) -> int:
        """Return the Audio VAE owner rank."""
        del device
        world_size = dist.get_world_size(group)
        return int(default_rank) if 0 <= int(default_rank) < world_size else 0

    def _calibrate_rank_speeds(
        self, group: dist.ProcessGroup, device: torch.device
    ) -> tuple[float, ...]:
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        warmup_iters = _CALIBRATION_WARMUP_ITERS
        timed_iters = _CALIBRATION_TIMED_ITERS

        with torch.inference_mode():
            gen = torch.Generator(device=device)
            gen.manual_seed(2026)
            a = torch.randn((16384, 2048), generator=gen, dtype=torch.float16, device=device) * 0.02
            b = torch.randn((2048, 16384), generator=gen, dtype=torch.float16, device=device) * 0.02
            c = torch.empty((16384, 16384), dtype=torch.float16, device=device)
            torch.mm(a, b, out=c)
            torch.cuda.synchronize(device)
            dist.barrier(group=group)

            for _ in range(warmup_iters):
                torch.mm(a, b, out=c)

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(timed_iters):
                torch.mm(a, b, out=c)
            end_ev.record()
            end_ev.synchronize()
            elapsed_ms = float(start_ev.elapsed_time(end_ev))
            del a, b, c

        elapsed_us = max(1, int(round(elapsed_ms * 1000.0)))
        local_t = torch.tensor([elapsed_us], dtype=torch.int64, device=device)
        gathered_t = torch.empty((world_size,), dtype=torch.int64, device=device)
        all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        all_gather_single(gathered_t, local_t, group=group)
        times_us = [max(1, int(v)) for v in gathered_t.cpu().tolist()]
        max_us = max(times_us)
        min_us = min(times_us)
        spread = (max_us - min_us) / max_us
        if spread < _CALIBRATION_NOISE_DEADBAND:
            rel_speeds = tuple(1.0 for _ in range(world_size))
        else:
            rel_speeds = tuple(max_us / float(t) for t in times_us)
        if rank == 0:
            times_ms_str = ", ".join(f"{t / 1000.0:.2f}" for t in times_us)
            speeds_str = ", ".join(f"{s:.4f}" for s in rel_speeds)
            logger.info(
                f"MiniMax-H3 Video VAE tile calibration: timed_ms=[{times_ms_str}] "
                f"spread={spread * 100.0:.2f}% rel_speeds=[{speeds_str}]"
            )
        return rel_speeds

    def _compute_balance_max_slots(
        self, total_tiles: int, world_size: int, device: torch.device, headroom: int
    ) -> tuple[int, int]:
        base_slots = (total_tiles + world_size - 1) // world_size
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
        is_large_mem = total_mem >= 64 * (1024**3)
        eff_headroom = headroom if is_large_mem else 0
        max_single_wave = (
            (self.distributed_max_tiles_per_wave + eff_headroom)
            if is_large_mem
            else min(self.distributed_max_tiles_per_wave, 25)
        )
        if base_slots <= max_single_wave:
            return max_single_wave, eff_headroom
        return base_slots + max(eff_headroom, _DEFAULT_MAX_WAVE_HEADROOM), eff_headroom

    def _resolve_audio_first_accounting(
        self,
        *,
        world_size: int,
        audio_owner_rank: int | None,
        audio_ms: float,
        user_fixed_oh: tuple[float, ...] | None,
        measured_pre_audio_ms: float | None = None,
    ) -> tuple[bool, float, float, tuple[float, ...] | None]:
        """Account for audio-first pre-video wait on audio_owner_rank without double-counting."""
        if bool(getattr(self, "_audio_concurrent", False)):
            return False, 0.0, 0.0, user_fixed_oh
        is_audio_first = (
            bool(getattr(self, "_audio_first", False))
            and audio_owner_rank is not None
            and 0 <= audio_owner_rank < world_size
        )
        if not is_audio_first:
            return False, 0.0, audio_ms, user_fixed_oh
        prior_pre_ms = _DEFAULT_PRE_AUDIO_MS
        damping = _DEFAULT_PRE_AUDIO_DAMPING
        raw_pre_ms: float | None = None
        if (
            measured_pre_audio_ms is not None
            and math.isfinite(measured_pre_audio_ms)
            and measured_pre_audio_ms > 0.0
        ):
            raw_pre_ms = float(measured_pre_audio_ms)
        else:
            stored_pre = getattr(self, "_vae_measured_pre_audio_ms", None)
            if stored_pre is not None and math.isfinite(stored_pre) and stored_pre > 0.0:
                raw_pre_ms = float(stored_pre)
        if raw_pre_ms is not None:
            pre_ms = (1.0 - damping) * prior_pre_ms + damping * raw_pre_ms
        else:
            pre_ms = prior_pre_ms
        if user_fixed_oh is not None and len(user_fixed_oh) == world_size:
            base_oh = tuple(float(x) for x in user_fixed_oh)
        else:
            base_oh = tuple(0.0 for _ in range(world_size))
        eff_fixed_oh = tuple(
            base_oh[r] + (pre_ms if r == audio_owner_rank else 0.0) for r in range(world_size)
        )
        return True, pre_ms, 0.0, eff_fixed_oh

    def _resolve_balanced_rank_counts(
        self,
        *,
        total_tiles: int,
        world_size: int,
        audio_owner_rank: int | None,
        device: torch.device,
        group: dist.ProcessGroup,
    ) -> tuple[tuple[int, ...] | None, int]:
        headroom = _DEFAULT_MAX_WAVE_HEADROOM
        if (
            device.type != "cuda"
            or world_size < 2
            or total_tiles < world_size
            or torch.cuda.is_current_stream_capturing()
        ):
            return None, 0

        max_slots, eff_headroom = self._compute_balance_max_slots(
            total_tiles, world_size, device, headroom
        )

        cache = getattr(self, "_vae_tile_balance_cache", None)
        if cache is None:
            cache = {}
            self._vae_tile_balance_cache = cache

        audio_ms = _DEFAULT_AUDIO_MS
        tile_ms = _DEFAULT_TILE_MS
        ag_ms_per_slot = _DEFAULT_AG_PER_SLOT_MS
        stitch_overlap_ms = _DEFAULT_STITCH_OVERLAP_MS
        quack_scale = 1.0
        fixed_oh = tuple(_DEFAULT_FIXED_OVERHEAD_MS for _ in range(world_size))
        audio_first, pre_audio_ms, eff_audio_ms, eff_fixed_oh = (
            self._resolve_audio_first_accounting(
                world_size=world_size,
                audio_owner_rank=audio_owner_rank,
                audio_ms=audio_ms,
                user_fixed_oh=fixed_oh,
            )
        )
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        thermal_locked = bool(getattr(self, "_vae_thermal_locked", False))
        thermal_key = (world_size, int(dev_idx))
        thermal_map = getattr(self, "_vae_thermal_per_tile_ms", None)
        thermal_ptm = (
            thermal_map.get(thermal_key)
            if (thermal_locked and isinstance(thermal_map, dict))
            else None
        )
        phase_tag = "thermal_locked" if thermal_ptm is not None else "thermal_prior"
        cache_key = (
            phase_tag,
            total_tiles,
            world_size,
            audio_owner_rank,
            audio_first,
            max_slots,
            dev_idx,
            eff_audio_ms,
            tile_ms,
            ag_ms_per_slot,
            stitch_overlap_ms,
            quack_scale,
            eff_fixed_oh,
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return cached, eff_headroom

        if thermal_ptm is not None:
            counts = solve_minimax_tile_counts(
                total_tiles,
                thermal_ptm,
                max_slots_per_rank=max_slots,
                audio_owner_rank=audio_owner_rank,
                audio_ms=eff_audio_ms,
                allgather_ms_per_slot=ag_ms_per_slot,
                stitch_overlap_ms=stitch_overlap_ms,
                fixed_overhead_ms=eff_fixed_oh,
                quack_high_row_scale=quack_scale,
            )
            cache[cache_key] = counts
            if dist.get_rank(group) == 0:
                ptm_str = ", ".join(f"{t:.3f}" for t in thermal_ptm)
                logger.info(
                    f"MiniMax-H3 Video VAE tile balance: mode=auto(thermal_locked) "
                    f"total_tiles={total_tiles} world_size={world_size} "
                    f"audio_owner={audio_owner_rank} per_tile_ms=[{ptm_str}] -> "
                    f"rank_counts={counts} slots={max(counts)} max_slots={max_slots}"
                    + (
                        f" audio_first=True pre_audio_ms={pre_audio_ms:.2f}ms"
                        if audio_first
                        else ""
                    )
                )
            return counts, eff_headroom

        prior_speeds = tuple(1.0 for _ in range(world_size))
        counts = _solve_balanced_tile_counts(
            total_tiles,
            prior_speeds,
            max_slots_per_rank=max_slots,
            audio_owner_rank=audio_owner_rank,
            tile_ms_ref=tile_ms,
            audio_ms=eff_audio_ms,
            allgather_ms_per_slot=ag_ms_per_slot,
            stitch_overlap_ms=stitch_overlap_ms,
            quack_high_row_scale=quack_scale,
            fixed_overhead_ms=eff_fixed_oh,
        )
        cache[cache_key] = counts
        if dist.get_rank(group) == 0:
            measure_call = _DEFAULT_THERMAL_MEASURE_CALL
            logger.info(
                f"MiniMax-H3 Video VAE tile balance: mode=auto(thermal_prior) "
                f"total_tiles={total_tiles} world_size={world_size} "
                f"audio_owner={audio_owner_rank} -> rank_counts={counts} "
                f"slots={max(counts)} max_slots={max_slots} "
                f"(thermal lock scheduled at decode_call={measure_call})"
            )
        return counts, eff_headroom

    def _finalize_thermal_calibration(
        self,
        *,
        wave_timing_events: Sequence[tuple[torch.cuda.Event, torch.cuda.Event]],
        owner_counts: tuple[int, ...],
        total_tiles: int,
        world_size: int,
        rank: int,
        audio_owner_rank: int | None,
        device: torch.device,
        group: dist.ProcessGroup,
        max_wave_headroom: int,
        decode_call_idx: int,
        batch: int,
        t_clip_lat: int,
        h_lat: int,
        w_lat: int,
        stitch_lut_args: dict | None = None,
    ) -> tuple[int, ...] | None:
        """Gather video timings once, solve exact minimax, lock and prepare native variants."""
        if not wave_timing_events:
            return None
        wave_timing_events[-1][1].synchronize()
        local_decode_ms = sum(float(s.elapsed_time(e)) for s, e in wave_timing_events)
        local_decode_us = max(1, int(round(local_decode_ms * 1000.0)))
        is_audio_first = (
            bool(getattr(self, "_audio_first", False))
            and audio_owner_rank is not None
            and 0 <= audio_owner_rank < world_size
        )
        local_pre_audio_us = 0
        if is_audio_first and rank == audio_owner_rank:
            pre_ev = getattr(self, "_pre_audio_events", None)
            if pre_ev is not None:
                try:
                    pre_ms_val = float(pre_ev[0].elapsed_time(pre_ev[1]))
                    if math.isfinite(pre_ms_val) and pre_ms_val > 0.0:
                        local_pre_audio_us = max(1, int(round(pre_ms_val * 1000.0)))
                except (RuntimeError, ValueError):
                    local_pre_audio_us = 0
        local_t = torch.tensor(
            [local_decode_us, local_pre_audio_us], dtype=torch.int64, device=device
        )
        gathered_t = torch.empty((world_size, 2), dtype=torch.int64, device=device)
        all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        all_gather_single(gathered_t, local_t, group=group)
        gathered_rows = gathered_t.cpu().tolist()
        decode_ms = tuple(max(1, int(row[0])) / 1000.0 for row in gathered_rows)
        measured_pre_audio_ms: float | None = None
        if is_audio_first and audio_owner_rank is not None:
            owner_pre_us = int(gathered_rows[audio_owner_rank][1])
            if owner_pre_us > 0:
                measured_pre_audio_ms = owner_pre_us / 1000.0
                self._vae_measured_pre_audio_ms = measured_pre_audio_ms

        fixed_oh = tuple(_DEFAULT_FIXED_OVERHEAD_MS for _ in range(world_size))
        measured_ptm, spread = _derive_thermal_per_tile_ms(
            decode_ms,
            owner_counts,
            fixed_overhead_ms=fixed_oh,
        )

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        thermal_map = getattr(self, "_vae_thermal_per_tile_ms", None)
        if not isinstance(thermal_map, dict):
            thermal_map = {}
            self._vae_thermal_per_tile_ms = thermal_map
        thermal_map[(world_size, int(dev_idx))] = measured_ptm
        self._vae_thermal_locked = True

        headroom = _DEFAULT_MAX_WAVE_HEADROOM
        max_slots, eff_headroom = self._compute_balance_max_slots(
            total_tiles, world_size, device, headroom
        )
        audio_ms = _DEFAULT_AUDIO_MS
        tile_ms = _DEFAULT_TILE_MS
        ag_ms_per_slot = _DEFAULT_AG_PER_SLOT_MS
        stitch_overlap_ms = _DEFAULT_STITCH_OVERLAP_MS
        quack_scale = 1.0
        eff_audio_first, pre_audio_ms, eff_audio_ms, eff_fixed_oh = (
            self._resolve_audio_first_accounting(
                world_size=world_size,
                audio_owner_rank=audio_owner_rank,
                audio_ms=audio_ms,
                user_fixed_oh=fixed_oh,
                measured_pre_audio_ms=measured_pre_audio_ms,
            )
        )

        locked_counts = solve_minimax_tile_counts(
            total_tiles,
            measured_ptm,
            max_slots_per_rank=max_slots,
            audio_owner_rank=audio_owner_rank,
            audio_ms=eff_audio_ms,
            allgather_ms_per_slot=ag_ms_per_slot,
            stitch_overlap_ms=stitch_overlap_ms,
            fixed_overhead_ms=eff_fixed_oh,
            quack_high_row_scale=quack_scale,
        )

        cache = getattr(self, "_vae_tile_balance_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._vae_tile_balance_cache = cache
        cache_key = (
            "thermal_locked",
            total_tiles,
            world_size,
            audio_owner_rank,
            eff_audio_first,
            max_slots,
            dev_idx,
            eff_audio_ms,
            tile_ms,
            ag_ms_per_slot,
            stitch_overlap_ms,
            quack_scale,
            eff_fixed_oh,
        )
        cache[cache_key] = locked_counts

        if rank == 0:
            prev_ms, _, _, _, _ = _evaluate_tile_schedule(
                owner_counts,
                measured_ptm,
                audio_owner_rank=audio_owner_rank,
                audio_ms=eff_audio_ms,
                allgather_ms_per_slot=ag_ms_per_slot,
                stitch_overlap_ms=stitch_overlap_ms,
                quack_high_row_scale=quack_scale,
                fixed_overhead_ms=eff_fixed_oh,
            )
            new_ms, _, _, _, _ = _evaluate_tile_schedule(
                locked_counts,
                measured_ptm,
                audio_owner_rank=audio_owner_rank,
                audio_ms=eff_audio_ms,
                allgather_ms_per_slot=ag_ms_per_slot,
                stitch_overlap_ms=stitch_overlap_ms,
                quack_high_row_scale=quack_scale,
                fixed_overhead_ms=eff_fixed_oh,
            )
            dec_str = ", ".join(f"{t:.2f}" for t in decode_ms)
            ptm_str = ", ".join(f"{t:.3f}" for t in measured_ptm)
            logger.info(
                f"MiniMax-H3 Video VAE thermal calibration locked (call={decode_call_idx}): "
                f"decode_ms=[{dec_str}] prev_counts={owner_counts} "
                f"per_tile_ms=[{ptm_str}] spread={spread * 100.0:.2f}% -> "
                f"locked_counts={locked_counts} slots={max(locked_counts)} "
                f"pred_makespan={new_ms:.2f}ms (vs prev={prev_ms:.2f}ms, save={prev_ms - new_ms:+.2f}ms)"
                + (
                    f" audio_first=True pre_audio_ms={pre_audio_ms:.2f}ms"
                    if eff_audio_first
                    else ""
                )
            )

        if locked_counts != owner_counts:
            new_wave_plan, new_audio_lead = _resolve_distributed_wave_plan(
                total_tiles,
                world_size,
                self.distributed_max_tiles_per_wave,
                audio_owner_rank,
                device,
                rank_counts=locked_counts,
                max_wave_headroom=eff_headroom,
            )
            new_owner_tiles, new_tile_owner_slot, new_use_asym = _assign_distributed_tiles(
                total_tiles,
                world_size,
                new_wave_plan,
                audio_owner_rank,
                audio_lead_tiles=new_audio_lead,
                rank_counts=locked_counts,
            )
            new_own_indices = new_owner_tiles[rank]
            new_wave_spans: list[tuple[int, int]] = []
            ss = 0
            for w_slots in new_wave_plan:
                new_wave_spans.append((ss, w_slots))
                ss += w_slots
            new_needed_batch_sizes = sorted(
                {
                    len(new_own_indices[s : s + w]) * batch
                    for s, w in new_wave_spans
                    if len(new_own_indices[s : s + w]) > 0
                }
            )
            self._prepare_decoder_wave_kernels(
                new_needed_batch_sizes, t_clip_lat, h_lat, w_lat, device
            )
            if stitch_lut_args is not None:
                self._get_stitch_box_luts(
                    **stitch_lut_args,
                    wave_plan=new_wave_plan,
                    audio_owner_rank=audio_owner_rank if new_use_asym else None,
                    owner_counts=tuple(len(t) for t in new_owner_tiles),
                    tile_owner_slot=new_tile_owner_slot,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if world_size > 1 and group is not None:
                dist.barrier(group=group)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            if rank == 0:
                logger.info(
                    f"MiniMax-H3 Video VAE thermal native preparation complete: "
                    f"locked_counts={locked_counts} wave_plan={new_wave_plan} "
                    f"(CUDA Graphs disabled; native variant readiness is observed separately)"
                )
        return locked_counts

    def configure_parallel(self, group: dist.ProcessGroup | None = None) -> None:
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
        count = min(self.max_tiles_per_decoder_call, remaining)
        if self._decode_bytes_per_latent and tile.device.type == "cuda":
            per_tile = self._decode_bytes_per_latent * tile.numel()
            budget = available_device_bytes(tile.device) * TILE_DECODE_MEMORY_FRACTION
            count = min(count, int(budget // per_tile))
        return max(1, count)

    def _group_tiles_per_decoder_call(
        self, tile: torch.Tensor, remaining: int, group: dist.ProcessGroup
    ) -> int:
        count = torch.tensor(self._tiles_per_decoder_call(tile, remaining), device=tile.device)
        dist.all_reduce(count, op=dist.ReduceOp.MIN, group=group)
        return int(count.item())

    def _tile_geometry(
        self, z: torch.Tensor
    ) -> tuple[list[tuple[int, int, int, int]], int, list[int], list[int]]:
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

    def _prepare_decoder_wave_kernels(
        self,
        needed_batch_sizes: list[int],
        t_clip_lat: int,
        h_lat: int,
        w_lat: int,
        device: torch.device,
    ) -> None:
        """Prepare native kernels/plans without capturing or executing the decoder.

        Operator caches retain their existing ownership and shape keys. In particular,
        preparing a native specialization is not proof of dynamic-shape support; callers
        must observe fresh-shape compile/plan misses separately from TorchDynamo counters.
        """
        if device.type != "cuda" or torch.is_grad_enabled() or not needed_batch_sizes:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Video VAE CUDA Graph capture is disabled in this target.")
        tokens_per_tile = (
            t_clip_lat * h_lat * w_lat + int(getattr(self.decoder, "num_register_tokens", 0)) + 1
        )
        for b_sz in needed_batch_sizes:
            try:
                h3_vae_attention.warmup(device, b_sz, seq=tokens_per_tile)
                warmup_vae_rmsnorm_cute(device)
                warmup_pinned_vae_projections(self.decoder, b_sz * tokens_per_tile, device=device)
            except (RuntimeError, OSError, ValueError) as exc:
                logger.warning(
                    f"MiniMax-H3 Video VAE native preparation failed for batch={b_sz} ({exc}); "
                    "continuing with deployed eager/compiled decoder dispatch."
                )

    def _run_decoder_wave(
        self,
        batch_z: torch.Tensor,
        kept_ranges: tuple[tuple[int, int], ...],
    ) -> torch.Tensor:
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
        owner_counts: tuple[int, ...],
        tile_owner_slot: list[tuple[int, int]],
        device: torch.device,
    ):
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
            owner_counts,
            device,
        )
        entry = cache.get(key)
        if entry is not None:
            return entry

        rows = len(y_starts)
        cols = len(x_starts)
        num_spatial = rows * cols
        total_tiles = num_chunks * num_spatial

        slot_to_wave: list[tuple[int, int, int]] = []
        ss = 0
        for w_slots in wave_plan:
            for s_off in range(w_slots):
                slot_to_wave.append((ss, w_slots, s_off))
            ss += w_slots

        tile_lut_host = [0] * total_tiles
        for g in range(total_tiles):
            owner_rank, slot = tile_owner_slot[g]
            w_ss, w_slots, s_off = slot_to_wave[slot]
            tile_lut_host[g] = w_ss * world_size + owner_rank * w_slots + s_off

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

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        group = self.tile_parallel_group
        if not self.use_tiling or group is None or dist.get_world_size(group) <= 1:
            return super()._decode(z)
        return self._decode_distributed_global(z, group)

    def _decode_distributed_global(self, z: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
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
        batch = int(z_work.shape[0])
        audio_owner_rank = self._audio_owner_group_rank
        rank_counts, max_wave_headroom = self._resolve_balanced_rank_counts(
            total_tiles=total_tiles,
            world_size=world_size,
            audio_owner_rank=audio_owner_rank,
            device=z_work.device,
            group=group,
        )
        wave_plan, audio_lead_tiles = _resolve_distributed_wave_plan(
            total_tiles,
            world_size,
            self.distributed_max_tiles_per_wave,
            audio_owner_rank,
            z_work.device,
            rank_counts=rank_counts,
            max_wave_headroom=max_wave_headroom,
        )
        slots = sum(wave_plan)

        owner_tiles, tile_owner_slot, use_asym = _assign_distributed_tiles(
            total_tiles,
            world_size,
            wave_plan,
            audio_owner_rank,
            audio_lead_tiles=audio_lead_tiles,
            rank_counts=rank_counts,
        )
        effective_audio_owner = audio_owner_rank if use_asym else None
        own_indices = owner_tiles[rank]
        owner_counts = tuple(len(t) for t in owner_tiles)

        wave_spans: list[tuple[int, int]] = []
        ss = 0
        for w_slots in wave_plan:
            wave_spans.append((ss, w_slots))
            ss += w_slots

        audio_event_wave_idx = _compute_audio_event_wave_idx(
            wave_spans, own_indices, rank, effective_audio_owner
        )

        pixel_norm = self._uint8_pixel_norm
        rank0_only = (
            bool(getattr(self, "_rank0_only_output", False))
            and world_size > 1
            and pixel_norm is not None
        )
        rank0_gather_mode = resolve_vae_rank0_gather_mode() if rank0_only else "allgather"

        needed_batch_sizes = sorted(
            {
                len(own_indices[s : s + w]) * batch
                for s, w in wave_spans
                if len(own_indices[s : s + w]) > 0
            }
        )
        if z_work.device.type == "cuda" and self._decode_bytes_per_latent is not None:
            max_wave_tiles = max(needed_batch_sizes) if needed_batch_sizes else 0
            last_start, last_w = wave_spans[-1] if wave_spans else (0, 0)
            last_wave_kept = len(own_indices[last_start : last_start + last_w])
            allocates_gather = not rank0_only or rank == 0 or rank0_gather_mode == "allgather"
            gather_tiles = (world_size * slots) if allocates_gather else 0
            if rank0_only and rank0_gather_mode == "p2p":
                send_tiles = 0 if rank == 0 else len(own_indices)
            else:
                send_tiles = slots
            allocates_output = (not rank0_only) or (rank == 0)
            per_tile_peak = self._decode_bytes_per_latent * float(
                int(z_work.shape[1]) * t_clip_lat * h_lat * w_lat
            )
            dtype_bytes = 2 if torch.is_autocast_enabled() else z_work.element_size()
            out_dtype_bytes = 1 if pixel_norm is not None else dtype_bytes
            out_frames = int(z_work.shape[2] - pad_tokens) * int(self.temporal_compression_ratio)
            est_peak = estimate_distributed_vae_wave_peak_bytes(
                max_wave_tiles=max_wave_tiles,
                per_tile_peak_bytes=per_tile_peak,
                batch=batch,
                out_channels=int(self.config.out_channels),
                kept_frames=int(l_main + l_ov),
                tile_out_h=int(h_lat * self.spatial_compression_ratio),
                tile_out_w=int(w_lat * self.spatial_compression_ratio),
                out_frames=out_frames,
                out_h=int(height),
                out_w=int(width),
                dtype_bytes=dtype_bytes,
                gather_tiles=gather_tiles,
                send_tiles=send_tiles,
                last_wave_kept_tiles=last_wave_kept,
                allocates_output=allocates_output,
                output_dtype_bytes=out_dtype_bytes,
            )
            fits = int(
                est_peak <= int(available_device_bytes(z_work.device) * TILE_DECODE_MEMORY_FRACTION)
            )
            fits_t = torch.tensor([fits], dtype=torch.int32, device=z_work.device)
            dist.all_reduce(fits_t, op=dist.ReduceOp.MIN, group=group)
            if int(fits_t.item()) == 0:
                return super()._decode(z)
        self._prepare_decoder_wave_kernels(
            needed_batch_sizes, t_clip_lat, h_lat, w_lat, z_work.device
        )

        gathered_flat: torch.Tensor | None = None
        pending_comms: list[tuple[Any, Any]] = []
        c_out = t_kept = tile_h = tile_w = 0
        out_dtype: torch.dtype | None = None
        audio_wave_event = self._audio_wave_done_event
        all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)

        decode_call_idx = int(getattr(self, "_vae_thermal_decode_calls", 0))
        measure_call_idx = _DEFAULT_THERMAL_MEASURE_CALL
        should_measure_thermal = (
            rank_counts is not None
            and not bool(getattr(self, "_vae_thermal_locked", False))
            and decode_call_idx >= measure_call_idx
            and z_work.device.type == "cuda"
            and not torch.cuda.is_current_stream_capturing()
            and all(c >= 1 for c in owner_counts)
        )
        wave_timing_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        timing_stream = torch.cuda.current_stream(z_work.device) if should_measure_thermal else None
        raw_audio_launch_cb = getattr(self, "_audio_launch_cb", None)
        audio_launch_fired = False

        def _fire_audio_launch_cb() -> None:
            nonlocal audio_launch_fired
            if audio_launch_fired or raw_audio_launch_cb is None:
                return
            audio_launch_fired = True
            raw_audio_launch_cb()

        for wave_idx, (slot_start, w_slots) in enumerate(wave_spans):
            wave_own = own_indices[slot_start : slot_start + w_slots]
            n_local = len(wave_own)
            local_kept: torch.Tensor | None = None
            ev_start: torch.cuda.Event | None = None
            if n_local > 0:
                if should_measure_thermal:
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_start.record(timing_stream)
                chunk_tensors = []
                for g in wave_own:
                    c_idx, sp_idx = divmod(g, num_spatial)
                    t0 = c_idx * tokens_chunk_size
                    y0, h0, x0, w0 = tiles[sp_idx]
                    chunk_tensors.append(
                        z_work[:, :, t0 : t0 + t_clip_lat, y0 : y0 + h0, x0 : x0 + w0]
                    )
                batch_z = torch.cat(chunk_tensors, dim=0)
                wave_audio_cb = (
                    _fire_audio_launch_cb
                    if (
                        raw_audio_launch_cb is not None
                        and wave_idx == 0
                        and effective_audio_owner is not None
                        and rank == effective_audio_owner
                    )
                    else None
                )
                if wave_audio_cb is not None:
                    with vae_after_first_block_callback(wave_audio_cb):
                        local_kept = self._run_decoder_wave(batch_z, kept_ranges)
                else:
                    local_kept = self._run_decoder_wave(batch_z, kept_ranges)
                if out_dtype is None:
                    _, c_out, t_kept, tile_h, tile_w = local_kept.shape
                    out_dtype = local_kept.dtype
                if gathered_flat is None and (
                    not rank0_only or rank == 0 or rank0_gather_mode == "allgather"
                ):
                    gathered_flat = torch.empty(
                        (world_size * slots, batch, c_out, t_kept, tile_h, tile_w),
                        dtype=out_dtype,
                        device=z_work.device,
                    )

            assert out_dtype is not None
            if rank0_only and rank0_gather_mode == "p2p":
                if ev_start is not None:
                    ev_end = torch.cuda.Event(enable_timing=True)
                    ev_end.record(timing_stream)
                    wave_timing_events.append((ev_start, ev_end))
                n_by_rank = [
                    len(owner_tiles[r_idx][slot_start : slot_start + w_slots])
                    for r_idx in range(world_size)
                ]
                if rank == 0:
                    assert gathered_flat is not None
                    out_w = gathered_flat[
                        slot_start * world_size : (slot_start + w_slots) * world_size
                    ].view(world_size, w_slots, batch, c_out, t_kept, tile_h, tile_w)
                    if n_local > 0:
                        assert local_kept is not None
                        out_w[0, :n_local].copy_(
                            local_kept.view(n_local, batch, c_out, t_kept, tile_h, tile_w)
                        )
                    ops = [
                        dist.P2POp(
                            dist.irecv,
                            out_w[src_r, : n_by_rank[src_r]],
                            peer=dist.get_global_rank(group, src_r),
                            group=group,
                        )
                        for src_r in range(1, world_size)
                        if n_by_rank[src_r] > 0
                    ]
                    if ops:
                        reqs = dist.batch_isend_irecv(ops)
                        for req in reqs:
                            pending_comms.append((req, out_w))
                elif n_local > 0:
                    assert local_kept is not None
                    send_view = local_kept.contiguous().view(
                        n_local, batch, c_out, t_kept, tile_h, tile_w
                    )
                    reqs = dist.batch_isend_irecv(
                        [
                            dist.P2POp(
                                dist.isend,
                                send_view,
                                peer=dist.get_global_rank(group, 0),
                                group=group,
                            )
                        ]
                    )
                    for req in reqs:
                        pending_comms.append((req, send_view))
            else:
                assert gathered_flat is not None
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
                if ev_start is not None:
                    ev_end = torch.cuda.Event(enable_timing=True)
                    ev_end.record(timing_stream)
                    wave_timing_events.append((ev_start, ev_end))

                out_w = gathered_flat[
                    slot_start * world_size : (slot_start + w_slots) * world_size
                ].view(world_size, w_slots, batch, c_out, t_kept, tile_h, tile_w)
                work = all_gather_single(out_w, send_buf, group=group, async_op=True)
                pending_comms.append((work, send_buf))

            if (
                effective_audio_owner is not None
                and rank == effective_audio_owner
                and audio_wave_event is not None
                and wave_idx == audio_event_wave_idx
            ):
                audio_wave_event.record(torch.cuda.current_stream(z_work.device))
                if overlap_state is not None:
                    overlap_state.wave_event_recorded = True

        if (
            raw_audio_launch_cb is not None
            and not audio_launch_fired
            and effective_audio_owner is not None
            and rank == effective_audio_owner
        ):
            _fire_audio_launch_cb()

        for work, _ in pending_comms:
            work.wait()
        pending_comms.clear()

        stitch_lut_base_args = {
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
            "world_size": world_size,
            "device": z_work.device,
        }
        result: torch.Tensor
        if rank0_only and rank != 0:
            result = torch.empty((0, 0, 0, 0, 3), dtype=torch.uint8, device=z_work.device)
        else:
            tile_lut, box_luts, t_luts, max_box_h, max_box_w = self._get_stitch_box_luts(
                **stitch_lut_base_args,
                wave_plan=wave_plan,
                audio_owner_rank=effective_audio_owner,
                owner_counts=owner_counts,
                tile_owner_slot=tile_owner_slot,
            )

            assert gathered_flat is not None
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

        if should_measure_thermal:
            self._finalize_thermal_calibration(
                wave_timing_events=wave_timing_events,
                owner_counts=owner_counts,
                total_tiles=total_tiles,
                world_size=world_size,
                rank=rank,
                audio_owner_rank=audio_owner_rank,
                device=z_work.device,
                group=group,
                max_wave_headroom=max_wave_headroom,
                decode_call_idx=decode_call_idx,
                batch=batch,
                t_clip_lat=t_clip_lat,
                h_lat=h_lat,
                w_lat=w_lat,
                stitch_lut_args=stitch_lut_base_args,
            )
        self._vae_thermal_decode_calls = decode_call_idx + 1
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
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        own = [z[..., y : y + h, x : x + w] for y, h, x, w in tiles[rank::world_size]]
        waves = (len(tiles) + world_size - 1) // world_size
        count = self._group_tiles_per_decoder_call(own[0], waves, group)
        batch = z.shape[0]
        decoded_tiles: list[torch.Tensor] = [z.new_empty(0)] * len(tiles)
        local: torch.Tensor | None = None
        for start in range(0, waves, count):
            chunk = own[start : start + count]
            if chunk:
                local = self.decoder(self.post_quant_conv(torch.cat(chunk, dim=0))).contiguous()
            else:
                assert local is not None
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
