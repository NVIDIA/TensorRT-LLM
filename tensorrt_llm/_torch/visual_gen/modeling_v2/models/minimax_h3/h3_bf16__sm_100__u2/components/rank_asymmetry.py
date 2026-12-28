# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop per-step token rebalancing for 2-rank MiniMax-H3 Ulysses deployments.

Provides deterministic integer token-split ladders and a damped deadband controller
(``OnlineTokenRebalancer``) driven by lagged 2-rank SymmMem telemetry so both ranks
compute identical per-step ``(m0, m1)`` row splits with zero NCCL collectives.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Iterable

import torch

from tensorrt_llm.logger import logger

from ..kernels.dit_attn_cute import dit_attn_cute_available
from ..kernels.dit_attn_cute import precompile_for_heads as precompile_dit_attn_for_heads
from ..kernels.qkv_qk_rope_cute import (
    HALF_HEADS,
    NUM_HEADS,
    qkv_qk_rope_u2_peer_first_available,
    qkv_qk_rope_u2_peer_first_norm_available,
)
from ..kernels.qkv_qk_rope_cute import precompile_u2_peer_first as precompile_qkv_u2_peer_first

FFN_CLUSTER_SLOT_ROWS = 512  # cluster_m=4 x TILE_M=128 in ffn_swiglu_cute
LINEAR_TILE_M = 256  # cluster_m=2 x TILE_M=128 in qkv_qk_rope_cute & cuBLAS BF16 tiles
NORM_HEAD_STRIDE = 64  # 256B-aligned FP32 per-rank norm column stride covering 1..56 heads
DEFAULT_WARMUP_SEQ_LEN = 37757

_MIN_HEAD_PER_RANK = 1
_MIN_TOKEN_FRAC = 0.40
_MAX_TOKEN_FRAC = 0.60

ONLINE_REBAL_DEFAULT_MAX_LEVEL: int = 2
ONLINE_REBAL_DEFAULT_LAG_STEPS: int = 2
ONLINE_REBAL_DEFAULT_DEADBAND_MS_PER_BLOCK: float = 0.25
ONLINE_REBAL_SEG_A_DEADBAND_MS_PER_BLOCK: float = 0.15
ONLINE_REBAL_SEG_AB_DEADBAND_MS_PER_BLOCK: float = 0.20
ONLINE_REBAL_SEG_B_SHIFT: int = 2  # rank-symmetric weight 1/4 = >> 2 on Segment-B duration
ONLINE_REBAL_DEFAULT_CONFIRM_STEPS: int = 2
ONLINE_REBAL_DEFAULT_ENTRY_SKIP_STEPS: int = 1
ONLINE_REBAL_EMA_NUM: int = 1  # fixed-point EMA weight alpha = 1/2 (integer-deterministic)
ONLINE_REBAL_EMA_DEN: int = 2
ONLINE_REBAL_DEFAULT_SETTLE_STREAK: int = 4
ONLINE_REBAL_DEFAULT_SETTLED_STRIDE: int = 0


def _env_get(primary: str, alias: str, default: str) -> str:
    """Read ``primary`` env var if set and non-empty, else fall back to ``alias`` / ``default``."""
    val = os.environ.get(primary)
    if val is not None and val.strip() != "":
        return val
    val_alias = os.environ.get(alias)
    if val_alias is not None and val_alias.strip() != "":
        return val_alias
    return default


def rebal_signal_mode() -> str:
    """Return telemetry signal mode for ``OnlineTokenRebalancer`` (``seg_ab|seg_a|barrier|coupled``)."""
    raw = _env_get("H3_ASYM_U2_SIGNAL", "H3_ASYM_U2_REBAL_SIGNAL", "seg_ab").strip().lower()
    if raw in ("seg_ab", "segab", "segment_ab", "ab", "power_aware"):
        return "seg_ab"
    if raw in ("seg_a", "sega", "segment_a", "decoupled"):
        return "seg_a"
    if raw in ("barrier", "bar", "legacy"):
        return "barrier"
    if raw in ("coupled", "total", "both", "bar_ws"):
        return "coupled"
    raise ValueError(
        f"Invalid H3_ASYM_U2_SIGNAL/H3_ASYM_U2_REBAL_SIGNAL={raw!r}; "
        "expected 'seg_ab', 'seg_a', 'barrier', or 'coupled'."
    )


def default_rebal_deadband_ms_per_block(signal_mode: str | None = None) -> float:
    """Resolve token rebalancer deadband (ms/block), honoring ``H3_ASYM_U2_REBAL_DEADBAND_MS``."""
    raw = os.environ.get("H3_ASYM_U2_REBAL_DEADBAND_MS")
    if raw is not None and raw.strip() != "":
        return max(0.0, float(raw.strip()))
    sig = rebal_signal_mode() if signal_mode is None else str(signal_mode).strip().lower()
    if sig == "seg_ab":
        return ONLINE_REBAL_SEG_AB_DEADBAND_MS_PER_BLOCK
    if sig == "seg_a":
        return ONLINE_REBAL_SEG_A_DEADBAND_MS_PER_BLOCK
    return ONLINE_REBAL_DEFAULT_DEADBAND_MS_PER_BLOCK


def online_rebal_enabled(*, mode_override: str | None = None) -> bool:
    """Return True when closed-loop online per-step token rebalancing is permitted by env."""
    raw = os.environ.get("H3_ASYM_U2_ONLINE_REBAL")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    mode = (
        (
            mode_override
            if mode_override is not None
            else _env_get("H3_ASYM_U2_MODE", "H3_ASYM_MODE", "auto")
        )
        .strip()
        .lower()
    )
    if mode in ("off", "0", "none", "false", "disabled", "sym", "symmetric", "heads", "head", "h"):
        return False
    if mode.startswith("fixed:"):
        return False
    return True


def _active_ffn_cluster_slot_rows() -> int:
    """Return the ladder zero-waste slot height (256-row linear tile by default)."""
    raw = os.environ.get("TRTLLM_H3_ONLINE_REBAL_FILTER_512_CLUSTER")
    if raw is not None and raw.strip() != "":
        if raw.strip().lower() not in ("0", "false", "no", "off"):
            return FFN_CLUSTER_SLOT_ROWS
    return LINEAR_TILE_M


def _online_rebal_slow_align_enabled() -> bool:
    """Return True when tiny-tail prompts (1 <= S % 256 <= 64) align ``m_slow`` to 256 rows."""
    raw = os.environ.get("TRTLLM_H3_ONLINE_REBAL_SLOW_ALIGN")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return False


def build_cliff_free_split_ladder(
    seq_len: int,
    *,
    max_level: int = ONLINE_REBAL_DEFAULT_MAX_LEVEL,
    align: int = LINEAR_TILE_M,
    filter_ffn_cluster_waste: bool = True,
    ffn_slot_rows: int | None = None,
    prefer_slow_align: bool | None = None,
) -> dict[int, tuple[int, int]]:
    """Build the signed zero-waste ``align``-row token-split ladder.

    Level semantics:
      - ``level == 0`` : exact symmetric split ``((S + 1) // 2, S // 2)``
      - ``level > 0``  : Rank 0 is faster -> ``m0`` increases monotonically across valid rungs
      - ``level < 0``  : Rank 1 is faster -> mirror image ``(m_slow, m_fast)``
    """
    seq = int(seq_len)
    if seq < 2:
        return {0: (seq, 0)}
    half_hi = (seq + 1) // 2
    half_lo = seq - half_hi
    ladder: dict[int, tuple[int, int]] = {0: (half_hi, half_lo)}
    if seq < 1024 or max_level <= 0:
        return ladder

    min_m = max(1, int(math.floor(seq * _MIN_TOKEN_FRAC)))
    max_m = min(seq - 1, int(math.ceil(seq * _MAX_TOKEN_FRAC)))
    slot_rows = (
        _active_ffn_cluster_slot_rows() if ffn_slot_rows is None else max(1, int(ffn_slot_rows))
    )
    slow_align = (
        _online_rebal_slow_align_enabled() if prefer_slow_align is None else bool(prefer_slow_align)
    )
    rem = seq % align
    use_slow_align = slow_align and (1 <= rem <= (align // 4))

    if use_slow_align:
        base_slow = ((half_lo - 1) // align) * align
        base_fast = seq - base_slow
    else:
        min_fast = half_hi + (align // 2)
        base_fast = ((min_fast + align - 1) // align) * align

    max_fast_cap = min(max_m, base_fast + (int(max_level) - 1) * align)
    min_ffn_clusters = (seq + slot_rows - 1) // slot_rows
    min_lin_tiles = (seq + align - 1) // align

    lvl = 1
    m_fast = base_fast
    while m_fast <= max_fast_cap and lvl <= int(max_level):
        m_slow = seq - m_fast
        if m_slow < min_m:
            break
        if m_fast <= half_hi:
            m_fast += align
            continue
        if filter_ffn_cluster_waste:
            ffn_clusters = ((m_fast + slot_rows - 1) // slot_rows) + (
                (m_slow + slot_rows - 1) // slot_rows
            )
            lin_tiles = ((m_fast + align - 1) // align) + ((m_slow + align - 1) // align)
            if ffn_clusters > min_ffn_clusters or lin_tiles > min_lin_tiles:
                m_fast += align
                continue
        ladder[lvl] = (int(m_fast), int(m_slow))
        ladder[-lvl] = (int(m_slow), int(m_fast))
        lvl += 1
        m_fast += align
    return ladder


def precompile_u2_asym_kernels(
    device: torch.device,
    rank: int,
    h0_values: Iterable[int] = (HALF_HEADS,),
    *,
    seq_len: int = DEFAULT_WARMUP_SEQ_LEN,
) -> None:
    """Pre-compile SM100 Ulysses-2 CuTe-DSL kernels for the active head split."""
    peer_half = 1 - rank
    unique_h0 = sorted({int(h) for h in h0_values if _MIN_HEAD_PER_RANK <= int(h) < NUM_HEADS})
    for h0 in unique_h0:
        local_heads = h0 if rank == 0 else (NUM_HEADS - h0)
        if dit_attn_cute_available():
            precompile_dit_attn_for_heads(
                device,
                length=seq_len,
                heads=local_heads,
                qk_max_cols=NORM_HEAD_STRIDE,
            )
        if qkv_qk_rope_u2_peer_first_norm_available() or qkv_qk_rope_u2_peer_first_available():
            precompile_qkv_u2_peer_first(
                device,
                peer_half=peer_half,
                split_heads=h0,
                norm_stride=NORM_HEAD_STRIDE,
            )
    try:
        from ..kernels.ffn_down_c21_cute import precompile_w5_c21_kernels

        precompile_w5_c21_kernels(
            device=device,
            include_ffn_down=True,
            include_to_out=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("MiniMaxH3 c21 GEMM precompile skipped: %s", exc)


@dataclass(frozen=True)
class RebalStepDecision:
    """Immutable audit record emitted by ``OnlineTokenRebalancer.observe_and_step``."""

    step: int
    observed_step: int
    wait_r0_ns: int
    wait_r1_ns: int
    skew_ns: int
    ema_skew_ns: int
    prev_level: int
    new_level: int
    m0: int
    m1: int
    action: str


class OnlineTokenRebalancer:
    """Integer-deterministic damped deadband controller for per-step token rebalancing."""

    def __init__(
        self,
        seq_len: int,
        *,
        num_blocks: int = 50,
        max_level: int = ONLINE_REBAL_DEFAULT_MAX_LEVEL,
        lag_steps: int = ONLINE_REBAL_DEFAULT_LAG_STEPS,
        deadband_ms_per_block: float | None = None,
        deadband_ns: int | None = None,
        confirm_steps: int = ONLINE_REBAL_DEFAULT_CONFIRM_STEPS,
        entry_skip_steps: int = ONLINE_REBAL_DEFAULT_ENTRY_SKIP_STEPS,
        filter_ffn_cluster_waste: bool = True,
        initial_level: int = 0,
        ema_num: int = ONLINE_REBAL_EMA_NUM,
        ema_den: int = ONLINE_REBAL_EMA_DEN,
        settle_streak: int | None = None,
        settled_stride: int | None = None,
        rebound_lock: bool | None = None,
    ) -> None:
        self.seq_len = int(seq_len)
        self.num_blocks = max(1, int(num_blocks))
        self.max_level = max(0, int(max_level))
        self.lag_steps = max(1, int(lag_steps))
        self.confirm_steps = max(1, int(confirm_steps))
        self.entry_skip_steps = max(0, int(entry_skip_steps))
        self.filter_ffn_cluster_waste = bool(filter_ffn_cluster_waste)
        self.ema_num = max(1, int(ema_num))
        self.ema_den = max(self.ema_num, int(ema_den))
        if deadband_ns is not None:
            self.deadband_ns = max(0, int(deadband_ns))
        else:
            eff_db_ms = (
                default_rebal_deadband_ms_per_block()
                if deadband_ms_per_block is None
                else float(deadband_ms_per_block)
            )
            self.deadband_ns = max(1, int(round(eff_db_ms * float(self.num_blocks) * 1_000_000.0)))
        self.ladder = build_cliff_free_split_ladder(
            self.seq_len,
            max_level=self.max_level,
            filter_ffn_cluster_waste=self.filter_ffn_cluster_waste,
        )
        self._active_max_level: int = max(self.ladder.keys())
        self.level = max(-self._active_max_level, min(self._active_max_level, int(initial_level)))
        init_m0, init_m1 = self.ladder[self.level]
        self._target_delta_rows: int = int(init_m0) - int(init_m1)
        self._min_observed_step: int = 0
        self.ema_skew_ns: int = 0
        self._has_ema: bool = False
        self._cooldown_remaining: int = 0
        self._confirm_dir: int = 0
        self._confirm_cnt: int = 0
        if settle_streak is None:
            try:
                settle_streak = int(
                    os.environ.get(
                        "TRTLLM_H3_ONLINE_REBAL_SETTLE_STREAK",
                        str(ONLINE_REBAL_DEFAULT_SETTLE_STREAK),
                    )
                )
            except ValueError:
                settle_streak = ONLINE_REBAL_DEFAULT_SETTLE_STREAK
        if settled_stride is None:
            try:
                settled_stride = int(
                    os.environ.get(
                        "TRTLLM_H3_ONLINE_REBAL_SETTLED_STRIDE",
                        str(ONLINE_REBAL_DEFAULT_SETTLED_STRIDE),
                    )
                )
            except ValueError:
                settled_stride = ONLINE_REBAL_DEFAULT_SETTLED_STRIDE
        self.settle_streak: int = max(1, int(settle_streak))
        self.settled_stride: int = max(0, int(settled_stride))
        if rebound_lock is None:
            raw_rl = os.environ.get("TRTLLM_H3_ONLINE_REBAL_REBOUND_LOCK", "1").strip().lower()
            rebound_lock = raw_rl not in ("0", "false", "no", "off")
        self.rebound_lock: bool = bool(rebound_lock)
        self._last_shift_from: int | None = None
        self._last_shift_to: int | None = None
        self._blocked_levels: set[int] = set()
        self._settled_streak: int = 0
        self.history: list[RebalStepDecision] = []

    def should_sample_step(self, step: int) -> bool:
        """Skip cold-entry transient steps; sample while converging, then freeze or sparse-sample."""
        step_idx = int(step)
        if step_idx < self._min_observed_step:
            return False
        if self._settled_streak >= self.settle_streak:
            if self.settled_stride <= 0:
                return False
            if self.settled_stride > 1:
                return ((step_idx - self._min_observed_step) % self.settled_stride) == 0
        return True

    def current_split(self) -> tuple[int, int]:
        """Return active cliff-free ``(m0, m1)`` for the current signed ``level``."""
        return self.ladder[self.level]

    def _nearest_level_for_delta(self, target_delta_rows: int) -> int:
        """Map a physical token delta ``(m0 - m1)`` to the nearest rung in ``self.ladder``."""
        best_lvl = 0
        best_key: tuple[int, int, int] | None = None
        for lvl, (m0, m1) in self.ladder.items():
            key = (abs((int(m0) - int(m1)) - int(target_delta_rows)), abs(int(lvl)), int(lvl))
            if best_key is None or key < best_key:
                best_key = key
                best_lvl = int(lvl)
        return best_lvl

    def reset_for_seq_len(self, seq_len: int, *, preserve_level: bool = True) -> tuple[int, int]:
        """Rebuild the zero-waste split ladder for a new prompt sequence length."""
        self.seq_len = int(seq_len)
        self.ladder = build_cliff_free_split_ladder(
            self.seq_len,
            max_level=self.max_level,
            filter_ffn_cluster_waste=self.filter_ffn_cluster_waste,
        )
        self._active_max_level = max(self.ladder.keys())
        if not preserve_level:
            self.level = 0
            m0, m1 = self.ladder[0]
            self._target_delta_rows = int(m0) - int(m1)
            self._min_observed_step = 0
        else:
            self.level = self._nearest_level_for_delta(self._target_delta_rows)
            self._min_observed_step = self.entry_skip_steps
        self._settled_streak = 0
        self.ema_skew_ns = 0
        self._has_ema = False
        self._cooldown_remaining = 0
        self._confirm_dir = 0
        self._confirm_cnt = 0
        self._last_shift_from = None
        self._last_shift_to = None
        self._blocked_levels.clear()
        return self.current_split()

    def observe_and_step(
        self,
        *,
        step: int,
        observed_step: int,
        wait_r0_ns: int,
        wait_r1_ns: int,
        is_duration: bool = False,
    ) -> RebalStepDecision:
        """Consume integer ``(wait_r0_ns, wait_r1_ns)`` from ``observed_step`` and update ``level``."""
        w0 = int(wait_r0_ns)
        w1 = int(wait_r1_ns)
        obs_st = int(observed_step)
        skew_ns = (w1 - w0) if is_duration else (w0 - w1)
        prev_level = self.level

        if self.settled_stride <= 0 and self._settled_streak >= self.settle_streak:
            m0, m1 = self.current_split()
            dec = RebalStepDecision(
                step=int(step),
                observed_step=obs_st,
                wait_r0_ns=w0,
                wait_r1_ns=w1,
                skew_ns=skew_ns,
                ema_skew_ns=self.ema_skew_ns,
                prev_level=prev_level,
                new_level=self.level,
                m0=m0,
                m1=m1,
                action="frozen",
            )
            self.history.append(dec)
            return dec

        if obs_st < self._min_observed_step:
            m0, m1 = self.current_split()
            dec = RebalStepDecision(
                step=int(step),
                observed_step=obs_st,
                wait_r0_ns=w0,
                wait_r1_ns=w1,
                skew_ns=skew_ns,
                ema_skew_ns=self.ema_skew_ns,
                prev_level=prev_level,
                new_level=self.level,
                m0=m0,
                m1=m1,
                action="entry_skip",
            )
            self.history.append(dec)
            return dec

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            m0, m1 = self.current_split()
            dec = RebalStepDecision(
                step=int(step),
                observed_step=obs_st,
                wait_r0_ns=w0,
                wait_r1_ns=w1,
                skew_ns=skew_ns,
                ema_skew_ns=self.ema_skew_ns,
                prev_level=prev_level,
                new_level=self.level,
                m0=m0,
                m1=m1,
                action="cooldown",
            )
            self.history.append(dec)
            return dec

        if not self._has_ema:
            self.ema_skew_ns = skew_ns
            self._has_ema = True
        else:
            num = self.ema_num * skew_ns + (self.ema_den - self.ema_num) * self.ema_skew_ns
            if num >= 0:
                self.ema_skew_ns = num // self.ema_den
            else:
                self.ema_skew_ns = -((-num) // self.ema_den)

        direction = 0
        if self.ema_skew_ns > self.deadband_ns:
            direction = 1
        elif self.ema_skew_ns < -self.deadband_ns:
            direction = -1

        if direction == 0:
            self._confirm_dir = 0
            self._confirm_cnt = 0
            action = "hold"
        else:
            candidate_target = max(
                -self._active_max_level,
                min(self._active_max_level, self.level + direction),
            )
            if candidate_target == self.level:
                self._confirm_dir = 0
                self._confirm_cnt = 0
                action = "clamped"
            elif self.rebound_lock and candidate_target in self._blocked_levels:
                self._confirm_dir = 0
                self._confirm_cnt = 0
                action = "locked"
            else:
                if direction == self._confirm_dir:
                    self._confirm_cnt += 1
                else:
                    self._confirm_dir = direction
                    self._confirm_cnt = 1

                if self._confirm_cnt < self.confirm_steps:
                    action = "confirming"
                else:
                    if (
                        self.rebound_lock
                        and self._last_shift_from is not None
                        and self._last_shift_to == self.level
                        and candidate_target == self._last_shift_from
                    ):
                        self._blocked_levels.add(self.level)
                    self._last_shift_from = self.level
                    self._last_shift_to = candidate_target
                    self.level = candidate_target
                    new_m0, new_m1 = self.ladder[self.level]
                    self._target_delta_rows = int(new_m0) - int(new_m1)
                    self.ema_skew_ns = 0
                    self._has_ema = False
                    self._cooldown_remaining = self.lag_steps
                    self._confirm_dir = 0
                    self._confirm_cnt = 0
                    action = "shift_to_r0" if direction > 0 else "shift_to_r1"

        if action in ("hold", "clamped", "locked"):
            self._settled_streak += 1
        else:
            self._settled_streak = 0

        m0, m1 = self.current_split()
        dec = RebalStepDecision(
            step=int(step),
            observed_step=obs_st,
            wait_r0_ns=w0,
            wait_r1_ns=w1,
            skew_ns=skew_ns,
            ema_skew_ns=self.ema_skew_ns,
            prev_level=prev_level,
            new_level=self.level,
            m0=m0,
            m1=m1,
            action=action,
        )
        self.history.append(dec)
        return dec

    def observe_4ch_and_step(
        self,
        *,
        step: int,
        observed_step: int,
        bar_r0_ns: int,
        bar_r1_ns: int,
        ws_r0_ns: int,
        ws_r1_ns: int,
        seg_a_r0_ns: int,
        seg_a_r1_ns: int,
        seg_b_r0_ns: int = 0,
        seg_b_r1_ns: int = 0,
        signal_mode: str = "seg_ab",
    ) -> RebalStepDecision:
        """Dispatch 4-channel telemetry into ``observe_and_step`` per ``signal_mode``."""
        sig = str(signal_mode).strip().lower()
        if sig == "seg_ab":
            eff_r0_ns = int(seg_a_r0_ns) + (max(0, int(seg_b_r0_ns)) >> ONLINE_REBAL_SEG_B_SHIFT)
            eff_r1_ns = int(seg_a_r1_ns) + (max(0, int(seg_b_r1_ns)) >> ONLINE_REBAL_SEG_B_SHIFT)
            return self.observe_and_step(
                step=step,
                observed_step=observed_step,
                wait_r0_ns=eff_r0_ns,
                wait_r1_ns=eff_r1_ns,
                is_duration=True,
            )
        if sig == "seg_a":
            return self.observe_and_step(
                step=step,
                observed_step=observed_step,
                wait_r0_ns=seg_a_r0_ns,
                wait_r1_ns=seg_a_r1_ns,
                is_duration=True,
            )
        if sig == "coupled":
            return self.observe_and_step(
                step=step,
                observed_step=observed_step,
                wait_r0_ns=int(bar_r0_ns) + int(ws_r0_ns),
                wait_r1_ns=int(bar_r1_ns) + int(ws_r1_ns),
                is_duration=False,
            )
        return self.observe_and_step(
            step=step,
            observed_step=observed_step,
            wait_r0_ns=bar_r0_ns,
            wait_r1_ns=bar_r1_ns,
            is_duration=False,
        )
