# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python context-local active target policy registry for MiniMax-H3 deployment targets.

Generic family components and kernels read deployment-specific LUT paths, default
feature switches, and SM100 kernel tuning parameters from this module so the
default ``MiniMaxH3Pipeline`` stays strictly isolated from deployment-specific
targets such as ``h3_bf16__sm_100__u8``.

Pipeline instances bind their own ``H3TargetPolicy`` and scope execution with
``target_policy_context(...)`` backed by ``contextvars.ContextVar`` so concurrent
threads, interleaved calls, or constructing another pipeline in the same process
never mutate an existing pipeline instance's behavior.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class H3TargetPolicy:
    """Deployment-specific config paths, defaults, and tuning knobs for one H3 target."""

    name: str = "default"
    seg1_lut_v8_path: Path | None = None
    seg1_lut_v9_path: Path | None = None
    cublaslt_pin_config_path: Path | None = None
    default_seg1_lut_v8: bool = False
    default_seg1_lut_v9: bool = False
    default_cublaslt_pin_down: bool = False
    default_cublaslt_pin_out: bool = False
    default_vae_d64_fa4_clc: bool = False
    default_vae_rank0_output_only: bool = False
    default_te_attn_replicated: bool = False
    default_audio_vae_graph_off: bool = False
    default_video_vae_graph_off: bool = False
    default_te_graph_off: bool = False
    default_te_fp32_partials: bool = False
    default_asym_shard: bool = False
    default_step44_prewarm_all: bool = False
    default_pr24441_2cta_attn: bool = False
    default_vae_ffn_down_fused: bool = False
    default_vae_tile_rebalance: bool = False
    default_ulysses_fused_qkv_fmha_out_p2p: bool = False
    default_fmha_delegation: bool = False
    default_fmha_delegation_ce_heads: int = 0
    default_r5_ragged_p2p_deleg: bool = False
    default_r5_pre_opt: bool = False
    vae_d64_fa4_clc_ex2_emu_freq: int = 16
    vae_d64_fa4_clc_ex2_emu_start_frg: int = 1
    vae_d64_fa4_clc_s0_s1_barrier: bool = False
    fmha_r5_alloc_mode: str | None = None
    fmha_r5_wave_cap: bool | None = None
    fmha_wave_beta: float | None = None
    fmha_max_donors: int | None = None
    fmha_r5_cost_exp: float | None = None
    fmha_r5_donor_cost_exp: float | None = None
    fmha_extra_donor_penalty_frac: float | None = None
    fmha_r5_min_donor_ctas: int | None = None
    fmha_r5_min_helper_ctas: int | None = None


DEFAULT_TARGET_POLICY = H3TargetPolicy()
_ACTIVE_POLICY: H3TargetPolicy = DEFAULT_TARGET_POLICY
_POLICY_CVAR: ContextVar[H3TargetPolicy | None] = ContextVar(
    "_h3_active_target_policy", default=None
)
_POLICY_GENERATION: int = 0


def get_target_policy() -> H3TargetPolicy:
    """Return the active deployment target policy for the current execution context."""
    ctx_pol = _POLICY_CVAR.get()
    return ctx_pol if ctx_pol is not None else _ACTIVE_POLICY


def get_target_policy_generation() -> int:
    """Return a monotonic counter incremented on every policy change."""
    return _POLICY_GENERATION


def set_target_policy(policy: H3TargetPolicy) -> H3TargetPolicy:
    """Activate ``policy`` as the process fallback policy and advance the cache generation."""
    global _ACTIVE_POLICY, _POLICY_GENERATION
    _ACTIVE_POLICY = policy
    _POLICY_GENERATION += 1
    return _ACTIVE_POLICY


def reset_target_policy() -> H3TargetPolicy:
    """Reset the process fallback target policy back to the neutral default."""
    return set_target_policy(DEFAULT_TARGET_POLICY)


@contextmanager
def target_policy_context(policy: H3TargetPolicy) -> Iterator[H3TargetPolicy]:
    """Context-local policy scope isolated across threads and interleaved calls (lock-free, no global mutation)."""
    token = _POLICY_CVAR.set(policy)
    try:
        yield policy
    finally:
        _POLICY_CVAR.reset(token)
