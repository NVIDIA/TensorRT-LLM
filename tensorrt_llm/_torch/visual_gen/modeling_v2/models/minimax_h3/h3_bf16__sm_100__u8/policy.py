# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 Ulysses-8 BF16 deployment-specific LUT paths, policy flags, and SM100 tuning."""

from __future__ import annotations

from pathlib import Path

from .ops.target_policy import H3TargetPolicy, set_target_policy

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"

TARGET_POLICY = H3TargetPolicy(
    name="h3_bf16__sm_100__u8",
    seg1_lut_v8_path=CONFIGS_DIR / "seg1_lut_v8.json",
    seg1_lut_v9_path=CONFIGS_DIR / "seg1_lut_v9.json",
    cublaslt_pin_config_path=CONFIGS_DIR / "cublaslt_pinned_bf16_config.json",
    default_seg1_lut_v8=True,
    default_seg1_lut_v9=True,
    default_cublaslt_pin_down=True,
    default_cublaslt_pin_out=True,
    default_vae_d64_fa4_clc=True,
    default_vae_rank0_output_only=True,
    default_te_attn_replicated=True,
    default_audio_vae_graph_off=True,
    default_video_vae_graph_off=True,
    default_te_graph_off=True,
    default_te_fp32_partials=True,
    default_asym_shard=True,
    default_step44_prewarm_all=True,
    default_pr24441_2cta_attn=True,
    default_vae_ffn_down_fused=True,
    default_vae_tile_rebalance=True,
    default_ulysses_fused_qkv_fmha_out_p2p=True,
    default_fmha_delegation=True,
    default_fmha_delegation_ce_heads=4,
    default_r5_ragged_p2p_deleg=True,
    default_r5_pre_opt=True,
    vae_d64_fa4_clc_ex2_emu_freq=16,
    vae_d64_fa4_clc_ex2_emu_start_frg=1,
    vae_d64_fa4_clc_s0_s1_barrier=False,
    fmha_r5_alloc_mode="linear_wave_cap",
    fmha_r5_wave_cap=True,
    fmha_wave_beta=0.35,
    fmha_max_donors=3,
    fmha_r5_cost_exp=1.45,
    fmha_r5_donor_cost_exp=1.0,
    fmha_extra_donor_penalty_frac=0.003,
    fmha_r5_min_donor_ctas=6,
    fmha_r5_min_helper_ctas=2,
)


def activate_target_policy() -> H3TargetPolicy:
    """Install the SM100 Ulysses-8 BF16 target policy as the active H3 policy."""
    return set_target_policy(TARGET_POLICY)
