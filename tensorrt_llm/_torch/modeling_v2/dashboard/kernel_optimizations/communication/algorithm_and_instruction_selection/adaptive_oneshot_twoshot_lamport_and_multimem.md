<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Adaptive One-Shot/Two-Shot Lamport & NVLink Multimem Collectives

Selects between one-shot Lamport, two-shot Lamport, 8-CTA multicast clusters (`multimem`), or stock collectives based on token rows `M` and byte payload thresholds.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Multi-rank TP or CP collective targets (`tp_gt1` or `helix`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (1), `glm5_next` (4), `glm_moe_dsa` (3), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (5), `kimi_k3_vl` (5), `minimax_m3` (9), `mistral_large4` (4), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**24/49** Targets) — **50.0%** of eligible models / **64.9%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `mistral_large4` | `tp` & `tep` (`sm_103`, `sm_107`) | One-shot Lamport `1 <= M <= 3072` (`TWOSHOT_ABOVE=3072`); two-shot `3073..32768`; stock above | `cute_dsl_allreduce_add_rmsnorm.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | One-shot `M <= 64` (`QUANT_TWOSHOT_ABOVE=64`); two-shot `M > 64` | `tp4_allreduce_fused_rms.py` + `ops/comm/_lamport.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4`: `M <= 512` (`_ONESHOT_MAX_ROWS`); `nvfp4_tp4`: `M <= 1024` (`AR_MAX_TOKENS=1024`), SP `>= 2048` | `mhc_ar_boundary.py`, `csrc/kernels/allreduce.cu`, `sp_comm.cu` |
| `kimi_k31` | `sm_103__tep`, `tep8`, `helix8` | `M <= 32` (`_ULL_TAIL_MAX_ROWS=32`), within `_MOE_OWN_WS_MAX_BYTES` | `rubin_lamport_ar.py`, `moe_tail_collective.py` (CTA ReduceScatter early exit), `moe_tail_twoshot_collective.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | `M <= 32` (`_LATE_TAIL_MAX_TOKENS=32`), `_K3_AR_PUSH_ONE_SHOT_MAX_BYTES` | `k3_lamport_ar.py`, `k3MnnvlAllreduce.cu`, `mnnvlAllreduceAttnRes.cu` |
| `minimax_m3` | `m3_*` (`sm_103`/`107` TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `tp2ctx`) | `M <= 8` cluster (`MC_AR_CLUSTER_MAX_ROWS=8`), `M <= 48` MC AR (`MC_AR_MAX_TOKENS=48`); prefill MNNVL `M <= 8192` | `m3_mc_allreduce.py`, `mcAllreduceNorm.cu`, `tp4c1/allreduce_norm_quant_ext.cu` |
