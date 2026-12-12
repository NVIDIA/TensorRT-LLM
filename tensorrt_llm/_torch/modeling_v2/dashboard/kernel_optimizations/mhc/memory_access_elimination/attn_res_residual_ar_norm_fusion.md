<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AttnRes + Residual + AllReduce + RMSNorm Fusion

Combines layer-group softmax attention-residual mixing with incoming residual add, MNNVL/Lamport TP all-reduce or deferred MoE sums, RMSNorm, and MXFP8 epilogues in one kernel.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: Models with Attention Residuals (`attn_res`).
- **Eligible (Architecture / Config Conditions)**: **2/13** Models (**14/49** Targets)
  - *Eligible breakdown*: `kimi_k31` (7), `kimi_k3_vl` (7)
- **Adopted (Actually Used)**: **2/13** Models (**14/49** Targets) — **100.0%** of eligible models / **100.0%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | `M <= 32` (`_FUSED_ATTN_RES_MAX_TOKENS`), `33..4096` persistent (`_X_MAX_ROWS`), chunked `<= 16384` | `rubin_attn_res_lamport_add_rmsnorm.py`, `rubin_attn_res_moe_add_rmsnorm.py`, `oproj_push_attn_res_add_rmsnorm.py`, `rubin_attn_res_add_rmsnorm_persistent_x.py` |
| `kimi_k3_vl` | All 7 `kimi_k3_vl` targets | `M <= 32` (`sm_107` fused), `<= 16384` (`_ATTN_RES_OP_MAX_TOKENS`); ULL sandwich on `helix16` | `mnnvlAllreduceAttnRes.cu`, `k3_attn_res.py`, `k3_attn_res_ull.py` |
