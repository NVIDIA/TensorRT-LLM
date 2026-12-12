<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PDL Pre-Wait & Early Trigger on Residual / AttnRes Boundaries

Launches AttnRes/residual+RMSNorm boundaries with PDL prologues and issues `griddepcontrol.launch_dependents()` early so subsequent QKV or MoE GEMMs start weight fetches immediately.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `dep16`, `tep8`, `helix8`, `sm_103__dep`, `tep` | `M <= pdl_max_m` (`32` on Rubin `dep16`/`tep8`/`helix8`, `1..32` on SM103) | `rubin_attn_res.py`, `rubin_attn_res_lamport_add_rmsnorm.py`, `attn_res.py` |
| `kimi_k3_vl` | `sm_107` (`tp1`, `dep16`, `helix8*`, `helix16`) | `M <= 64` (`dep16`), `M <= 128` (`_K3_ATTN_RES_PDL_MAX_M=128` on `helix8*`) | `k3_attn_res.py`, `k3_attn_res_ull.py` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Gemma add+RMSNorm decode when `TRTLLM_ENABLE_PDL` is on | `_gemma_add_rmsnorm_early_trigger.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | Decode RMSNorm steps when PDL is enabled | `rmsnorm_early_trigger.py` |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep2ctx`) | Decode `M <= 48`; context `M >= 1024` (`_NORMQ_MIN_ROWS`) | `spAddNormqSm107.cu`, `ctxBoundaryNormQuantSm107.cu` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `T <= 4` (`mhc_et_used()` staged mHC early trigger) | `csrc/step.cpp` (`pdl.cuh`) |
