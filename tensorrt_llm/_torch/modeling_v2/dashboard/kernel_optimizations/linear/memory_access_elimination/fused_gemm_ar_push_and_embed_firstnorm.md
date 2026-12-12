<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused GEMM+`AR_PUSH` & Embed+FirstNorm

Eliminates local intermediate HBM buffers by pushing `o_proj`/shared-down GEMM outputs directly into peer all-reduce workspaces (`AR_PUSH`) or fusing layer-0 embedding lookup with the first RMSNorm.

## Eligibility & Adoption Statistics

### Item 1: Fused GEMM + Direct Peer Workspace Push (`AR_PUSH`)

- **Eligibility Condition**: Multi-rank attention-TP or Helix-CP targets performing all-reduce after row-parallel projections (`o_proj`, `shared_down`, `latent_up`, draft `o_proj`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**38/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (1 `tep8`), `glm5_next` (4), `glm_moe_dsa` (3: `tep4`, `tp8`, `ll`), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (5: `tep`, `mxfp4_default`, `helix8`, `tep8`, `nvfp4_default`), `kimi_k3_vl` (5: `sm_100` x2, `helix8` x2, `helix16`), `minimax_m3` (10: non-`dep` targets), `mistral_large4` (4: `tp`, `tep`), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**17/49** Targets) — **33.3%** of eligible models / **44.7%** of eligible targets (`kimi_k31` [3], `kimi_k3_vl` [5], `minimax_m3` [8], `glm_moe_dsa` [1]; plus `glm5_next/nvfp4_tp4` TMA `o_proj` push inside C++ `StepProgram`)

### Item 2: Fused Layer-0 Embedding + First RMSNorm (`Embed + FirstNorm`)

- **Eligibility Condition**: All model targets (every transformer starts with embedding lookup followed by layer-0 input RMSNorm).
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
- **Adopted (Actually Used)**: **2/13** Models (**9/49** Targets) — **15.4%** of eligible models / **18.4%** of eligible targets (`minimax_m3` 8 non-ctx TP targets + `glm_moe_dsa/sm_107__low_latency` 1 target)

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_103`/`107` TP) | `ATTN_PUSH` `M <= 8` (`tp4`/`tp8`) or `<= 32` (`tp2`), `PUSH_GEMM >= 49` (`tp2`); Embed+FirstNorm `M <= 8` (`<= 48` in `tp2` if `TP2`) | `lamport_push_gemm.py`, `arPrepushedSm107.cu`, `m3_embedding_firstnorm_kernel.py` |
| `kimi_k31` | `sm_103__tep`, `sm_107__tep8`, `sm_107__helix8` | `M <= pdl_max_m` (`32`), `o_proj` & drafter split-K `<= 32` | `bf16_ar_push_gemm.py`, `oproj_allreduce_push.py`, `rubin_draft_gemm_push.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | Decode `M <= 8` (`k3_fp8w_lowm_gemm`), up to `_K3_AR_PUSH_ONE_SHOT_MAX_BYTES` | `k3_fp8w_lowm_gemm.py`, `dspark_draft_gemm_push.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency`, `sm_103__tp8` | Decode `M <= 8` (`glmFusedEmbeddingLookup`, `o_proj_publish`) | `o_proj_publish.py`, `glmFusedEmbeddingLookup` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `o_proj` TMA push `M <= 4` (`kOprojTmaMaxTokens=4`), KDA push `dt <= 4` | `csrc/kernels/gemv_tma.cu` inside `step.cpp` (`kArPushLevel=2`) |
