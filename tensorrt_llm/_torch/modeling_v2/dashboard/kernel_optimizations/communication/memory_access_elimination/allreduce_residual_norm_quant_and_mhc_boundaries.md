<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused AR + Residual + Norm / mHC / AttnRes + Quantization Boundaries

Merges TP/SP all-reduce collectives (including `AR_PUSH` direct peer writes and `tp2ctx_ipc` ring steps) with residual add, RMSNorm/mHC/AttnRes, and downstream MXFP8/NVFP4 quantization.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v3` / `gpt_oss` | `r1_0528_nvfp4__sm_10x__default`, `gpt_oss_120b__sm_10x__default` | All TP steps (`RESIDUAL_RMS_NORM`) | `catalog/comm/allreduce.py`, `mnnvl_allreduce.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | Decode/gen steps (`hc_allreduce_post_collapse_norm`, `M <= 4096`) | `hc_allreduce_post_collapse_norm.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4`: `M <= 8` (`mhc_ar_boundary`); `nvfp4_tp4`: `M <= 1024` (`allreduce.cu`) | `mhc_ar_boundary.py`, `csrc/kernels/allreduce.cu` |
| `glm_moe_dsa` | All 4 `glm_moe_dsa` targets | `tep4` (`1..8192`), `tp8` (`<= 16`), `ll` (`<= 8`), `ht` | `cute_dsl_allreduce_add_rmsnorm_quant_nvfp4.py`, `post_attention_hop`, `post_moe_hop`, `intra_node_moe_finalize.py` |
| `kimi_k31` | `sm_103__tep`, `tep8`, `helix8` (and `dep16` AR paths) | `M <= 32` (`pdl_max_m`, `_ULL_TAIL_MAX_ROWS=32`) | `rubin_attn_res_lamport_add_rmsnorm.py`, `oproj_push_attn_res_add_rmsnorm.py`, `rubin_latent_ar_norm.py` |
| `kimi_k3_vl` | All 7 `kimi_k3_vl` targets | `M <= 32` (`_LATE_TAIL_MAX_TOKENS`), `M <= 128` (`_K3_ATTN_RES_PDL_MAX_M`) | `mnnvlAllreduceAttnRes.cu`, `k3_attn_res_lamport` |
| `minimax_m3` | All 11 `minimax_m3` / `m3_1_flash` targets | Decode `M <= 48`; `tp2ctx`/`dep2ctx` `M >= 1024` (`NORMQ`) & `>= 12288` (`SP_OVL`/`PMOVL`) | `m3_mc_allreduce_norm.py`, `spAddNormqSm107.cu`, `tp2ctx_ipc.py` (`TP2CTX_SP_ADDNORM`) |
| `mistral_large4` | `tp` & `tep` (`sm_103`, `sm_107`) | `1 <= M <= 32768` (`<= 3072` one-shot, `> 3072` two-shot) | `cute_dsl_allreduce_add_rmsnorm.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | `M >= 33` (`_HC_AR_INJECT_MIN_ROWS=33`, `>= 3072` rstd) | `hcAllreduceInjectNorm.cu` |
