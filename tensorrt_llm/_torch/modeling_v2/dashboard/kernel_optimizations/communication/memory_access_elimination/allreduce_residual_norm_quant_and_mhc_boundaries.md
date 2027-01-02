<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused AR + Residual + Norm / mHC / AttnRes + Quantization Boundaries

Merges TP/SP all-reduce collectives (including `AR_PUSH` direct peer writes and `tp2ctx_ipc` ring steps) with residual add, RMSNorm/mHC/AttnRes, and downstream MXFP8/NVFP4 quantization.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Eliminates `[M, H]` global HBM writes across TP/SP AllReduce, residual add, RMSNorm/mHC/AttnRes, and downstream quantization. (*Tracked dimensions*: `M`, `Parallelism`, `Residual Type`)
- **Eligibility Condition**: Multi-rank collective targets (`multi_rank`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**47/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **10/13** Models (**36/49** Targets) — **83.3%** of eligible models / **76.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 35 (9) | 35 (9) | 20 (8) | 13 (7) | 13 (7) |

- **Stratified by Architecture**: `SM100`: **7/12** | `SM103`: **14/22** | `SM107`: **21/25** | `SM120`: **0/0**
- **Stratified by Parallelism**: `Attn-TP>1`: **26/33** | `DEP/ADP`: **6/10** | `Helix-CP`: **4/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Context/default targets without AR+norm boundary fusion (`beam`, `inkling2`, `deepseek_v41/dep2`, `glm5_next` defaults, `kimi_k31` defaults, `mistral_large4/dep`, `qwen4_exp/nvfp4`) (**11**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Multiple `[M, H]` Boundary Passes**: Merging AllReduce, residual add, RMSNorm/mHC/AttnRes, and FP4/MXFP8 quantization removes 2–4 full `[M, H]` HBM round-trips and launches per sublayer.
- **Limitations, Resource Costs & Prerequisites**:
  - **Complex Register Pressure & Numerical Alignment**: Fusing norm + quant + collective increases register pressure and demands strict bit-exactness with downstream quantization scales and Lamport parity rules.
- **Composable With**: `Adaptive Lamport AR`, `Producer AR_PUSH`, `Epilogue Pre-Quant`, `Lagged mHC`, `AttnRes`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same boundary): `k3_sandwich` (also pulls preceding GEMV into the kernel) or separate `catalog/comm` + `catalog/norm` + `catalog/quantization`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v3` / `gpt_oss` | `r1_0528_nvfp4__sm_10x__default`, `gpt_oss_120b__sm_10x__default` | All TP steps (`RESIDUAL_RMS_NORM`) | `catalog/comm/allreduce.py`, `mnnvl_allreduce.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | Decode/gen steps (`hc_allreduce_post_collapse_norm`, `M <= 4096`) | `hc_allreduce_post_collapse_norm.py` |
| `glm5_next` | `glm_5_3_flash_fp8__sm_10x__tp4`, `nvfp4_tp4` | `fp8_tp4`: `M <= 8` (`mhc_ar_boundary`); `nvfp4_tp4`: `M <= 1024` (`allreduce.cu`) | `mhc_ar_boundary.py`, `csrc/kernels/allreduce.cu` |
| `glm_moe_dsa` | All 4 `glm_moe_dsa` targets | `tep4` (`1..8192`), `tp8` (`<= 16`), `ll` (`<= 8`), `ht` | `cute_dsl_allreduce_add_rmsnorm_quant_nvfp4.py`, `post_attention_hop`, `post_moe_hop`, `intra_node_moe_finalize.py` |
| `kimi_k31` | `sm_103__tep`, `tep8`, `helix8` (and `dep16` AR paths) | `M <= 32` (`pdl_max_m`, `_ULL_TAIL_MAX_ROWS=32`) | `rubin_attn_res_lamport_add_rmsnorm.py`, `oproj_push_attn_res_add_rmsnorm.py`, `rubin_latent_ar_norm.py` |
| `kimi_k3_vl` | `sm_100` (2), `dep16`, `helix8*` (2), `helix16` | `M <= 32` (`_LATE_TAIL_MAX_TOKENS`), `M <= 128` (`_K3_ATTN_RES_PDL_MAX_M`) | `mnnvlAllreduceAttnRes.cu`, `k3_attn_res_lamport` (excludes 1-GPU `tp1`) |
| `minimax_m3` | All 11 `minimax_m3` / `m3_1_flash` targets | Decode `M <= 48`; `tp2ctx`/`dep2ctx` `M >= 1024` (`NORMQ`) & `>= 12288` (`SP_OVL`/`PMOVL`) | `m3_mc_allreduce_norm.py`, `spAddNormqSm107.cu`, `tp2ctx_ipc.py` (`TP2CTX_SP_ADDNORM`) |
| `mistral_large4` | `tp` & `tep` (`sm_103`, `sm_107`) | `1 <= M <= 32768` (`<= 3072` one-shot, `> 3072` two-shot) | `cute_dsl_allreduce_add_rmsnorm.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | `M >= 33` (`_HC_AR_INJECT_MIN_ROWS=33`, `>= 3072` rstd) | `hcAllreduceInjectNorm.cu` |
