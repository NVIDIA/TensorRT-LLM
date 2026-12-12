<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Sandwich & Front/Back Boundary-Eating GEMVs (`RMSNorm`/`x+x2`/`SLOT` -> GEMV -> `RoPE+Quant`/`Lamport`/`x_slab`)

Absorbs upstream and downstream memory-bound stages directly into low-M `tcgen05` decode GEMVs: eating pre-GEMV `RMSNorm`, dual-source inputs (`x + x2` or `[tma_x | tma_x2]`), or `m3_prequant.SLOT` at the front, and eating `QK-RMSNorm + RoPE + FP8/NVFP4 KV store`, multicast `Lamport` `AR_PUSH`, 3-buffer `x_slab` ring publication, or `AttnRes` collective updates at the back.

## Eligibility & Adoption Statistics

### Item 1: Forward Consumption (Pre-GEMV `RMSNorm` / Dual-Source `x + x2` / `tma_x + tma_x2` / `SLOT`)

- **Eligibility Condition**: SM100/103/107 decode targets with residual+norm or dual-source (`[latent | act]`, `attn + moe`) boundaries feeding narrow projections (`!sm120` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
- **Adopted (Actually Used)**: **2/13** Models (**11/49** Targets) — **16.7%** of eligible models / **25.0%** of eligible targets (`kimi_k3_vl` 3 targets via `k3_decode_gemv`/`k3_ctm_gemv`/`k3_sandwich_tail` + `minimax_m3` 8 TP targets via `x2` boundary, `SLOT`, and `qkvFrontSm107`)

### Item 2: Backward Consumption (`RoPE+Quant` Producer Epilogue / `Lamport` / `x_slab` / `AttnRes` Sandwich)

- **Eligibility Condition**: Multi-rank decode targets where QKV/o_proj/tail GEMVs feed KV cache writes or collective all-reduce/residual updates (`has_decode` & `multi_rank` & `!sm120`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
- **Adopted (Actually Used)**: **5/13** Models (**20/49** Targets) — **41.7%** of eligible models / **45.5%** of eligible targets (`kimi_k3_vl` [5: `k3_sandwich`, `k3_fp8w_lowm_gemm`], `minimax_m3` [8 TP: `m3_mx_gemv` `PR_ON`/`ar_mode=2`, `qkvFrontSm107`, `lamport_push_gemm`], `kimi_k31` [3], `glm_moe_dsa` [2: `tp8`, `ll`], `glm5_next` [`nvfp4_tp4`])

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `sm_100` (`moetp16ep1`, `moetp4ep4`), `sm_107__helix16` | Decode `M <= 8` (`SANDWICH_MAX_TOKENS=8`, `k3_decode_gemv`/`ctm_gemv` `<= 8`) | `k3_sandwich_kernel.py` (`k3_sandwich_oproj`, `k3_sandwich_tail`, `k3_sandwich_plain`, 3-buf `x_slab` Lamport slab), `k3_decode_gemv_kernel.py`, `k3_ctm_gemv_kernel.py` |
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_103`/`107` TP) | `qkv_front` / `PR_ON` `M <= 8` (`split=8`); `ar_mode=2` `M <= 8..32`; `x2` boundary `M <= 48` | `qkvFrontSm107.cu`, `m3_mx_gemv_kernel.py` (`PR_ON`, `PO_EARLY_PARITY \| PO_VEC16`), `m3_mc_allreduce_norm.py` (`x + x2`), `m3_prequant.SLOT` |
| `kimi_k31` | `sm_103__tep`, `sm_107__tep8`, `helix8` | Decode `M <= 32` (`pdl_max_m`) | `bf16_ar_push_gemm.py`, `oproj_allreduce_push.py` (GEMM -> Lamport + AttnRes) |
| `glm_moe_dsa` / `glm5_next` | `glm_moe_dsa` (`sm_103__tp8`, `sm_107__ll`), `glm5_next` (`nvfp4_tp4`) | `tp8` (`<=16`), `ll` (`<=8`), `nvfp4_tp4` (`T <= 4`) | `o_proj_publish.py`, `csrc/kernels/gemv_tma.cu` (`kArPushLevel=2`) |
