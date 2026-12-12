<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Producer `AR_PUSH`, PDL Release Policies & CTA Early-Exit ReduceScatter

Overlaps collective communication with producer GEMM/MoE epilogues (`AR_PUSH`), avoids Lamport deadlocks via `"output_safe"` PDL release points, or lets ReduceScatter CTAs exit early to start downstream norms.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | `tp2`: `ATTN_PUSH <= 32`, `PUSH_GEMM >= 49`; `tp4`/`tp8`: `ATTN/DENSE/MOE_PUSH <= 8`; `m3`: `<= 48` | `arPrepushedSm107.cu`, `lamport_push_gemm.py`, `tp4c1/router_exchange.py` |
| `kimi_k31` | `sm_103__tep`, `sm_107__tep8`, `helix8` | `M <= 32` (`pdl_max_m`, `_ULL_TAIL_MAX_ROWS=32`) | `rubin_lamport_push.py`, `oproj_allreduce_push.py`, `moe_tail_collective.py` (CTA early-exit ReduceScatter) |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | `M <= 8..32` (`_LATE_TAIL_MAX_TOKENS=32`) | `k3_fp8w_lowm_gemm.py`, `k3_lamport_ar.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8`, `sm_107__ll` | `tp8`: `M <= 16`; `ll`: `M <= 8` (`o_proj_publish`) | `post_moe_hop`, `o_proj_publish.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `T <= 4` (`kOprojTmaMaxTokens=4`, KDA `dt <= 4`) | `csrc/step.cpp` (`kArPushLevel=2`) |
| `mistral_large4` | All 6 `mistral_large4` targets | `1 <= M <= 32768` Lamport collectives | `kernels/_lamport.py` (`"output_safe"` vs. `"entry"` PDL release prevents collective deadlocks) |
