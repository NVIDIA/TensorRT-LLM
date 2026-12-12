<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PDL Pre-Wait & Early Trigger on Norm / Producer Kernels

Releases `griddepcontrol.launch_dependents()` early on attention RMSNorms (`q_a`), `rope_kv_append`, or horizontal QKV producers while downstream GEMM/index-K readers prefetch weights/KV pages before `wait()`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | `M <= pdl_max_m` (`32`), `q_a` RMSNorm steps | `q_norm_release.py` / `rmsnorm_release.py` (releases `q_b` GEMM at launch) |
| `kimi_k3_vl` | All 5 `kimi_k3_nvfp4__sm_107__*` targets | `M <= 64` (`dep16`) or `_K3_MLA_Q_NORM_PDL` (`helix16`) | `q_norm_pdl.py` (`q_a` norm triggers `q_b`) |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Decode generation steps (horizontal producer -> index-K reader) | `idx_pdl.py` (reader prefetches 6 index-K pages before PDL `wait()`) |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4`, `tp8`, M3 SM107 TP targets | Producer rows `> PRODUCER_LATE_TRIGGER_MAX_ROWS` (`M=1..48`) | `m31_qkv_insert.py` / `qkv_front.py` (`PRODUCER_EARLY_TRIGGER`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Generation decode steps | `indexer_layer_front/rope.py` (triggers dependents after final row) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `T <= 4` (`kEarlyTriggerMaxTokens=4`, mode 3) | C++ `pdl.cuh` inside `StepProgram` (`step.cpp`) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | GDN replay `head_rows <= 24`, decode/verify `TRTLLM_ENABLE_PDL` | `gdn_decode_gated_norm_pdl.py` |
