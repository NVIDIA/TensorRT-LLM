<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Selective Output Zeroing & Segmented Prefill Quantization

Zeroes only active rank/expert output slices prior to `scatter_add` (rather than `torch.zeros_like` over full output tensors) or assigns disjoint CTA-owned segments for contention-free prefill quantization.

## Eligibility & Adoption Statistics

- **Eligibility Condition**: All MoE models using `scatter_add` expert outputs or quantized prefill MoE (`moe`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**48/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**4/49** Targets) — **16.7%** of eligible models / **8.3%** of eligible targets

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | Routed `FC2` finalize steps (`M = 1..256`+) | `rubin_moe_zero_rows.py`, `rubin_moe_output_memset.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | `DECODE_MAX_ROWS=64`, `PREFILL_MIN_ROWS=65..8192`, `moe_frontend_zero` (`<= 512`) | `cute_dsl_moe_zero.py`, `moe_frontend_zero.py`, `moe_prefill_quantize_segmented.py` |
