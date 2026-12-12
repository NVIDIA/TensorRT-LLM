<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Selective Output Zeroing & Segmented Prefill Quantization

Zeroes only active rank/expert output slices prior to `scatter_add` (rather than `torch.zeros_like` over full output tensors) or assigns disjoint CTA-owned segments for contention-free prefill quantization.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | Routed `FC2` finalize steps (`M = 1..256`+) | `rubin_moe_zero_rows.py`, `rubin_moe_output_memset.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | `DECODE_MAX_ROWS=64`, `PREFILL_MIN_ROWS=65..8192`, `moe_frontend_zero` (`<= 512`) | `cute_dsl_moe_zero.py`, `moe_frontend_zero.py`, `moe_prefill_quantize_segmented.py` |
