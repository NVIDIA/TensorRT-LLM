<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Lagged mHC Split-Boundary Coefficients on `aux_stream`

Computes Sinkhorn/pre/post hyper-connection mixing coefficients concurrently on `aux_stream` alongside attention/Engram work before the main stream collapses the 4 residual streams.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | Small-M decode steps (`M <= _ANY_COEFF_MAX_ROWS` / `SMALL_MAX_ROWS`) | `hc_lagged_coefficients.py` + `hc_coefficients.py` on `aux_stream` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4` | Small-M / `hc` fast-site steps | Concurrent HC projection & Sinkhorn prep |
