<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DeepGEMM Mega-mHC Boundary (`sm100_mega_mhc_impl`)

Executes lagged post-mapping, Sinkhorn normalization, pre-mapping collapse, and RMSNorm inside one DeepGEMM mega-kernel compiled across K buckets at warmup.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep` | Decode & generation steps (`M > SMALL_M_ROWS` uses MXFP8 path; all rows within bucketed `prime()`) | `ops/residual/hc_mega_boundary.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context prefill & decode (`prime()` per K bucket) | `ops/residual/hc_mega_boundary.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | Generation TEP8 (`M > SMALL_M_ROWS` MXFP8; all rows) | `ops/residual/hc_mega_boundary.py` |
