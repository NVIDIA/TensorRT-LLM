<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rubin VR200 uGPU SM-Domain Locality Scheduling

Explicitly models two 100-SM uGPU domains (+ 12 remainder SMs) on SM107 Rubin GPUs to steer tile scheduling and memory placement so GEMM CTAs read weights from their local die domain.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4`, `tp8`, `minimax_m3_nvfp4__sm_107__tp2` | Decode GEMV / `UGPU_HEAD` (`M <= 8..48`) & `local_moe` on SM107 multi-die GPUs | `ops/gemm/locality.py` (`2 x 100` SMs + `12` remainder domain descriptor) |
