<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DWDP (Distributed Weight Data Parallelism)

## Introduction

Serves context workers with one rank per process (`tp=1`) while fetching expert weights stored on peer GPUs over NVLink via DWDP, avoiding full expert replication on context nodes.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097
- **Adopted by**:
  - `kimi_k3_vl` (1): `kimi_k3_nvfp4__sm_107__tp1`

## Implementation Differences

- `kimi_k3_vl/routing.py` routes SM107 deployments with `dwdp_config` set and `world_size == 1` to `kimi_k3_nvfp4__sm_107__tp1` using the `CUTEDSL` MoE backend and `dspark` context-KV-only drafting.
- Other families such as `glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused` explicitly decline DWDP in `routing.py` so DWDP deployments stay on split drafters that register repeated MTP layers.
