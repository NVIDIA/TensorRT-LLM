<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DP LoadBalance (`kv_balanced_admission_planner`)

## Introduction

Plugs a custom `KvBalancedAdmissionPlanner` into `RuntimeHooks.kv_balanced_admission_planner` to replace the default attention-DP admission policy (`DefaultADPRouter`) when `attention_dp_config.enable_kv_balanced_admission` is enabled, controlling how incoming requests are distributed across DP ranks.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 8/49 (16.3%)
- **Score**: 0.317
- **Adopted by**:
  - `kimi_k31` (7): all 7 targets via `K31_RUNTIME_HOOKS` (`K31CountFirstAdmission` in `kimi_k31/runtime.py`)
  - `kimi_k3_vl` (1): `kimi_k3_nvfp4__sm_107__dep16` (`K3Dep16KvBalancedAdmission`)

## Implementation Differences

- **Count-first admission (`kimi_k31/runtime.py`, `K31CountFirstAdmission`)**: caps each rank's post-admission KV tokens within `1.1x` (`_COUNT_FIRST_KV_SLACK`) of the per-rank mean, then assigns each request to the rank with the **fewest active requests** (breaking ties by least KV), while respecting `candidate_groups` priority and sorting largest-first when `budget >= len(candidates)`. This reflects Kimi K3.1 decode step latency depending more strongly on the busiest rank's request count than KV length.
- **KV-token-balanced admission (`kimi_k3_vl/dep16`, `K3Dep16KvBalancedAdmission`)**: uses a fixed `WINDOW = 32` without `candidate_groups` and delegates directly to `plan_kv_balanced_admission`, balancing **KV token load** across ranks.
