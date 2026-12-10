<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Helix Context Parallelism

## Introduction

Shards long-context KV cache pages across CP ranks (`mapping.has_cp_helix()`) during generation, swaps attention mappings for KV-owned vs. replicated computations, merges partial attention outputs and indexer Top-K selections across ranks, and handles zero-KV masks.

## Adoption Statistics

- **Models**: 2/13 (15.4%)
- **Targets**: 6/49 (12.2%)
- **Score**: 0.276
- **Adopted by**:
  - `kimi_k31` (3): `kimi_k31_pro_mxfp4__sm_10x__default`, `kimi_k31_pro_nvfp4__sm_107__helix8`, `kimi_k31_pro_nvfp4__sm_10x__default`
  - `kimi_k3_vl` (3): `kimi_k3_nvfp4__sm_107__helix8_moeep8`, `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4`, `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1`

## Implementation Differences

- **Dedicated Helix targets with native all-to-all** (`kimi_k3_vl`): isolates CP8 (`helix8_moeep8`, `helix8_moetp2ep4`) and CP16 ULL (`helix16_moetp16ep1`) into dedicated ModelCores using `HelixAllToAllNative` and DSpark drafting (`dspark/`).
- **Shared Helix module across specialized and `default` targets** (`kimi_k31`): centralizes `setup_helix_mappings`, `HelixDSAMetadataMixin`, `rubin_merge_helix_topk`, and `HelixDraftShard` in `ops/attention/helix.py`, enabling Helix with DFlash2 rejection sampling (`supports_helix_rejection_sampling=True`) on both `helix8` and `default` targets (with KV cache block reuse disabled under Helix).
