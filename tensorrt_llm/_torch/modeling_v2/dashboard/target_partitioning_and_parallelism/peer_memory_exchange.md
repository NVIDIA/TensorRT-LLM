<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Peer-Memory One-Sided Exchange (`EngramAdpExchange`)

## Introduction

Replaces attention-DP all-gather + local lookup + reduce-scatter for head-sharded Engram tables with direct peer-memory pushes: each rank gathers hash indices, looks up its local Engram heads for all group tokens, and writes directly into the requesting rank's receive buffer.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 1/49 (2.0%)
- **Score**: 0.097
- **Adopted by**:
  - `deepseek_v41` (1): `flash_nvfp4__sm_103__dep`

## Implementation Differences

- `deepseek_v41/flash_nvfp4__sm_103__dep/ops/engram/engram_adp_exchange.py` wraps `EngramAdpExchange` into three `OpWrapper` stages (`engram_adp_exchange_hashes`, `engram_adp_push` runnable on a side stream, and `engram_adp_receive`), gating engagement by per-rank token counts (`engram_adp_takes`) so small/decode-sized ADP batches avoid zero-fill and redundant all-gather traffic.
