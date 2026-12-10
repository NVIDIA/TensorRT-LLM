<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Producer Direct Write to Comm Workspace (`AR_PUSH`)

## Introduction

Allows producer GEMMs and MoE finalize kernels to write outputs directly into peer all-reduce / exchange workspaces instead of local intermediate buffers, eliminating an extra global copy before collective reduction.

## Adoption Statistics

- **Models**: 4/13 (30.8%)
- **Targets**: 18/49 (36.7%)
- **Score**: 0.675
- **Adopted by**: `glm_moe_dsa` (`sm_103__tp8`, `sm_107__low_latency`), `kimi_k31` (`sm_107` targets), `kimi_k3_vl` (`sm_107` targets), `minimax_m3` (`tp2`/`tp4`/`tp8` targets).

## Implementation Differences

- **One-shot / two-shot Lamport push in GEMV** (`kimi_k3_vl/sm_107` `k3_fp8w_lowm_gemm`, `minimax_m3` `m3_lowm_splitk`): accepts peer workspace pointers and broadcasts epilogue tiles directly to peer slots.
- **MoE shared/routed push** (`minimax_m3` `tp4`/`tp8` shared expert push, `glm_moe_dsa` `post_moe_hop` / `postAttentionHopFromPartials`): writes partial sums directly into collective workspaces ahead of the boundary reduction.
