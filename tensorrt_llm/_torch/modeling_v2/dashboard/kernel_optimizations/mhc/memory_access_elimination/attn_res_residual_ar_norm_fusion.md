<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AttnRes + Residual + AllReduce + RMSNorm Fusion

Combines layer-group softmax attention-residual mixing with incoming residual add, MNNVL/Lamport TP all-reduce or deferred MoE sums, RMSNorm, and MXFP8 epilogues in one kernel.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Merges layer-group softmax attention-residual mixing with residual add, TP MNNVL/Lamport all-reduce or MoE tail, RMSNorm, and MXFP8 epilogue. (*Tracked dimensions*: `M`, `Snapshot Depth`, `Parallelism (TP vs EP)`)
- **Eligibility Condition**: Models with Attention Residuals (`attn_res`).
- **Eligible (Architecture / Config Conditions)**: **2/13** Models (**14/49** Targets)
  - *Eligible breakdown*: `kimi_k31` (7), `kimi_k3_vl` (7)
- **Adopted (Actually Used)**: **2/13** Models (**14/49** Targets) — **100.0%** of eligible models / **100.0%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 14 (2) | 14 (2) | 14 (2) | 14 (2) | 14 (2) |

- **Stratified by Architecture**: `SM100`: **4/4** | `SM103`: **4/4** | `SM107`: **10/10** | `SM120`: **0/0**
- **Observed Hardware Constraints & Measured Caveats**:
  - Fused Lamport/MoE variants (`_FUSED_ATTN_RES_MAX_TOKENS=32`) target decode; persistent grid spans `33..4096` (`_X_MAX_ROWS=4096`), chunked up to `16384`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates `[M, H]` Writes Across Collective + AttnRes + Norm**: Fusing TP/Lamport AllReduce (or MoE tail) with AttnRes softmax mixing, RMSNorm, and MXFP8 quantization removes 2–3 `[M, H]` HBM passes.
- **Limitations, Resource Costs & Prerequisites**:
  - **Snapshot Stack Read Bandwidth & `M <= 32` Collective Cap**: AttnRes softmax grows linearly with layer snapshot depth (`k <= 8`); Lamport-coupled variants cap at `_FUSED_ATTN_RES_MAX_TOKENS=32`.
- **Composable With**: `7-CTA / Persistent AttnRes`, `Mailbox AttnRes`, `Lamport / MNNVL AR`, `AR_PUSH` (`bf16_ar_push_gemm`), `Epilogue Pre-Quant` (`MXFP8`), `AttnRes Group Tables`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `k3_sandwich` (`M <= 8` merges GEMV+AR+AttnRes+Norm into one kernel) or decoupled `catalog/comm` + `catalog/norm`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | All 7 `kimi_k31` targets | `M <= 32` (`_FUSED_ATTN_RES_MAX_TOKENS`), `33..4096` persistent (`_X_MAX_ROWS`), chunked `<= 16384` | `rubin_attn_res_lamport_add_rmsnorm.py`, `rubin_attn_res_moe_add_rmsnorm.py`, `oproj_push_attn_res_add_rmsnorm.py`, `rubin_attn_res_add_rmsnorm_persistent_x.py` |
| `kimi_k3_vl` | All 7 `kimi_k3_vl` targets | `M <= 32` (`sm_107` fused), `<= 16384` (`_ATTN_RES_OP_MAX_TOKENS`); ULL sandwich on `helix16` | `mnnvlAllreduceAttnRes.cu`, `k3_attn_res.py`, `k3_attn_res_ull.py` |
