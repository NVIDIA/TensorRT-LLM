<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused GEMM+`AR_PUSH` & Embed+FirstNorm

Eliminates local intermediate HBM buffers by pushing `o_proj`/shared-down GEMM outputs directly into peer all-reduce workspaces (`AR_PUSH`) or fusing layer-0 embedding lookup with the first RMSNorm.

## Eligibility & Adoption Statistics

### Item 1: Fused GEMM + Direct Peer Workspace Push (`AR_PUSH`)

- **Governing Hardware Principle & Dimensions**: Pushes `[M, H]` partial sums directly into peer Lamport buffers (`O(M * TP)` wire traffic) when `Attn-TP > 1` / `Helix` requires downstream AllReduce and `split <= 4`. (*Tracked dimensions*: `M`, `Topology (Attn-TP>1 / Helix)`, `K` (`split <= 4`), `Arch`)
- **Eligibility Condition**: Multi-rank attention-TP or Helix-CP targets performing all-reduce after row-parallel projections (`o_proj`, `shared_down`, `latent_up`, draft `o_proj`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**37/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (1), `glm5_next` (4), `glm_moe_dsa` (3), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (5), `kimi_k3_vl` (5), `minimax_m3` (9), `mistral_large4` (4), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**18/49** Targets) — **41.7%** of eligible models / **48.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 18 (5) | 10 (3) | 6 (1) | 1 (1) | 0 |

**Observed Adoption by `K` (Reduction Depth) Regime** (`Targets (Models)`):

| `Short-K (<= 768)` | `Mid-K (769..3584)` | `Long-K (>= 4096)` |
|---|---|---|
| 12 (3) | 12 (3) | 8 (1) |

- **Stratified by Architecture**: `SM100`: **3/12** | `SM103`: **5/18** | `SM107`: **11/19** | `SM120`: **0/0**
- **Stratified by Topology**: `Attn-TP>1`: **14/33** | `Attn-DP/DEP`: **0/0** | `Helix/Other`: **4/4**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard GEMM followed by separate One-Shot/Two-Shot Lamport or NCCL AllReduce (`mistral_large4`, `glm_moe_dsa/tep4`, `deepseek_v3`, etc.) (**19**)
- **Observed Hardware Constraints & Measured Caveats**:
  - Payload scales as `O(M * TP)` peer multicast writes; cutoffs observed at `T <= 4` (`glm5_next`), `M <= 8..32` (`minimax_m3` / `kimi_k31` / `kimi_k3_vl`), and `PUSH_GEMM >= 49` (`m3_1/tp2` pinned Lamport).

### Item 2: Fused Layer-0 Embedding + First RMSNorm (`Embed + FirstNorm`)

- **Governing Hardware Principle & Dimensions**: Eliminates layer-0 `[M, H]` embedding HBM write+read and launch latency at low `M`. (*Tracked dimensions*: `M`, `H (Hidden Width)`, `Arch`)
- **Eligibility Condition**: All model targets (every transformer starts with embedding lookup followed by layer-0 input RMSNorm).
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**9/49** Targets) — **15.4%** of eligible models / **18.4%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 9 (2) | 6 (1) | 5 (1) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **2/22** | `SM107`: **7/26** | `SM120`: **0/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Separate `torch.nn.functional.embedding` + `RMSNorm` / `HC` setup (**40**)

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates Local `[M, H]` HBM Write+Reload (`AR_PUSH`)**: Multicast/peer stores in GEMM epilogue push BF16 results straight into peer Lamport slots (`-0.0 -> +0.0` sanitized), cutting 1 launch and 2 local HBM passes.
  - **Removes Layer-0 Embedding Buffer (`Embed+FirstNorm`)**: Computes RMSNorm directly on gathered embedding vectors in registers at low `M`.
- **Limitations, Resource Costs & Prerequisites**:
  - **`O(M * TP)` Wire Amplification & Split-K/PDL Constraints**: One-shot peer multicast saturates NVLink once `M` grows past `8..48` (`TP`-dependent); requires `split <= 4` reduced to 1 owner CTA and strict `"output_safe"` PDL release + parity pre-load (`PO_EARLY_PARITY`).
- **Composable With**: `AR_PUSH`: `tcgen05 Decode GEMV` (`split <= 4`), `BF16 Split-K`, `Swap-AB` (`lamport_push_gemm`), `PDL` (`"output_safe"`), `Lamport Finish / AttnRes`; `Embed+FirstNorm`: Layer-0 QKV `Epilogue Pre-Quant` / `SLOT`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive`: `AR_PUSH` is exclusive with `Attn-DP/DEP` (`attn_tp=1`, no AR) and with `Two-Shot ReduceScatter` / `Pure-IPC SP Ring` at large `M`; `Embed+FirstNorm` is exclusive with separate `mHC` Layer-0 setup.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`), `m3_*` (`sm_103`/`107` TP) | `ATTN_PUSH` `M <= 8` (`tp4`/`tp8`) or `<= 32` (`tp2`), `PUSH_GEMM >= 49` (`tp2`); Embed+FirstNorm `M <= 8` (`<= 48` in `tp2` if `TP2`) | `lamport_push_gemm.py`, `arPrepushedSm107.cu`, `m3_embedding_firstnorm_kernel.py` |
| `kimi_k31` | `sm_103__tep`, `sm_107__tep8`, `sm_107__helix8` | `M <= pdl_max_m` (`32`), `o_proj` & drafter split-K `<= 32` | `bf16_ar_push_gemm.py`, `oproj_allreduce_push.py`, `rubin_draft_gemm_push.py` |
| `kimi_k3_vl` | `sm_100` (2) & `sm_107` (`helix8*`, `helix16`) | Decode `M <= 8` (`k3_fp8w_lowm_gemm`), up to `_K3_AR_PUSH_ONE_SHOT_MAX_BYTES` | `k3_fp8w_lowm_gemm.py`, `dspark_draft_gemm_push.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency`, `sm_103__tp8` | Decode `M <= 8` (`glmFusedEmbeddingLookup`, `o_proj_publish`) | `o_proj_publish.py`, `glmFusedEmbeddingLookup` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `o_proj` TMA push `M <= 4` (`kOprojTmaMaxTokens=4`), KDA push `dt <= 4` | `csrc/kernels/gemv_tma.cu` inside `step.cpp` (`kArPushLevel=2`) |
