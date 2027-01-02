<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PDL Pre-Wait & Early Trigger on Norm / Producer Kernels

Releases `griddepcontrol.launch_dependents()` early on attention RMSNorms (`q_a`), `rope_kv_append`, or horizontal QKV producers while downstream GEMM/index-K readers prefetch weights/KV pages before `wait()`.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Signals downstream attention/GEMM/Top-K kernels immediately after final norm/RoPE/index-K row store so static weights prefetch before the kernel exits. (*Tracked dimensions*: `M`, `Arch`)
- **Eligibility Condition**: All PDL-capable targets (`sm_100`/`103`/`107`/`120`).
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **6/13** Models (**18/49** Targets) — **46.2%** of eligible models / **36.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 18 (6) | 16 (5) | 5 (2) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **2/12** | `SM103`: **3/22** | `SM107`: **16/26** | `SM120`: **0/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard `catalog/attention` / `flashinfer` launches without custom early triggers (**31**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `glm5_next/nvfp4_tp4`: `kEarlyTriggerMaxTokens = 4`; `kimi_k31`: `M <= 32`; `minimax_m3_1/dep`: `idx_pdl` prefetches 6 index-K pages before PDL wait.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Hides Producer / KV-Append Prologue Latency**: Triggering dependents immediately after the last norm/RoPE/index-K row lets downstream attention or Top-K kernels overlap setup and weight/page prefetches.
- **Limitations, Resource Costs & Prerequisites**:
  - **Row Threshold Fragility & Graph Capture Rules**: Helps only at tiny `M` (`<= 4..64`, e.g., `kEarlyTriggerMaxTokens=4`) and requires strict memory clobber barriers so loads never hoist above `griddepcontrol.wait`.
- **Composable With**: `Fused QK-Norm+RoPE+Append`, `16-CTA Sparse Decode`, `PrimTS Split-KV`, `Index-K L2 Prefetch`, `PDL GEMM Pre-Wait`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Resource-Budget Contention`: firing `early_trigger` outside `M <= 4..64` risks L2 thrashing or stale reads if memory clobbers are omitted.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_nvfp4__sm_107__dep16`, `tep8`, `helix8` | `M <= pdl_max_m` (`32`), `q_a` RMSNorm steps | `q_norm_release.py` / `rmsnorm_release.py` (releases `q_b` GEMM at launch) |
| `kimi_k3_vl` | All 5 `kimi_k3_nvfp4__sm_107__*` targets | `M <= 64` (`dep16`) or `_K3_MLA_Q_NORM_PDL` (`helix16`) | `q_norm_pdl.py` (`q_a` norm triggers `q_b`) |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | Decode generation steps (horizontal producer -> index-K reader) | `idx_pdl.py` (reader prefetches 6 index-K pages before PDL `wait()`) |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2`, `tp4`, `tp8`, M3 SM107 TP targets | Producer rows `> PRODUCER_LATE_TRIGGER_MAX_ROWS` (`M=1..48`) | `m31_qkv_insert.py` / `qkv_front.py` (`PRODUCER_EARLY_TRIGGER`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Generation decode steps | `indexer_layer_front/rope.py` (triggers dependents after final row) |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `T <= 4` (`kEarlyTriggerMaxTokens=4`, mode 3) | C++ `pdl.cuh` inside `StepProgram` (`step.cpp`) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | GDN replay `head_rows <= 24`, decode/verify `TRTLLM_ENABLE_PDL` | `gdn_decode_gated_norm_pdl.py` |
