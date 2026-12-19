<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Vocab-Sharded Two-Phase Verify & One-Draw Gumbel-Max Sampling

Avoids gathering `[M, vocab]` across TP ranks by picking local `(value, index)` winners first, or computes Markov-block / MTP draws in one Gumbel-max kernel without materializing probabilities.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Reduces `[M, V/TP]` to 8-byte `(max_val, argmax)` or Gumbel-max per rank first, eliminating `[M, V]` full-vocab AllGather before sampling (`M <= 48`). (*Tracked dimensions*: `M`, `Vocab Sharding (TP-Sharded vs Full)`)
- **Eligibility Condition**: Decode targets (`has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**17/49** Targets) — **33.3%** of eligible models / **38.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 17 (4) | 16 (3) | 8 (3) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **2/12** | `SM103`: **7/21** | `SM107`: **11/23** | `SM120`: **0/0**
- **Stratified by Vocab Sharding**: `TP-Sharded Vocab`: **13/32** | `Replicated Vocab (DEP/Helix/TP1)`: **4/12**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Full `[M, V]` AllGather + stock `torch.argmax` / FlashInfer Top-P sampling (**27**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3`: `SHARD_ACCEPT` / `SAMPLED_ACCEPT` capped at `M <= 48`; `glm5_next/nvfp4_tp4`: `head <= 1`.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Eliminates `[M, V]` Vocab AllGather**: Reducing `[M, V/TP]` to 8-byte `(val, idx)` or Gumbel-max pairs per rank cuts cross-GPU gather traffic by `~10000×` at `M <= 48`.
- **Limitations, Resource Costs & Prerequisites**:
  - **Restricted to Greedy / Gumbel-Max / Temperature Sampling**: Cannot directly compute exact full-vocab Top-P truncation without gathering filtered probabilities or running distributed Top-P (`M <= 48`).
- **Composable With**: `12-Bit / Quantized / Vocab-Sharded Draft Head`, `spec_step_fold`, `DFlash2 Block Verify`, `In-Forward MTP`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same sampling step): `Fused Vocab AllGather+Cast` + `Multi-CTA Deterministic Top-P` (when full-vocab Top-P filtering is needed without sharded Top-P).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `sm_103__dep`, `tep`, `sm_107` (`dep16`, `tep8`, `helix8`), `default` | Greedy/temperature-only verify rows on TP-sharded `lm_head` (`M = 1..224`) | `vocab_parallel_argmax.py`, `vocab_parallel_sample.py` |
| `minimax_m3` | `m3_*` (5 TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Verify rows `M <= 48` (`SHARD_ACCEPT` / `SAMPLED_ACCEPT`), Markov-block draw (`markov_sampling.py` / `markovSamplingSm107.cu`) | `m3_shard_accept.py`, `m3_sampled_accept.py`, `markov_sampling.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | All decode/verify steps (`head <= 1`, `lm_head.n % 4 == 0`) inside C++ `StepProgram` | `csrc/kernels/sampling.cu` (Gumbel-max sampling returning empty `logits`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Row-wise greedy argmax over full FP32 `154880` vocab | `sampler_argmax_v154880_fp32.py`, `cute_dsl_argmax.py` |
