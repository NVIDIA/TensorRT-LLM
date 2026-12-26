<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Multi-CTA Softmax, Deterministic Top-P & Chain Rejection Sampling

Splits softmax, top-p renormalization, and rejection sampling across multiple CTAs or thread-block clusters per row so vocabulary-wide reductions beat single-CTA FlashInfer latency.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Distributes large `[M, V]` softmax/Top-P across multiple CTAs per row (`pathb` for `129..448` rows, `split` for `33..96`) with deterministic FP32 prefix sums. (*Tracked dimensions*: `M` (`Verify Rows`), `Vocab Size`, `Arch`)
- **Eligibility Condition**: All speculative/sampling decode targets (`has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **2/13** Models (**9/49** Targets) — **16.7%** of eligible models / **20.5%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 9 (2) | 9 (2) | 7 (2) | 3 (2) | 0 |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **2/21** | `SM107`: **7/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard `flashinfer.sampling` (`compute_probs_from_logits` / `sample_from_logits`) (**35**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/tp2`: `softmax_pathb` covers `129..448` rows; `kimi_k31`: `fused_compute_probs_split` handles `33..96` verify rows (`32`-row chunks).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Multi-CTA Softmax Parallelism Over Large `V`**: Splitting `[M, V]` across multiple CTAs per row (`pathb` `129..448`, `split` `33..96`) overcomes single-CTA bandwidth bottlenecks during speculative verification while keeping Top-P prefix sums deterministic.
- **Limitations, Resource Costs & Prerequisites**:
  - **Cross-CTA Reduction Scratch & Row Bucket Tuning**: Requires inter-CTA partial max/sum buffers and explicit per-`M` bucket cutoffs vs. FlashInfer defaults.
- **Composable With**: `Fused Vocab AllGather+Cast`, `spec_step_fold`, `12-Bit / Quantized Draft Head`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same sampling call): `Vocab-Sharded Greedy / Gumbel-Max` (no softmax probs needed), stock `flashinfer.sampling`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Decode & verify steps; `softmax_pathb` for `rows = 129..448` (`tp2`), persistent `topp_det`, multi-CTA `rej_mc` & `samplingFromProbsMcFiSm107` | `m31_softmax_mc.py`, `m31_softmax_pathb.py`, `m31_topp_det.py`, `m31_chain_spec_mc.py`, `rej_mc_fi.py`, `sfp_mc_fi.py` |
| `kimi_k31` | `sm_103__tep`, `dep`, `sm_107` (`dep16`, `tep8`, `helix8`) | `fused_compute_probs_split` for `33..96` verify rows (`32`-row chunks); `topp_probs_cluster` (`NO_TOPK` 1-cluster/row); single C++ `fused_sample_from_logits` | `fused_compute_probs_split.py`, `topp_probs_cluster.py`, `fused_sample_from_logits.py` |
