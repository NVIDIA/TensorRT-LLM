<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Standard Ops & Consolidation Candidates

Uses the [Speculative & Sampling Dashboard](README.md) to separate shared engine ops, proposed standalone `OpWrapper` additions, and model-coupled draft/step graphs kept outside `catalog/`.

## 1. Existing Shared Engine Ops (`_torch/speculative/` & FlashInfer)

| Op / Module | Location | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `flashinfer.sampling` | `flashinfer` (`compute_probs_from_logits`, `sample_from_logits`) | Standard softmax + Top-P/Top-K sampling | `deepseek_v3`, `deepseek_v41`, `mistral_large4`, `glm_moe_dsa` |
| `SpecWorker` / `strict_accept` | `_torch/speculative/` | Baseline Eagle3 / MTP / DFlash2 / DSpark worker skeletons | All 9 speculative model families |

## 2. Proposed `catalog/` Standalone Ops (`OpWrapper` Candidates)

| Proposed `catalog/` Op | Target Spectrum (`M`, `Vocab Sharding`, `Arch`) | Dashboard Evidence | Currently Duplicated Implementations |
|---|---|---|---|
| `catalog/sampling/multi_cta_softmax_and_det_topp` | `M = 1..448`, multi-CTA split softmax + deterministic Top-P | **9/40** Decode Targets (**2** Models) | `minimax_m3` (`m31_softmax_mc`, `m31_softmax_pathb`, `m31_topp_det`, `samplingFromProbsMcFiSm107.cu`), `kimi_k31` (`fused_compute_probs_split`, `topp_probs_cluster`) |
| `catalog/sampling/vocab_parallel_argmax_and_sample` | `M = 1..48`, TP-sharded `lm_head` greedy/Gumbel verify (avoids `[M, V]` AllGather) | **18/44** Decode Targets (**4** Models) | `kimi_k31` (`vocab_parallel_argmax`, `vocab_parallel_sample`), `minimax_m3` (`m3_shard_accept`, `m3_sampled_accept`), `glm_moe_dsa` (`sampler_argmax_v154880_fp32`, `cute_dsl_argmax`), `glm5_next` |
| `catalog/speculative/strict_accept_and_step_fold` | Strict speculative accept + next-step offset update | **10/38** Spec Targets (**3** Models) | `kimi_k31` (`strict_accept`), `minimax_m3` (`strict_accept`, `m3_fold_tail`), `kimi_k3_vl` (`k3_spec_accept_kernel`) |

## 3. Intentionally Kept Outside `catalog/` (Model-Specific or Fusion-Boundary Paths)

- `dflash2` sliding rings/tree verify (`kimi_k31`), `dspark` Markov chain & `tailfork`/`tailfold` (`kimi_k3_vl` / `minimax_m3`), `Glm5NextMtpStep` C++ `StepProgram` in-forward loop, and `m31_capture_fork` / `12-bit draft head`.
