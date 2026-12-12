<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Standard & Reusable Ops

## Existing Shared Engine Ops (`_torch/speculative/` & FlashInfer)

- **Engine `SpecWorker` & `flashinfer.sampling` chains**: baseline verify/draft sampling (`flashinfer_compute_probs_from_logits`, `flashinfer_sample_from_logits`), Eagle3/MTP/DFlash/DSpark worker skeletons, and strict acceptance (`strict_accept`).

## High-ROI Consolidation Candidates (Currently Duplicated Across Families)

- **Multi-CTA Softmax, Deterministic Top-P, and Chain Rejection Sampling**:
  - `minimax_m3` (`m31_softmax_mc.py`, `m31_softmax_pathb.py`, `m31_topp_det.py`, `m31_chain_spec_mc.py`, `samplingFromProbsMcFiSm107.cu`) and `kimi_k31` (`fused_compute_probs_split.py`, `topp_probs_cluster.py`, `fused_sample_from_logits.py`) independently rewrite FlashInfer's sampling pipeline into multi-CTA / persistent CUDA & CuTe DSL kernels.
- **Vocab-Parallel Greedy Argmax / Sampled Verify (Without Full Vocab AllGather)**:
  - `kimi_k31` (`vocab_parallel_argmax.py`, `vocab_parallel_sample.py`), `minimax_m3` (`m3_shard_accept.py`, `m3_sampled_accept.py`), `glm_moe_dsa` (`sampler_argmax_v154880_fp32.py`, `cute_dsl_argmax.py`).
- **One-Launch DSpark Markov-Chain Draft Loop**:
  - `kimi_k3_vl` (`k3_dspark_markov_chain.py`, `k3_markov_kernel.py`) and `minimax_m3` (`dspark_markov_chain_kernel.py`, `m31_markov16.py`) implement the same greedy/Gumbel intra-block Markov chain over vocab-sharded logits.
- **Strict Acceptance & Next-Step Input Folding**:
  - `kimi_k31` (`strict_accept.py`), `minimax_m3` (`strict_accept.py`, `m3_fold_tail.py`), `kimi_k3_vl` (`k3_spec_accept_kernel.py`).
