<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Algorithm & Instruction Selection

- **Multi-CTA / Cluster Sampling & Deterministic Top-P**:
  - `minimax_m3` (`m31_softmax_mc.py` multi-CTA softmax, `m31_softmax_pathb.py` fixed-vocab rows `129..448`, `m31_topp_det.py` persistent C++ deterministic top-p renorm, `m31_chain_spec_mc.py` multi-CTA rejection sampling, `samplingFromProbsMcFiSm107.cu`): parallelizes across vocabulary chunks using multiple CTAs per row to beat single-CTA sampling latency.
  - `kimi_k31` (`topp_probs_cluster.py` 1-cluster/row under `NO_TOPK`, `fused_compute_probs_split.py` 32-row chunks for `33..96` rows, `fused_sample_from_logits.py` single C++ launch).
- **One-Draw Gumbel-Max & In-Kernel Sampling**:
  - `minimax_m3` (`markov_sampling.py` / `markovSamplingSm107.cu`): computes DSpark Markov-block draws via one fused Gumbel-max kernel without materializing softmax probabilities.
  - `glm5_next/nvfp4_tp4` (`csrc/kernels/sampling.cu`): performs greedy/Gumbel-max sampling directly inside C++ `StepProgram`, returning empty `logits`.
- **Vocab-Sharded Two-Phase Argmax / Sampling**:
  - `kimi_k31` (`vocab_parallel_argmax.py`, `vocab_parallel_sample.py`) & `minimax_m3` (`m3_shard_accept.py`, `m3_sampled_accept.py`): pick per-shard winners in registers/SMEM and exchange only `[rows, (value, index)]` over MNNVL/multicast instead of gathering full `[rows, vocab]`.
- **CuTe DSL DFlash2 Block Verification & Candidate Selector**:
  - `kimi_k31` (`dflash2_block_verify.py`, `dflash2_greedy_verify.py`, `dflash2_top32.py` exact `torch.topk`-order top-32, `dflash2_global_top32.py`, `dflash2_selector_walk.py`, `dflash2_grouped_conv.py`): dedicated CuTe DSL kernels for DFlash2 block-proposal verification and candidate tree walks.
- **Batch-1 LL Flag-in-Payload Exchange**:
  - `minimax_m3` (`dspark_markov_chain_kernel_b1_ll.py`): folds synchronization flags into the exchanged payload word to minimize cross-rank Markov chain step latency at batch 1.
