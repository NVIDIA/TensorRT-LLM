<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Multi-CTA Softmax, Deterministic Top-P & Chain Rejection Sampling

Splits softmax, top-p renormalization, and rejection sampling across multiple CTAs or thread-block clusters per row so vocabulary-wide reductions beat single-CTA FlashInfer latency.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`, `tp8`, `dep`) | Decode & verify steps; `softmax_pathb` for `rows = 129..448` (`tp2`), persistent `topp_det`, multi-CTA `rej_mc` & `samplingFromProbsMcFiSm107` | `m31_softmax_mc.py`, `m31_softmax_pathb.py`, `m31_topp_det.py`, `m31_chain_spec_mc.py`, `rej_mc_fi.py`, `sfp_mc_fi.py` |
| `kimi_k31` | `sm_103__tep`, `dep`, `sm_107` (`dep16`, `tep8`, `helix8`) | `fused_compute_probs_split` for `33..96` verify rows (`32`-row chunks); `topp_probs_cluster` (`NO_TOPK` 1-cluster/row); single C++ `fused_sample_from_logits` | `fused_compute_probs_split.py`, `topp_probs_cluster.py`, `fused_sample_from_logits.py` |
