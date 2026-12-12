<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Async `publish_stream` Candidates & Off-Path Schedule Construction

Forks candidate-block publication onto a parallel stream concurrently with Top-K selection, or builds per-SM MQA logit schedules once per step off the critical path.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8` | Source indexer layers (`step.n <= 4096`) when `publish_stream` is provided | `csa2_indexer_decode.py` + `csa2_indexer_candidates.py` (`publish_done` CUDA event) |
| `kimi_k31` | All 7 `kimi_k31` targets | Decode & prefill MQA logits calls | `paged_mqa_schedule.py`, `rubin_mqa_logits_metadata.py` (in-place CuTe DSL schedule) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tp8` | Decode `M <= 8/16` cross-rank Top-K | `cross_rank_topk_global_emit/bridge.py` (pipelined behind `rope_kv_append`) |
