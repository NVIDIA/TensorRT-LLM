<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Overlap

- **Parallel Candidate Publication on `publish_stream`**:
  - `deepseek_v41` (`csa2_indexer_decode.py` lines 470–483): on source layers, forks `publish_candidates` onto a dedicated `publish_stream` concurrently with the source layer's own Top-K selection, synchronizing downstream consumer layers via `publish_done` event.
- **Off-Critical-Path DeepGEMM / Paged Schedule Construction**:
  - `deepseek_v41` (`csa2_logits_schedule.py`, `csa2_consumer_schedule.py`), `kimi_k31` (`paged_mqa_schedule.py`, `rubin_mqa_logits_metadata.py`): computes per-SM schedule metadata once ahead of consumers or in-place in CuTe DSL without host sync.
- **PDL `early_trigger` Before Selection Exit**:
  - `minimax_m3` (`m3_select_long_dsl.py`): compiles `(use_pdl, early_trigger, trigger_phase)` kernels that wait on `griddepcontrol.wait()`, read all block scores, and fire `griddepcontrol.launch_dependents()` (`trigger_phase=1`) immediately after score loads so downstream `sparse_decode` warms up while Top-16 selection finishes.
- **SM Co-Scheduling with Dense Projections**:
  - `glm_moe_dsa/sm_107__low_latency` (`_full_context_topk.py`): bounds CTA count of streaming `K=2048` Top-K to share SMs concurrently with `q_b` projection.
  - `glm_moe_dsa/sm_103__tp8` (`cross_rank_topk_global_emit/bridge.py`): pipelines cross-rank Top-K emission behind `rope_kv_append` triggers.
