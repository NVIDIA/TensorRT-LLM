<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Overlap

## Inter-Kernel & Stream-Level Overlap

- **QKV / Indexer / RoPE Parallel Forks on `aux_stream`**:
  - `kimi_k3_vl` (`fork_join` in `sm107_streams.py`): overlaps KDA `qkvg` vs. `(beta, g)`, MLA `w_uk` BMM vs. RoPE + cache update, and `q` vs. `compressed_kv`.
  - `kimi_k31`: overlaps `qkvg` vs. `(beta, g)` and MLA projections via `maybe_execute_in_parallel`.
  - `qwen3_5`: overlaps `in_proj_qkvz` vs. `in_proj_ba` (`maybe_execute_in_parallel` in decode; raw CUDA events above `_BA_FORK_MIN_ROWS` in prefill).
  - `minimax_m3` (`tp2ctx`/`dep2ctx`/TP): overlaps `(q, k, v)` vs. `(idx_q, idx_k)` and `q_a`/`k_a` vs. indexer projections; in `m3_1/tp2` (`dspark_draft_fmha.py`) splits batch-2 DSpark window decode across two streams.
- **PDL Early Release on Norm / Producer Kernels**:
  - `kimi_k31/q_norm_release.py` & `kimi_k3_vl/q_norm_pdl.py`: `q_a` RMSNorm triggers `griddepcontrol.launch_dependents()` at launch so `q_b` GEMM overlaps weight loads.
  - `minimax_m3_1/dep/idx_pdl.py`: horizontal producer triggers `launch_dependents()` after its own wait while the index-K reader L2-prefetches 6 index-K pages before waiting.
  - `glm_moe_dsa/sm_103__tp8` (`rope.py`): `rope_kv_append` releases downstream consumers right after the last row completes.

## Intra-Kernel Resource Overlap (Warp Specialization / Multi-CTA)

- **TMA / Producer vs. MMA / Recurrence Warps**:
  - `kimi_k3_vl` (`kda/ull/kernel.py`): cluster-split KDA recurrence where a dedicated fifth warp computes `F_B` and multicasts results while recurrence warps advance.
  - `glm_moe_dsa/sm_107__low_latency` (`_full_context_topk.py`): co-schedules streaming Top-K CTAs on the same SMs concurrently with `q_b` projection.
  - `minimax_m3` (`m3_layer/phase_producer.py` & `producer_tp8.py`): runs Q/K/index-Q/index-K RMSNorm + NeoX RoPE + KV write as one phase of the fused per-layer kernel alongside TMA/MMA stages.
