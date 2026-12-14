<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Standard Ops & Consolidation Candidates

Uses the [Top-K Dashboard](README.md) to separate `topk/` into shared engine ops, proposed standalone `OpWrapper` additions, and fusion-coupled hot paths kept outside `catalog/`.

## 1. Existing Shared Engine Ops (`_torch/` & `deep_gemm`)

| Op | File / Entry | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `selfsampling_topk_run_varlen` | `_torch/kernels/blackwell/top_k.py` | CuTe DSL self-sampling GVR Top-K (`K=2048`, deterministic optional) | `kimi_k31`, `deepseek_v41`, `glm_moe_dsa`, `mistral_large4` |
| `cute_dsl_indexer_topk_decode` / `prefill` | `torch.ops.trtllm.cute_dsl_indexer_topk_decode` | CuTe DSL 4-pass radix Top-K (`[R, C] -> [R, K]`) | `deepseek_v41`, `kimi_k31`, `glm5_next`, `glm_moe_dsa`, `mistral_large4` |
| `fp8_paged_mqa_logits` / `fp8_mqa_logits` | `deep_gemm` + `_torch/attention/` | Paged / dense FP8 indexer MQA logits + schedule metadata | `kimi_k31`, `deepseek_v41`, `glm5_next`, `glm_moe_dsa`, `mistral_large4` |

## 2. Proposed `catalog/` Standalone Ops (`OpWrapper` Candidates)

| Proposed `catalog/` Op | Target Spectrum (`K_select`, `M`, `Precision`) | Dashboard Evidence | Currently Duplicated Implementations |
|---|---|---|---|
| `catalog/topk/cute_dsl_paged_mqa_logits` | FP8/FP4 paged MQA logits + `paged_mqa_schedule` (`M = 1..>512`) | **27/37** Indexer Targets (**6** Models) | `kimi_k31` (`cute_dsl_fp8_paged_mqa_logits`), `deepseek_v41` (`cute_dsl_fp4_paged_mqa_logits`), `glm_moe_dsa` (`fp8_paged_mqa_logits_rows`), `minimax_m3`, `qwen4_exp` |
| `catalog/topk/dsa_topk_order_remap` | Ascending physical KV key-order remap after Top-K (`K = 512/2048`) | **11/24** MLA-Idx Targets (**3** Models) | `kimi_k31` (`dsa_topk_order_remap`), `glm_moe_dsa` (`self_attn_req_index_to_global`), `glm5_next` (`kpool_expand`) |
| `catalog/topk/small_k_group_bound_select` | Standalone `K = 16` group-bound register Top-K (`blocks <= 9216`) | **7/13** Small-K Targets | `minimax_m3` (`m3_select_long_dsl` selection core) |

## 3. Intentionally Kept Outside `catalog/` (Model-Specific or Fusion-Boundary Paths)

- `m3_select_long_dsl` (forced `init/local` boosts + `early_trigger` PDL), `kpool_select` (fused `Radix+Expand+Compact`), `csa2_block_select` (`block_max32` + `publish_stream`), `dsa_key_shard_prune` / `glmDsaHistTopK` (distributed TP/Helix key pruning), and `nvfp4_index_k` / `kpool=4`.
