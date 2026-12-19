<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Kernel Optimizations Statistics

Ranked by $\text{Score} = \frac{\text{Models}}{13} + \frac{\text{Targets}}{49}$.

| Rank | Optimization | Model Coverage | Target Coverage | Score | Details |
|---:|---|---|---|---:|---|
| 1 | Attention preprocessing fusion (QKNorm + RoPE + KV / Index-K append) | 11/13 (84.6%) | 45/49 (91.8%) | 1.765 | [attention_preprocessing_fusion.md](attention_preprocessing_fusion.md) |
| 2 | Norm / Residual / SSM / AttnRes fusion | 11/13 (84.6%) | 43/49 (87.8%) | 1.724 | [norm_residual_ssm_fusion.md](norm_residual_ssm_fusion.md) |
| 3 | Aux CUDA Stream (concurrency / SM isolation / copy forks) | 10/13 (76.9%) | 42/49 (85.7%) | 1.626 | [aux_cuda_stream.md](aux_cuda_stream.md) |
| 4 | Programmatic Dependent Launch (PDL) | 9/13 (69.2%) | 43/49 (87.8%) | 1.570 | [pdl.md](pdl.md) |
| 5 | Row-count / token-bucket kernel dispatch | 9/13 (69.2%) | 41/49 (83.7%) | 1.529 | [row_count_kernel_dispatch.md](row_count_kernel_dispatch.md) |
| 6 | Epilogue pre-quantization fusion | 9/13 (69.2%) | 40/49 (81.6%) | 1.509 | [epilogue_prequant_fusion.md](epilogue_prequant_fusion.md) |
| 7 | Communication-compute fusion | 10/13 (76.9%) | 33/49 (67.3%) | 1.443 | [comm_compute_fusion.md](comm_compute_fusion.md) |
| 8 | MoE Finalize / Post-Attention multi-stage megakernels | 5/13 (38.5%) | 17/49 (34.7%) | 0.732 | [moe_finalize_megakernels.md](moe_finalize_megakernels.md) |
| 9 | Producer direct write to comm workspace (`AR_PUSH`) | 4/13 (30.8%) | 17/49 (34.7%) | 0.655 | [producer_ar_push.md](producer_ar_push.md) |
| 10 | Router + TopK + Quant fusion | 4/13 (30.8%) | 11/49 (22.4%) | 0.532 | [router_topk_quant_fusion.md](router_topk_quant_fusion.md) |
| 11 | MegaMoE (`MEGAMOE_CUTEDSL`) | 5/13 (38.5%) | 6/49 (12.2%) | 0.507 | [megamoe.md](megamoe.md) |
| 12 | Decode Prologue fusion | 4/13 (30.8%) | 8/49 (16.3%) | 0.471 | [decode_prologue_fusion.md](decode_prologue_fusion.md) |
| 13 | Spec Step Fold | 2/13 (15.4%) | 10/49 (20.4%) | 0.358 | [spec_step_fold.md](spec_step_fold.md) |
| 14 | Embedding + first RMSNorm fusion | 2/13 (15.4%) | 9/49 (18.4%) | 0.338 | [embed_first_norm_fusion.md](embed_first_norm_fusion.md) |
| 15 | Green Context SM partitioning (184 / 28 SM) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 | [green_context_sm_partition.md](green_context_sm_partition.md) |
| 16 | Deferred Top-K Reduce + Co-Run Band | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 | [deferred_topk_reduce_corun_band.md](deferred_topk_reduce_corun_band.md) |
