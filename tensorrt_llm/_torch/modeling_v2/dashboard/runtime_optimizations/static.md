<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Runtime Optimizations Statistics

Ranked by $\text{Score} = \frac{\text{Models}}{13} + \frac{\text{Targets}}{49}$.

| Rank | Optimization | Model Coverage | Target Coverage | Score | Details |
|---:|---|---|---|---:|---|
| 1 | Decode CUDA Graph (static capture + padding) | 11/13 (84.6%) | 44/49 (89.8%) | 1.744 | [decode_cuda_graph.md](decode_cuda_graph.md) |
| 2 | `RuntimeHooks` step-loop adoption (incl. `loop_on_execution_stream`) | 9/13 (69.2%) | 37/49 (75.5%) | 1.447 | [runtime_hooks.md](runtime_hooks.md) |
| 3 | Custom KV cache format & layout | 8/13 (61.5%) | 27/49 (55.1%) | 1.166 | [custom_kv_cache_layout.md](custom_kv_cache_layout.md) |
| 4 | Custom `SpecWorker` / worker-side draft pipeline | 5/13 (38.5%) | 31/49 (63.3%) | 1.017 | [custom_spec_worker.md](custom_spec_worker.md) |
| 5 | Breakable / Piecewise Prefill CUDA Graph | 5/13 (38.5%) | 20/49 (40.8%) | 0.793 | [prefill_cuda_graph.md](prefill_cuda_graph.md) |
| 6 | Warmup / build-time kernel prewarming | 4/13 (30.8%) | 11/49 (22.4%) | 0.532 | [warmup_kernel_prewarm.md](warmup_kernel_prewarm.md) |
| 7 | Custom H2D — Legacy `StepInputPack` / `stage_decode_inputs` | 3/13 (23.1%) | 13/49 (26.5%) | 0.496 | [legacy_h2d_step_pack.md](legacy_h2d_step_pack.md) |
| 8 | `torch_mem_safety_margin` | 2/13 (15.4%) | 11/49 (22.4%) | 0.378 | [torch_mem_safety_margin.md](torch_mem_safety_margin.md) |
| 9 | Custom H2D — In-Graph `StepInputPack` & `EarlyCopy` | 1/13 (7.7%) | 7/49 (14.3%) | 0.220 | [in_graph_h2d_pack.md](in_graph_h2d_pack.md) |
| 10 | KV prefix reuse — `UnifiedDraftCacheMixin` | 1/13 (7.7%) | 7/49 (14.3%) | 0.220 | [unified_draft_cache.md](unified_draft_cache.md) |
| 11 | `ExecutorEvents` lifecycle hooks | 2/13 (15.4%) | 2/49 (4.1%) | 0.195 | [executor_events.md](executor_events.md) |
| 12 | Fused Speculative Decoding (`spec_worker = None`) | 1/13 (7.7%) | 2/49 (4.1%) | 0.118 | [fused_speculative_decoding.md](fused_speculative_decoding.md) |
| 13 | Host offload + `SCM_RIGHTS` FD sharing (`chunk_broker`) | 1/13 (7.7%) | 2/49 (4.1%) | 0.118 | [host_offload_fd_sharing.md](host_offload_fd_sharing.md) |
| 14 | Full-step native C++ `StepProgram` | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 | [full_step_cpp_program.md](full_step_cpp_program.md) |
| 15 | KV prefix hit-rate — KDA midchunk snapshot & `exact_context_demotion` | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 | [kda_midchunk_snapshot_demotion.md](kda_midchunk_snapshot_demotion.md) |
| 16 | KV prefix reuse — `defer_gen_reuse_commit` | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 | [defer_gen_reuse_commit.md](defer_gen_reuse_commit.md) |
| 17 | OS page-table retention (`host_page_retention`) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 | [host_page_retention.md](host_page_retention.md) |
| 18 | Custom H2D — `CopyPlan` (`device_copy.py`) | 0/13 (0.0%) | 0/49 (0.0%) | 0.000 | [copy_plan.md](copy_plan.md) |
