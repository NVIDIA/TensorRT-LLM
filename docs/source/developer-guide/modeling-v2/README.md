<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Modeling V2 Implementation Guides

Concise, pattern-focused guides showing how runtime optimizations and execution features are implemented inside Modeling V2 ModelCores.

For architecture rules, routing, and testing conventions, see `tensorrt_llm/_torch/modeling_v2/README.md` and `tensorrt_llm/_torch/modeling_v2/FEATURES.md`.

## Guides

| Guide | Topic |
|---|---|
| [Aux CUDA Stream](aux-cuda-stream.md) | Fork/join concurrency, `record_stream` lifetime safety, SM isolation via Green Contexts, and PDL-preserving memcpy forks |
| [Programmatic Dependent Launch (PDL)](pdl.md) | Target-level PDL gating, pre-wait weight loads and L2 prefetches, early dependent triggers, and CUDA graph edge preservation |
| [Copy Plan (H2D / D2D Optimization)](copy-plan.md) | Merging per-step metadata copies with `CopyPlan`, skipping unchanged uploads with `DeviceCopyBuffer`, and `InGraph` prologue scatters |
| [Fused Speculative Decoding](fused-speculative-decoding.md) | Running verify, accept, state commit, and drafting inside `forward` with `spec_worker = None` |
