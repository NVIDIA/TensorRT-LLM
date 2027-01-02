.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. TensorRT LLM documentation master file, created by
   sphinx-quickstart on Wed Sep 20 08:35:21 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to TensorRT LLM's Documentation!
========================================

.. toctree::
   :maxdepth: 2
   :caption: Getting Started
   :name: Getting Started

   overview.md
   quick-start-guide.md
   installation/index.rst
   supported-hardware.md


.. toctree::
   :maxdepth: 2
   :caption: Deployment Guide
   :name: Deployment Guide

   examples/llm_api_examples.rst
   examples/visual_gen_examples.rst
   examples/trtllm_serve_examples
   examples/dynamo_k8s_example.rst
   deployment-guide/index.rst
   deployment-guide/configuring-cpu-affinity.md

.. toctree::
   :maxdepth: 2
   :caption: Models
   :name: Models

   models/supported-models.md
   models/visual-generation.md
   models/adding-new-model.md



.. toctree::
   :maxdepth: 2
   :caption: CLI Reference
   :name: CLI Reference

   commands/trtllm-bench
   commands/trtllm-eval
   commands/trtllm-serve/index


.. toctree::
   :maxdepth: 2
   :caption: API Reference

   llm-api/index.md
   llm-api/reference.rst


.. toctree::
   :maxdepth: 2
   :caption: Features

   features/feature-combination-matrix.md
   features/attention.md
   features/disagg-serving.md
   features/subagent-routing.md
   features/decisions.md
   features/embeddings.md
   features/reranking.md
   features/kvcache.md
   features/kv-hints.md
   features/locality-domains.md
   features/kv-cache-compression.md
   features/long-sequence.md
   features/lora.md
   features/multi-modality.md
   features/prompt-embeds.md
   features/overlap-scheduler.md
   features/host-completion-events.md
   features/paged-attention-ifb-scheduler.md
   features/parallel-strategy.md
   features/quantization.md
   features/kda-2fp4-replay.md
   features/sampling.md
   features/sampling-shared-prefix-attention.md
   features/watermarking.md
   features/beam-search-shared-prefix-attention.md
   features/additional-outputs.md
   features/post-processor-hook.md
   features/guided-decoding.md
   features/speculative-decoding.md
   features/checkpoint-loading.md
   features/checkpoint-lifecycle.md
   features/model-express.md
   features/sleep-wakeup.md
   features/forward-hot-reload.md
   features/memory-monitor.md
   features/ray-orchestrator.md
   features/torch_compile_and_piecewise_cuda_graph.md
   features/helix.md
   features/kv-cache-connector.md
   features/sparse-attention.md
   features/visual-generation.md
   features/prefix-tokenization-cache.md


.. toctree::
   :maxdepth: 2
   :caption: Developer Guide

   developer-guide/overview.md
   developer-guide/multimodal.md
   developer-guide/perf-analysis.md
   developer-guide/profiler-metadata.md
   developer-guide/workflow-profiler-regions.md
   developer-guide/kv-transfer-profiler.md
   developer-guide/nccl-profiler-metadata.md
   developer-guide/perf-benchmarking.md
   developer-guide/moe-perf-guide.md
   developer-guide/ci-overview.md
   developer-guide/static-type-checking.md
   developer-guide/dev-containers.md
   developer-guide/api-change.md
   developer-guide/kv-transfer.md
   developer-guide/kv-cache-cold-page-codec.md
   developer-guide/kv-cache-compression-development.md
   developer-guide/sparse-attention-development-guide.md
   developer-guide/device-copy-plan.md
   developer-guide/telemetry.md


.. toctree::
   :maxdepth: 2
   :caption: Blogs
   :glob:
   :reversed:

   blogs/quantization-in-TRT-LLM.md
   blogs/Falcon180B-H200.md
   blogs/H100vsA100.md
   blogs/XQA-kernel.md
   blogs/H200launch.md
   blogs/Best_perf_practice_on_DeepSeek-R1_in_TensorRT-LLM.md
   blogs/tech_blog/*


.. toctree::
   :maxdepth: 2
   :caption: Quick Links

   Releases <https://github.com/NVIDIA/TensorRT-LLM/releases>
   Github Code <https://github.com/NVIDIA/TensorRT-LLM>
   Roadmap <https://github.com/NVIDIA/TensorRT-LLM/issues?q=is%3Aissue%20state%3Aopen%20label%3Aroadmap>

.. toctree::
   :maxdepth: 2
   :caption: Migration

   legacy/tensorrt-backend-removal.md

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

.. Test only: check workflow approval for CodeRabbit-triggered runs (do not merge).
