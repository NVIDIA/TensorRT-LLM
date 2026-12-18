<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Visual Generation (Beta)

This section documents optimization features for VisualGen image and video generation. Use the guides below for configuration, supported options, and interactions between features.

For supported models and an overview of VisualGen, see the [model overview](../models/visual-generation.md). For usage examples, see [VisualGen Examples](https://nvidia.github.io/TensorRT-LLM/examples/visual_gen_examples.html).

- [CUDA Graphs](visualgen-cuda-graph.md)
- [Dynamic Batching](visualgen-dynamic-batching.md)
- [Quantized Attention](visualgen-quantized-attention.md)
- [Sparse Attention](visualgen-sparse-attention.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

CUDA Graphs <visualgen-cuda-graph>
Dynamic Batching <visualgen-dynamic-batching>
Quantized Attention <visualgen-quantized-attention>
Sparse Attention <visualgen-sparse-attention>
```
-->

## Related technical blogs

These articles explain the design choices and benchmark results behind VisualGen optimizations:

- [Scaling video generation across NVL72](../blogs/tech_blog/blog25_Scaling_Video_Generation_Across_NVL72_Rack_with_TensorRT-LLM.md) covers multi-GPU parallelism and scaling results.
- [Quantization and skipsoftmax attention for video generation](../blogs/tech_blog/blog28_Accelerating_Video_Generation_with_GEMM_Quantization_Attention_Quantization_and_Skip_Softmax_Attention_in_TensorRT-LLM.md) covers GEMM quantization, quantized attention, and Skip Softmax Attention, including performance and visual-quality trade-offs.
- [Speeding up FLUX 3 image generation on Blackwell](https://developer.nvidia.com/blog/speed-up-image-generation-with-flux-3-image-klein-on-nvidia-blackwell-gpus/) covers NVFP4, fused GEMMs, torch.compile, VC-Attention, SOL-Attn and Cache-DiT for FLUX 3 Image Klein, with sample configs. Its YAMLs target the `feat/flux3-image-klein` container image; on main, remove `compilation_config.modes`.
