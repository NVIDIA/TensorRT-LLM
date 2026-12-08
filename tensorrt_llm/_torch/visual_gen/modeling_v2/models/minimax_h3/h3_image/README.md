<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MiniMax-H3-Image

This target registers the image checkpoint through the public VisualGen API.
It reuses the H3 family's transformer blocks, token refiner, rotary embeddings,
adaptive normalization, projection loader and dynamic quantization. Image input
and output projections and timestep embeddings retain their checkpoint precision.

The target owns the six PDD output heads and schedule, image packing and tiled
spatial decoder. Its text encoder reuses the family Qwen weight loader but keeps
separate projection GEMMs and explicit BF16 rounding boundaries. Do not replace
this forward with the fused video text-encoder forward without comparing
layer-50 hidden states and generated images.

There are no new V1 backend dependencies. Indirect dependencies through the H3
family components and V2 catalogs are recorded in the family's dependency test.
The public API, checkpoint names and example YAML paths are unchanged.
