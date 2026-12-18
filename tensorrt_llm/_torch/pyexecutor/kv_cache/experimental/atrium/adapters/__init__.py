# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine adapters: what an engine needs to run atrium, one package per engine (``trtllm``: TensorRT-LLM's PyTorch
executor and KV cache manager v2). Adapters never import each other."""
