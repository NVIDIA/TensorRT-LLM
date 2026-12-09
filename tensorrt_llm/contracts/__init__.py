# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protocol contract bindings and helpers owned by TensorRT-LLM.

The shared ``.proto`` schemas live at repository top-level ``contracts/``.
Keep this package root strictly lazy so importing ``tensorrt_llm`` does not load protobuf/gRPC.
"""
