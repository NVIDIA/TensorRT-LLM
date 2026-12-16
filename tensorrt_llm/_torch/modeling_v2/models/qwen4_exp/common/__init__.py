# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Code the two Qwen4-35B-A3B ModelCores (`qwen4_35b_a3b_fp8__sm_103__default` and
`qwen4_35b_a3b_bf16__sm_103__default`) share: deployment checks, checkpoint reading, and vision rotary embedding.

Each ModelCore keeps its own forward, weight packing and per-step preparation; this package
imports nothing from either of them.
"""
