# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Register fake operators for the context worker."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

from ..fake_ops import expert_layout, routed_experts

# MV2-EXCEPTION(modelcore): the worker runs only the packed-norm kernel; DeepGEMM's kernel stays
# as the bitwise reference of ops/moe/_ergo_packed_norm_context_experts_rank_job.py.
torch.library.register_fake(f"{namespace_of(__name__)}::context_expert_layout", expert_layout)
torch.library.register_fake(f"{namespace_of(__name__)}::context_experts", routed_experts)
torch.library.register_fake(
    f"{namespace_of(__name__)}::packed_norm_context_expert_layout", expert_layout
)
torch.library.register_fake(
    f"{namespace_of(__name__)}::packed_norm_context_experts", routed_experts
)
