# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Register fake operators for the decode worker."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

from ..fake_ops import expert_layout, routed_and_shared_experts, routed_experts

# MV2-EXCEPTION(modelcore): the worker runs only the shared-expert kernel; the decode kernel stays
# as the bitwise reference of ops/moe/_ergo_shared_decode_experts_rank_job.py.
torch.library.register_fake(f"{namespace_of(__name__)}::decode_expert_layout", expert_layout)
torch.library.register_fake(f"{namespace_of(__name__)}::decode_experts", routed_experts)
torch.library.register_fake(f"{namespace_of(__name__)}::shared_decode_expert_layout", expert_layout)
torch.library.register_fake(
    f"{namespace_of(__name__)}::shared_decode_experts", routed_and_shared_experts
)
