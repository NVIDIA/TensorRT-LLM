# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Register fake operators for the decode worker."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

from ..fake_ops import (
    expert_layout,
    routed_and_shared_experts,
    routed_experts,
    routed_experts_with_pair_partials,
)

# MV2-EXCEPTION(modelcore): the worker runs only the paired kernel. The decode and shared-expert
# kernels stay as the bitwise references of the rank jobs in ops/moe/.
torch.library.register_fake(f"{namespace_of(__name__)}::decode_expert_layout", expert_layout)
torch.library.register_fake(f"{namespace_of(__name__)}::decode_experts", routed_experts)
torch.library.register_fake(f"{namespace_of(__name__)}::shared_decode_expert_layout", expert_layout)
torch.library.register_fake(
    f"{namespace_of(__name__)}::shared_decode_experts", routed_and_shared_experts
)
torch.library.register_fake(f"{namespace_of(__name__)}::paired_decode_expert_layout", expert_layout)
torch.library.register_fake(
    f"{namespace_of(__name__)}::paired_decode_experts", routed_experts_with_pair_partials
)
