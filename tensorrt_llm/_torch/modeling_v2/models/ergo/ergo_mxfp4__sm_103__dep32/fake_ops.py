# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Register fake operators for the decode worker."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

from ..fake_ops import expert_layout, routed_experts_with_pair_partials

for replica in ("", "replica_"):
    torch.library.register_fake(
        f"{namespace_of(__name__)}::paired_{replica}decode_expert_layout", expert_layout
    )
    torch.library.register_fake(
        f"{namespace_of(__name__)}::paired_{replica}decode_experts",
        routed_experts_with_pair_partials,
    )
