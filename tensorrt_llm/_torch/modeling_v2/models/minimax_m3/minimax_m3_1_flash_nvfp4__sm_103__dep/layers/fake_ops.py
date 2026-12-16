# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the native ops in csrc/layer*, imported by the ModelCore's `fake_ops`. Both ops
write only into their output arguments."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _returns_none(*args, **kwargs):
    return None


torch.library.register_fake(f"{_NS}::minimax_m31_dep_route_stage")(_returns_none)
torch.library.register_fake(f"{_NS}::minimax_m31_dep_router_chain_stage")(_returns_none)
