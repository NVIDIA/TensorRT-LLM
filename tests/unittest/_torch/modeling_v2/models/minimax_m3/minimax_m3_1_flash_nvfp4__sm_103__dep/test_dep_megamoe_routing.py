# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 sm_103 DEP ModelCore's MegaMoE routing method as `megamoe.install` adopts it: bound to the layer's
backend, which holds the method as its own submodule. CPU only."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.moe.fused_moe.routing import MiniMaxM3MoeRoutingMethod

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.megamoe import (  # noqa: E501
        routing,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

EXPERTS = 128


class _Backend(torch.nn.Module):
    """The layer's MegaMoE backend as the routing reads it: it holds the routing method as a submodule, as the stock
    backend does, and owns the expert -> slot table."""

    def __init__(self, routing_method: torch.nn.Module):
        super().__init__()
        self.routing_method = routing_method
        self.table = torch.arange(EXPERTS, dtype=torch.int32).flip(0)

    def m31_slot_of_expert(self) -> torch.Tensor:
        return self.table


def test_adopted_routing_reads_the_layer_backend():
    method = MiniMaxM3MoeRoutingMethod(
        top_k=4,
        num_experts=EXPERTS,
        callable_e_score_correction_bias=lambda: torch.zeros(EXPERTS),
        routed_scaling_factor=2.0,
    )
    backend = _Backend(method)
    moe = torch.nn.Module()
    moe.routing_method = method
    moe.backend = backend

    assert routing.adopt_routing(moe, backend) is method
    assert type(method) is routing.DepRoutingMethod
    assert method.backend is backend
    assert method.slot_of_expert(torch.device("cpu")) is backend.table
    # The backend is not the method's submodule: the module tree has no cycle, so its walks end.
    assert "backend" not in dict(method.named_children())
    moe.eval()
    assert not method.training and not backend.training
    assert all(not name.startswith("routing_method.backend") for name in moe.state_dict())
