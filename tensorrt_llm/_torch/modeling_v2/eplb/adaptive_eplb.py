# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Layer registration, routing operands and backend support for adaptive EPLB.

Targets that launch their own MoE kernels supply one backend per balanced layer.
The engine owns the balancer and decides when to install replicas.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import torch

from tensorrt_llm._torch.moe.core.eplb import get_moe_load_balancer
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.transport import AdaptiveEplbModule
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEStaticCapability


class AdaptiveEplbBackendModule(AdaptiveEplbModule):
    """Base of a target's adaptive EPLB backend: the module of one balanced MoE layer of a target that
    launches its MoE kernels itself and holds the layer's slot planes in its own weight table.

    The balancer finds it among the model's modules by the layer handle it keeps in
    ``layer_load_balancer`` (the one ``adaptive_eplb_add_layer`` returns); its capabilities declare
    adaptive EPLB. A subclass provides the methods of the balancer's backend protocol
    (``adaptive_eplb.transport.AdaptiveEplbBackend``): the slot planes, their slot id dtype, the
    movability check, the decode time model and the calibration's timed decode steps.
    """

    capabilities = MoEStaticCapability(supports_adaptive_eplb=True)


def adaptive_eplb_balancer(num_experts: int) -> Optional[Any]:
    """Return the active adaptive load balancer, or None if absent or disabled.

    Check capacity even with ``balance: off``. The layer still needs a home
    slot for each expert. An invalid capacity raises ``ValueError``.
    """
    balancer = get_moe_load_balancer()
    config = getattr(balancer, "config", None)
    if balancer is None or getattr(config, "mode", None) != "adaptive":
        return None
    config.validate_expert_capacity(int(num_experts))
    if getattr(config, "balance", "on") == "off":
        return None
    return balancer


def adaptive_eplb_add_layer(balancer: Any, num_experts: int, top_k: int, local_slots: int) -> Any:
    """Register one layer in execution order and return its handle.

    ``local_slots`` includes this rank's home experts and replica slots.
    """
    return balancer.add_layer(
        expert_count=int(num_experts), top_k=int(top_k), slot_count_per_rank=int(local_slots)
    )


class AdaptiveRoute(NamedTuple):
    """Operands for a dispatch router that maps and counts expert IDs.

    Attributes:
        table: The layer's packed route table row.
        stats: Its statistics rows.
        forwards: Its forward count.
        stats_enabled: The flag that enables route statistics.
        first_call: Whether this launch starts the layer's forward and counts it.
    """

    table: torch.Tensor
    stats: torch.Tensor
    forwards: torch.Tensor
    stats_enabled: Any
    first_call: bool


def adaptive_route(handle: Any, first: bool) -> Optional[AdaptiveRoute]:
    """Return the dispatch router's operands, or None if the route op must map and count IDs.

    If the balancer records routed rows, the caller passes the expert IDs to
    ``handle.record_routed_rows`` exactly once.
    """
    if getattr(handle, "records_routed_rows", False):
        route = handle.router_route(first, records_rows=True)
    else:
        route = handle.router_route(first)
    return None if route is None else AdaptiveRoute(*route)
