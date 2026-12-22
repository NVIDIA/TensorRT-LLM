# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routing the fused-communication scheduler calls: written straight into the MegaMoE launch bucket.

`DepRoutingMethod` (each MoE layer's routing method, its class swapped at install) routes the router logits into the
staging of the bucket the next MegaMoE launch selects (`backend.DepMegaMoe.m31_route_stage`) and returns views of it.
Anything the staging does not serve (a route capture, expert statistics, a calibrator that collects or replays the
routes, logits or a bucket the stage kernel does not take) runs the stock `apply`.

The scheduler sets the launch's bucket hint (`set_adaptive_launch_tokens`) before it routes, so the staging written
here is the one that launch reads.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm._torch.moe.fused_moe.routing import MiniMaxM3MoeRoutingMethod
from tensorrt_llm._torch.route_capture import get_active_route_capture
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator


def _routes_unrewritten() -> bool:
    """Whether nothing reads or rewrites this forward's routes between the routing and the launch (a route capture,
    expert statistics, a calibrator that collects or replays them)."""
    if get_active_route_capture() is not None or ExpertStatistic.get() is not None:
        return False
    return getattr(getattr(get_calibrator(), "mode", None), "name", "NONE") not in (
        "COLLECT",
        "REPLAY",
    )


class DepRoutingMethod(MiniMaxM3MoeRoutingMethod):
    """`MiniMaxM3MoeRoutingMethod` whose `apply` routes into the MegaMoE launch bucket (module docstring).
    `backend` is the layer's `backend.DepMegaMoe`, set at install."""

    backend = None

    def slot_of_expert(self, device: torch.device) -> Optional[torch.Tensor]:
        """The int32 expert -> slot table [E] of the layer's placement, or None (slot e holds expert e)."""
        del device  # The table lives on the layer's device, built once.
        return self.backend.m31_slot_of_expert()

    def apply(
        self, router_logits: torch.Tensor, input_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        staged = self._staged_routes(router_logits)
        if staged is not None:
            return staged
        return MiniMaxM3MoeRoutingMethod.apply(self, router_logits, input_ids)

    def _staged_routes(
        self, router_logits: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        from ..layers.kernels import m31_gen_fuse

        backend = self.backend
        if (
            is_torch_compiling()
            or router_logits.shape[0] == 0
            or self.output_dtype != torch.float32
            or not _routes_unrewritten()
        ):
            return None
        bias = self.e_score_correction_bias
        if not m31_gen_fuse.route_applicable(router_logits, bias, self.num_experts, self.top_k):
            return None
        return backend.m31_route_stage(
            router_logits,
            bias,
            int(self.top_k),
            float(self.routed_scaling_factor),
            backend._active_launch_max_tokens,
            backend._active_launch_output_dtype,
        )


def adopt_routing(moe, backend) -> DepRoutingMethod:
    """Run the routing method of the MoE wrapper `moe` (and of its backend, when that is another object) as
    `DepRoutingMethod` bound to `backend`."""
    methods = {
        id(method): method
        for method in (moe.routing_method, getattr(backend, "routing_method", None))
        if method is not None
    }
    for method in methods.values():
        if type(method) is not MiniMaxM3MoeRoutingMethod:
            raise RuntimeError(
                f"expected the MiniMax-M3 routing method, got {type(method).__name__}"
            )
        method.__class__ = DepRoutingMethod
        # Kept out of the method's submodules: the backend is the layer's (it holds the method as its own submodule),
        # and a registered one would be shadowed by the class default and close a module cycle.
        object.__setattr__(method, "backend", backend)
    return moe.routing_method
