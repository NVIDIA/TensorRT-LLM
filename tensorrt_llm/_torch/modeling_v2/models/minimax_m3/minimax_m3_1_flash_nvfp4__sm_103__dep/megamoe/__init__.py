# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MegaMoE of this ModelCore: its kernel (`kernel`, `comm`, `topk_reduce`) and its backend (`backend`).

* `prepare`: makes the MegaMoE op build `kernel.DepBlackwellMegaMoeKernel` for the process, before the base model
  builds its MoE layers, so every rank sizes the same symmetric workspace for it.
* `prepared` / `release`: whether the process builds that class already, and the stock class put back for a
  construction that fails after `prepare`.
* `install`: runs every MoE layer's backend as `backend.DepMegaMoe` with the launch-bucket ladder of
  `plan.megamoe_rungs` and, at 16 ranks, the expert placement of `plan.expert_placement`, and its routing method
  as `routing.DepRoutingMethod`; before the layers create their weights.
* `finalize`: checks, once the weights are real, that every MoE layer still runs both.

The route staging launches the layers area's routing kernels (`layers.kernels.m31_gen_fuse`,
`layers.kernels.m31_router_chain`).

The layer's kernels reach the backend through `backend.DepMegaMoe`'s hooks, wait for a deferred plane with
`comm.wait_epoch_arrivals`, and size the shared expert's GEMMs beside a launch with `plan.reserved_sms`. The kernel
and backend modules import the CuTe DSL, so this package imports them where they are used and its planning module
(`plan`) stays importable without them.
"""

from __future__ import annotations

from typing import Dict

import torch

from ..deployment import DepPlan
from . import plan as _plan

__all__ = ["finalize", "install", "prepare", "prepared", "release"]


def _experts_of(layer: torch.nn.Module):
    """(the MoE wrapper, its MegaMoE backend) of `layer`, or None for a dense layer."""
    moe = getattr(layer, "block_sparse_moe", None)
    if moe is None:
        return None
    experts = getattr(moe, "experts", moe)
    return experts, getattr(experts, "backend", experts)


def prepare(plan: DepPlan) -> None:
    """Make the MegaMoE op build this ModelCore's kernel class for the process."""
    del plan  # The kernel's choices are the same at 16 and 32 ranks; its bucket and world size are kernel inputs.
    from .kernel import install_kernel_class

    install_kernel_class()


def prepared() -> bool:
    """Whether the MegaMoE op builds this ModelCore's kernel class in this process already."""
    from .kernel import kernel_class_installed

    return kernel_class_installed()


def release() -> None:
    """Make the MegaMoE op build its stock kernel class again; for a construction that failed after `prepare`."""
    from .kernel import uninstall_kernel_class

    uninstall_kernel_class()


def install(model: torch.nn.Module, plan: DepPlan) -> Dict[str, int]:
    """Run every MoE layer's backend as `DepMegaMoe` with this ModelCore's ladder and placement; returns the layer
    counts. Raises when a backend is not the stock MegaMoE CuTe DSL one or created its weights already."""
    from .backend import adopt_backend
    from .kernel import kernel_class_installed
    from .routing import adopt_routing

    if not kernel_class_installed():
        raise RuntimeError(
            "the MegaMoE kernel class must be installed (megamoe.prepare) before install"
        )
    layers = placed = buckets = 0
    for layer_idx, layer in enumerate(model.model.layers):
        found = _experts_of(layer)
        if found is None:
            continue
        experts, backend = found
        cap = int(backend._maxt_buckets[-1])
        if cap != plan.megamoe_per_rank_cap:
            raise RuntimeError(
                f"MoE layer {layer_idx}: the MegaMoE per-rank cap is {cap}, the engine limits give "
                f"{plan.megamoe_per_rank_cap}"
            )
        rungs = _plan.megamoe_rungs(cap)
        order = _plan.expert_placement(plan.world_size, layer_idx, int(backend.num_experts))
        adopt_backend(backend, rungs, order)
        if experts is not backend:
            experts.initial_global_assignments = list(backend.initial_global_assignments)
            experts.initial_local_expert_ids = list(backend.initial_local_expert_ids)
        adopt_routing(experts, backend)
        layers += 1
        placed += order is not None
        buckets = len(rungs)
    if not layers:
        raise RuntimeError("the MiniMax-M3.1 DEP ModelCore found no MegaMoE layer")
    return {"megamoe_layers": layers, "placed_layers": placed, "megamoe_buckets": buckets}


def finalize(model: torch.nn.Module, plan: DepPlan) -> Dict[str, int]:
    """Check that every MoE layer still runs `DepMegaMoe` once its weights are real; returns the layer count."""
    del plan
    from .backend import DepMegaMoe
    from .routing import DepRoutingMethod

    count = 0
    for layer in model.model.layers:
        found = _experts_of(layer)
        if found is None:
            continue
        if not isinstance(found[1], DepMegaMoe):
            raise RuntimeError(
                f"a MoE layer's backend is {type(found[1]).__name__}, not DepMegaMoe"
            )
        if not isinstance(found[0].routing_method, DepRoutingMethod):
            raise RuntimeError(
                f"a MoE layer's routing method is {type(found[0].routing_method).__name__}, not DepRoutingMethod"
            )
        count += 1
    return {"megamoe_layers": count}
