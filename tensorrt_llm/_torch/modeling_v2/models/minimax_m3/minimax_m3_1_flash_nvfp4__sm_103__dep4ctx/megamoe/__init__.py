# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts of this ModelCore: the MegaMoE kernel, its default tactics and the backend.

Call order: `prepare` before the model is built, `install_at_construction` before weight loading, `install` once
the weights are real and before warmup. The kernel and backend modules import the CuTe DSL, so they are imported
where used.
"""

from __future__ import annotations

from typing import List

import torch

__all__ = ["install", "install_at_construction", "prepare"]


def _megamoe_backends(model: torch.nn.Module) -> List[torch.nn.Module]:
    """Every MegaMoE CuTe DSL backend of `model`, in module order."""
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
        TrtllmCutedslMegaMoeNvfp4Impl,
    )

    return [m for m in model.modules() if isinstance(m, TrtllmCutedslMegaMoeNvfp4Impl)]


_prepared = False


def prepare() -> None:
    """Install this ModelCore's kernel class and default tactic in the shared MegaMoE op and keep the workspaces
    `install` allocates, for the process. Idempotent.

    Layers size their symmetric workspaces for the installed kernel and tactic, so this runs before they are built.
    """
    global _prepared
    from . import tactics
    from .backend import keep_primed_workspaces
    from .kernel import install_kernel_class

    install_kernel_class()
    tactics.install_default_tactic()
    keep_primed_workspaces()
    _prepared = True


def install_at_construction(model: torch.nn.Module) -> int:
    """Run every MoE layer's backend as `Dep4ctxMegaMoe` and return the layer count."""
    from .backend import adopt

    if not _prepared:
        raise RuntimeError(
            "the MiniMax-M3.1 sm_103 DEP4 context ModelCore must call megamoe.prepare() before the model is built"
        )
    backends = _megamoe_backends(model)
    if not backends:
        raise RuntimeError("the MiniMax-M3.1 sm_103 DEP4 context ModelCore found no MegaMoE layer")
    for backend in backends:
        adopt(backend)
    return len(backends)


def install(model: torch.nn.Module) -> str:
    """Check every MoE layer and allocate its launch buckets' workspaces and staging; return a summary."""
    from .backend import Dep4ctxMegaMoe, primed_workspace_bytes

    backends = _megamoe_backends(model)
    if not backends:
        raise RuntimeError("the MiniMax-M3.1 sm_103 DEP4 context ModelCore found no MegaMoE layer")
    for backend in backends:
        if not isinstance(backend, Dep4ctxMegaMoe):
            raise RuntimeError(
                f"MoE layer {backend.layer_idx}: the backend is {type(backend).__name__}, not Dep4ctxMegaMoe "
                "(install_at_construction runs before the weights are created)"
            )
        if set(backend._symm_providers) != set(backend._maxt_buckets):
            raise RuntimeError(
                f"MoE layer {backend.layer_idx}: the MegaMoE symmetric workspaces of buckets "
                f"{backend._maxt_buckets} do not all exist"
            )
        # The pre-MoE norm's NVFP4 input is taken where the launch quantizes and stages its inputs in one step.
        if backend.layer_load_balancer is not None or not backend.supports_fused_prepare():
            raise RuntimeError(
                f"MoE layer {backend.layer_idx}: the MegaMoE launch does not prepare its inputs in one step (a load "
                "balancer, a per-channel pre-quant scale fc31_act_scale, or no megamoe_stage_inputs op)"
            )
        backend.prime_workspaces()
    buckets = backends[0]._maxt_buckets
    gib = primed_workspace_bytes() / 2**30
    return (
        f"{len(backends)} layers on Dep4ctxMegaMoe, launch buckets {list(buckets)}, {gib:.2f} GiB of local "
        "workspaces kept from load"
    )
