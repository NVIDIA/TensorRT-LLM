# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Construction check of the MiniMax-M3.1 DEP target: the MoE every layer runs (``deployment.py`` checks the
deployment it serves before it is built).

Kept free of modeling imports so the checks run on CPU against stub layers.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any, Iterable, List, Sequence

from ..deployment import DEP_MOE_BACKEND as MOE_BACKEND

# The canonical MoEImplId every MoE layer must declare, by whether the runtime's MoE resolution can select the MegaMoE
# local implementation (``local_impl.is_registered``): TrtllmCutedslMegaMoeNvfp4Impl when not, the MegaMoE local
# implementation when it can. Both are MOE_BACKEND members, so membership cannot tell them apart, and a local
# implementation that declines a layer resolves to the stock identity.
ARM_IDENTITIES = {
    False: "trtllm.cutedsl.mega_moe.nvfp4",
    True: "trtllm.cutedsl.mega_moe_local.nvfp4",
}


@dataclass(frozen=True)
class MoeLayerIdentity:
    """What one MoE layer's experts run, as the identity log prints it."""

    impl: str
    identity: str
    bias: Any
    activation: str
    combine_format: Any


def _activation(backend: Any) -> str:
    activation = getattr(backend, "activation", None)
    if activation is None:
        return "unknown"
    constants = activation.constants()
    return f"{type(activation).__name__}(alpha={constants.alpha!r}, beta={constants.beta!r}, limit={constants.limit!r})"


def moe_engagement(
    layers: Sequence[Any], moe_layer_ids: Iterable[int], fused_comm: Any, identity: str
) -> List[MoeLayerIdentity]:
    """The identity of every MoE layer's experts; raises unless all of them are ``identity`` with fused comm.

    ``moe_layer_ids`` is the config's MoE layer set (``get_moe_layer_ids``): each of those layers must carry a MoE
    and no other layer may. The resolver serves a layer every ``MOE_BACKEND`` member rejects with its CutlassFusedMoE
    fallback, so a layer is matched by its implementation's declared identity, never by family membership.
    """
    expected = frozenset(moe_layer_ids)
    if not expected:
        raise RuntimeError("the MiniMax-M3.1 DEP target found no MoE layer in the config")
    identities, refused = [], []
    for idx in sorted(expected - set(range(len(layers)))):
        refused.append(f"layer {idx}: not built ({len(layers)} layers)")
    for idx, layer in enumerate(layers):
        moe = getattr(layer, "block_sparse_moe", None)
        if idx not in expected:
            if moe is not None:
                refused.append(f"layer {idx}: a MoE on a layer the config makes dense")
            continue
        if moe is None:
            refused.append(f"layer {idx}: no MoE on a layer the config makes MoE")
            continue
        backend = getattr(moe.experts, "backend", moe.experts)
        impl = type(backend)
        declared = str(getattr(getattr(impl, "descriptor", None), "identity", None))
        scheduler = getattr(backend, "scheduler_kind", None)
        if declared != identity or scheduler != fused_comm:
            refused.append(
                f"layer {idx}: {impl.__name__} (identity {declared}, scheduler {scheduler})"
            )
            continue
        identities.append(
            MoeLayerIdentity(
                impl=impl.__name__,
                identity=declared,
                bias=getattr(backend, "bias", None),
                activation=_activation(backend),
                combine_format=getattr(backend, "combine_format", None),
            )
        )
    if refused:
        # MV2-EXCEPTION(routing): which implementation a MoE layer runs is what the engine's MoE resolution builds
        # for it (each candidate's can_implement on this GPU and checkpoint), known once the layers exist; the
        # deployment declines here with every refused layer.
        arm = "selectable" if identity == ARM_IDENTITIES[True] else "not selectable on this runtime"
        raise RuntimeError(
            f"the MiniMax-M3.1 DEP target requires every MoE layer on {identity} ({MOE_BACKEND}, "
            f"MegaMoE local {arm}) with fused communication; refused: " + "; ".join(refused)
        )
    return identities


def identity_lines(
    rank: int, world: int, identities: List[MoeLayerIdentity], kernel: str
) -> List[str]:
    """One log line per distinct layer identity, with its layer count."""
    counts = collections.Counter(identities)
    return [
        f"[M3.1 DEP] rank {rank}/{world} MoE {ident.identity} x{count} impl={ident.impl} kernel={kernel} "
        f"bias={ident.bias} act={ident.activation} combine={ident.combine_format}"
        for ident, count in counts.items()
    ]
