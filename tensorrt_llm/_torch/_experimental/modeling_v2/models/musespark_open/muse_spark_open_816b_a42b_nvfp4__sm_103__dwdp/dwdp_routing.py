# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DWDP target's MoE routing method: the built-in method whose fused routing is the target's op.

``DwdpRoutingMethod`` re-classes each MoE layer's built-in ``MuseSparkOpenRoutingMethod`` (``dwdp_routing``).
Its ``apply`` keeps the built-in memo -- the backend and the model route the same logits tensor twice per
layer, and the second call returns the first's tensors -- and on the built-in fused path's operands routes on
``ops/fusions/routing.dwdp_route`` at every row count, with the large-batch torch accumulation order, instead
of the built-in ``MUSESPARK_OPEN_FULL_ROUTING_*`` / ``MUSESPARK_OPEN_CTX_FUSIONS`` switches. Any other operands
take the built-in method. Numerics: bitwise the built-in method with those three switches on.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.models import modeling_musespark_open as _builtin
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenRoutingMethod
from tensorrt_llm.logger import logger

from .dispatch import TAG
from .ops.fusions.routing import EXPERTS, SMALL_ROWS, TOP_K, dwdp_route


class DwdpRoutingMethod(MuseSparkOpenRoutingMethod):
    """The built-in routing method with the target's fused routing. Never constructed: re-classed in place."""

    def apply(self, router_logits: torch.Tensor, input_ids: Optional[torch.Tensor] = None):
        version = _builtin._version_or_none(router_logits)
        memo = self._routing_memo if self._memo_enabled else None
        if memo is not None and memo[0] is router_logits and memo[1] == version:
            return memo[2], memo[3]
        bias = self.e_score_correction_bias
        if (
            router_logits.is_cuda
            and router_logits.dtype == torch.float32
            and router_logits.ndim == 2
            and router_logits.is_contiguous()
            and router_logits.shape[0] > 0
            and router_logits.shape[1] == EXPERTS
            and self.top_k == TOP_K
            and self.output_dtype == torch.float32
            and bias is not None
            and bias.is_cuda
            and bias.dtype == torch.float32
            and bias.shape == (EXPERTS,)
            and bias.is_contiguous()
        ):
            selected, weights = dwdp_route(router_logits, bias, self.renorm_eps)
            self._routing_memo = (router_logits, version, selected, weights)
            if router_logits.shape[0] > SMALL_ROWS:
                # The built-in torch-order arm returns the kernel's ids (not the memo's slot ids).
                return selected, weights
            return self._routing_memo[2], weights
        return MuseSparkOpenRoutingMethod.apply(self, router_logits, input_ids)


def routing_methods(model) -> list:
    """Every MoE layer's routing method (the built-in ``feed_forward.experts.routing_method``), once each."""
    seen, out = set(), []
    for layer in model.layers:
        method = getattr(
            getattr(getattr(layer, "feed_forward", None), "experts", None), "routing_method", None
        )
        if method is not None and id(method) not in seen:
            seen.add(id(method))
            out.append(method)
    return out


def install_dwdp_routing(model, plan, compute_capability=None) -> int:
    """``dwdp_routing``: every MoE layer's routing method runs ``DwdpRoutingMethod.apply``. Returns the count.

    Raises:
        TypeError: if a routing method is not exactly the built-in ``MuseSparkOpenRoutingMethod``.
    """
    methods = routing_methods(model)
    for method in methods:
        if type(method) is not MuseSparkOpenRoutingMethod:
            raise TypeError(
                f"{TAG} dwdp_routing adopts the built-in MuseSparkOpenRoutingMethod, "
                f"got {type(method).__name__}"
            )
    for method in methods:
        method.__class__ = DwdpRoutingMethod
    logger.info(
        f"{TAG} dwdp dwdp_routing installed on {len(methods)} MoE layers: routing runs ops/fusions/routing "
        f"(sorted at 1..{SMALL_ROWS} rows, the torch accumulation order by eight max-extractions above)"
    )
    return len(methods)
