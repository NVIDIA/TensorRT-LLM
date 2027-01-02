# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weights this target expects: the GLM-5.2 NVFP4 checkpoint as the built-in model loads it.

The target's module tree is the built-in model's, so the built-in loader maps
every checkpoint tensor, including the bf16 MTP layer and the NVFP4 scales.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tensorrt_llm._torch.models.modeling_deepseekv3 import GlmMoeDsaForCausalLM

if TYPE_CHECKING:
    from .modeling import ModelingV2Glm52Nvfp4Sm103Tp8


def load(model: "ModelingV2Glm52Nvfp4Sm103Tp8", weights: Any) -> None:
    """Load the checkpoint ``weights`` into ``model`` with the built-in loader.

    With the opt-in three-kernel MoE (``TRTLLM_GLM52_THREE_KERNEL=1``), every NVFP4 expert module
    also retains a device copy of its routed weights in K2 layout.
    """
    from ..kernels import three_kernel_routed

    wrapped = []
    if three_kernel_routed.enabled():
        mapping = model.model_config.mapping
        for layer in model.model.layers:
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            owner = getattr(experts, "backend", experts)
            if (
                owner is None
                or not hasattr(owner, "fc31_alpha")
                or not hasattr(owner, "fc31_scale_c")
            ):
                continue

            def load_and_attach(weights, *args, _load=owner.load_weights, _owner=owner, **kwargs):
                out = _load(weights, *args, **kwargs)
                three_kernel_routed.attach_routed_weights(
                    _owner, weights[0], mapping.moe_tp_rank, mapping.moe_tp_size
                )
                return out

            owner.load_weights = load_and_attach
            wrapped.append(owner)
    try:
        GlmMoeDsaForCausalLM.load_weights(model, weights)
    finally:
        for owner in wrapped:
            del owner.load_weights
