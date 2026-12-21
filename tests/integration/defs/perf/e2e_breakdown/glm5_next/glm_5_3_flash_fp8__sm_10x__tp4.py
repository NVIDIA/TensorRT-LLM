# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Non-speculative decode breakdown for GLM-5.3-Flash FP8 on TP4."""

from torch import nn

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers.ffn import (
    MoeLayer,
)
from tensorrt_llm.tools.e2e_breakdown.spec import (
    ATTN,
    ENTRY,
    EXIT,
    MHC,
    MLP,
    MOE,
    OTHER,
    BreakdownSpec,
    Mark,
)


def breakdown_spec(model: nn.Module) -> BreakdownSpec:
    """Time each attention partial before the TP reduction in the decode loop.

    The MLA attention segment covers only MlaLayer.generation_partial. The next mHC
    segment includes the reduction. Each FFN segment includes its trailing boundary.
    """
    if model.spec_worker is not None:
        raise ValueError("The GLM-5.3-Flash TP4 breakdown requires non-speculative decode")
    layers = model.model.layers
    attention_calls = ("module.KdaLayer.partial", "module.MlaLayer.generation_partial")
    return BreakdownSpec(
        layers=[layer.attention for layer in layers],
        layer_kinds={
            layer.index: ("kda" if layer.is_kda else "mla")
            + ("_moe" if isinstance(layer.mlp, MoeLayer) else "_dense")
            for layer in layers
        },
        layer_forwards=(),
        layer_calls=attention_calls,
        layers_end=("module.DecodeTarget.forward",),
        model_marks=(Mark("module.flashinfer_rmsnorm", EXIT, OTHER),),
        layer_start=ATTN,
        layer_marks=(
            *(Mark(call, EXIT, MHC) for call in attention_calls),
            Mark("module.DenseMlp.partial", ENTRY, MLP),
            Mark("module.MoeLayer.partial", ENTRY, MOE),
        ),
        layer_segments=((ATTN,), (MHC,), (MLP, MOE)),
    )
