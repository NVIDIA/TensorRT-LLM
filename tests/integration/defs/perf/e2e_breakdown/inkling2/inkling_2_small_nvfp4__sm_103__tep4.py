# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forward breakdown for Inkling-2-Small on GB300 with attention TP4 and MoE EP4."""

from types import SimpleNamespace

from torch import nn

from tensorrt_llm.tools.e2e_breakdown.spec import (
    ATTN,
    ENTRY,
    EXIT,
    MHC,
    MOE,
    OTHER,
    BreakdownSpec,
    Mark,
)


def breakdown_spec(model: nn.Module) -> BreakdownSpec:
    """Time the complete attention call, including the TP reduction and output convolution.

    Each layer starts at its attention call. The preceding layer includes the next input mix
    in its final residual segment. The first input norm ends the work before layer zero.
    """
    dims = model.model.dims
    kinds = {
        index: "global" if dims.is_global(index) else "sliding" for index in range(dims.num_layers)
    }
    return BreakdownSpec(
        layers=[SimpleNamespace(layer_idx=index) for index in kinds],
        layer_kinds=kinds,
        layer_forwards=(),
        layer_calls=("model.model._attention",),
        layers_end=("model.model.forward",),
        model_marks=(Mark("module.rmsnorm_to_bf16", EXIT, OTHER),),
        layer_start=ATTN,
        layer_marks=(
            Mark("model.model._attention", EXIT, MHC),
            Mark("model.model._moe", ENTRY, MOE),
            Mark("model.model._moe", EXIT, MHC),
        ),
        layer_segments=((ATTN,), (MOE,)),
    )
