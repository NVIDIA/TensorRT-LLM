# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One tp8 rank's MiniMax-M3 MoE layer operands for the decode-engine entries' tests: the family-level
``_m3_moe_layer_operands`` (how the operands are built) at this rank's sizes, routed by this ModelCore's ``moe_route``.
"""

__extra_import_path__ = ["../../../ops/moe"]
from _m3_moe_layer_operands import (  # noqa: E402 — needs the path declared above
    CONCENTRATED,
    NUM_EXPERTS,
    TOP_K,
    H,
    MoeLayerOperands,
    hidden_states,
)

__all__ = [
    "CONCENTRATED",
    "H",
    "I_TP",
    "NUM_EXPERTS",
    "SHARED_I",
    "TOP_K",
    "experts",
    "hidden_states",
    "layer_for",
]

# The routed experts' intermediate per rank at TP8 (1536 / 8 x 2: every expert on every rank) and the shared
# expert's intermediate per rank.
I_TP = 384
SHARED_I = 384


def _moe_route(*args):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.moe.m3_moe_engine import (  # noqa: E501
        moe_route,
    )

    return moe_route(*args)


_OPERANDS = MoeLayerOperands(i_tp=I_TP, shared_i=SHARED_I, moe_route=_moe_route)
experts = _OPERANDS.experts
layer_for = _OPERANDS.layer_for
