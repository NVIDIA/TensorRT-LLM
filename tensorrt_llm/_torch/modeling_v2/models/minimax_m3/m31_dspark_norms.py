# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax DSpark drafter's backbone norms as plain RMSNorms, for the sm_103 ModelCores.

Every RMSNorm of the drafter is a Gemma norm, (1 + weight) * x. The shared loader (`modeling_dspark`) folds
``1 + weight`` into q_norm / k_norm / hidden_norm at load and builds the backbone norms (``input_layernorm``,
``post_attention_layernorm``, the final ``norm``) with ``use_gemma=True``. The fused kernels these ModelCores run at
the backbone norms take a plain RMSNorm only: the TP4 drafter all-reduce + add + RMSNorm in one launch, the TP8
multicast all-reduce + norm and the DEP add + RMSNorm + MXFP8 hand-off. So a ModelCore builds the backbone norms
plain once the drafter is built (`build_backbone_norms_plain`) and folds ``1 + weight`` into their checkpoint tensors
before the shared loader reads them (`fold_backbone_norm_weights`). The fold rounds ``1 + weight`` to bf16 once, as
the shared loader does for the other norms and the MiniMax-M3 target for its layer-boundary norms.
"""

from __future__ import annotations

from typing import Dict, Mapping

from tensorrt_llm._torch.models.modeling_dspark import (
    MiniMaxDSparkForCausalLM,
    remap_minimax_dspark_weight_name,
)

#: The backbone norms' loader names: a layer's two by suffix, the final norm whole (every norm's name ends in it).
_LAYER_NORM_SUFFIXES = ("input_layernorm.weight", "post_attention_layernorm.weight")
_FINAL_NORM = "norm.weight"


def _is_backbone_norm(name: str) -> bool:
    loader_name = remap_minimax_dspark_weight_name(name)
    return loader_name.endswith(_LAYER_NORM_SUFFIXES) or loader_name == _FINAL_NORM


def build_backbone_norms_plain(draft_model) -> int:
    """Build the drafter's backbone norms (Gemma, as the shared loader builds them) plain; returns how many. Their
    checkpoint tensors must then be folded at load (`fold_backbone_norm_weights`). The MiniMax DSpark drafter only:
    the fold matches its checkpoint's norm names."""
    if not isinstance(draft_model, MiniMaxDSparkForCausalLM):
        raise TypeError(
            "the backbone norms are built plain for the MiniMax DSpark drafter only "
            "(MiniMaxDSparkForCausalLM), whose checkpoint norm names the load-time fold matches; "
            f"this drafter is {type(draft_model).__name__}"
        )
    model = draft_model.model
    norms = [model.norm] + [
        n for layer in model.layers for n in (layer.input_layernorm, layer.post_attention_layernorm)
    ]
    if not all(norm.use_gemma for norm in norms):
        raise RuntimeError(
            "the MiniMax DSpark drafter's backbone norms are expected to be built as Gemma RMSNorms"
        )
    for norm in norms:
        norm.use_gemma = False
        # A Gemma RMSNorm is initialised to weight 0, (1 + 0) * x. Plain, it starts at 1, as a norm built plain does,
        # so it stays the identity norm until the folded checkpoint tensor loads.
        norm.weight.data.fill_(1.0)
    return len(norms)


def fold_backbone_norm_weights(weights: Mapping) -> Dict:
    """The drafter checkpoint with ``1 + weight`` folded into each backbone norm's tensor, the rest as given."""
    folded = {}
    for name, value in weights.items():
        if _is_backbone_norm(name):
            value = (value[:] if hasattr(value, "__getitem__") else value) + 1.0
        folded[name] = value
    return folded
