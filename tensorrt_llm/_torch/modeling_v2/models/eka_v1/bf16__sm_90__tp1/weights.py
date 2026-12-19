# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Map the EKA-1 checkpoint to unsharded decoder weights."""

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

import torch
from transformers import PretrainedConfig

from .layers import eka_config

if TYPE_CHECKING:
    from .modeling import ModelingV2Eka1Bf16Sm90Tp1

_GLOBALS = {
    "model.embed_tokens.weight": "model.embedding.word_embeddings.weight",
    "model.norm.weight": "model.decoder.final_norm.weight",
    "lm_head.weight": "output_layer.weight",
}
_NORMS = {
    "M": "mixer.in_proj.layer_norm_weight",
    "E": "pre_mlp_layernorm.weight",
    "*": "input_layernorm.weight",
}


def _layer_views(
    config: PretrainedConfig, kind: str, name: str, target: torch.Tensor
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield checkpoint names and disjoint views into a packed parameter."""
    if name == "pre_norm.weight":
        yield _NORMS[kind], target
    elif kind == "M":
        inner = config.mamba_num_heads * config.mamba_head_dim
        grouped = config.mamba_num_groups * config.mamba_state_dim
        if name == "in_proj.weight":
            sizes = [inner, inner, grouped, grouped, config.mamba_num_heads]
            for part, view in zip(("z", "x", "B", "C", "dt"), target.split(sizes), strict=True):
                yield f"mixer.in_proj.weight.{part}", view
        elif name in ("conv1d.weight", "conv1d.bias"):
            for part, view in zip("xBC", target.split([inner, grouped, grouped]), strict=True):
                yield f"mixer.{name}.{part}", view
        else:
            yield "mixer.A_log" if name == "A" else f"mixer.{name}", target
    elif kind == "E":
        if name == "router_bias":
            yield "mlp.router.e_score_correction_bias", target
        elif name.endswith(".linear_fc1.weight"):
            gate, up = target.chunk(2)
            root = name.removesuffix(".weight")
            yield f"mlp.{root}.gate_proj.weight", gate
            yield f"mlp.{root}.up_proj.weight", up
        else:
            yield f"mlp.{name}", target
    else:
        yield f"self_attention.{name}", target


def _weight_views(model: "ModelingV2Eka1Bf16Sm90Tp1") -> dict[str, torch.Tensor]:
    config = eka_config(model.model_config)
    views = {}
    for name, target in model.state_dict().items():
        if name in _GLOBALS:
            views[_GLOBALS[name]] = target
            continue
        if not name.startswith("model.layers."):
            raise ValueError(f"Unknown EKA parameter {name}")
        _, _, index, field = name.split(".", 3)
        kind = config.hybrid_override_pattern[int(index)]
        for suffix, view in _layer_views(config, kind, field, target):
            key = f"model.decoder.layers.{index}.{suffix}"
            if key in views:
                raise ValueError(f"Duplicate destination for {key}")
            views[key] = view
    return views


def _mtp_names(keys: Mapping[str, torch.Tensor], pattern: str) -> set[str]:
    # The unserved MTP block combines an attention layer and a routed layer.
    names = {
        f"mtp.layers.0.{name}.weight" for name in ("eh_proj", "enorm", "hnorm", "final_layernorm")
    }
    for kind in ("*", "E"):
        if kind in pattern:
            prefix = f"model.decoder.layers.{pattern.index(kind)}."
            names.update(
                "mtp.layers.0.transformer_layer." + key.removeprefix(prefix)
                for key in keys
                if key.startswith(prefix)
            )
    return names


@torch.no_grad()
def load_eka_weights(
    model: "ModelingV2Eka1Bf16Sm90Tp1", weights: Mapping[str, torch.Tensor]
) -> None:
    """Copy checkpoint tensors into the preallocated model without a second GPU copy."""
    views = _weight_views(model)
    missing = views.keys() - weights.keys()
    extra = weights.keys() - views.keys()
    if extra:
        extra -= _mtp_names(views, eka_config(model.model_config).hybrid_override_pattern)
    if missing or extra:
        raise ValueError(
            f"EKA checkpoint mismatch. Missing {sorted(missing)}, unexpected {sorted(extra)}"
        )
    for key, target in views.items():
        source = weights[key]
        is_log = key.endswith(".mixer.A_log")
        bias = key.endswith(".router.e_score_correction_bias")
        dtype = torch.float32 if bias else torch.bfloat16
        if source.shape != target.shape or source.dtype != dtype:
            raise ValueError(
                f"{key} expected {target.shape} {dtype}, got {source.shape} {source.dtype}"
            )
        if target.dtype != (torch.float32 if is_log or bias else torch.bfloat16):
            raise ValueError(f"Wrong destination dtype for {key}: {target.dtype}")
        target.copy_(source)
        if is_log:
            # The reference exponentiates on the target device before the scan.
            target.exp_().neg_()
