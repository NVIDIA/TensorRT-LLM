# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hugging Face configuration for the EKA-1 hybrid decoder."""

from typing import Any

from transformers import PretrainedConfig

_LAYER_TYPES = {"M": "linear_attention", "E": "moe", "*": "full_attention"}


def _normalize_rope(params: dict[str, Any]) -> dict[str, Any]:
    result = dict(params)
    legacy = result.pop("type", None)
    if legacy is not None and result.setdefault("rope_type", legacy) != legacy:
        raise ValueError("EKA RoPE type and rope_type disagree")
    for key in ("factor", "beta_fast", "beta_slow"):
        if isinstance(result.get(key), int):
            result[key] = float(result[key])
    return result


class EkaV1Config(PretrainedConfig):
    """Keep the checkpoint layer order and expose the runtime's Mamba geometry."""

    model_type = "eka_v1"
    keys_to_ignore_at_inference = ["past_key_values"]
    pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"

    def __init__(
        self,
        *,
        num_hidden_layers: int = 52,
        hybrid_override_pattern: str = pattern,
        moe_layer_freq: list[int] | None = None,
        layer_types: list[str] | None = None,
        mamba_state_dim: int = 128,
        mamba_num_groups: int = 8,
        max_position_embeddings: int = 65536,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if (
            not hybrid_override_pattern
            or len(hybrid_override_pattern) != num_hidden_layers
            or set(hybrid_override_pattern).difference(_LAYER_TYPES)
        ):
            raise ValueError("EKA requires one M, E or * per decoder layer")
        self.num_hidden_layers = num_hidden_layers
        self.hybrid_override_pattern = hybrid_override_pattern
        self.layer_types = [_LAYER_TYPES[k] for k in hybrid_override_pattern]
        self.moe_layer_freq = [int(k == "E") for k in hybrid_override_pattern]
        if layer_types is not None:
            normalized = ["linear_attention" if name == "mamba" else name for name in layer_types]
            if normalized != self.layer_types:
                raise ValueError("layer_types disagrees with hybrid_override_pattern")
        if moe_layer_freq is not None and moe_layer_freq != self.moe_layer_freq:
            raise ValueError("moe_layer_freq disagrees with hybrid_override_pattern")

        self.mamba_state_dim = mamba_state_dim
        self.mamba_num_groups = mamba_num_groups
        if kwargs.pop("ssm_state_size", mamba_state_dim) != mamba_state_dim:
            raise ValueError("ssm_state_size disagrees with mamba_state_dim")
        if kwargs.pop("n_groups", mamba_num_groups) != mamba_num_groups:
            raise ValueError("n_groups disagrees with mamba_num_groups")
        self.conv_kernel = kwargs.pop("conv_kernel", kwargs.get("mamba_d_conv", 4))
        self.chunk_size = kwargs.pop("chunk_size", kwargs.get("mamba_chunk_size", 128))
        if kwargs.get("mamba_d_conv", self.conv_kernel) != self.conv_kernel:
            raise ValueError("conv_kernel disagrees with mamba_d_conv")
        if kwargs.get("mamba_chunk_size", self.chunk_size) != self.chunk_size:
            raise ValueError("chunk_size disagrees with mamba_chunk_size")
        if type(self.chunk_size) is not int or self.chunk_size < 1:
            raise ValueError("EKA Mamba chunk_size must be a positive integer")
        self.max_position_embeddings = max_position_embeddings
        self.rope_parameters = _normalize_rope(
            rope_parameters if rope_parameters is not None else rope_scaling or {}
        )
        if rope_parameters is not None and rope_scaling is not None:
            if self.rope_parameters != _normalize_rope(rope_scaling):
                raise ValueError("rope_scaling and rope_parameters disagree")
        kwargs.setdefault("enable_mamba", True)
        kwargs.setdefault("ep_size", 1)
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)

    @property
    def n_groups(self) -> int:
        return self.mamba_num_groups

    @property
    def ssm_state_size(self) -> int:
        return self.mamba_state_dim
