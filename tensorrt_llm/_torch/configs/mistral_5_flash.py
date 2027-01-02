# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Checkpoint configuration for the Mistral 5 Flash architecture family."""

from __future__ import annotations

from typing import Any, Literal

from transformers.configuration_utils import PretrainedConfig

_MIXER_LAYER_TYPES = {
    "linear_attention": "linear_attention",
    "full_attention": "full_attention",
    "mlp": "dense",
    "shortcut_moe_attn": "full_attention",
    "shortcut_moe_gdp": "linear_attention",
}

_VALID_INDEX_SHARING_ROLES = frozenset({"full", "shared", "off"})

DEFAULT_HYBRID_LAYER_PATTERN = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
)


def fold_hybrid_layer_pattern(
    pattern: str,
) -> tuple[list[str], list[int]]:
    """Fold a sublayer pattern string into decoder blocks and checkpoint sublayer indices.

    Symbols:
    - ``M`` followed by ``E`` -> ``shortcut_moe_gdp`` (consumes both sublayers).
    - ``*`` followed by ``E`` -> ``shortcut_moe_attn`` (consumes both sublayers).
    - Standalone ``M`` -> ``linear_attention``.
    - Standalone ``*`` -> ``full_attention``.
    - ``-`` -> ``mlp``.

    Returns:
        ``(block_types, sublayer_indices)`` where ``sublayer_indices[block_idx]``
        gives the serialized checkpoint layer index under ``layers.{sublayer_idx}.*``.
    """
    if not pattern:
        raise ValueError("hybrid_layer_pattern must not be empty.")
    block_types: list[str] = []
    sublayer_indices: list[int] = []
    idx = 0
    total = len(pattern)
    while idx < total:
        symbol = pattern[idx]
        if symbol == "M":
            if idx + 1 < total and pattern[idx + 1] == "E":
                block_types.append("shortcut_moe_gdp")
                sublayer_indices.append(idx)
                idx += 2
            else:
                block_types.append("linear_attention")
                sublayer_indices.append(idx)
                idx += 1
        elif symbol == "*":
            if idx + 1 < total and pattern[idx + 1] == "E":
                block_types.append("shortcut_moe_attn")
                sublayer_indices.append(idx)
                idx += 2
            else:
                block_types.append("full_attention")
                sublayer_indices.append(idx)
                idx += 1
        elif symbol == "-":
            block_types.append("mlp")
            sublayer_indices.append(idx)
            idx += 1
        else:
            raise ValueError(
                f"Unexpected symbol {symbol!r} at sublayer {idx} of hybrid_layer_pattern."
            )
    return block_types, sublayer_indices


class Mistral5FlashVisionConfig(PretrainedConfig):
    """Pixtral vision tower and patch-merge projector configuration."""

    model_type = "mistral_5_flash_vision"

    def __init__(
        self,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        num_hidden_layers: int = 30,
        num_attention_heads: int = 16,
        head_dim: int | None = None,
        num_channels: int = 3,
        image_size: int = 1540,
        max_image_size: int | None = None,
        patch_size: int = 14,
        rope_theta: float = 10000.0,
        mm_projector_id: str = "patch_merge",
        spatial_merge_size: int = 2,
        add_pre_mm_projector_layer_norm: bool = True,
        adapter_bias: bool = False,
        projector_gelu_tanh_approximate: bool = True,
        image_token_id: int = 10,
        image_break_token_id: int = 12,
        image_end_token_id: int = 13,
        rms_norm_eps: float = 1e-5,
        **kwargs: Any,
    ) -> None:
        """Initialize Pixtral vision tower and patch-merge projector parameters.

        Key non-obvious fields: ``max_image_size`` defaults to ``image_size``,
        ``head_dim`` defaults to ``hidden_size // num_attention_heads``, and
        ``adapter_bias`` maps ``vision_encoder.adapter_bias`` (or
        ``multimodal.use_mlp_bias``) in ``params.json``.
        """
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.head_dim = (
            int(head_dim) if head_dim is not None else self.hidden_size // self.num_attention_heads
        )
        self.num_channels = int(num_channels)
        self.max_image_size = int(max_image_size if max_image_size is not None else image_size)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.rope_theta = float(rope_theta)
        self.mm_projector_id = str(mm_projector_id)
        self.spatial_merge_size = int(spatial_merge_size)
        self.add_pre_mm_projector_layer_norm = bool(add_pre_mm_projector_layer_norm)
        self.adapter_bias = bool(adapter_bias)
        self.projector_gelu_tanh_approximate = bool(projector_gelu_tanh_approximate)
        self.image_token_id = int(image_token_id)
        self.image_break_token_id = int(image_break_token_id)
        self.image_end_token_id = int(image_end_token_id)
        self.rms_norm_eps = float(rms_norm_eps)
        super().__init__(**kwargs)


class Mistral5FlashConfig(PretrainedConfig):
    """Mistral 5 Flash hybrid decoder, MoE, DSA, MTP, and vision configuration."""

    model_type = "mistral_5_flash"
    causal_lm_architecture = "Mistral5FlashForCausalLM"
    conditional_generation_architecture = "Mistral5FlashForConditionalGeneration"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 5632,
        intermediate_size: int = 22528,
        num_hidden_layers: int | None = None,
        n_sublayers: int | None = None,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-5,
        max_position_embeddings: int = 1048576,
        tie_word_embeddings: bool = False,
        nope: bool = True,
        mlp_hidden_act: str = "relu2",
        activation_clamp_value: float = 16.0,
        unemb_logits_in_fp32: bool = True,
        residual_in_fp32: bool = True,
        hybrid_layer_pattern: str = DEFAULT_HYBRID_LAYER_PATTERN,
        block_types: list[str] | None = None,
        layer_types: list[str] | None = None,
        sublayer_indices: list[int] | None = None,
        # GDP linear attention
        gdp_num_heads: int = 40,
        gdp_num_groups: int = 40,
        gdp_num_householder: int = 3,
        gdp_head_dim: int = 64,
        gdp_key_head_dim: int = 128,
        gdp_conv_kernel: int = 4,
        gdp_norm_eps: float = 1e-5,
        gdp_g_clamp_value: float = 20.0,
        gdp_output_gate: str = "mamba2",
        # Wide residual
        wide_residual_num_streams: int = 3,
        wide_residual_wide_embedding: bool = False,
        wide_residual_learned_retention: bool = True,
        wide_residual_retention_max_forget: float = 0.1,
        # DSA sparse MQA and FP8 indexer
        index_topk: int | None = 2048,
        index_n_heads: int = 8,
        index_head_dim: int = 128,
        index_rope_head_dim: int = 0,
        indexer_match_nope: bool = True,
        indexer_ssmax_scaling: bool = False,
        indexer_norm_eps: float = 1e-6,
        dsa_fp8_indexer: bool = True,
        dsa_fp8_kv_cache: bool = True,
        index_sharing: list[str] | None = None,
        # Latent shortcut MoE
        n_routed_experts: int = 512,
        num_experts_per_tok: int = 10,
        n_group: int = 1,
        topk_group: int = 1,
        routed_scaling_factor: float = 3.16,
        moe_intermediate_size: int = 7168,
        n_shared_experts: int = 1,
        moe_shared_expert_intermediate_size: int = 7168,
        moe_latent_size: int = 1536,
        moe_use_norm_before_up_proj: bool = True,
        moe_shortcut_pos1: bool = True,
        moe_shortcut_post_norm: bool = False,
        moe_experts_fake_quant: str | None = "mxfp4",
        moe_renorm_strategy: str = "NORMALIZED_SIGMOID",
        use_load_balancing_bias: bool = True,
        moe_router_bias_space: Literal["score", "logit"] = "logit",
        mxfp4_routed_experts: bool = True,
        # Multi-token prediction
        mtp_num_hidden_layers: int = 1,
        num_nextn_predict_layers: int = 3,
        mtp_use_repeated_layer: bool = True,
        mtp_norm_strategy: str = "megatron",
        mtp_target_activation_layers: str = "-1",
        mtp_is_moe: bool = True,
        mtp_nope: bool = True,
        moe_shortcut_disable_mtp: bool = True,
        mtp_dsa_config: dict[str, Any] | None = None,
        # Vision subconfig
        vision_config: Mistral5FlashVisionConfig | dict[str, Any] | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize a Mistral 5 Flash configuration.

        Key non-obvious parameters adapted from Mistral-native ``params.json``:
        - ``hybrid_layer_pattern`` / ``n_sublayers``: Unfolded sublayer string and count
          (``n_layers``); ``block_types``, ``layer_types``, and ``sublayer_indices``
          (mapping each folded block to its ``layers.<idx>.*`` checkpoint prefix) are
          derived from it and validated if passed explicitly.
        - ``gdp_g_clamp_value``: Positive log-decay clamp magnitude (``abs(lower_bound)``).
        - ``index_sharing``: Per-block DSA indexer role (``"full"``, ``"shared"``, or
          ``"off"``); non-``"off"`` roles require a ``full_attention`` block and positive
          ``index_topk``.
        - ``moe_router_bias_space``: Domain where router bias is added (``"score"`` or
          ``"logit"``).
        - ``mxfp4_routed_experts``: Derived from ``converted.PackMxfp4RoutedExperts``;
          True only when routed expert weights are packed as MXFP4.
        - ``num_nextn_predict_layers``: MTP speculative prediction depth (``mtp.depth``).
        """
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.max_position_embeddings = int(max_position_embeddings)
        self.nope = bool(nope)
        self.mlp_hidden_act = str(mlp_hidden_act)
        self.activation_clamp_value = float(activation_clamp_value)
        self.unemb_logits_in_fp32 = bool(unemb_logits_in_fp32)
        self.residual_in_fp32 = bool(residual_in_fp32)
        self.use_cache = bool(use_cache)

        self.hybrid_layer_pattern = str(hybrid_layer_pattern)
        folded_blocks, folded_sublayers = fold_hybrid_layer_pattern(self.hybrid_layer_pattern)
        expected_layer_types = [_MIXER_LAYER_TYPES[kind] for kind in folded_blocks]
        if block_types is not None and list(block_types) != folded_blocks:
            raise ValueError("block_types must match hybrid_layer_pattern.")
        if sublayer_indices is not None and [int(i) for i in sublayer_indices] != folded_sublayers:
            raise ValueError("sublayer_indices must match hybrid_layer_pattern.")
        if layer_types is not None and list(layer_types) != expected_layer_types:
            raise ValueError("layer_types must match hybrid_layer_pattern.")
        if n_sublayers is not None and int(n_sublayers) != len(self.hybrid_layer_pattern):
            raise ValueError(
                f"n_sublayers ({int(n_sublayers)}) must match hybrid_layer_pattern length "
                f"({len(self.hybrid_layer_pattern)})."
            )
        self.block_types = folded_blocks
        self.sublayer_indices = folded_sublayers
        self.layer_types = expected_layer_types
        self.num_hidden_layers = (
            int(num_hidden_layers) if num_hidden_layers is not None else len(self.block_types)
        )
        if self.num_hidden_layers != len(self.block_types):
            raise ValueError(
                f"num_hidden_layers ({self.num_hidden_layers}) must match folded "
                f"block count ({len(self.block_types)})."
            )
        self.n_sublayers = len(self.hybrid_layer_pattern)

        # GDP parameters
        self.gdp_num_heads = int(gdp_num_heads)
        self.gdp_num_groups = int(gdp_num_groups)
        self.gdp_num_householder = int(gdp_num_householder)
        self.gdp_head_dim = int(gdp_head_dim)
        self.gdp_key_head_dim = int(gdp_key_head_dim)
        self.gdp_conv_kernel = int(gdp_conv_kernel)
        self.gdp_norm_eps = float(gdp_norm_eps)
        self.gdp_g_clamp_value = float(gdp_g_clamp_value)
        self.gdp_output_gate = str(gdp_output_gate)

        # Wide residual parameters
        self.wide_residual_num_streams = int(wide_residual_num_streams)
        self.wide_residual_wide_embedding = bool(wide_residual_wide_embedding)
        self.wide_residual_learned_retention = bool(wide_residual_learned_retention)
        self.wide_residual_retention_max_forget = float(wide_residual_retention_max_forget)

        # DSA sparse MQA and indexer parameters
        self.index_topk = int(index_topk) if index_topk is not None else None
        self.index_n_heads = int(index_n_heads)
        self.index_head_dim = int(index_head_dim)
        self.index_rope_head_dim = int(index_rope_head_dim)
        self.indexer_match_nope = bool(indexer_match_nope)
        self.indexer_ssmax_scaling = bool(indexer_ssmax_scaling)
        self.indexer_norm_eps = float(indexer_norm_eps)
        self.dsa_fp8_indexer = bool(dsa_fp8_indexer)
        self.dsa_fp8_kv_cache = bool(dsa_fp8_kv_cache)
        if index_sharing is not None:
            self.index_sharing = list(index_sharing)
        else:
            self.index_sharing = [
                "full" if lt == "full_attention" and self.index_topk is not None else "off"
                for lt in self.layer_types
            ]
        if len(self.index_sharing) != self.num_hidden_layers:
            raise ValueError(
                f"index_sharing length ({len(self.index_sharing)}) must match "
                f"num_hidden_layers ({self.num_hidden_layers})."
            )
        unknown_roles = sorted(set(self.index_sharing) - _VALID_INDEX_SHARING_ROLES)
        if unknown_roles:
            raise ValueError(
                f"index_sharing entries must be 'full', 'shared', or 'off'; got {unknown_roles}."
            )
        for block_idx, (lt, role) in enumerate(zip(self.layer_types, self.index_sharing)):
            if lt != "full_attention" and role != "off":
                raise ValueError(
                    f"index_sharing role {role!r} at block {block_idx} is only valid on "
                    f"full_attention blocks (got {lt!r})."
                )
            if self.index_topk is None and role != "off":
                raise ValueError(
                    f"index_sharing role {role!r} at block {block_idx} requires a positive "
                    "index_topk."
                )

        # Latent shortcut MoE parameters
        self.n_routed_experts = int(n_routed_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.n_shared_experts = int(n_shared_experts)
        self.moe_shared_expert_intermediate_size = int(moe_shared_expert_intermediate_size)
        self.moe_latent_size = int(moe_latent_size)
        self.moe_use_norm_before_up_proj = bool(moe_use_norm_before_up_proj)
        self.moe_shortcut_pos1 = bool(moe_shortcut_pos1)
        self.moe_shortcut_post_norm = bool(moe_shortcut_post_norm)
        self.moe_experts_fake_quant = moe_experts_fake_quant
        self.moe_renorm_strategy = str(moe_renorm_strategy)
        self.use_load_balancing_bias = bool(use_load_balancing_bias)
        self.moe_router_bias_space = str(moe_router_bias_space)
        self.mxfp4_routed_experts = bool(mxfp4_routed_experts)

        # MTP parameters
        self.mtp_num_hidden_layers = int(mtp_num_hidden_layers)
        self.num_nextn_predict_layers = int(num_nextn_predict_layers)
        self.mtp_use_repeated_layer = bool(mtp_use_repeated_layer)
        self.mtp_norm_strategy = str(mtp_norm_strategy)
        self.mtp_target_activation_layers = str(mtp_target_activation_layers)
        self.mtp_is_moe = bool(mtp_is_moe)
        self.mtp_nope = bool(mtp_nope)
        self.moe_shortcut_disable_mtp = bool(moe_shortcut_disable_mtp)
        self.mtp_dsa_config = dict(mtp_dsa_config) if mtp_dsa_config is not None else None

        # Vision subconfig
        if isinstance(vision_config, dict):
            self.vision_config: Mistral5FlashVisionConfig | None = (
                Mistral5FlashVisionConfig.from_dict(vision_config)
            )
        else:
            self.vision_config = vision_config

        if self.num_key_value_heads <= 0 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_key_value_heads must be positive and divide num_attention_heads.")
        if self.gdp_num_groups <= 0 or self.gdp_num_heads % self.gdp_num_groups:
            raise ValueError("gdp_num_groups must be positive and divide gdp_num_heads.")
        if not 0 < self.num_experts_per_tok <= self.n_routed_experts:
            raise ValueError("num_experts_per_tok must be between 1 and n_routed_experts.")
        if self.index_topk is not None and self.index_topk <= 0:
            raise ValueError("index_topk must be positive when set.")
        if self.gdp_g_clamp_value <= 0:
            raise ValueError("gdp_g_clamp_value must be positive.")
        if self.moe_router_bias_space not in ("score", "logit"):
            raise ValueError("moe_router_bias_space must be 'score' or 'logit'.")

        if "architectures" not in kwargs or kwargs["architectures"] is None:
            kwargs["architectures"] = [
                self.conditional_generation_architecture
                if self.vision_config is not None
                else self.causal_lm_architecture
            ]
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @property
    def gdp_conv_section_widths(self) -> list[int]:
        """Global GDP convolution section widths in ``(V, K, Q)`` layout."""
        value_width = self.gdp_num_heads * self.gdp_head_dim
        key_width = self.gdp_num_groups * self.gdp_key_head_dim
        return [value_width] * self.gdp_num_householder + [key_width] * (
            self.gdp_num_householder + 1
        )

    @property
    def gdp_conv_dim(self) -> int:
        """Total global GDP convolution channel width."""
        return sum(self.gdp_conv_section_widths)

    @property
    def has_vision(self) -> bool:
        """Return whether the checkpoint includes a Pixtral vision encoder."""
        return self.vision_config is not None

    @property
    def image_token_id(self) -> int | None:
        return self.vision_config.image_token_id if self.vision_config is not None else None

    @property
    def image_break_token_id(self) -> int | None:
        return self.vision_config.image_break_token_id if self.vision_config is not None else None

    @property
    def image_end_token_id(self) -> int | None:
        return self.vision_config.image_end_token_id if self.vision_config is not None else None
