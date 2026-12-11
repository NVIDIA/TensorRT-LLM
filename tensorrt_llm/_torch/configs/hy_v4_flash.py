# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-tree configuration classes for Hy4-Flash (``hy_v4_flash``) checkpoints.

Provides :class:`HYV4FlashConfig` (composite VLM + bundled DFly2 metadata),
:class:`HYV4FlashTextConfig` (42-layer hybrid Gated MLA + LatentMoE + iHC + Engram),
and :class:`HYV4VLVisionConfig` (27-layer SigLIP2-like vision tower + RMSNorm/MLP adapter)
so ``AutoConfig.from_pretrained`` and ``load_pretrained_config`` load published checkpoints
without requiring a newer ``transformers`` release or ``trust_remote_code``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from transformers.configuration_utils import PretrainedConfig

__all__ = [
    "HYV4FlashConfig",
    "HYV4FlashTextConfig",
    "HYV4VLVisionConfig",
]


def _default_layer_types(num_hidden_layers: int) -> List[str]:
    return [
        "deepseek_sparse_attention"
        if layer_idx < 2 or (layer_idx - 1) % 4 == 0
        else "sliding_attention"
        for layer_idx in range(num_hidden_layers)
    ]


def _default_mlp_layer_types(num_hidden_layers: int) -> List[str]:
    if num_hidden_layers <= 0:
        return []
    return ["dense"] + ["sparse"] * (num_hidden_layers - 1)


def _default_rope_parameters() -> Dict[str, Dict[str, Any]]:
    return {
        "sliding_attention": {
            "mrope_interleaved": True,
            "mrope_section": [12, 10, 10],
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
        "deepseek_sparse_attention": {
            "mrope_interleaved": True,
            "mrope_section": [12, 10, 10],
            "rope_theta": 10000000.0,
            "rope_type": "default",
        },
    }


class HYV4VLVisionConfig(PretrainedConfig):
    """Vision encoder + RMSNorm/MLP spatial-merge projector sub-config for Hy4-Flash."""

    model_type = "hy_v4_vl_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        num_hidden_layers: int = 27,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 16,
        num_channels: int = 3,
        patch_size: int = 16,
        spatial_merge_size: int = 2,
        spatial_patch_size: int = 1,
        temporal_patch_size: int = 1,
        out_hidden_size: int = 3072,
        text_hidden_size: int = 3072,
        hidden_act: str = "gelu",
        rms_norm_eps: float = 1e-5,
        interpolate_mode: str = "bilinear",
        add_patchemb_bias: bool = True,
        min_image_size: int = 512,
        max_image_size: int = 2048,
        resize_resolution: int = 2048,
        anyres_vit_max_image_size: int = 2048,
        video_min_image_size: int = 256,
        video_max_image_size: int = 768,
        img_max_token_num: int = 4096,
        max_vit_seq_len: int = 16384,
        projector_type: str = "rmsnorm_mlp_adapter",
        attention_dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        **kwargs: Any,
    ) -> None:
        # Published checkpoints stamp vision_config.model_type = "hy_v4_flash".
        kwargs.pop("model_type", None)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.text_hidden_size = text_hidden_size
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.interpolate_mode = interpolate_mode
        self.add_patchemb_bias = add_patchemb_bias
        self.min_image_size = min_image_size
        self.max_image_size = max_image_size
        self.resize_resolution = resize_resolution
        self.anyres_vit_max_image_size = anyres_vit_max_image_size
        self.video_min_image_size = video_min_image_size
        self.video_max_image_size = video_max_image_size
        self.img_max_token_num = img_max_token_num
        self.max_vit_seq_len = max_vit_seq_len
        self.projector_type = projector_type
        self.attention_dropout = attention_dropout
        self.hidden_dropout = hidden_dropout
        super().__init__(**kwargs)


class HYV4FlashTextConfig(PretrainedConfig):
    """Language-model sub-config for Hy4-Flash (hybrid Gated MLA + LatentMoE + iHC + Engram)."""

    model_type = "hy_v4_flash_text"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 120832,
        hidden_size: int = 3072,
        intermediate_size: int = 13824,
        moe_intermediate_size: int = 1536,
        routed_expert_hidden_size: int = 1536,
        num_hidden_layers: int = 42,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 32,
        swa_num_attention_heads: int = 64,
        head_dim: int = 64,
        q_lora_rank: int = 1024,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 192,
        qk_rope_head_dim: int = 64,
        qk_head_dim: int = 256,
        v_head_dim: int = 256,
        swa_qk_nope_head_dim: int = 192,
        swa_qk_rope_head_dim: int = 64,
        swa_qk_head_dim: int = 256,
        swa_v_head_dim: int = 256,
        hidden_act: str = "silu",
        max_position_embeddings: int = 1048576,
        initializer_range: float = 0.006,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        pad_token_id: Optional[int] = 120002,
        bos_token_id: Optional[int] = 120000,
        eos_token_id: Optional[Union[int, List[int]]] = 120025,
        tie_word_embeddings: bool = False,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        # Hybrid MLA + SWA + Compressed IndexPool
        use_mla: bool = True,
        use_dsa: bool = True,
        use_compressed_indexer: bool = True,
        gated_mla: bool = True,
        gating_type: str = "elementwise",
        qk_norm: bool = True,
        sandwich_norm: bool = True,
        learnable_sink: bool = True,
        learnable_sink_init: float = 0.0,
        sliding_window: int = 512,
        window_size: Optional[List[int]] = None,
        layer_types: Optional[List[str]] = None,
        swa_pattern: Optional[List[int]] = None,
        mlp_layer_types: Optional[List[str]] = None,
        rope_parameters: Optional[Dict[str, Any]] = None,
        index_topk: int = 2048,
        index_head_dim: int = 128,
        index_n_heads: int = 16,
        compressed_indexer_compress_ratio: int = 4,
        compressed_indexer_group_topk: int = 512,
        compressed_indexer_candidate_topk: int = 2048,
        compressed_indexer_head_dim: int = 128,
        compressed_indexer_num_attention_heads: int = 16,
        compressed_indexer_key_pooling: str = "gated",
        # LatentMoE
        first_k_dense_replace: int = 1,
        n_routed_experts: int = 512,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 16,
        routed_scaling_factor: float = 3.998,
        norm_topk_prob: bool = True,
        n_group: int = 1,
        topk_group: int = 1,
        moe_router_enable_expert_bias: bool = True,
        moe_router_use_sigmoid: bool = True,
        swiglu_limit: float = 10.0,
        # iHC
        enable_ihc: bool = True,
        hc_mult: int = 4,
        hc_magnitude: float = 2.0,
        hc_eps: float = 1e-6,
        # LM head precision
        enable_lm_head_fp32: bool = True,
        # Engram
        engram_layer_ids: Optional[List[int]] = None,
        engram_max_ngram_size: int = 3,
        engram_n_embed_per_ngram: int = 768,
        engram_n_head_per_ngram: int = 8,
        engram_pad_id: int = 120002,
        engram_seed: int = 0,
        engram_fp8_embedding: bool = True,
        engram_layer_head_vocab_sizes: Optional[Dict[str, List[List[int]]]] = None,
        engram_vocab_size: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> None:
        # Published checkpoints stamp text_config.model_type = "hy_v4_flash".
        kwargs.pop("model_type", None)
        # Keep rope_parameters out of PretrainedConfig's generic rope standardization,
        # which rejects custom layer_type keys like "deepseek_sparse_attention".
        rope_params = (
            dict(rope_parameters) if rope_parameters is not None else _default_rope_parameters()
        )
        kwargs.pop("rope_scaling", None)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.routed_expert_hidden_size = routed_expert_hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.swa_num_attention_heads = swa_num_attention_heads
        self.head_dim = head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = v_head_dim
        self.swa_qk_nope_head_dim = swa_qk_nope_head_dim
        self.swa_qk_rope_head_dim = swa_qk_rope_head_dim
        self.swa_qk_head_dim = swa_qk_head_dim
        self.swa_v_head_dim = swa_v_head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        self.use_mla = use_mla
        self.use_dsa = use_dsa
        self.use_compressed_indexer = use_compressed_indexer
        self.gated_mla = gated_mla
        self.gating_type = gating_type
        self.qk_norm = qk_norm
        self.sandwich_norm = sandwich_norm
        self.learnable_sink = learnable_sink
        self.learnable_sink_init = learnable_sink_init
        self.sliding_window = sliding_window
        self.window_size = list(window_size) if window_size is not None else [sliding_window - 1, 0]
        resolved_layer_types = (
            list(layer_types)
            if layer_types is not None
            else _default_layer_types(num_hidden_layers)
        )
        self.swa_pattern = (
            list(swa_pattern)
            if swa_pattern is not None
            else [1 if "sliding" in lt.lower() else 0 for lt in resolved_layer_types]
        )
        self.mlp_layer_types = (
            list(mlp_layer_types)
            if mlp_layer_types is not None
            else _default_mlp_layer_types(num_hidden_layers)
        )
        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        self.compressed_indexer_compress_ratio = compressed_indexer_compress_ratio
        self.compressed_indexer_group_topk = compressed_indexer_group_topk
        self.compressed_indexer_candidate_topk = compressed_indexer_candidate_topk
        self.compressed_indexer_head_dim = compressed_indexer_head_dim
        self.compressed_indexer_num_attention_heads = compressed_indexer_num_attention_heads
        self.compressed_indexer_key_pooling = compressed_indexer_key_pooling

        self.first_k_dense_replace = first_k_dense_replace
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.norm_topk_prob = norm_topk_prob
        self.n_group = n_group
        self.topk_group = topk_group
        self.moe_router_enable_expert_bias = moe_router_enable_expert_bias
        self.moe_router_use_sigmoid = moe_router_use_sigmoid
        self.swiglu_limit = swiglu_limit

        self.enable_ihc = enable_ihc
        self.hc_mult = hc_mult
        self.hc_magnitude = hc_magnitude
        self.hc_eps = hc_eps
        self.enable_lm_head_fp32 = enable_lm_head_fp32

        self.engram_layer_ids = list(engram_layer_ids) if engram_layer_ids is not None else []
        self.engram_max_ngram_size = engram_max_ngram_size
        self.engram_n_embed_per_ngram = engram_n_embed_per_ngram
        self.engram_n_head_per_ngram = engram_n_head_per_ngram
        self.engram_pad_id = engram_pad_id
        self.engram_seed = engram_seed
        self.engram_fp8_embedding = engram_fp8_embedding
        self.engram_layer_head_vocab_sizes = (
            dict(engram_layer_head_vocab_sizes)
            if engram_layer_head_vocab_sizes is not None
            else None
        )
        self.engram_vocab_size = list(engram_vocab_size) if engram_vocab_size is not None else None
        self.rope_scaling = None

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.layer_types = resolved_layer_types
        self.rope_parameters = rope_params

    def validate_layer_type(self) -> None:
        allowed = {
            "deepseek_sparse_attention",
            "indexed_attention",
            "sliding_attention",
            "full_attention",
        }
        layer_types = getattr(self, "layer_types", None)
        if layer_types is not None and any(lt not in allowed for lt in layer_types):
            raise ValueError(
                f"HYV4FlashTextConfig layer_types must be in {sorted(allowed)}, got {layer_types}"
            )

    @property
    def num_local_experts(self) -> int:
        return self.n_routed_experts


class HYV4FlashConfig(PretrainedConfig):
    """Composite config for ``HYV4FlashForConditionalGeneration`` checkpoints.

    Nests :class:`HYV4FlashTextConfig` and :class:`HYV4VLVisionConfig`, preserves top-level
    multimodal token IDs and bundled DFly2 metadata, synchronizes ``quantization_config``
    between top level and ``text_config``, and forwards public text attributes so generic
    TRT-LLM helpers (``is_mla``, ``get_layer_attention_window``, ``resolve_vocab_size``,
    ``ModelConfig``) work seamlessly.
    """

    model_type = "hy_v4_flash"
    keys_to_ignore_at_inference = ["past_key_values"]
    sub_configs = {
        "text_config": HYV4FlashTextConfig,
        "vision_config": HYV4VLVisionConfig,
    }

    def __init__(
        self,
        text_config: Optional[Union[Dict[str, Any], HYV4FlashTextConfig]] = None,
        vision_config: Optional[Union[Dict[str, Any], HYV4VLVisionConfig]] = None,
        image_token_id: int = 120120,
        video_token_id: int = 120124,
        image_start_token_id: int = 120118,
        image_end_token_id: int = 120119,
        image_newline_token_id: int = 120121,
        video_start_token_id: int = 120122,
        video_end_token_id: int = 120123,
        vision_start_token_id: int = 120118,
        spatial_merge_size: int = 2,
        tie_word_embeddings: bool = False,
        dfly_mtp_fusion: Optional[str] = None,
        dfly_target_index_topk: Optional[int] = None,
        dfly_context_local_window: Optional[int] = None,
        dfly_enable_hidden_correction: Optional[bool] = None,
        dfly_num_hidden_layers: Optional[int] = None,
        dfly_mask_token_id: Optional[int] = None,
        dfly_target_index_layer: Optional[List[int]] = None,
        dfly_target_kv_layers: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

        top_quant = getattr(self, "quantization_config", None)
        if text_config is None:
            text_obj = HYV4FlashTextConfig()
        elif isinstance(text_config, dict):
            text_dict = dict(text_config)
            if top_quant is not None:
                text_dict.setdefault("quantization_config", top_quant)
            text_obj = HYV4FlashTextConfig(**text_dict)
        else:
            text_obj = text_config

        text_quant = getattr(text_obj, "quantization_config", None)
        if top_quant is None and text_quant is not None:
            self.quantization_config = (
                dict(text_quant) if isinstance(text_quant, dict) else text_quant
            )
        elif top_quant is not None and text_quant is None:
            text_obj.quantization_config = (
                dict(top_quant) if isinstance(top_quant, dict) else top_quant
            )

        if vision_config is None:
            vision_obj = HYV4VLVisionConfig()
        elif isinstance(vision_config, dict):
            vision_dict = dict(vision_config)
            if vision_dict.get("model_type") == self.model_type:
                vision_dict["model_type"] = HYV4VLVisionConfig.model_type
            vision_obj = HYV4VLVisionConfig(**vision_dict)
        else:
            vision_obj = vision_config

        self.text_config = text_obj
        self.vision_config = vision_obj
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.image_newline_token_id = image_newline_token_id
        self.video_start_token_id = video_start_token_id
        self.video_end_token_id = video_end_token_id
        self.vision_start_token_id = vision_start_token_id
        self.spatial_merge_size = spatial_merge_size

        self.dfly_mtp_fusion = dfly_mtp_fusion
        self.dfly_target_index_topk = dfly_target_index_topk
        self.dfly_context_local_window = dfly_context_local_window
        self.dfly_enable_hidden_correction = dfly_enable_hidden_correction
        self.dfly_num_hidden_layers = dfly_num_hidden_layers
        self.dfly_mask_token_id = dfly_mask_token_id
        self.dfly_target_index_layer = (
            list(dfly_target_index_layer) if dfly_target_index_layer is not None else None
        )
        self.dfly_target_kv_layers = (
            list(dfly_target_kv_layers) if dfly_target_kv_layers is not None else None
        )

    def get_text_config(self, decoder: bool = False) -> PretrainedConfig:
        del decoder
        text_config = self.__dict__.get("text_config")
        return text_config if text_config is not None else self

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_") and name not in ("text_config", "vision_config"):
            text_config = self.__dict__.get("text_config")
            if text_config is not None:
                return getattr(text_config, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
