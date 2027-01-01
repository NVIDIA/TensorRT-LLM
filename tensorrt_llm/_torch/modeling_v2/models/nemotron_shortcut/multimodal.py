# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose the Shortcut text decoder with its Pixtral vision tower."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.multimodal import (
    MultimodalEncoderSpec,
    MultimodalModelForCausalLM,
)
from tensorrt_llm.inputs.multimodal import validate_multimodal_output_lengths
from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES
from tensorrt_llm.inputs.registry import register_input_processor

from .input_processor import PLACEHOLDER_METADATA, ShortcutInputProcessor, load_vision_normalization
from .vision import _PROJECTOR_PREFIX, _VIDEO_PATCH_PREFIX, _VISION_PREFIX, ShortcutVisionFrontend

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs


@register_input_processor(
    ShortcutInputProcessor, NemotronShortcutConfig.model_type, PLACEHOLDER_METADATA
)
class ShortcutMultimodalModel(MultimodalModelForCausalLM):
    supports_multimodal_breakable_cuda_graph = True
    supports_mm_encoder_data_parallel = True
    mm_encoder_specs = {
        "vision": MultimodalEncoderSpec(
            ShortcutVisionFrontend,
            (_VISION_PREFIX, _PROJECTOR_PREFIX, _VIDEO_PATCH_PREFIX),
            ("image", "video"),
        )
    }

    def __init__(self, model_config: ModelConfig) -> None:
        mm_config = model_config.multimodal_config
        mapping = getattr(model_config, "mapping", None)
        if (
            not model_config.disable_mm_encoder
            and mm_config is not None
            and mm_config.encoder_data_parallel_size is not None
            and mapping is not None
            and mm_config.encoder_data_parallel_size != mapping.tp_size
        ):
            raise ValueError(
                "ShortcutVisionFrontend is replicated and requires "
                "encoder_data_parallel_size == tensor_parallel_size."
            )
        cfg = model_config.pretrained_config
        checkpoint_dir = getattr(cfg, "_name_or_path", None)
        if isinstance(cfg, NemotronShortcutConfig):
            text, media = cfg.text_config, cfg
        else:
            text = cfg
            media = cfg.get_media_config() if hasattr(cfg, "get_media_config") else None
        checkpoint_dir = checkpoint_dir or getattr(text, "_name_or_path", None)
        self._image_token_ids = (
            torch.tensor([media.image_token_id], dtype=torch.int, device="cpu")
            if media is not None
            else None
        )
        is_first_pp = True if mapping is None else mapping.is_first_pp_rank()
        if media is not None:
            model_config.pretrained_config = PretrainedConfig(
                text_config=text, vision_config=media if is_first_pp else None
            )
        super().__init__(model_config)
        if "vision" in self.mm_encoders:
            vision = self.mm_encoders["vision"]
            if hasattr(vision, "set_text_embedding"):
                vision.set_text_embedding(self.text_embedding_layer)
            vision._vision_gpu_normalize = bool(
                mm_config is not None and mm_config.vision_gpu_normalize
            )
            if vision._vision_gpu_normalize and checkpoint_dir:
                vision._vision_normalization = load_vision_normalization(checkpoint_dir)

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        return cls.llm_class.requires_kv_cache_manager_v2(pretrained_config)

    @classmethod
    def get_model_defaults(cls, llm_args: Any) -> dict[str, Any]:
        return cls.llm_class.get_model_defaults(llm_args)

    @property
    def embedding_dim(self) -> int:
        return self.llm.model.hidden

    @property
    def multimodal_token_ids(self) -> torch.Tensor | None:
        return (
            self._image_token_ids
            if self._image_token_ids is not None
            else super().multimodal_token_ids
        )

    @property
    def lora_owner(self) -> Any:
        return replace(self.llm.lora_owner, module_path=f"llm.{self.llm.lora_owner.module_path}")

    def select_multimodal_params(
        self, multimodal_params: Sequence[Any], num_context_requests: int
    ) -> Sequence[Any]:
        if not getattr(self.llm.model, "is_first_pp", True):
            return []
        return super().select_multimodal_params(multimodal_params, num_context_requests)

    def validate_request(self, request: Any) -> None:
        if getattr(self.llm.model, "is_first_pp", True) or self.model_config.disable_mm_encoder:
            super().validate_request(request)
            return
        # Non-first PP stages omit local encoders; check token IDs and declared modalities.
        num_embeddings = self.llm.lm_head.num_embeddings
        token_bound = request.py_prompt_token_bound
        if token_bound is not None:
            if token_bound >= num_embeddings:
                raise ValueError("Token ID out of range")
        elif not request.check_token_id_range(num_embeddings):
            raise ValueError("Token ID out of range")
        if request.is_generation_only_request:
            return
        if request.py_multimodal_data:
            media = {m for m in MEDIA_MODALITIES if request.py_multimodal_data.get(m) is not None}
            for spec in self.mm_encoder_specs.values():
                media.difference_update(spec.modalities)
            if media:
                raise ValueError(f"No local multimodal encoder supports {sorted(media)}")

    def validate_multimodal_request_data(self, mm_data: dict) -> None:
        super().validate_multimodal_request_data(mm_data)
        if getattr(self.llm.model, "is_first_pp", True) or self.model_config.disable_mm_encoder:
            return
        # Repeat stage 0's per-item length check for declared modalities without local towers.
        if mm_data.get("multimodal_embedding") is None and any(
            mm_data.get(modality) is not None
            for spec in self.mm_encoder_specs.values()
            for modality in spec.modalities
        ):
            validate_multimodal_output_lengths(mm_data)

    def get_language_model_extra_forward_kwargs(
        self, *, raw_input_ids: torch.Tensor | None, mm_inputs: PreparedLlmInputs, **kwargs: Any
    ) -> dict[str, Any]:
        return {"raw_input_ids": raw_input_ids} if mm_inputs.inputs_embeds is not None else {}

    def set_guided_decoder(self, guided_decoder: Any) -> bool:
        return self.llm.set_guided_decoder(guided_decoder)

    @property
    def samples_from_vocab_shards(self) -> bool:
        return self.llm.samples_from_vocab_shards

    @property
    def samples_greedy_from_vocab_shards(self) -> bool:
        return self.llm.samples_greedy_from_vocab_shards

    @property
    def requires_adp_capture_key_agreement(self) -> bool:
        return self.llm.requires_adp_capture_key_agreement
