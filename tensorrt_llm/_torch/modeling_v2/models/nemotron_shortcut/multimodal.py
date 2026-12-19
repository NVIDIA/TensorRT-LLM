# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose the Shortcut text decoder with its Pixtral vision tower."""

from __future__ import annotations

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
from tensorrt_llm.inputs.registry import register_input_processor

from .input_processor import PLACEHOLDER_METADATA, ShortcutInputProcessor
from .vision import _PROJECTOR_PREFIX, _VISION_PREFIX, ShortcutVisionFrontend

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs


@register_input_processor(
    ShortcutInputProcessor, NemotronShortcutConfig.model_type, PLACEHOLDER_METADATA
)
class ShortcutMultimodalModel(MultimodalModelForCausalLM):
    mm_encoder_specs = {
        "vision": MultimodalEncoderSpec(
            ShortcutVisionFrontend, (_VISION_PREFIX, _PROJECTOR_PREFIX), ("image", "video")
        )
    }

    def __init__(self, model_config: ModelConfig) -> None:
        cfg = model_config.pretrained_config
        if isinstance(cfg, NemotronShortcutConfig):
            text, media = cfg.text_config, cfg
        else:
            text = cfg
            media = cfg.get_media_config() if hasattr(cfg, "get_media_config") else None
        self._image_token_ids = (
            torch.tensor([media.image_token_id], dtype=torch.int, device="cpu")
            if media is not None
            else None
        )
        if media is not None:
            model_config.pretrained_config = PretrainedConfig(text_config=text, vision_config=media)
        super().__init__(model_config)
        if "vision" in self.mm_encoders and hasattr(
            self.mm_encoders["vision"], "set_text_embedding"
        ):
            self.mm_encoders["vision"].set_text_embedding(self.text_embedding_layer)

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        return cls.llm_class.requires_kv_cache_manager_v2(pretrained_config)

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

    def get_language_model_extra_forward_kwargs(
        self, *, raw_input_ids: torch.Tensor | None, mm_inputs: PreparedLlmInputs, **kwargs: Any
    ) -> dict[str, Any]:
        return {"raw_input_ids": raw_input_ids} if mm_inputs.inputs_embeds is not None else {}

    def set_guided_decoder(self, guided_decoder: Any) -> bool:
        return self.llm.set_guided_decoder(guided_decoder)
