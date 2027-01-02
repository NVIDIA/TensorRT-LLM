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
"""Composite multimodal shell pairing Mistral 5 Flash decoder and Pixtral vision tower."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.multimodal import (
    MultimodalEncoderSpec,
    MultimodalModelForCausalLM,
)
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.inputs.registry import register_input_processor, support_multimodal_disaggregated

from .input_processor import PLACEHOLDER_METADATA, Mistral5FlashInputProcessor
from .vision import VISION_WEIGHT_PREFIXES, Mistral5FlashVisionFrontend

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs


@support_multimodal_disaggregated
@register_input_processor(
    Mistral5FlashInputProcessor,
    Mistral5FlashConfig.model_type,
    PLACEHOLDER_METADATA,
)
class Mistral5FlashMultimodalModel(MultimodalModelForCausalLM):
    """V2 multimodal composite combining the language decoder with Pixtral vision."""

    mm_encoder_specs = {
        "vision": MultimodalEncoderSpec(
            Mistral5FlashVisionFrontend,
            VISION_WEIGHT_PREFIXES,
            ("image",),
        )
    }

    def __init__(self, model_config: ModelConfig) -> None:
        cfg = model_config.pretrained_config
        image_token_id = getattr(cfg, "image_token_id", None)
        self._image_token_ids = (
            torch.tensor([int(image_token_id)], dtype=torch.int, device="cpu")
            if image_token_id is not None
            else None
        )
        super().__init__(model_config)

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

    def build_multimodal_encoder_input(
        self,
        param: MultimodalParams,
        local_item_indices: Sequence[int],
        modality: str | None = None,
    ) -> MultimodalParams:
        """Select miss-item image tensors and trim trailing batch padding."""
        selected = super().build_multimodal_encoder_input(param, local_item_indices, modality)
        image = selected.multimodal_data.get("image")
        if not isinstance(image, dict):
            return selected
        pixel_values = image.get("pixel_values")
        image_sizes = image.get("image_sizes")
        if (
            isinstance(pixel_values, torch.Tensor)
            and pixel_values.dim() >= 4
            and image_sizes is not None
            and len(image_sizes) > 0
        ):
            height = max(int(size[0]) for size in image_sizes)
            width = max(int(size[1]) for size in image_sizes)
            image["pixel_values"] = pixel_values[..., :height, :width]
        return selected

    def get_language_model_extra_forward_kwargs(
        self,
        *,
        raw_input_ids: torch.Tensor | None,
        mm_inputs: PreparedLlmInputs,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        return {"raw_input_ids": raw_input_ids} if mm_inputs.inputs_embeds is not None else {}

    def set_guided_decoder(self, guided_decoder: Any) -> bool:
        return self.llm.set_guided_decoder(guided_decoder)
