# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve DeepSeek-V4.1 image prompts with a vision tower and a text target.

Each target defines a composite that names its decoder in `llm_class`.
Routing selects that composite when the checkpoint has a vision tower and the encoder is on.

* The processor replaces each image placeholder with a span of image tokens and supplies patches.
* The base reuses embeddings from earlier chunks or runs `DeepseekV41ImageTower`.
  It replaces the current chunk's image token embeddings with the corresponding image features.
* The text target receives the raw token IDs and an image mask. Image tokens use the vision
  routing bias, skip the Engram delta and interrupt the following text's Engram n-grams.

Generation steps need no mask. With `disable_mm_encoder`, the text target refuses image prefill.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.multimodal import (
    MultimodalEncoderSpec,
    MultimodalModelForCausalLM,
)
from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs
from tensorrt_llm.inputs.multimodal import MultimodalParams

from ..image_input import (  # noqa: F401 (re-exported to the targets)
    refuse_image_request,
    refuse_image_step,
)
from .encoder import DeepseekV41ImageEncoder

_Image = tuple[torch.Tensor, tuple[int, int], tuple[int, int], int]


def image_rows_mask(
    input_ids: torch.Tensor,
    mm_token_indices: Optional[torch.Tensor],
    image_token_id: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Mark image tokens with the executor's indices, or use the raw token IDs if absent."""
    if mm_token_indices is None:
        return input_ids.to(device) == image_token_id
    mask = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=device)
    if mm_token_indices.numel():
        mask[mm_token_indices.to(device=device, non_blocking=True).long()] = True
    return mask


def _images(data: dict[str, Any]) -> list[_Image]:
    """`(patches, patch grid, LLM grid, span length)` of each image in one request's payload."""
    image = data["image"]
    fields = [image[key] for key in ("pixel_values", "image_grid_hw", "llm_grid_hw", "num_tokens")]
    if len({len(field) for field in fields}) != 1:
        raise ValueError("DeepSeek-V4.1 image metadata lengths disagree")
    return list(zip(*fields))


class DeepseekV41ImageTower(nn.Module):
    """Encode each image in request order and return one span per image."""

    multimodal_data_device_paths = ("image.pixel_values", "multimodal_embedding")

    def __init__(
        self,
        vision_config: PretrainedConfig | dict[str, Any],
        dtype: torch.dtype,
        *,
        text_hidden: int,
    ) -> None:
        super().__init__()
        self.encoder = DeepseekV41ImageEncoder(vision_config, text_hidden, dtype)

    def load_weights(self, weights: Mapping[str, torch.Tensor]) -> None:
        self.encoder.load(weights, torch.device("cuda", torch.cuda.current_device()))

    def build_batched_input(self, params: Sequence[MultimodalParams]) -> dict[str, Any]:
        """The images of `params`, request after request, image after image (stock's order)."""
        return {"images": [image for param in params for image in _images(param.multimodal_data)]}

    def forward(self, images: Sequence[_Image]) -> torch.Tensor:
        """Return one span per image in input order."""
        if not images:
            raise ValueError("No images supplied to DeepSeek-V4.1 encoder")
        encoder = self.encoder
        device = encoder.w["image_start"].device
        spans = [
            encoder(
                pixels.to(device=device, dtype=encoder.dtype), *map(int, (*grid, *llm_grid, length))
            )
            for pixels, grid, llm_grid, length in images
        ]
        return spans[0] if len(spans) == 1 else torch.cat(spans)


class DeepseekV41ImageModel(MultimodalModelForCausalLM):
    """A text target (`llm_class`, the subclass sets it) behind the family's image encoder."""

    # The checkpoint's image keys: the vision transformer, the projector and the three separator embeddings.
    mm_encoder_specs = {
        "vision": MultimodalEncoderSpec(
            DeepseekV41ImageTower,
            ("vision.", "aligner.", "image_start", "image_newline", "image_end"),
            ("image",),
        )
    }

    def __init__(self, model_config: ModelConfig) -> None:
        # The base replaces the composite config with the text config.
        composite = model_config.pretrained_config
        super().__init__(model_config)
        assert composite is not None
        self.image_token_id = int(composite.image_token_id)
        # Enable the vision routing bias before the decoder loads its weights.
        self.llm.model.serve_images()

    def mm_encoder_kwargs(self, name: str) -> dict[str, Any]:
        # The projector maps to the text model's width, which the checkpoint's vision config does not carry.
        return {**super().mm_encoder_kwargs(name), "text_hidden": self.config.hidden_size}

    @property
    def model(self) -> nn.Module:
        """Expose the decoder core so the executor can read its CSA2 replay settings."""
        return self.llm.model

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        return torch.tensor([self.image_token_id], dtype=torch.int32, device="cpu")

    def get_language_model_extra_forward_kwargs(
        self,
        *,
        raw_input_ids: Optional[torch.Tensor],
        mm_inputs: PreparedLlmInputs,
        **forward_kwargs: Any,
    ) -> dict[str, Any]:
        """Give Engram and the draft model the raw token IDs. Mark image positions for the decoder."""
        embeds = mm_inputs.inputs_embeds
        if embeds is None:
            return {}
        if raw_input_ids is None or raw_input_ids.shape[0] != embeds.shape[0]:
            raise ValueError("DeepSeek-V4.1 image steps need one raw token id per input embedding")
        extra: dict[str, Any] = {"orig_input_ids": raw_input_ids}
        indices = forward_kwargs.get("mm_token_indices")
        if indices is None or indices.numel() > 0:
            extra["image_mask"] = image_rows_mask(
                raw_input_ids, indices, self.image_token_id, embeds.device
            )
        return extra
