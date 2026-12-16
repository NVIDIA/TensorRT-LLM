# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve DeepSeek-V4.1 image prompts with a vision tower and a text target.

Each target defines a composite that names its decoder in `llm_class`.
Routing selects that composite when the checkpoint has a vision tower and the encoder is on.

* The processor replaces each image placeholder with a span of image tokens and supplies patches.
* The base reuses embeddings from earlier chunks or the encoder cache.
  `DeepseekV41ImageTower` encodes the remaining images.
  The base replaces the current chunk's image token embeddings with the corresponding image features.
* The text target receives the raw token IDs and an image mask. Image tokens use the vision
  routing bias, skip the Engram delta and interrupt the following text's Engram n-grams.

Generation steps need no mask. With `disable_mm_encoder`, the text target refuses image prefill.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import zip_longest
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.multimodal import (
    MultimodalEncoderSpec,
    MultimodalModelForCausalLM,
)
from tensorrt_llm._torch.models.deepseek_v41_processor import image_item_record
from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs
from tensorrt_llm.inputs.multimodal import MultimodalParams, get_multimodal_item_metadata

from ..image_input import (  # noqa: F401 (re-exported to the targets)
    refuse_image_request,
    refuse_image_step,
)
from .encoder import DeepseekV41ImageEncoder, _field

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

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
    # Item selection slices every list, including the fields the encoder does not read.
    for name, values in image.items():
        if not isinstance(values, (list, tuple)):
            raise ValueError(
                f"DeepSeek-V4.1 image 0: {name} is {type(values).__name__}, expected a list or tuple"
            )
    count = len(image["pixel_values"])
    for name, values in image.items():
        if len(values) != count:
            raise ValueError(
                f"DeepSeek-V4.1 image {min(count, len(values))}: {name} length is {len(values)}, "
                f"expected {count} to match pixel_values"
            )
    return list(
        zip(*(image[key] for key in ("pixel_values", "image_grid_hw", "llm_grid_hw", "num_tokens")))
    )


class DeepseekV41ImageTower(nn.Module):
    """Encode all images of a tower call in one pass, with one attention segment per image."""

    multimodal_data_device_paths = ("image.pixel_values", "multimodal_embedding")
    # The cache key includes the media hash and the image token count.
    supports_encoder_cache = True
    supports_mm_encoder_item_scheduling = True

    def __init__(
        self,
        vision_config: PretrainedConfig | dict[str, Any],
        dtype: torch.dtype,
        *,
        text_hidden: int,
    ) -> None:
        super().__init__()
        self.encoder = DeepseekV41ImageEncoder(vision_config, text_hidden, dtype)
        # The widest image spans one line with two separators and one line break.
        # Each remaining token covers a square of ratio by ratio patches.
        self.max_call_tokens = self.encoder.ratio**2 * (
            _field(vision_config, "max_image_tokens", 1024) - 3
        )

    def load_weights(self, weights: Mapping[str, torch.Tensor]) -> None:
        self.encoder.load(weights, torch.device("cuda", torch.cuda.current_device()))

    def validate_request(self, request: LlmRequest) -> None:
        """Check the patch geometry, placeholder span and item record before scheduling the request."""
        data = request.py_multimodal_data or {}
        if data.get("image") is None:
            return
        images, ratio = _images(data), self.encoder.ratio
        patch_values = self.encoder.w["vision.patch_embed.proj.weight"].shape[1]
        for i, (pixels, (height, width), grid, length) in enumerate(images):
            prefix = f"DeepSeek-V4.1 image {i}"
            if height <= 0 or width <= 0:
                raise ValueError(
                    f"{prefix}: image_grid_hw is {height}x{width}, expected positive dimensions"
                )
            if pixels.ndim < 2 or pixels.shape[0] != height * width:
                raise ValueError(
                    f"{prefix}: pixel_values has shape {tuple(pixels.shape)}, "
                    f"expected {height * width} patches for image_grid_hw {height}x{width}"
                )
            values = math.prod(pixels.shape[1:])
            if values != patch_values:
                raise ValueError(
                    f"{prefix}: pixel_values has {values} values per patch, expected {patch_values}"
                )
            merged = (math.ceil(height / ratio), math.ceil(width / ratio))
            if tuple(grid) != merged:
                raise ValueError(f"{prefix}: llm_grid_hw is {grid}, expected {merged}")
            span = merged[0] * (merged[1] + 1) + 2
            if length != span:
                raise ValueError(f"{prefix}: num_tokens is {length}, expected {span}")

        record = get_multimodal_item_metadata(data)
        if record is None or record.output_embedding_lengths is None:
            return  # The shared admission check requires the record and output lengths.
        expected = image_item_record(data["image"])
        for name in ("item_refs", "encoder_token_lengths", "output_embedding_lengths"):
            actual, required = getattr(record, name), getattr(expected, name)
            if actual != required:
                for i, (got, want) in enumerate(zip_longest(actual or (), required)):
                    if got != want:
                        raise ValueError(
                            f"DeepSeek-V4.1 image {i}: {name} is {got}, expected {want}"
                        )
        if record.input_partitions != expected.input_partitions:
            raise ValueError(
                f"DeepSeek-V4.1 images 0 to {len(images) - 1}: input_partitions is "
                f"{record.input_partitions}, expected {expected.input_partitions}"
            )

    def build_batched_input(self, params: Sequence[MultimodalParams]) -> dict[str, Any]:
        """The images of `params`, request after request, image after image (stock's order)."""
        return {"images": [image for param in params for image in _images(param.multimodal_data)]}

    def forward(self, images: Sequence[_Image]) -> torch.Tensor:
        """Return one span per image in input order."""
        if not images:
            raise ValueError("No images supplied to DeepSeek-V4.1 encoder")
        encoder = self.encoder
        device = encoder.w["image_start"].device
        inputs = [
            (pixels.to(device=device, dtype=encoder.dtype), *map(int, (*grid, *llm_grid, length)))
            for pixels, grid, llm_grid, length in images
        ]
        return encoder(*inputs[0]) if len(inputs) == 1 else encoder.forward_batch(inputs)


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
