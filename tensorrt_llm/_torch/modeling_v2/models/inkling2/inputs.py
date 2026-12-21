# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2's input processor: prompts with images, for every target of the family.

The checkpoint's chat template writes one `<|unused_200054|>` per image part, between
`<|content_image|>` and `<|end_message|>`. The processor repeats it once per 40x40-pixel tile of
the image, row by row, and hands the tiles' pixels to the target's vision tower, which turns each
tile into the embedding row of its placeholder.

An image is never resized. It is padded at the bottom and right to whole tiles with -1 on the
0-255 scale, then normalized to [-1, 1] as `(x - 127.5) / 127.5`. An image that reaches the
processor with transparency is first composited onto a checkerboard of 8-pixel squares, grays 204
and 153. transformers 5.23's `Inkling2ImageProcessor` and `Inkling2Processor` do the same; the
pinned transformers has neither. This processor also refuses an image with a side over
`MAX_IMAGE_SIDE` pixels, which transformers' processor takes.

Only an LLM API caller can hand over an image with transparency, as a PIL image or an array with
an alpha channel. `trtllm-serve` loads each image through the shared loader
(`tensorrt_llm/inputs/media_io.py`), which pastes a transparent image onto white. The processor
then gets an image without transparency, so a served transparent image has other pixels than the
same image through the LLM API or through transformers' processor.

The payload, `multimodal_data["image"]`:

    pixel_values     [tiles, 40, 40, 3] bf16: each tile row-major with channels last, an
                     image's tiles row-major, the images in prompt order
    image_grid_thw   [images, 3] int64: (1, tile rows, tile columns) per image
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import PretrainedConfig, PreTrainedTokenizerBase

from tensorrt_llm.inputs.content_format import ContentFormat
from tensorrt_llm.inputs.data import TextPrompt
from tensorrt_llm.inputs.registry import (
    BaseMultimodalInputProcessor,
    ExtraProcessedInputs,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
)
from tensorrt_llm.inputs.tokenization import tokenize_prompt
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.tokenizer import TransformersTokenizer

from .config import MAX_IMAGE_SIDE

ARCHITECTURE = "Inkling2ForConditionalGeneration"
MODEL_TYPE = "inkling2"
#: One per image, where the chat template puts it; the processor repeats it once per tile.
IMAGE_PLACEHOLDER = "<|unused_200054|>"
#: Side of a tile in pixels: 2x2 of the vision tower's 20-pixel patches.
TILE = 40
#: The padding, on the 0-255 scale.
PAD_VALUE = -1.0
#: transformers' rescale by 1/255 and normalization by mean and std 0.5, fused: (x - 127.5) / 127.5.
NORM = 127.5
#: The channels an image can have: gray, RGB, and RGB with alpha.
CHANNELS = (1, 3, 4)
#: The checkerboard a transparent image is composited onto: square side and grays.
CHECKER = 8
CHECKER_GRAYS = (204, 153)

#: The chat template renders image parts itself (`ContentFormat.OPENAI`), so the placeholder map
#: names the token a prompt without the template carries per image.
PLACEHOLDERS = MultimodalPlaceholderMetadata(
    placeholder_map={"image": IMAGE_PLACEHOLDER},
    placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
    placeholders_separator="",
    content_format=ContentFormat.OPENAI,
)


def image_grid(height: int, width: int) -> tuple[int, int]:
    """Tile rows and columns of an image of `height` x `width` pixels."""
    return math.ceil(height / TILE), math.ceil(width / TILE)


def composite_on_checkerboard(rgba: torch.Tensor) -> torch.Tensor:
    """uint8 `[4, H, W]` over the checkerboard, as uint8 `[3, H, W]`, rounded to nearest."""
    height, width = rgba.shape[-2:]
    rows = torch.arange(height)[:, None] // CHECKER
    cols = torch.arange(width)[None, :] // CHECKER
    background = torch.where((rows + cols) % 2 == 0, CHECKER_GRAYS[0], CHECKER_GRAYS[1])
    rgba = rgba.to(torch.int32)
    alpha = rgba[3:4]
    return ((rgba[:3] * alpha + background * (255 - alpha) + 127) // 255).to(torch.uint8)


def to_rgb(image: Any) -> torch.Tensor:
    """An image as uint8 `[3, H, W]`.

    Takes a PIL image; a `[C, H, W]` tensor, uint8 or float in [0, 1] (the server's `pt` format,
    `k / 255` per pixel); or an `[H, W, C]` uint8 array. C is 1 (gray), 3, or 4 (with alpha,
    composited onto the checkerboard).

    The framework hashes a uint8 array and a uint8 tensor of one shape and content to the same
    key, and the two layouts read them as different images. So uint8 pixels whose shape is an
    image in both layouts are refused (`_refuse_both_layouts`)."""
    if isinstance(image, Image.Image):
        transparent = getattr(image, "has_transparency_data", None)
        if transparent is None:  # Pillow before 10.1
            transparent = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
        image = image.convert("RGBA" if transparent else "RGB")
        pixels = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1)
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3:
            raise ValueError(
                f"Inkling2: an image array must be uint8 [H, W, C]; got {image.dtype} "
                f"{list(image.shape)}"
            )
        _refuse_both_layouts(image.shape)
        pixels = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    elif isinstance(image, torch.Tensor):
        if image.dim() != 3:
            raise ValueError(
                f"Inkling2: an image tensor must be [C, H, W]; got {list(image.shape)}"
            )
        pixels = image.detach().cpu()
        if pixels.is_floating_point():
            pixels = (pixels.float() * 255).round().clamp(0, 255).to(torch.uint8)
        elif pixels.dtype != torch.uint8:
            raise ValueError(
                f"Inkling2: an image tensor must be uint8 or float; got {pixels.dtype}"
            )
        else:
            _refuse_both_layouts(pixels.shape)
    else:
        raise TypeError(
            f"Inkling2: an image must be a PIL image, a tensor or an array; got {type(image)}"
        )
    channels, height, width = pixels.shape
    if height == 0 or width == 0:
        raise ValueError(f"Inkling2: an image needs at least one pixel; got {height}x{width}")
    if channels == 4:
        return composite_on_checkerboard(pixels)
    if channels == 1:
        return pixels.expand(3, -1, -1).contiguous()
    if channels != 3:
        raise ValueError(f"Inkling2: an image has 1, 3 or 4 channels; got {channels}")
    return pixels.contiguous()


def _refuse_both_layouts(shape: Sequence[int]) -> None:
    """Refuse uint8 pixels whose shape is an image as `[H, W, C]` and as `[C, H, W]`."""
    if shape[0] in CHANNELS and shape[2] in CHANNELS:
        raise ValueError(
            f"Inkling2: uint8 pixels of shape {list(shape)} are an image as [H, W, C] and as "
            "[C, H, W]; send this image as a PIL image"
        )


def image_tiles(rgb: torch.Tensor) -> torch.Tensor:
    """uint8 `[3, H, W]` as its tiles' normalized pixels, `[rows * columns, 40, 40, 3]` bf16."""
    channels, height, width = rgb.shape
    rows, cols = image_grid(height, width)
    padded = torch.full((channels, rows * TILE, cols * TILE), PAD_VALUE, dtype=torch.float32)
    padded[:, :height, :width] = rgb
    pixels = (padded - NORM) / NORM
    tiles = pixels.reshape(channels, rows, TILE, cols, TILE).permute(1, 3, 2, 4, 0)
    return tiles.reshape(rows * cols, TILE, TILE, channels).to(torch.bfloat16)


def _has_image_dims(image: Any) -> bool:
    """True for a value with a type and a number of dimensions that `to_rgb` takes."""
    if isinstance(image, (np.ndarray, torch.Tensor)):
        return image.ndim == 3
    return isinstance(image, Image.Image)


def _image_size(image: Any) -> tuple[int, int]:
    """`(height, width)` in pixels, of an image `to_rgb` takes."""
    if isinstance(image, Image.Image):
        return image.height, image.width
    if isinstance(image, np.ndarray):
        return image.shape[0], image.shape[1]
    return image.shape[-2], image.shape[-1]


class Inkling2InputProcessor(BaseMultimodalInputProcessor):
    """Tokenizes a prompt and expands its image placeholders, one per tile; see the module
    docstring. Prompts arrive as text (rendered by the chat template) or as token ids, each with
    one `<|unused_200054|>` per image, in the order of `multi_modal_data["image"]`.

    The processor loads no tokenizer of its own. Without one, it takes prompts of token ids
    only, and a text prompt fails. The LLM passes none with `skip_tokenizer_init`, and so does
    every engine worker.

    Args:
        model_path: Checkpoint directory.
        config: The checkpoint's `Inkling2Config`.
        tokenizer: The tokenizer, or None.
        trust_remote_code: For the base class; this processor loads no checkpoint code.
    """

    supports_token_id_mm_expansion = True
    runs_without_gpu = True

    def __init__(
        self,
        model_path: str,
        config: PretrainedConfig,
        tokenizer: Optional[PreTrainedTokenizerBase],
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path, config, tokenizer, trust_remote_code, **kwargs)
        # The KV cache keys an image's tokens by the image's hash. A request whose images cannot
        # be hashed fails; it is never served without hashes, and hashing never turns off.
        self.multimodal_hashing_supported = True
        vision = config.vision_config
        tile = vision.native_patch_size * vision.adapter_merge_size
        if tile != TILE:
            raise ValueError(
                f"Inkling2: the vision config makes {tile}-pixel tiles "
                f"({vision.native_patch_size}-pixel patches, merged {vision.adapter_merge_size}x"
                f"{vision.adapter_merge_size}); this processor cuts {TILE}-pixel tiles"
            )
        self._image_token_id = int(config.image_token_id)
        if tokenizer is None:
            return
        hf_tokenizer = (
            tokenizer.tokenizer if isinstance(tokenizer, TransformersTokenizer) else tokenizer
        )
        token_id = hf_tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        if token_id != self._image_token_id:
            raise ValueError(
                f"Inkling2: the tokenizer maps {IMAGE_PLACEHOLDER} to {token_id}, the config's "
                f"image_token_id is {self._image_token_id}"
            )

    @property
    def config(self) -> PretrainedConfig:
        return self._config

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def tokenizer(self) -> Optional[PreTrainedTokenizerBase]:
        return self._tokenizer

    @property
    def processor(self) -> None:
        """No transformers processor: the pinned transformers has none for Inkling 2."""
        return None

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    def get_vocab_size(self) -> int:
        return int(self.config.text_config.vocab_size)

    def get_mm_token_ids(self) -> torch.Tensor:
        """The image placeholder, which is in the vocabulary."""
        return torch.tensor([self._image_token_id], dtype=torch.int32)

    def get_num_tokens_per_image(self, *, image: Any, **kwargs: Any) -> int:
        rows, cols = image_grid(*_image_size(image))
        return rows * cols

    def get_text_with_mm_placeholders(self, mm_counts: dict[str, int]) -> str:
        """One placeholder per image."""
        self._check_modalities(mm_counts)
        return IMAGE_PLACEHOLDER * mm_counts.get("image", 0)

    def expand_prompt_token_ids_for_mm(
        self,
        prompt_token_ids: Sequence[int],
        num_mm_tokens_per_placeholder: Sequence[int],
        *,
        hf_processor_mm_kwargs: Optional[dict[str, Any]] = None,
        mm_data: Optional[dict[str, Any]] = None,
    ) -> tuple[list[int], None]:
        """Each image placeholder repeated as many times as its image has tiles."""
        count = list(prompt_token_ids).count(self._image_token_id)
        if count != len(num_mm_tokens_per_placeholder):
            raise ValueError(
                f"Inkling2: the prompt holds {count} image placeholders ({IMAGE_PLACEHOLDER}) for "
                f"{len(num_mm_tokens_per_placeholder)} images"
            )
        tiles = iter(num_mm_tokens_per_placeholder)
        expanded: list[int] = []
        for token in prompt_token_ids:
            if token == self._image_token_id:
                expanded.extend([token] * next(tiles))
            else:
                expanded.append(token)
        return expanded, None

    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> tuple[list[int], Optional[ExtraProcessedInputs]]:
        if inputs.get("prompt") is None:
            return self.call_with_token_ids(inputs, sampling_params)
        token_ids = tokenize_prompt(
            self.tokenizer,
            inputs["prompt"],
            add_special_tokens=sampling_params.add_special_tokens if sampling_params else True,
            truncate_prompt_tokens=(
                sampling_params.truncate_prompt_tokens if sampling_params else None
            ),
        )
        return self._process(list(token_ids), inputs)

    def call_with_token_ids(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> tuple[list[int], Optional[ExtraProcessedInputs]]:
        return self._process(list(inputs["prompt_token_ids"]), inputs)

    @staticmethod
    def _check_modalities(mm_counts) -> None:
        others = sorted(modality for modality in mm_counts if modality != "image")
        if others:
            raise ValueError(f"Inkling2 takes images only; the request carries {others}")

    def _process(
        self, token_ids: list[int], inputs: TextPrompt
    ) -> tuple[list[int], Optional[ExtraProcessedInputs]]:
        mm_data = inputs.get("multi_modal_data") or {}
        self._check_modalities(mm_data)
        if inputs.get("mm_processor_kwargs"):
            raise ValueError(
                "Inkling2 takes no image processor options; got "
                f"{sorted(inputs['mm_processor_kwargs'])}"
            )
        # As the framework's hashing reads it: a list of images, or one image.
        images = mm_data.get("image", [])
        if not isinstance(images, list):
            images = [images]
        if not images:
            if self._image_token_id in token_ids:
                raise ValueError(
                    f"Inkling2: the prompt holds image placeholders ({IMAGE_PLACEHOLDER}) but the "
                    "request carries no image"
                )
            return token_ids, None
        tiles, grids = [], []
        for item, image in enumerate(images):
            # Before the conversion, so an image over the limit costs no work on its pixels.
            # `to_rgb` refuses a value of another type or number of dimensions.
            if _has_image_dims(image):
                height, width = _image_size(image)
                if max(height, width) > MAX_IMAGE_SIDE:
                    raise ValueError(
                        f"Inkling2: image {item} is {width}x{height} pixels; an image's side is "
                        f"at most {MAX_IMAGE_SIDE} pixels, so send it at a lower resolution"
                    )
            rgb = to_rgb(image)
            tiles.append(image_tiles(rgb))
            grids.append(image_grid(rgb.shape[1], rgb.shape[2]))
        expanded, _ = self.expand_prompt_token_ids_for_mm(
            token_ids, [rows * cols for rows, cols in grids]
        )
        image_grid_thw = torch.tensor([[1, rows, cols] for rows, cols in grids], dtype=torch.int64)
        return expanded, {
            "multimodal_data": {
                "image": {"pixel_values": torch.cat(tiles), "image_grid_thw": image_grid_thw}
            }
        }


__all__ = ["Inkling2InputProcessor", "image_grid", "image_tiles", "to_rgb"]
