# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multimodal input processor, image/video preprocessors, and 3D MRoPE index generator for Hy4-Flash.

Ported from HuggingFace Transformers PR #50903
(``transformers.models.hy_v4_flash.processing_hy_v4_flash``,
``transformers.models.hy_v4_vl.image_processing_hy_v4_vl``,
``transformers.models.hy_v4_vl.video_processing_hy_v4_vl``, and
``transformers.models.hy_v4_flash.modeling_hy_v4_flash``) so TensorRT-LLM can preprocess
Hy4-Flash image and video prompts without requiring a newer ``transformers`` release:

- Dynamic aspect-ratio-preserving resizing (``smart_resize_image`` / ``smart_resize_video``)
  and row-major patchification into flat ``[N, 3 * 16 * 16]`` patch sequences.
- Per-row ``image_newline`` placeholder expansion: each frame of merged dimensions
  ``(H // merge_size, W // merge_size)`` expands into
  ``(H // merge_size) * (W // merge_size + 1)`` placeholder tokens (one extra slot per row
  for ``vit.perceive.image_newline``).
- 3D MRoPE position index generation (``get_vision_position_ids`` / ``get_rope_index``)
  with ``W // 2 + 1`` row width and ``max(H // 2, W // 2 + 1)`` per-frame temporal stride.
- ``MULTIMODAL_PLACEHOLDER_REGISTRY`` metadata for ``model_type="hy_v4_flash"``.
- ``HYV4FlashDummyInputsBuilder`` for KV-cache / encoder profiling.
"""

from __future__ import annotations

import base64
import itertools
import json
import math
import os
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as tvF
from transformers import AutoTokenizer, PretrainedConfig, PreTrainedTokenizerBase

from tensorrt_llm.inputs import (
    BaseMultimodalDummyInputsBuilder,
    BaseMultimodalInputProcessor,
    ContentFormat,
    ExtraProcessedInputs,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
    TextPrompt,
)
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    get_multimodal_item_metadata,
)
from tensorrt_llm.inputs.multimodal_data import VideoData
from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY
from tensorrt_llm.sampling_params import SamplingParams

__all__ = [
    "DEFAULT_IMAGE_END_TOKEN_ID",
    "DEFAULT_IMAGE_NEWLINE_TOKEN_ID",
    "DEFAULT_IMAGE_START_TOKEN_ID",
    "DEFAULT_IMAGE_TOKEN_ID",
    "DEFAULT_VIDEO_END_TOKEN_ID",
    "DEFAULT_VIDEO_START_TOKEN_ID",
    "DEFAULT_VIDEO_TOKEN_ID",
    "DEFAULT_VOCAB_SIZE",
    "HYV4FlashDummyInputsBuilder",
    "HYV4FlashInputProcessor",
    "HYV4FlashProcessor",
    "HYV4VLImageProcessor",
    "HYV4VLVideoProcessor",
    "HYV4_FLASH_PLACEHOLDER_METADATA",
    "IMAGE_END_TOKEN",
    "IMAGE_NEWLINE_TOKEN",
    "IMAGE_START_TOKEN",
    "IMAGE_TOKEN",
    "MODEL_TYPE",
    "VIDEO_END_TOKEN",
    "VIDEO_START_TOKEN",
    "VIDEO_TOKEN",
    "get_rope_index",
    "get_vision_position_ids",
    "num_frame_tokens",
    "register_hyv4_flash_placeholder_metadata",
    "smart_resize_image",
    "smart_resize_video",
]

#: Top-level HuggingFace ``model_type`` for Hy4-Flash checkpoints.
MODEL_TYPE = "hy_v4_flash"

#: Checkpoint special token strings (from ``tokenizer_config.json`` & ``chat_template.jinja``).
IMAGE_START_TOKEN = "<｜hy_image▁start:opensource｜>"
IMAGE_END_TOKEN = "<｜hy_image▁end:opensource｜>"
IMAGE_TOKEN = "<｜hy_image▁pad:opensource｜>"
IMAGE_NEWLINE_TOKEN = "<｜hy_image▁newline:opensource｜>"
VIDEO_START_TOKEN = "<｜hy_video▁start:opensource｜>"
VIDEO_END_TOKEN = "<｜hy_video▁end:opensource｜>"
VIDEO_TOKEN = "<｜hy_video▁pad:opensource｜>"

#: Checkpoint default token IDs (from ``config.json``).
DEFAULT_IMAGE_START_TOKEN_ID = 120118
DEFAULT_IMAGE_END_TOKEN_ID = 120119
DEFAULT_IMAGE_TOKEN_ID = 120120
DEFAULT_IMAGE_NEWLINE_TOKEN_ID = 120121
DEFAULT_VIDEO_START_TOKEN_ID = 120122
DEFAULT_VIDEO_END_TOKEN_ID = 120123
DEFAULT_VIDEO_TOKEN_ID = 120124
DEFAULT_VOCAB_SIZE = 120832

#: Default preprocessing constants matching checkpoint ``processor_config.json``.
_DEFAULT_IMAGE_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
_DEFAULT_IMAGE_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)
_DEFAULT_RESCALE_FACTOR: float = 1.0 / 255.0
_DEFAULT_PATCH_SIZE: int = 16
_DEFAULT_TEMPORAL_PATCH_SIZE: int = 1
_DEFAULT_MERGE_SIZE: int = 2
_DEFAULT_IMAGE_MIN_PIXELS: int = 4096
_DEFAULT_IMAGE_MAX_PIXELS: int = 4194304  # 2048 * 2048
_DEFAULT_VIDEO_MIN_PIXELS: int = 16384
_DEFAULT_VIDEO_MAX_PIXELS: int = 61440000
_DEFAULT_VIDEO_MAX_IMAGE_SIZE: int = 1024 * 1024
_DEFAULT_VIDEO_MIN_FRAMES: int = 2
_DEFAULT_VIDEO_MAX_FRAMES: int = 2048
_DEFAULT_VIDEO_FPS: float = 2.0

#: Placeholder metadata registered in ``MULTIMODAL_PLACEHOLDER_REGISTRY`` for ``hy_v4_flash``.
HYV4_FLASH_PLACEHOLDER_METADATA = MultimodalPlaceholderMetadata(
    placeholder_map={
        "image": f"{IMAGE_START_TOKEN}{IMAGE_TOKEN}{IMAGE_END_TOKEN}",
        "video": f"{VIDEO_START_TOKEN}{VIDEO_TOKEN}{VIDEO_END_TOKEN}",
    },
    placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
    placeholders_separator="",
    content_format=ContentFormat.OPENAI,
    interleave_placeholders=True,
)


def register_hyv4_flash_placeholder_metadata(
    registrant_module: Optional[str] = None,
) -> None:
    """Register Hy4-Flash placeholder metadata in ``MULTIMODAL_PLACEHOLDER_REGISTRY``."""
    MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
        MODEL_TYPE,
        HYV4_FLASH_PLACEHOLDER_METADATA,
        registrant_module=registrant_module or __name__,
    )


register_hyv4_flash_placeholder_metadata(__name__)


# ---------------------------------------------------------------------------
# Geometry, smart_resize, and token counting (ported from HF hy_v4_{flash,vl})
# ---------------------------------------------------------------------------


def num_frame_tokens(grid_h: int, grid_w: int, merge_size: int = _DEFAULT_MERGE_SIZE) -> int:
    """Number of visual placeholder tokens emitted for one frame (includes per-row newline)."""
    return (int(grid_h) // int(merge_size)) * (int(grid_w) // int(merge_size) + 1)


def smart_resize_image(
    height: int,
    width: int,
    factor: int = _DEFAULT_PATCH_SIZE * _DEFAULT_MERGE_SIZE,
    min_pixels: int = _DEFAULT_IMAGE_MIN_PIXELS,
    max_pixels: int = _DEFAULT_IMAGE_MAX_PIXELS,
) -> Tuple[int, int]:
    """Rescale an image to ``(resized_height, resized_width)`` divisible by ``factor`` within
    ``[min_pixels, max_pixels]`` while preserving aspect ratio (HF ``hy_v4_vl.smart_resize``).
    """
    if min(height, width) <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({height}, {width})")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, "
            f"got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def smart_resize_video(
    frame_height: int,
    frame_width: int,
    num_frames: int,
    *,
    factor: int = _DEFAULT_PATCH_SIZE * _DEFAULT_MERGE_SIZE,
    max_pixels: int = _DEFAULT_VIDEO_MAX_PIXELS,
    max_image_size: int = _DEFAULT_VIDEO_MAX_IMAGE_SIZE,
) -> Tuple[int, int]:
    """Largest aligned ``(height, width)`` per video frame fitting both per-frame and clip token
    budgets (ported verbatim from HF ``HYV4VLVideoProcessor.smart_resize``).

    Never upscales, keeps each frame within ``max_image_size`` pixels, and keeps
    ``num_frames * rows * (cols + 1)`` within ``max_pixels // factor**2``.
    """
    if min(num_frames, frame_height, frame_width, factor, max_pixels, max_image_size) <= 0:
        raise ValueError("Video dimensions, resize factor, and pixel budgets must be positive.")
    if max(frame_height, frame_width) / min(frame_height, frame_width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, "
            f"got {max(frame_height, frame_width) / min(frame_height, frame_width)}"
        )
    max_rows = max(1, frame_height // factor)
    max_cols = max(1, frame_width // factor)
    visual_budget = max_pixels // (factor * factor)
    for rows in range(max_rows, 0, -1):
        low_cols = 1 if rows == 1 else max(1, frame_width * rows // frame_height)
        high_cols = min(max_cols, max(1, -(-frame_width * (rows + 1) // frame_height) - 1))
        budget_cols = visual_budget // (num_frames * rows) - 1 if visual_budget > 0 else 0
        cap_cols = max_image_size // (factor * factor * rows)
        cols = min(high_cols, budget_cols, cap_cols)
        if cols >= low_cols:
            return rows * factor, cols * factor
    return factor, factor


# ---------------------------------------------------------------------------
# Tensor conversion & rescale/normalize helpers
# ---------------------------------------------------------------------------


def _is_scaled_float_tensor(tensor: torch.Tensor) -> bool:
    """Whether a floating-point image tensor is already rescaled to ``[0, 1]``."""
    if not tensor.is_floating_point():
        return False
    if tensor.numel() == 0:
        return True
    return bool(tensor.min().item() >= 0.0 and tensor.max().item() <= 1.0)


def _image_to_chw_tensor(
    image: Union[Image.Image, np.ndarray, torch.Tensor],
    *,
    do_convert_rgb: bool = True,
) -> Tuple[torch.Tensor, bool]:
    """Convert PIL Image, numpy array, or torch Tensor into a ``[3, H, W]`` CPU tensor.

    Returns ``(tensor, already_rescaled)``, where ``already_rescaled`` is True when the input
    was a floating-point tensor/array already normalized into ``[0, 1]`` (e.g. from
    ``ImageMediaIO(format="pt")``).
    """
    if isinstance(image, Image.Image):
        if do_convert_rgb and image.mode != "RGB":
            image = image.convert("RGB")
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        tensor = torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1).contiguous()
        return tensor, False

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3:
            raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
        if arr.shape[-1] in (1, 3, 4) and arr.shape[0] not in (1, 3, 4):
            tensor = torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1).contiguous()
        elif arr.shape[-1] in (1, 3, 4) and arr.shape[0] in (1, 3, 4):
            # Ambiguous tiny square (e.g. 3x3x3): treat numpy arrays as HWC (standard PIL/MediaIO).
            tensor = torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1).contiguous()
        else:
            tensor = torch.from_numpy(np.array(arr, copy=True)).contiguous()
        already_scaled = _is_scaled_float_tensor(tensor)
    elif isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
        if tensor.ndim == 4 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).expand(3, -1, -1).contiguous()
        if tensor.ndim != 3:
            raise ValueError(f"Expected 2D or 3D image tensor, got shape {tuple(tensor.shape)}")
        if tensor.shape[0] not in (1, 3, 4) and tensor.shape[-1] in (1, 3, 4):
            tensor = tensor.permute(2, 0, 1).contiguous()
        else:
            tensor = tensor.contiguous()
        already_scaled = _is_scaled_float_tensor(tensor)
    else:
        raise TypeError(f"Unsupported image input type: {type(image).__name__}")

    if do_convert_rgb:
        channels = tensor.shape[0]
        if channels == 1:
            tensor = tensor.expand(3, -1, -1).contiguous()
        elif channels == 4:
            tensor = tensor[:3].contiguous()
        elif channels != 3:
            raise ValueError(f"Expected 1, 3, or 4 image channels, got {channels}")
    return tensor, already_scaled


def _image_hw(image: Union[Image.Image, np.ndarray, torch.Tensor]) -> Tuple[int, int]:
    """Return ``(height, width)`` of a PIL Image, numpy array (HWC), or torch Tensor (CHW)."""
    if isinstance(image, torch.Tensor):
        if image.ndim == 3 and image.shape[0] not in (1, 3, 4) and image.shape[-1] in (1, 3, 4):
            return int(image.shape[0]), int(image.shape[1])
        return int(image.shape[-2]), int(image.shape[-1])
    if isinstance(image, np.ndarray):
        if image.ndim == 3 and image.shape[-1] in (1, 3, 4):
            return int(image.shape[0]), int(image.shape[1])
        return int(image.shape[-2]), int(image.shape[-1])
    return int(image.height), int(image.width)


def _rescale_and_normalize(
    tensor: torch.Tensor,
    *,
    do_rescale: bool,
    rescale_factor: float,
    do_normalize: bool,
    image_mean: Sequence[float],
    image_std: Sequence[float],
) -> torch.Tensor:
    """Apply float32 rescaling and per-channel normalization matching HF ``TorchvisionBackend``."""
    out = tensor.to(dtype=torch.float32)
    if do_rescale:
        out = out * float(rescale_factor)
    if do_normalize:
        mean = torch.tensor(image_mean, dtype=torch.float32, device=out.device).view(
            *([1] * (out.ndim - 3)), -1, 1, 1
        )
        std = torch.tensor(image_std, dtype=torch.float32, device=out.device).view(
            *([1] * (out.ndim - 3)), -1, 1, 1
        )
        out = (out - mean) / std
    return out


# ---------------------------------------------------------------------------
# HYV4VLImageProcessor & HYV4VLVideoProcessor & HYV4FlashProcessor
# ---------------------------------------------------------------------------


class HYV4VLImageProcessor:
    """Standalone Hy4-Flash image processor matching HF PR #50903 ``HYV4VLImageProcessor``."""

    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        *,
        do_resize: bool = True,
        size: Optional[Dict[str, int]] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        do_rescale: bool = True,
        rescale_factor: float = _DEFAULT_RESCALE_FACTOR,
        do_normalize: bool = True,
        image_mean: Sequence[float] = _DEFAULT_IMAGE_MEAN,
        image_std: Sequence[float] = _DEFAULT_IMAGE_STD,
        do_convert_rgb: bool = True,
        patch_size: int = _DEFAULT_PATCH_SIZE,
        temporal_patch_size: int = _DEFAULT_TEMPORAL_PATCH_SIZE,
        merge_size: int = _DEFAULT_MERGE_SIZE,
        **kwargs: Any,
    ) -> None:
        del kwargs
        resolved_size = (
            dict(size)
            if size is not None
            else {
                "shortest_edge": _DEFAULT_IMAGE_MIN_PIXELS,
                "longest_edge": _DEFAULT_IMAGE_MAX_PIXELS,
            }
        )
        if min_pixels is not None:
            resolved_size["shortest_edge"] = int(min_pixels)
        if max_pixels is not None:
            resolved_size["longest_edge"] = int(max_pixels)
        self.do_resize = bool(do_resize)
        self.size = resolved_size
        self.min_pixels = int(resolved_size["shortest_edge"])
        self.max_pixels = int(resolved_size["longest_edge"])
        self.do_rescale = bool(do_rescale)
        self.rescale_factor = float(rescale_factor)
        self.do_normalize = bool(do_normalize)
        self.image_mean = tuple(float(x) for x in image_mean)
        self.image_std = tuple(float(x) for x in image_std)
        self.do_convert_rgb = bool(do_convert_rgb)
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)

    def _resolve_size(
        self,
        size: Optional[Dict[str, int]] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
    ) -> Tuple[int, int]:
        shortest = (
            int(size["shortest_edge"])
            if size is not None and "shortest_edge" in size
            else self.size["shortest_edge"]
        )
        longest = (
            int(size["longest_edge"])
            if size is not None and "longest_edge" in size
            else self.size["longest_edge"]
        )
        if min_pixels is not None:
            shortest = int(min_pixels)
        if max_pixels is not None:
            longest = int(max_pixels)
        return shortest, longest

    def get_number_of_image_patches(
        self,
        height: int,
        width: int,
        images_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, int]:
        """Return ``(grid_h, grid_w)`` patch grid for an image of pixel size ``(height, width)``."""
        kw = images_kwargs or {}
        shortest, longest = self._resolve_size(
            size=kw.get("size"),
            min_pixels=kw.get("min_pixels"),
            max_pixels=kw.get("max_pixels"),
        )
        patch_size = int(kw.get("patch_size", self.patch_size))
        merge_size = int(kw.get("merge_size", self.merge_size))
        do_resize = bool(kw.get("do_resize", self.do_resize))
        if do_resize:
            resized_h, resized_w = smart_resize_image(
                height,
                width,
                factor=patch_size * merge_size,
                min_pixels=shortest,
                max_pixels=longest,
            )
        else:
            resized_h, resized_w = height, width
        return resized_h // patch_size, resized_w // patch_size

    @staticmethod
    def patchify(
        images: torch.Tensor,
        patch_size: int,
        merge_size: int,
        temporal_patch_size: int,
    ) -> Tuple[torch.Tensor, int, int]:
        """Patchify ``[B, C, H, W]`` into row-major flat patches ``[B, grid_h * grid_w, D]``."""
        batch_size, channel, resized_height, resized_width = images.shape
        grid_h = resized_height // patch_size
        grid_w = resized_width // patch_size
        patches = images.reshape(
            batch_size,
            channel,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        # Row-major patch layout matching HF HYV4VLImageProcessor.patchify.
        patches = patches.permute(0, 2, 3, 5, 6, 1, 4, 7)
        flatten_patches = (
            patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
            .reshape(
                batch_size,
                grid_h * grid_w,
                channel * temporal_patch_size * patch_size * patch_size,
            )
        )
        return flatten_patches, grid_h, grid_w

    def preprocess(
        self,
        images: Union[Image.Image, np.ndarray, torch.Tensor, Sequence[Any]],
        *,
        do_resize: Optional[bool] = None,
        size: Optional[Dict[str, int]] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        do_rescale: Optional[bool] = None,
        rescale_factor: Optional[float] = None,
        do_normalize: Optional[bool] = None,
        image_mean: Optional[Sequence[float]] = None,
        image_std: Optional[Sequence[float]] = None,
        do_convert_rgb: Optional[bool] = None,
        patch_size: Optional[int] = None,
        temporal_patch_size: Optional[int] = None,
        merge_size: Optional[int] = None,
        return_tensors: Optional[str] = "pt",
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Resize, normalize, and row-major patchify one or more images."""
        del kwargs, return_tensors
        if isinstance(images, (Image.Image, np.ndarray, torch.Tensor)):
            image_list = [images]
        else:
            image_list = list(images)
        if not image_list:
            raise ValueError("images must be non-empty")

        do_resize_val = self.do_resize if do_resize is None else bool(do_resize)
        shortest, longest = self._resolve_size(
            size=size, min_pixels=min_pixels, max_pixels=max_pixels
        )
        rescale_factor_val = (
            self.rescale_factor if rescale_factor is None else float(rescale_factor)
        )
        do_normalize_val = self.do_normalize if do_normalize is None else bool(do_normalize)
        mean_val = self.image_mean if image_mean is None else tuple(float(x) for x in image_mean)
        std_val = self.image_std if image_std is None else tuple(float(x) for x in image_std)
        convert_rgb = self.do_convert_rgb if do_convert_rgb is None else bool(do_convert_rgb)
        p = self.patch_size if patch_size is None else int(patch_size)
        tp = self.temporal_patch_size if temporal_patch_size is None else int(temporal_patch_size)
        m = self.merge_size if merge_size is None else int(merge_size)
        factor = p * m

        all_patches: List[torch.Tensor] = []
        all_grids: List[List[int]] = []
        for img in image_list:
            tensor, already_scaled = _image_to_chw_tensor(img, do_convert_rgb=convert_rgb)
            batch_tensor = tensor.unsqueeze(0)
            if do_resize_val:
                h, w = int(batch_tensor.shape[-2]), int(batch_tensor.shape[-1])
                resized_h, resized_w = smart_resize_image(
                    h, w, factor=factor, min_pixels=shortest, max_pixels=longest
                )
                # Match HF HYV4VLImageProcessor.resize: always BICUBIC with antialias=True.
                batch_tensor = tvF.resize(
                    batch_tensor,
                    [resized_h, resized_w],
                    interpolation=tvF.InterpolationMode.BICUBIC,
                    antialias=True,
                )
            do_rescale_item = (
                (self.do_rescale and not already_scaled) if do_rescale is None else bool(do_rescale)
            )
            batch_tensor = _rescale_and_normalize(
                batch_tensor,
                do_rescale=do_rescale_item,
                rescale_factor=rescale_factor_val,
                do_normalize=do_normalize_val,
                image_mean=mean_val,
                image_std=std_val,
            )
            patches, grid_h, grid_w = self.patchify(
                batch_tensor, patch_size=p, merge_size=m, temporal_patch_size=tp
            )
            all_patches.append(patches[0])
            all_grids.append([1, grid_h, grid_w])

        pixel_values = all_patches[0] if len(all_patches) == 1 else torch.cat(all_patches, dim=0)
        image_grid_thw = torch.tensor(all_grids, dtype=torch.long)
        return {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}

    def __call__(self, images: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        return self.preprocess(images, **kwargs)


class HYV4VLVideoProcessor:
    """Standalone Hy4-Flash video processor matching HF PR #50903 ``HYV4VLVideoProcessor``."""

    model_input_names = ["pixel_values_videos", "video_grid_thw"]

    def __init__(
        self,
        *,
        do_resize: bool = True,
        size: Optional[Dict[str, int]] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        max_image_size: Optional[Union[Dict[str, int], int]] = None,
        video_max_image_size: Optional[int] = None,
        do_rescale: bool = True,
        rescale_factor: float = _DEFAULT_RESCALE_FACTOR,
        do_normalize: bool = True,
        image_mean: Sequence[float] = _DEFAULT_IMAGE_MEAN,
        image_std: Sequence[float] = _DEFAULT_IMAGE_STD,
        do_convert_rgb: bool = True,
        do_sample_frames: bool = False,
        patch_size: int = _DEFAULT_PATCH_SIZE,
        temporal_patch_size: int = _DEFAULT_TEMPORAL_PATCH_SIZE,
        merge_size: int = _DEFAULT_MERGE_SIZE,
        min_frames: int = _DEFAULT_VIDEO_MIN_FRAMES,
        max_frames: int = _DEFAULT_VIDEO_MAX_FRAMES,
        fps: float = _DEFAULT_VIDEO_FPS,
        **kwargs: Any,
    ) -> None:
        del kwargs
        resolved_size = (
            dict(size)
            if size is not None
            else {
                "shortest_edge": _DEFAULT_VIDEO_MIN_PIXELS,
                "longest_edge": _DEFAULT_VIDEO_MAX_PIXELS,
            }
        )
        if min_pixels is not None:
            resolved_size["shortest_edge"] = int(min_pixels)
        if max_pixels is not None:
            resolved_size["longest_edge"] = int(max_pixels)

        if isinstance(max_image_size, dict) and "longest_edge" in max_image_size:
            resolved_max_img = {"longest_edge": int(max_image_size["longest_edge"])}
        elif isinstance(max_image_size, int):
            resolved_max_img = {"longest_edge": int(max_image_size)}
        elif video_max_image_size is not None:
            edge = int(video_max_image_size)
            # processor_config.json stores edge length 1024 -> 1024*1024 pixel area cap.
            area = edge * edge if edge <= 4096 else edge
            resolved_max_img = {"longest_edge": area}
        else:
            resolved_max_img = {"longest_edge": _DEFAULT_VIDEO_MAX_IMAGE_SIZE}

        self.do_resize = bool(do_resize)
        self.size = resolved_size
        self.min_pixels = int(resolved_size.get("shortest_edge", _DEFAULT_VIDEO_MIN_PIXELS))
        self.max_pixels = int(resolved_size["longest_edge"])
        self.max_image_size = resolved_max_img
        self.do_rescale = bool(do_rescale)
        self.rescale_factor = float(rescale_factor)
        self.do_normalize = bool(do_normalize)
        self.image_mean = tuple(float(x) for x in image_mean)
        self.image_std = tuple(float(x) for x in image_std)
        self.do_convert_rgb = bool(do_convert_rgb)
        self.do_sample_frames = bool(do_sample_frames)
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)
        self.fps = float(fps)

    def get_num_of_video_patches(
        self,
        num_frames: int,
        height: int,
        width: int,
        videos_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, int, int, int]:
        """Return ``(num_patches, grid_t, grid_h, grid_w)`` for a video clip."""
        kw = videos_kwargs or {}
        do_resize = bool(kw.get("do_resize", self.do_resize))
        size_arg = kw.get("size")
        longest = (
            int(size_arg["longest_edge"])
            if isinstance(size_arg, dict) and "longest_edge" in size_arg
            else int(kw.get("max_pixels", self.max_pixels))
        )
        max_img_arg = kw.get("max_image_size", self.max_image_size)
        max_img_area = (
            int(max_img_arg["longest_edge"]) if isinstance(max_img_arg, dict) else int(max_img_arg)
        )
        p = int(kw.get("patch_size", self.patch_size))
        m = int(kw.get("merge_size", self.merge_size))
        tp = int(kw.get("temporal_patch_size", self.temporal_patch_size))

        if do_resize:
            height, width = smart_resize_video(
                frame_height=height,
                frame_width=width,
                num_frames=num_frames,
                factor=p * m,
                max_pixels=longest,
                max_image_size=max_img_area,
            )
        grid_t = (num_frames + (-num_frames % tp)) // tp
        grid_h = height // p
        grid_w = width // p
        return grid_t * grid_h * grid_w, grid_t, grid_h, grid_w

    @staticmethod
    def patchify(
        videos: torch.Tensor,
        patch_size: int,
        merge_size: int,
        temporal_patch_size: int,
    ) -> Tuple[torch.Tensor, int, int, int]:
        """Patchify ``[B, T, C, H, W]`` into row-major flat patches ``[B, grid_t*grid_h*grid_w, D]``."""
        batch_size, num_frames, channel, resized_height, resized_width = videos.shape
        pad = -num_frames % temporal_patch_size
        if pad:
            videos = torch.cat((videos, videos[:, -1:].expand(-1, pad, -1, -1, -1)), dim=1)
            num_frames += pad
        grid_t = num_frames // temporal_patch_size
        grid_h = resized_height // patch_size
        grid_w = resized_width // patch_size
        patches = videos.view(
            batch_size,
            grid_t,
            temporal_patch_size,
            channel,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        # Row-major patch layout matching HF HYV4VLVideoProcessor.patchify.
        patches = patches.permute(0, 1, 4, 5, 7, 8, 3, 2, 6, 9)
        flatten_patches = patches.reshape(
            batch_size,
            grid_t * grid_h * grid_w,
            channel * temporal_patch_size * patch_size * patch_size,
        )
        return flatten_patches, grid_t, grid_h, grid_w

    def _normalize_video_item(
        self,
        video: Any,
        *,
        do_convert_rgb: bool,
    ) -> Tuple[torch.Tensor, bool]:
        """Convert one video (``VideoData``, list of frames, or ``[T, C, H, W]``/``[T, H, W, C]``)
        into ``[T, 3, H, W]`` CPU tensor and ``already_rescaled`` flag."""
        if isinstance(video, VideoData):
            video = video.frames
        if isinstance(video, torch.Tensor) and video.ndim == 4:
            tensor = video.detach().cpu()
            if tensor.shape[1] not in (1, 3, 4) and tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.permute(0, 3, 1, 2).contiguous()
            else:
                tensor = tensor.contiguous()
            if do_convert_rgb:
                if tensor.shape[1] == 1:
                    tensor = tensor.expand(-1, 3, -1, -1).contiguous()
                elif tensor.shape[1] == 4:
                    tensor = tensor[:, :3].contiguous()
            return tensor, _is_scaled_float_tensor(tensor)
        if isinstance(video, np.ndarray) and video.ndim == 4:
            frames = [video[i] for i in range(video.shape[0])]
        else:
            frames = list(video)
        if not frames:
            raise ValueError("Video clip must contain at least one frame")
        frame_tensors: List[torch.Tensor] = []
        scaled_flags: List[bool] = []
        for frame in frames:
            ft, scaled = _image_to_chw_tensor(frame, do_convert_rgb=do_convert_rgb)
            frame_tensors.append(ft)
            scaled_flags.append(scaled)
        return torch.stack(frame_tensors, dim=0), all(scaled_flags)

    def preprocess(
        self,
        videos: Sequence[Any],
        *,
        do_resize: Optional[bool] = None,
        size: Optional[Dict[str, int]] = None,
        max_pixels: Optional[int] = None,
        max_image_size: Optional[Union[Dict[str, int], int]] = None,
        do_rescale: Optional[bool] = None,
        rescale_factor: Optional[float] = None,
        do_normalize: Optional[bool] = None,
        image_mean: Optional[Sequence[float]] = None,
        image_std: Optional[Sequence[float]] = None,
        do_convert_rgb: Optional[bool] = None,
        patch_size: Optional[int] = None,
        temporal_patch_size: Optional[int] = None,
        merge_size: Optional[int] = None,
        return_tensors: Optional[str] = "pt",
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Resize, normalize, and row-major patchify one or more videos."""
        del kwargs, return_tensors
        if isinstance(videos, (VideoData, torch.Tensor, np.ndarray)):
            video_list = [videos]
        else:
            video_list = list(videos)
        if not video_list:
            raise ValueError("videos must be non-empty")

        do_resize_val = self.do_resize if do_resize is None else bool(do_resize)
        longest = (
            int(size["longest_edge"])
            if isinstance(size, dict) and "longest_edge" in size
            else int(max_pixels if max_pixels is not None else self.max_pixels)
        )
        max_img_arg = self.max_image_size if max_image_size is None else max_image_size
        max_img_area = (
            int(max_img_arg["longest_edge"]) if isinstance(max_img_arg, dict) else int(max_img_arg)
        )
        rescale_factor_val = (
            self.rescale_factor if rescale_factor is None else float(rescale_factor)
        )
        do_normalize_val = self.do_normalize if do_normalize is None else bool(do_normalize)
        mean_val = self.image_mean if image_mean is None else tuple(float(x) for x in image_mean)
        std_val = self.image_std if image_std is None else tuple(float(x) for x in image_std)
        convert_rgb = self.do_convert_rgb if do_convert_rgb is None else bool(do_convert_rgb)
        p = self.patch_size if patch_size is None else int(patch_size)
        tp = self.temporal_patch_size if temporal_patch_size is None else int(temporal_patch_size)
        m = self.merge_size if merge_size is None else int(merge_size)
        factor = p * m

        all_patches: List[torch.Tensor] = []
        all_grids: List[List[int]] = []
        for video in video_list:
            clip, already_scaled = self._normalize_video_item(video, do_convert_rgb=convert_rgb)
            num_frames, _, h, w = clip.shape
            if do_resize_val:
                resized_h, resized_w = smart_resize_video(
                    frame_height=h,
                    frame_width=w,
                    num_frames=num_frames,
                    factor=factor,
                    max_pixels=longest,
                    max_image_size=max_img_area,
                )
                clip = tvF.resize(
                    clip,
                    [resized_h, resized_w],
                    interpolation=tvF.InterpolationMode.BICUBIC,
                    antialias=True,
                )
            do_rescale_item = (
                (self.do_rescale and not already_scaled) if do_rescale is None else bool(do_rescale)
            )
            clip = _rescale_and_normalize(
                clip,
                do_rescale=do_rescale_item,
                rescale_factor=rescale_factor_val,
                do_normalize=do_normalize_val,
                image_mean=mean_val,
                image_std=std_val,
            )
            patches, grid_t, grid_h, grid_w = self.patchify(
                clip.unsqueeze(0), patch_size=p, merge_size=m, temporal_patch_size=tp
            )
            all_patches.append(patches[0])
            all_grids.append([grid_t, grid_h, grid_w])

        pixel_values_videos = (
            all_patches[0] if len(all_patches) == 1 else torch.cat(all_patches, dim=0)
        )
        video_grid_thw = torch.tensor(all_grids, dtype=torch.long)
        return {
            "pixel_values_videos": pixel_values_videos,
            "video_grid_thw": video_grid_thw,
        }

    def __call__(self, videos: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        return self.preprocess(videos, **kwargs)


class HYV4FlashProcessor:
    """In-tree port of HF PR #50903 ``HYV4FlashProcessor`` for ``transformers 5.5.4``."""

    return_mm_token_type_ids = True

    def __init__(
        self,
        image_processor: Optional[HYV4VLImageProcessor] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        video_processor: Optional[HYV4VLVideoProcessor] = None,
        *,
        image_token: Optional[str] = None,
        video_token: Optional[str] = None,
        image_token_id: Optional[int] = None,
        video_token_id: Optional[int] = None,
    ) -> None:
        self.image_processor = image_processor or HYV4VLImageProcessor()
        self.video_processor = video_processor or HYV4VLVideoProcessor()
        self.tokenizer = tokenizer

        self.image_token = (
            image_token
            if image_token is not None
            else getattr(tokenizer, "image_token", None) or IMAGE_TOKEN
        )
        self.video_token = (
            video_token
            if video_token is not None
            else getattr(tokenizer, "video_token", None) or VIDEO_TOKEN
        )
        if image_token_id is not None:
            self.image_token_id = int(image_token_id)
        elif tokenizer is not None and getattr(tokenizer, "image_token_id", None) is not None:
            self.image_token_id = int(tokenizer.image_token_id)
        elif tokenizer is not None:
            converted = tokenizer.convert_tokens_to_ids(self.image_token)
            self.image_token_id = (
                int(converted) if converted is not None else DEFAULT_IMAGE_TOKEN_ID
            )
        else:
            self.image_token_id = DEFAULT_IMAGE_TOKEN_ID

        if video_token_id is not None:
            self.video_token_id = int(video_token_id)
        elif tokenizer is not None and getattr(tokenizer, "video_token_id", None) is not None:
            self.video_token_id = int(tokenizer.video_token_id)
        elif tokenizer is not None:
            converted = tokenizer.convert_tokens_to_ids(self.video_token)
            self.video_token_id = (
                int(converted) if converted is not None else DEFAULT_VIDEO_TOKEN_ID
            )
        else:
            self.video_token_id = DEFAULT_VIDEO_TOKEN_ID

    @classmethod
    def from_pretrained(
        cls,
        model_path: Optional[str],
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        config: Optional[PretrainedConfig] = None,
    ) -> "HYV4FlashProcessor":
        """Build from ``processor_config.json`` in ``model_path`` when available."""
        img_cfg: Dict[str, Any] = {}
        vid_cfg: Dict[str, Any] = {}
        if model_path and os.path.isdir(model_path):
            proc_cfg_path = os.path.join(model_path, "processor_config.json")
            if os.path.isfile(proc_cfg_path):
                with open(proc_cfg_path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                if isinstance(raw.get("image_processor"), dict):
                    img_cfg = dict(raw["image_processor"])
                if isinstance(raw.get("video_processor"), dict):
                    vid_cfg = dict(raw["video_processor"])
        if config is not None:
            vision_cfg = getattr(config, "vision_config", None)
            if vision_cfg is not None:
                img_cfg.setdefault(
                    "patch_size", getattr(vision_cfg, "patch_size", _DEFAULT_PATCH_SIZE)
                )
                img_cfg.setdefault(
                    "merge_size", getattr(vision_cfg, "spatial_merge_size", _DEFAULT_MERGE_SIZE)
                )
                img_cfg.setdefault(
                    "temporal_patch_size",
                    getattr(vision_cfg, "temporal_patch_size", _DEFAULT_TEMPORAL_PATCH_SIZE),
                )
                vid_cfg.setdefault(
                    "patch_size", getattr(vision_cfg, "patch_size", _DEFAULT_PATCH_SIZE)
                )
                vid_cfg.setdefault(
                    "merge_size", getattr(vision_cfg, "spatial_merge_size", _DEFAULT_MERGE_SIZE)
                )
                vid_cfg.setdefault(
                    "temporal_patch_size",
                    getattr(vision_cfg, "temporal_patch_size", _DEFAULT_TEMPORAL_PATCH_SIZE),
                )

        return cls(
            image_processor=HYV4VLImageProcessor(**img_cfg),
            tokenizer=tokenizer,
            video_processor=HYV4VLVideoProcessor(**vid_cfg),
            image_token_id=getattr(config, "image_token_id", None) if config is not None else None,
            video_token_id=getattr(config, "video_token_id", None) if config is not None else None,
        )

    @staticmethod
    def _num_frame_tokens(grid_h: int, grid_w: int, merge_size: int) -> int:
        return num_frame_tokens(grid_h, grid_w, merge_size)

    def replace_image_token(
        self, image_inputs: Mapping[str, torch.Tensor], image_idx: int, **kwargs: Any
    ) -> str:
        _, grid_h, grid_w = (int(x) for x in image_inputs["image_grid_thw"][image_idx].tolist())
        merge_size = int(kwargs.get("merge_size") or self.image_processor.merge_size)
        return self.image_token * self._num_frame_tokens(grid_h, grid_w, merge_size)

    def replace_video_token(
        self, video_inputs: Mapping[str, torch.Tensor], video_idx: int, **kwargs: Any
    ) -> str:
        grid_t, grid_h, grid_w = (
            int(x) for x in video_inputs["video_grid_thw"][video_idx].tolist()
        )
        merge_size = int(kwargs.get("merge_size") or self.video_processor.merge_size)
        return self.video_token * (grid_t * self._num_frame_tokens(grid_h, grid_w, merge_size))

    def _get_num_multimodal_tokens(
        self,
        image_sizes: Optional[Sequence[Tuple[int, int]]] = None,
        video_sizes: Optional[Sequence[Tuple[int, int, int]]] = None,
        **kwargs: Any,
    ) -> Dict[str, List[int]]:
        """Compute placeholder token counts for ``BaseMultimodalInputProcessor``."""
        vision_data: Dict[str, List[int]] = {}
        if image_sizes is not None:
            merge_size = int(kwargs.get("merge_size", self.image_processor.merge_size))
            grids = [
                self.image_processor.get_number_of_image_patches(h, w, kwargs)
                for h, w in image_sizes
            ]
            vision_data["num_image_patches"] = [gh * gw for gh, gw in grids]
            vision_data["num_image_tokens"] = [
                self._num_frame_tokens(gh, gw, merge_size) for gh, gw in grids
            ]
        if video_sizes is not None:
            merge_size = int(kwargs.get("merge_size", self.video_processor.merge_size))
            num_video_tokens: List[int] = []
            for num_frames, h, w in video_sizes:
                _, gt, gh, gw = self.video_processor.get_num_of_video_patches(
                    num_frames, h, w, kwargs
                )
                num_video_tokens.append(gt * self._num_frame_tokens(gh, gw, merge_size))
            vision_data["num_video_tokens"] = num_video_tokens
        return vision_data

    def _expand_placeholders_in_text(
        self,
        texts: List[str],
        image_inputs: Dict[str, torch.Tensor],
        video_inputs: Dict[str, torch.Tensor],
        merge_size: Optional[int] = None,
    ) -> List[str]:
        """Replace each single image/video placeholder token with its per-row expanded run."""
        expanded: List[str] = []
        img_idx = 0
        vid_idx = 0
        num_images = (
            int(image_inputs["image_grid_thw"].shape[0]) if "image_grid_thw" in image_inputs else 0
        )
        num_videos = (
            int(video_inputs["video_grid_thw"].shape[0]) if "video_grid_thw" in video_inputs else 0
        )

        for text in texts:
            if num_images > 0 and self.image_token in text:
                parts = text.split(self.image_token)
                out_parts = [parts[0]]
                for tail in parts[1:]:
                    if img_idx >= num_images:
                        raise ValueError(
                            f"More image placeholders ({img_idx + 1}) than images ({num_images})"
                        )
                    out_parts.append(
                        self.replace_image_token(image_inputs, img_idx, merge_size=merge_size)
                    )
                    out_parts.append(tail)
                    img_idx += 1
                text = "".join(out_parts)

            if num_videos > 0 and self.video_token in text:
                parts = text.split(self.video_token)
                out_parts = [parts[0]]
                for tail in parts[1:]:
                    if vid_idx >= num_videos:
                        raise ValueError(
                            f"More video placeholders ({vid_idx + 1}) than videos ({num_videos})"
                        )
                    out_parts.append(
                        self.replace_video_token(video_inputs, vid_idx, merge_size=merge_size)
                    )
                    out_parts.append(tail)
                    vid_idx += 1
                text = "".join(out_parts)

            expanded.append(text)

        if img_idx != num_images:
            raise ValueError(
                f"Prompt contained {img_idx} image placeholders for {num_images} images"
            )
        if vid_idx != num_videos:
            raise ValueError(
                f"Prompt contained {vid_idx} video placeholders for {num_videos} videos"
            )
        return expanded

    def __call__(
        self,
        *,
        text: Union[str, List[str]],
        images: Optional[Any] = None,
        videos: Optional[Any] = None,
        padding: Union[bool, str] = False,
        add_special_tokens: bool = True,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Process text + optional images/videos into tokenized ``input_ids`` and vision inputs."""
        if self.tokenizer is None:
            raise ValueError("HYV4FlashProcessor requires a tokenizer")

        texts = [text] if isinstance(text, str) else list(text)
        image_inputs: Dict[str, torch.Tensor] = {}
        video_inputs: Dict[str, torch.Tensor] = {}

        if images is not None and (
            isinstance(images, (Image.Image, np.ndarray, torch.Tensor)) or len(images) > 0
        ):
            image_inputs = self.image_processor.preprocess(images, **kwargs)
        if videos is not None and (
            isinstance(videos, (VideoData, np.ndarray, torch.Tensor)) or len(videos) > 0
        ):
            video_inputs = self.video_processor.preprocess(videos, **kwargs)

        expanded_texts = self._expand_placeholders_in_text(
            texts,
            image_inputs,
            video_inputs,
            merge_size=kwargs.get("merge_size"),
        )
        text_inputs = dict(
            self.tokenizer(
                expanded_texts,
                padding=padding,
                add_special_tokens=add_special_tokens,
                return_tensors=return_tensors,
            )
        )
        input_ids = text_inputs["input_ids"]
        mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
        mm_token_type_ids[input_ids == self.image_token_id] = 1
        mm_token_type_ids[input_ids == self.video_token_id] = 2
        text_inputs["mm_token_type_ids"] = mm_token_type_ids

        return {**text_inputs, **image_inputs, **video_inputs}


# ---------------------------------------------------------------------------
# 3D MRoPE index generation (ported verbatim from HF modeling_hy_v4_flash.py)
# ---------------------------------------------------------------------------


def get_vision_position_ids(
    start_position: int,
    grid_thw: Union[Sequence[int], torch.Tensor],
    temp_merge_size: int = 1,
    spatial_merge_size: int = _DEFAULT_MERGE_SIZE,
    time_interval: float = 1.0,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.LongTensor:
    """Compute 3D MRoPE positional indices ``[3, T * (H // s) * (W // s + 1)]`` for one media item.

    Each frame is laid out as ``llm_grid_h = H // s`` rows of ``llm_grid_w + 1 = W // s + 1``
    tokens (including the per-row ``image_newline`` token). All three axes of a frame share the
    frame start offset ``frame_idx * max(llm_grid_h, llm_grid_w + 1) + start_position``:

    - Temporal: ``start_position + T_grid``
    - Height:   ``start_position + H_grid + T_grid``
    - Width:    ``start_position + W_grid + T_grid``
    """
    del time_interval  # unused in HYV4-Flash; kept for HF signature parity
    if isinstance(grid_thw, torch.Tensor):
        t_raw, h_raw, w_raw = (int(v) for v in grid_thw.tolist())
    else:
        t_raw, h_raw, w_raw = (int(v) for v in grid_thw)

    llm_grid_t = t_raw // int(temp_merge_size)
    llm_grid_h = h_raw // int(spatial_merge_size)
    llm_grid_w = w_raw // int(spatial_merge_size)

    frame_stride = max(llm_grid_h, llm_grid_w + 1)
    position_temporal = torch.arange(llm_grid_t, device=device, dtype=torch.long) * frame_stride
    position_height = torch.arange(llm_grid_h, device=device, dtype=torch.long)
    position_width = torch.arange(llm_grid_w + 1, device=device, dtype=torch.long)

    t_grid, h_grid, w_grid = torch.meshgrid(
        position_temporal, position_height, position_width, indexing="ij"
    )
    vision_position_ids = torch.stack([t_grid, h_grid + t_grid, w_grid + t_grid], dim=0).reshape(
        3, -1
    )
    return vision_position_ids + int(start_position)


def get_rope_index(
    config: Optional[PretrainedConfig],
    input_ids: torch.Tensor,
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    mm_token_type_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 3D MRoPE ``(position_ids [3, B, S], mrope_position_deltas [B, 1])`` matching HF
    ``HYV4FlashModel.get_rope_index`` bit-for-bit.

    Derives ``mm_token_type_ids`` (0=text, 1=image, 2=video) from ``input_ids`` when omitted.
    Handles pure-text, image, video, mixed image+video, and padded batches.
    """
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
        if attention_mask is not None and attention_mask.ndim == 1:
            attention_mask = attention_mask.unsqueeze(0)
        if mm_token_type_ids is not None and mm_token_type_ids.ndim == 1:
            mm_token_type_ids = mm_token_type_ids.unsqueeze(0)

    vision_cfg = getattr(config, "vision_config", None) if config is not None else None
    spatial_merge_size = int(
        getattr(vision_cfg, "spatial_merge_size", None)
        or getattr(config, "spatial_merge_size", _DEFAULT_MERGE_SIZE)
    )
    image_token_id = int(getattr(config, "image_token_id", DEFAULT_IMAGE_TOKEN_ID))
    video_token_id = int(getattr(config, "video_token_id", DEFAULT_VIDEO_TOKEN_ID))

    device = input_ids.device
    batch_size, seq_len = input_ids.shape

    if mm_token_type_ids is None:
        mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
        if image_grid_thw is not None:
            mm_token_type_ids[input_ids == image_token_id] = 1
        if video_grid_thw is not None:
            mm_token_type_ids[input_ids == video_token_id] = 2

    position_ids = torch.zeros(3, batch_size, seq_len, dtype=torch.long, device=device)
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }
    mrope_position_deltas: List[int] = []

    for batch_idx in range(batch_size):
        current_input_ids = input_ids[batch_idx]
        input_token_type = mm_token_type_ids[batch_idx]
        if attention_mask is not None:
            valid_mask = attention_mask[batch_idx].bool()
            current_input_ids = current_input_ids[valid_mask]
            input_token_type = input_token_type[valid_mask]
        else:
            valid_mask = None

        if current_input_ids.numel() == 0:
            mrope_position_deltas.append(0)
            continue

        input_type_groups: List[Tuple[int, int, int]] = []
        for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
            entries = list(group)
            input_type_groups.append((int(key), entries[0][0], entries[-1][0] + 1))

        current_pos = 0
        llm_pos_ids_list: List[torch.Tensor] = []
        for modality_type, start_idx, end_idx in input_type_groups:
            run_len = end_idx - start_idx
            if modality_type == 0:
                llm_pos_ids_list.append(
                    torch.arange(run_len, device=device, dtype=torch.long).view(1, -1).expand(3, -1)
                    + current_pos
                )
                current_pos += run_len
            else:
                grid_iter = grid_iters.get(modality_type)
                if grid_iter is None:
                    raise ValueError(
                        f"Found modality_type={modality_type} tokens in prompt without "
                        "matching grid_thw"
                    )
                consumed = 0
                while consumed < run_len:
                    try:
                        grid_thw = next(grid_iter)
                    except StopIteration as err:
                        raise ValueError(
                            f"More modality_type={modality_type} visual runs than grid_thw entries"
                        ) from err
                    vision_pos = get_vision_position_ids(
                        current_pos,
                        grid_thw,
                        temp_merge_size=1,
                        spatial_merge_size=spatial_merge_size,
                        device=device,
                    )
                    item_len = int(vision_pos.shape[1])
                    if consumed + item_len > run_len:
                        raise ValueError(
                            f"Modality {modality_type} placeholder run length ({run_len}) does "
                            f"not match grid_thw item length ({item_len})"
                        )
                    llm_pos_ids_list.append(vision_pos)
                    current_pos = int(vision_pos.max().item()) + 1
                    consumed += item_len

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        if valid_mask is not None:
            position_ids[:, batch_idx, valid_mask] = llm_positions
        else:
            position_ids[:, batch_idx] = llm_positions
        mrope_position_deltas.append(
            int(llm_positions.max().item()) + 1 - int(current_input_ids.numel())
        )

    deltas_tensor = torch.tensor(mrope_position_deltas, dtype=torch.long, device=device).unsqueeze(
        1
    )
    return position_ids, deltas_tensor


# ---------------------------------------------------------------------------
# HYV4FlashDummyInputsBuilder & HYV4FlashInputProcessor
# ---------------------------------------------------------------------------


def _vision_item_partitions(
    mm_data: Dict[str, Any],
    modality: str,
    metadata: MultimodalItemMetadata,
) -> Dict[str, MultimodalItemPartition]:
    pixel_key = "pixel_values" if modality == "image" else "pixel_values_videos"
    grid_key = "image_grid_thw" if modality == "image" else "video_grid_thw"
    lengths = [
        int(enc_len)
        for (item_mod, _), enc_len in zip(metadata.item_refs, metadata.encoder_token_lengths or [])
        if item_mod == modality
    ]
    partitions: Dict[str, MultimodalItemPartition] = {
        grid_key: MultimodalItemPartition.batched(0),
    }
    if pixel_key in mm_data.get(modality, {}):
        partitions[pixel_key] = MultimodalItemPartition.packed(lengths, axis=0)
    return partitions


class HYV4FlashDummyInputsBuilder(BaseMultimodalDummyInputsBuilder):
    """Build deterministic Hy4-Flash multimodal inputs for KV-cache and encoder profiling."""

    def _vision_config(self) -> Any:
        return getattr(self.config, "vision_config", self.config)

    def _vision_pixel_bounds(self, modality: str = "image") -> Tuple[int, int]:
        proc = getattr(self, "processor", None)
        if modality == "image":
            img_proc = getattr(proc, "image_processor", None)
            if img_proc is not None:
                return int(img_proc.min_pixels), int(img_proc.max_pixels)
            vcfg = self._vision_config()
            min_edge = int(getattr(vcfg, "min_image_size", 64))
            max_edge = int(getattr(vcfg, "max_image_size", 2048))
            return min_edge * min_edge, max_edge * max_edge
        if modality == "video":
            vid_proc = getattr(proc, "video_processor", None)
            if vid_proc is not None:
                return int(vid_proc.min_pixels), int(vid_proc.max_pixels)
            return _DEFAULT_VIDEO_MIN_PIXELS, _DEFAULT_VIDEO_MAX_PIXELS
        raise ValueError(f"Unsupported vision modality: {modality}")

    def _size_for_max_tokens(
        self,
        *,
        max_tokens: int,
        min_pixels: int,
        max_pixels: int,
    ) -> Optional[Dict[str, int]]:
        """Largest processor-valid single-frame ``(height, width)`` fitting ``max_tokens``."""
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        vcfg = self._vision_config()
        patch_size = int(getattr(vcfg, "patch_size", _DEFAULT_PATCH_SIZE))
        merge_size = int(getattr(vcfg, "spatial_merge_size", _DEFAULT_MERGE_SIZE))
        unit = patch_size * merge_size
        merge_unit = merge_size * merge_size

        post_merger_budget = max_tokens // merge_unit
        min_post_merger = max(1, math.ceil(min_pixels / (unit * unit)))
        max_post_merger = max(1, max_pixels // (unit * unit))
        post_merger_budget = min(post_merger_budget, max_post_merger)
        if post_merger_budget < min_post_merger:
            return None

        for area in range(post_merger_budget, min_post_merger - 1, -1):
            for divisor in range(math.isqrt(area), 0, -1):
                if area % divisor == 0:
                    h_factor, w_factor = divisor, area // divisor
                    if w_factor / h_factor <= 200:
                        return {
                            "height": unit * h_factor,
                            "width": unit * w_factor,
                            "num_frames": 1,
                        }
                    break
        return None

    def _get_dummy_grid_for_modality(
        self,
        modality: str,
        max_num_encoder_tokens: Optional[int],
    ) -> Optional[Tuple[int, int, int]]:
        vcfg = self._vision_config()
        patch_size = int(getattr(vcfg, "patch_size", _DEFAULT_PATCH_SIZE))
        merge_size = int(getattr(vcfg, "spatial_merge_size", _DEFAULT_MERGE_SIZE))
        max_vit_seq_len = int(getattr(vcfg, "max_vit_seq_len", 16384))
        token_budget = max_num_encoder_tokens
        if token_budget is None:
            _, img_max = self._vision_pixel_bounds("image")
            token_budget = min(max_vit_seq_len, max(1, img_max // (patch_size * patch_size)))
        else:
            token_budget = min(int(token_budget), max_vit_seq_len)

        if modality == "image":
            min_px, max_px = self._vision_pixel_bounds("image")
            size = self._size_for_max_tokens(
                max_tokens=token_budget, min_pixels=min_px, max_pixels=max_px
            )
            if size is None:
                return None
            return (1, size["height"] // patch_size, size["width"] // patch_size)

        if modality == "video":
            _, clip_max_px = self._vision_pixel_bounds("video")
            proc = getattr(self, "processor", None)
            vid_proc = getattr(proc, "video_processor", None)
            frame_max_px = (
                int(vid_proc.max_image_size["longest_edge"])
                if vid_proc is not None
                else _DEFAULT_VIDEO_MAX_IMAGE_SIZE
            )
            # Single-frame minimum for video dummy is 1 merged block (factor x factor).
            unit = patch_size * merge_size
            size = self._size_for_max_tokens(
                max_tokens=token_budget,
                min_pixels=unit * unit,
                max_pixels=min(clip_max_px, frame_max_px),
            )
            if size is None:
                return None
            return (1, size["height"] // patch_size, size["width"] // patch_size)

        raise ValueError(f"Unsupported vision modality: {modality}")

    def get_mm_max_tokens_per_item(
        self,
        max_num_encoder_tokens: Optional[int] = None,
    ) -> Dict[str, int]:
        """Return largest legal pre-merger encoder token count per item for image & video."""
        result: Dict[str, int] = {}
        for modality in ("image", "video"):
            grid = self._get_dummy_grid_for_modality(modality, max_num_encoder_tokens)
            if grid is not None:
                result[modality] = math.prod(grid)
        return result

    def get_max_mm_encoder_output_embeddings(self, max_num_encoder_tokens: int) -> int:
        """Upper bound on post-merger output embeddings (including per-row ``image_newline``).

        For a merged grid of height ``H / s`` and width ``W / s`` with ``W >= s``,
        ``M = T * (H / s) * (W / s + 1) <= (2 / s^2) * T * H * W``; for ``s = 2``, ``M <= N // 2``.
        """
        vcfg = self._vision_config()
        merge_size = int(getattr(vcfg, "spatial_merge_size", _DEFAULT_MERGE_SIZE))
        return max(1, (2 * int(max_num_encoder_tokens)) // (merge_size * merge_size))

    def get_mm_encoder_attention_metadata_capacity(
        self, max_num_tokens: int
    ) -> Optional[Dict[str, int]]:
        """Upper bound on attention frame segments for ``max_num_tokens`` patches."""
        vcfg = self._vision_config()
        merge_size = int(getattr(vcfg, "spatial_merge_size", _DEFAULT_MERGE_SIZE))
        merge_unit = merge_size * merge_size
        return {"attention": max(1, int(max_num_tokens) // merge_unit)}

    def _dummy_vision_data_for_grid(
        self,
        *,
        modality: str,
        grid: Tuple[int, int, int],
        num_items: int,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        if num_items <= 0:
            return {}
        if modality not in ("image", "video"):
            raise ValueError(f"Unsupported vision modality: {modality}")
        vcfg = self._vision_config()
        in_channels = int(getattr(vcfg, "num_channels", 3))
        patch_size = int(getattr(vcfg, "patch_size", _DEFAULT_PATCH_SIZE))
        temporal_patch_size = int(
            getattr(vcfg, "temporal_patch_size", _DEFAULT_TEMPORAL_PATCH_SIZE)
        )
        in_dim = in_channels * temporal_patch_size * patch_size * patch_size
        total_patches = int(num_items) * math.prod(grid)
        target_dtype = dtype or getattr(self, "dtype", torch.bfloat16)
        pixel_values = torch.zeros((total_patches, in_dim), dtype=target_dtype)
        grid_thw = torch.tensor([list(grid)] * num_items, dtype=torch.long)
        pixel_key = "pixel_values" if modality == "image" else "pixel_values_videos"
        grid_key = "image_grid_thw" if modality == "image" else "video_grid_thw"
        return {modality: {pixel_key: pixel_values, grid_key: grid_thw}}

    def get_dummy_mm_data(
        self,
        *,
        max_num_encoder_tokens: int,
        mm_counts: Mapping[str, int],
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Materialize processed dummy vision tensors for KV-cache / encoder profiling."""
        if max_num_encoder_tokens <= 0:
            raise ValueError("max_num_encoder_tokens must be positive")
        vcfg = self._vision_config()
        merge_size = int(getattr(vcfg, "spatial_merge_size", _DEFAULT_MERGE_SIZE))

        mm_data: Dict[str, Any] = {}
        total_tokens = 0
        item_refs: List[Tuple[str, int]] = []
        encoder_token_lengths: List[int] = []
        output_embedding_lengths: List[int] = []

        for modality, num_items in mm_counts.items():
            if modality not in ("image", "video"):
                raise ValueError(f"Unsupported vision modality: {modality}")
            if num_items < 0:
                raise ValueError(
                    f"Multimodal item counts must be non-negative; got {num_items} for {modality}"
                )
            if num_items == 0:
                continue
            grid = self._get_dummy_grid_for_modality(modality, max_num_encoder_tokens)
            if grid is None:
                raise ValueError(
                    f"Hy4-Flash {modality} dummy does not fit within "
                    f"max_num_encoder_tokens={max_num_encoder_tokens}"
                )
            item_tokens = math.prod(grid)
            total_tokens += num_items * item_tokens
            if total_tokens > max_num_encoder_tokens:
                raise ValueError(
                    f"Requested multimodal dummy items ({total_tokens}) exceed "
                    f"max_num_encoder_tokens={max_num_encoder_tokens}"
                )
            mm_data.update(
                self._dummy_vision_data_for_grid(
                    modality=modality, grid=grid, num_items=num_items, dtype=dtype
                )
            )
            item_out = grid[0] * num_frame_tokens(grid[1], grid[2], merge_size)
            item_refs.extend((modality, i) for i in range(num_items))
            encoder_token_lengths.extend([item_tokens] * num_items)
            output_embedding_lengths.extend([item_out] * num_items)

        if item_refs:
            metadata = MultimodalItemMetadata(
                item_refs,
                encoder_token_lengths=encoder_token_lengths,
                output_embedding_lengths=output_embedding_lengths,
            )
            for modality in list(mm_data):
                metadata.input_partitions[modality] = _vision_item_partitions(
                    mm_data, modality, metadata
                )
            mm_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = metadata
        return mm_data


class HYV4FlashInputProcessor(BaseMultimodalInputProcessor, HYV4FlashDummyInputsBuilder):
    """TensorRT-LLM multimodal input processor for ``HYV4FlashForConditionalGeneration``."""

    _registered_model_type: ClassVar[str] = MODEL_TYPE
    supports_tokenization_cache: ClassVar[bool] = True

    def __init__(
        self,
        model_path: str,
        config: PretrainedConfig,
        tokenizer: Optional[PreTrainedTokenizerBase],
        trust_remote_code: bool = True,
        enable_tokenization_cache: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_path=model_path,
            config=config,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
        register_hyv4_flash_placeholder_metadata(__name__)
        self._config = config
        self._model_path = model_path
        self._tokenizer = (
            tokenizer
            if tokenizer is not None
            else AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=trust_remote_code,
                use_fast=self.use_fast,
            )
        )
        self._init_tokenization_cache(
            enable_tokenization_cache and self._tokenizer.num_special_tokens_to_add() == 0,
            self._tokenizer,
        )
        self._processor = HYV4FlashProcessor.from_pretrained(
            model_path=model_path, tokenizer=self._tokenizer, config=config
        )

        text_cfg = getattr(config, "text_config", config)
        raw_dtype = (
            getattr(text_cfg, "dtype", None)
            or getattr(text_cfg, "torch_dtype", None)
            or getattr(config, "dtype", None)
            or getattr(config, "torch_dtype", None)
            or torch.bfloat16
        )
        if isinstance(raw_dtype, str):
            raw_dtype = getattr(torch, raw_dtype, torch.bfloat16)
        self._dtype = raw_dtype if isinstance(raw_dtype, torch.dtype) else torch.bfloat16

        self._image_token_id = int(getattr(config, "image_token_id", DEFAULT_IMAGE_TOKEN_ID))
        self._video_token_id = int(getattr(config, "video_token_id", DEFAULT_VIDEO_TOKEN_ID))
        self._image_start_token_id = int(
            getattr(config, "image_start_token_id", DEFAULT_IMAGE_START_TOKEN_ID)
        )
        self._image_end_token_id = int(
            getattr(config, "image_end_token_id", DEFAULT_IMAGE_END_TOKEN_ID)
        )
        self._video_start_token_id = int(
            getattr(config, "video_start_token_id", DEFAULT_VIDEO_START_TOKEN_ID)
        )
        self._video_end_token_id = int(
            getattr(config, "video_end_token_id", DEFAULT_VIDEO_END_TOKEN_ID)
        )
        vision_cfg = getattr(config, "vision_config", None)
        self.spatial_merge_size = int(
            getattr(vision_cfg, "spatial_merge_size", None)
            or getattr(config, "spatial_merge_size", _DEFAULT_MERGE_SIZE)
        )
        self.temporal_patch_size = int(
            getattr(vision_cfg, "temporal_patch_size", _DEFAULT_TEMPORAL_PATCH_SIZE)
        )

    @property
    def config(self) -> PretrainedConfig:
        return self._config

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self._tokenizer

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def processor(self) -> HYV4FlashProcessor:
        return self._processor

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def get_vocab_size(self) -> int:
        text_cfg = getattr(self._config, "text_config", self._config)
        return int(getattr(text_cfg, "vocab_size", DEFAULT_VOCAB_SIZE))

    def get_mm_token_ids(self) -> Optional[torch.Tensor]:
        """In-vocab image and video placeholder token IDs ``[image_token_id, video_token_id]``."""
        return torch.tensor([self._image_token_id, self._video_token_id], dtype=torch.int32)

    def get_mm_special_token_ids(self) -> Optional[torch.Tensor]:
        """Framing tokens sit outside the expanded placeholder runs, so none are subtracted."""
        return None

    def get_num_tokens_per_image(
        self,
        *,
        image: Union[Image.Image, np.ndarray, torch.Tensor],
        **kwargs: Any,
    ) -> int:
        """Number of visual placeholder tokens emitted for one image (includes per-row newline)."""
        h, w = _image_hw(image)
        grid_h, grid_w = self._processor.image_processor.get_number_of_image_patches(h, w, kwargs)
        merge_size = int(kwargs.get("merge_size", self.spatial_merge_size))
        return num_frame_tokens(grid_h, grid_w, merge_size)

    def get_num_tokens_per_video(
        self,
        *,
        video: Union[
            VideoData, Sequence[Union[Image.Image, np.ndarray, torch.Tensor]], torch.Tensor
        ],
        video_metadata: Optional[dict] = None,
        video_audio: Optional[Any] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> int:
        """Number of visual placeholder tokens emitted for one video clip."""
        del video_metadata, video_audio
        merge_size = int(kwargs.get("merge_size", self.spatial_merge_size))
        if video_grid_thw is not None:
            if video_grid_thw.ndim == 1:
                t, gh, gw = (int(x) for x in video_grid_thw.tolist())
                return t * num_frame_tokens(gh, gw, merge_size)
            return sum(
                int(t) * num_frame_tokens(int(gh), int(gw), merge_size)
                for t, gh, gw in video_grid_thw.tolist()
            )

        if isinstance(video, VideoData):
            frames = video.frames
        else:
            frames = video
        num_frames = (
            int(frames.shape[0]) if isinstance(frames, (torch.Tensor, np.ndarray)) else len(frames)
        )
        first_frame = frames[0]
        frame_h, frame_w = _image_hw(first_frame)
        _, grid_t, grid_h, grid_w = self._processor.video_processor.get_num_of_video_patches(
            num_frames, frame_h, frame_w, kwargs
        )
        return grid_t * num_frame_tokens(grid_h, grid_w, merge_size)

    @staticmethod
    def get_vision_position_ids(
        start_position: int,
        grid_thw: Union[Sequence[int], torch.Tensor],
        temp_merge_size: int = 1,
        spatial_merge_size: int = _DEFAULT_MERGE_SIZE,
        time_interval: float = 1.0,
        device: Optional[Union[str, torch.device]] = None,
    ) -> torch.LongTensor:
        return get_vision_position_ids(
            start_position=start_position,
            grid_thw=grid_thw,
            temp_merge_size=temp_merge_size,
            spatial_merge_size=spatial_merge_size,
            time_interval=time_interval,
            device=device,
        )

    @classmethod
    def get_rope_index(
        cls,
        config: Optional[PretrainedConfig],
        input_ids: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return get_rope_index(
            config=config,
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
        )

    def get_mrope_config(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Build CPU ``mrope_config`` carrying ``mrope_position_ids`` and ``mrope_position_deltas``."""
        mrope_position_ids, mrope_position_deltas = type(self).get_rope_index(
            self._config,
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
        )
        max_i32 = torch.iinfo(torch.int32).max
        if mrope_position_ids.numel() > 0:
            if (
                int(mrope_position_ids.min().item()) < 0
                or int(mrope_position_ids.max().item()) > max_i32
            ):
                raise ValueError("Hy4-Flash mRoPE positions exceed int32 bounds")
        return {
            "mrope_position_ids": mrope_position_ids.to("cpu", dtype=torch.long).clone(),
            "mrope_position_deltas": mrope_position_deltas.to("cpu", dtype=torch.int32).clone(),
        }

    def export_decode_state(self, multimodal_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Serialize portable ``mrope_config`` for disaggregated decode restoration."""
        mrope_cfg = multimodal_data.get("mrope_config")
        if mrope_cfg is None:
            return None
        return {
            "mrope_config": {
                name: {
                    "shape": list(mrope_cfg[name].shape),
                    "data": base64.b64encode(
                        mrope_cfg[name].detach().cpu().numpy().astype("<i8").tobytes()
                    ).decode("ascii"),
                }
                for name in ("mrope_position_ids", "mrope_position_deltas")
            }
        }

    def restore_decode_state(
        self,
        state: Dict[str, Any],
        prompt_length: int,
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Restore and validate portable ``mrope_config`` on a disaggregated decode worker."""
        if set(state) != {"mrope_config"}:
            raise ValueError("invalid Hy4-Flash decode state")
        config_dict = state["mrope_config"]
        if not isinstance(config_dict, dict) or set(config_dict) != {
            "mrope_position_ids",
            "mrope_position_deltas",
        }:
            raise ValueError("invalid Hy4-Flash mRoPE fields")

        arrays: Dict[str, np.ndarray] = {}
        for name, value in config_dict.items():
            expected_shape = (3, 1, prompt_length) if name == "mrope_position_ids" else (1, 1)
            if not isinstance(value, dict) or set(value) != {"shape", "data"}:
                raise ValueError(f"invalid Hy4-Flash {name} descriptor")
            shape = value["shape"]
            if (
                not isinstance(shape, list)
                or any(type(size) not in (int, float) for size in shape)
                or shape != list(expected_shape)
            ):
                raise ValueError(f"invalid Hy4-Flash {name} shape")
            expected_bytes = math.prod(expected_shape) * 8
            encoded = value["data"]
            if not isinstance(encoded, str) or len(encoded) > ((expected_bytes + 2) // 3) * 4:
                raise ValueError(f"invalid Hy4-Flash {name} encoded length")
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (ValueError, UnicodeError) as err:
                raise ValueError(f"invalid Hy4-Flash {name} encoding") from err
            if len(raw) != expected_bytes:
                raise ValueError(f"invalid Hy4-Flash {name} byte length")
            arrays[name] = np.frombuffer(raw, dtype="<i8").astype(np.int64).reshape(expected_shape)

        text_cfg = getattr(self._config, "text_config", self._config)
        max_positions = int(getattr(text_cfg, "max_position_embeddings", 1048576))
        if max_length is None:
            max_length = max_positions
        if prompt_length <= 0 or max_length < prompt_length:
            raise ValueError("invalid Hy4-Flash mRoPE prompt length")
        positions = arrays["mrope_position_ids"]
        if np.any(positions < 0) or np.any(positions >= max_positions):
            raise ValueError("Hy4-Flash mRoPE positions exceed model bounds")
        delta = int(arrays["mrope_position_deltas"][0, 0])
        if delta != int(positions.max()) + 1 - prompt_length:
            raise ValueError("inconsistent Hy4-Flash mRoPE position delta")
        last_position = max_length - 1 + delta
        if not 0 <= last_position < max_positions:
            raise ValueError("Hy4-Flash mRoPE decode positions exceed model bounds")

        arrays["mrope_position_deltas"] = arrays["mrope_position_deltas"].astype(np.int32)
        return {"mrope_config": {name: torch.from_numpy(arr) for name, arr in arrays.items()}}

    def get_mm_item_metadata(
        self,
        prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
        mm_item_order: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[MultimodalItemMetadata]:
        """Return prompt-ordered item refs, pre-merger patch counts, post-merger row counts,
        and input partitions for images and videos."""
        prepared = get_multimodal_item_metadata(multimodal_data)
        if multimodal_data.get("multimodal_embedding") is not None:
            return prepared

        grids_by_modality: Dict[str, List[Tuple[int, int, int]]] = {}
        for modality, grid_key in (("image", "image_grid_thw"), ("video", "video_grid_thw")):
            bucket = multimodal_data.get(modality)
            if isinstance(bucket, dict) and bucket.get(grid_key) is not None:
                grids_by_modality[modality] = [
                    tuple(int(v) for v in row) for row in torch.as_tensor(bucket[grid_key]).tolist()
                ]
        if not grids_by_modality:
            return prepared

        if mm_item_order:
            item_refs: List[Tuple[str, int]] = [
                (entry["modality"], int(entry["index"])) for entry in mm_item_order
            ]
        elif prepared is not None:
            item_refs = list(prepared.item_refs)
        elif len(grids_by_modality) == 1:
            only_mod, only_grids = next(iter(grids_by_modality.items()))
            item_refs = [(only_mod, i) for i in range(len(only_grids))]
        else:
            # Infer prompt order by walking image/video placeholder runs in prompt_token_ids.
            item_refs = self._infer_item_refs_from_prompt(prompt_token_ids, grids_by_modality)

        merge_size = self.spatial_merge_size
        encoder_lengths: List[int] = []
        output_lengths: List[int] = []
        for modality, idx in item_refs:
            t, h, w = grids_by_modality[modality][idx]
            encoder_lengths.append(t * h * w)
            output_lengths.append(t * num_frame_tokens(h, w, merge_size))

        metadata = MultimodalItemMetadata(
            item_refs,
            encoder_token_lengths=encoder_lengths,
            output_embedding_lengths=output_lengths,
        )
        for modality in grids_by_modality:
            metadata.input_partitions[modality] = _vision_item_partitions(
                multimodal_data, modality, metadata
            )
        return metadata

    def _infer_item_refs_from_prompt(
        self,
        prompt_token_ids: List[int],
        grids_by_modality: Dict[str, List[Tuple[int, int, int]]],
    ) -> List[Tuple[str, int]]:
        """Walk placeholder runs in ``prompt_token_ids`` to recover mixed image/video order."""
        merge_size = self.spatial_merge_size
        cursors = {mod: 0 for mod in grids_by_modality}
        item_refs: List[Tuple[str, int]] = []
        i = 0
        n = len(prompt_token_ids)
        while i < n:
            tok = prompt_token_ids[i]
            if tok == self._image_token_id:
                modality = "image"
            elif tok == self._video_token_id:
                modality = "video"
            else:
                i += 1
                continue
            j = i
            while j < n and prompt_token_ids[j] == tok:
                j += 1
            run_len = j - i
            consumed = 0
            while consumed < run_len:
                idx = cursors[modality]
                if idx >= len(grids_by_modality[modality]):
                    raise ValueError(f"More {modality} placeholder runs in prompt than grids")
                t, h, w = grids_by_modality[modality][idx]
                item_len = t * num_frame_tokens(h, w, merge_size)
                if consumed + item_len > run_len:
                    raise ValueError(
                        f"{modality} placeholder run ({run_len}) does not match grid length ({item_len})"
                    )
                item_refs.append((modality, idx))
                cursors[modality] += 1
                consumed += item_len
            i = j
        return item_refs

    @torch.inference_mode()
    def call_with_text_prompt(
        self,
        inputs: TextPrompt,
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Tokenize text prompt and preprocess images/videos + 3D MRoPE coordinates."""
        text_prompt = inputs.get("prompt")
        mm_data = inputs.get("multi_modal_data") or {}
        mm_processor_kwargs = inputs.get("mm_processor_kwargs") or {}

        unsupported = sorted(
            modality
            for modality, items in mm_data.items()
            if modality not in ("image", "video") and items
        )
        if unsupported:
            raise ValueError(
                f"HYV4FlashInputProcessor supports image/video only, got {unsupported}"
            )

        images = mm_data.get("image")
        videos = mm_data.get("video")
        has_images = bool(images)
        has_videos = bool(videos)

        # Text-only fast path: skip vision processor and emit no multimodal_data / mrope_config.
        if not has_images and not has_videos:
            cached = self._encode_with_tokenization_cache(
                text_prompt, sampling_params, adds_no_special_tokens=True
            )
            if cached is not None:
                return cached, None
            add_special = (
                True if sampling_params is None else bool(sampling_params.add_special_tokens)
            )
            ids = (
                self._tokenizer(
                    text_prompt,
                    add_special_tokens=add_special,
                    return_tensors="pt",
                )
                .input_ids[0]
                .to(torch.int32)
                .tolist()
            )
            if sampling_params is not None and sampling_params.truncate_prompt_tokens is not None:
                ids = ids[-sampling_params.truncate_prompt_tokens :]
            return ids, None

        add_special = True if sampling_params is None else bool(sampling_params.add_special_tokens)
        processed = self._processor(
            text=[text_prompt],
            images=images if has_images else None,
            videos=videos if has_videos else None,
            padding=False,
            add_special_tokens=add_special,
            return_tensors="pt",
            **mm_processor_kwargs,
        )

        multimodal_data: Dict[str, Any] = {}
        if "pixel_values" in processed:
            multimodal_data["image"] = {
                "pixel_values": processed["pixel_values"].to(self._dtype),
                "image_grid_thw": processed["image_grid_thw"].to(dtype=torch.long),
            }
        if "pixel_values_videos" in processed:
            multimodal_data["video"] = {
                "pixel_values_videos": processed["pixel_values_videos"].to(self._dtype),
                "video_grid_thw": processed["video_grid_thw"].to(dtype=torch.long),
            }

        mrope_config = self.get_mrope_config(
            processed["input_ids"],
            image_grid_thw=processed.get("image_grid_thw"),
            video_grid_thw=processed.get("video_grid_thw"),
            attention_mask=processed.get("attention_mask"),
            mm_token_type_ids=processed.get("mm_token_type_ids"),
        )
        multimodal_data["mrope_config"] = mrope_config

        prompt_token_ids = processed["input_ids"][0].to(torch.int32).tolist()
        return prompt_token_ids, {"multimodal_data": multimodal_data}
