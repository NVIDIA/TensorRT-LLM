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
"""Request inputs of the Cosmos3 multiview (camera rig) RGB transfer pipeline.

A multiview request names its cameras and their per-camera inputs in
``extra_params["multiview"]``:

.. code-block:: python

    {
        "model_mode": "image2video",  # or "text2video" or "video2video"
        "views": [
            {
                "camera_key": "camera_front_wide_120fov",
                "caption": "...",  # this camera's caption text
                "control": b"...",  # WSM control video (encoded bytes or uint8 [T, H, W, 3])
                "vision": b"...",  # conditioning media, see below
            },
        ],
        "per_view_negative_prompt": "...",  # optional, one text for every camera
        "control_guidance": 1.0,  # optional; only 1.0 is supported
        "flow_shift": 10.0,  # optional
    }

``control`` is given for every camera (WSM transfer) or for none. Without controls the
cameras are generated from their captions and ``vision`` media alone, as the reference
generates a multiview sample without a transfer hint: no multiview system prompt (the system
turn follows the checkpoint's ``vlm_config.use_system_prompt``), no control sentence in the
captions and no control item in the token sequence. The released checkpoints were
trained with a control dropout rate of 0.0, so their output quality without controls is not
established. ``vision`` is given for every camera or for none:
``text2video`` takes none; ``image2video`` conditions latent frame 0 of every camera on the
first frame of its ``vision`` video; ``video2video`` conditions latent frames 0 and 1 of every
camera on the first ``1 + 4 * 1`` frames of its ``vision`` video.

The request ``height`` x ``width`` must be one of the resolution buckets of
:data:`MULTIVIEW_VIDEO_SIZES`; the bucket's aspect-ratio label is what the captions carry. The
frame count is rounded up to the next ``1 + 4 * k``.

The module also holds the per-camera pixel preparation: cover resize with antialiased bilinear
interpolation and a center crop, the ``[-1, 1]`` round trip back to uint8 levels, and the
repeat-last-frame temporal padding.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Tuple, Union

import torch

from tensorrt_llm.logger import logger

MULTIVIEW_EXTRA_PARAM = "multiview"
MODEL_MODES = ("image2video", "text2video", "video2video")
SUPPORTED_FPS = 30.0
SUPPORTED_CONTROL_GUIDANCE = 1.0
DEFAULT_FLOW_SHIFT = 10.0
MAX_GUIDANCE = 7.0
# Frames per latent frame of the checkpoints' VAE; a frame count is 1 + TEMPORAL_COMPRESSION * k.
TEMPORAL_COMPRESSION = 4
# Latent frames of every camera's target that start clean and stay fixed, per model mode (the
# reference defaults for no, image and video conditioning).
CONDITION_LATENT_FRAMES: Mapping[str, Tuple[int, ...]] = {
    "text2video": (),
    "image2video": (0,),
    "video2video": (0, 1),
}

# Video resolution buckets of the reference framework, tier -> aspect-ratio label -> (width,
# height) in pixels, for the 480p and 720p tiers and the five inference aspect ratios. The label
# is the form the captions carry.
MULTIVIEW_VIDEO_SIZES: Mapping[str, Mapping[str, Tuple[int, int]]] = {
    "480": {
        "1,1": (640, 640),
        "4,3": (736, 544),
        "3,4": (544, 736),
        "16,9": (832, 480),
        "9,16": (480, 832),
    },
    "720": {
        "1,1": (960, 960),
        "4,3": (1104, 832),
        "3,4": (832, 1104),
        "16,9": (1280, 720),
        "9,16": (720, 1280),
    },
}

_REQUEST_KEYS = frozenset(
    {"model_mode", "views", "per_view_negative_prompt", "control_guidance", "flow_shift"}
)
_VIEW_KEYS = frozenset({"camera_key", "caption", "control", "vision"})

Media = Union[bytes, torch.Tensor]


@dataclass(frozen=True)
class Cosmos3MultiviewView:
    camera_key: str
    caption: str
    control: Optional[Media]
    vision: Optional[Media]


@dataclass(frozen=True)
class Cosmos3MultiviewRequest:
    """A validated multiview request; cameras in request order."""

    views: Tuple[Cosmos3MultiviewView, ...]
    model_mode: str
    per_view_negative_prompt: Optional[str]
    flow_shift: float
    height: int
    width: int
    num_frames: int
    fps: float
    num_inference_steps: int
    guidance_scale: float
    seed: int
    # Aspect-ratio label of the (height, width) bucket, e.g. "16,9".
    aspect_ratio: str

    @property
    def camera_keys(self) -> Tuple[str, ...]:
        return tuple(view.camera_key for view in self.views)

    @property
    def has_control(self) -> bool:
        """Whether the cameras carry control videos (every camera does, or none)."""
        return self.views[0].control is not None

    @property
    def condition_latent_frames(self) -> Tuple[int, ...]:
        """Latent frames of every camera's target that are conditioned (start clean)."""
        return CONDITION_LATENT_FRAMES[self.model_mode]

    @property
    def num_vision_frames(self) -> int:
        """Leading frames read from each camera's ``vision`` media: the pixel frames that
        encode to the conditioned latent frames (0 when nothing is conditioned)."""
        frames = self.condition_latent_frames
        return max(frames) * TEMPORAL_COMPRESSION + 1 if frames else 0


def _is_media(value: Any) -> bool:
    return isinstance(value, (bytes, torch.Tensor))


def validate_multiview_extra_param(value: Any) -> None:
    """Structural check of ``extra_params["multiview"]`` (no model knowledge needed).

    Raises:
        ValueError: on a malformed block, unknown keys, a duplicate camera, a camera without
            a caption, empty media (``b""`` or an empty tensor), controls or conditioning media
            given for only some cameras, or media that contradicts ``model_mode``.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"must be an object, got {type(value).__name__}.")
    # Python callers may pass non-string keys; sort by str so mixed key types do not raise.
    unknown = sorted(set(value) - _REQUEST_KEYS, key=str)
    if unknown:
        raise ValueError(f"unknown keys {unknown}; supported: {sorted(_REQUEST_KEYS)}.")
    model_mode = value.get("model_mode")
    if model_mode not in MODEL_MODES:
        raise ValueError(f"model_mode must be one of {list(MODEL_MODES)}, got {model_mode!r}.")
    views = value.get("views")
    if not isinstance(views, (list, tuple)) or not views:
        raise ValueError("views must be a non-empty list of cameras.")
    keys = []
    for index, view in enumerate(views):
        if not isinstance(view, Mapping):
            raise ValueError(f"views[{index}] must be an object.")
        unknown = sorted(set(view) - _VIEW_KEYS, key=str)
        if unknown:
            raise ValueError(f"views[{index}] has unknown keys {unknown}.")
        camera_key = view.get("camera_key")
        if not isinstance(camera_key, str) or not camera_key:
            raise ValueError(f"views[{index}].camera_key must be a non-empty string.")
        keys.append(camera_key)
        caption = view.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"views[{index}] ({camera_key}) needs a non-empty caption.")
        for media_key in ("control", "vision"):
            media = view.get(media_key)
            if media is not None and not _is_media(media):
                raise ValueError(
                    f"views[{index}].{media_key} must be encoded video bytes or a uint8 "
                    f"[T, H, W, 3] tensor, got {type(media).__name__}."
                )
            if isinstance(media, bytes):
                empty = not media
            else:
                empty = isinstance(media, torch.Tensor) and media.numel() == 0
            if empty:
                raise ValueError(
                    f"views[{index}].{media_key} is empty; send encoded video bytes or a "
                    "non-empty uint8 [T, H, W, 3] tensor, or omit it."
                )
            if isinstance(media, torch.Tensor) and (
                media.dtype != torch.uint8 or media.dim() != 4 or media.shape[-1] != 3
            ):
                raise ValueError(
                    f"views[{index}].{media_key} must be a uint8 [T, H, W, 3] tensor, got "
                    f"{media.dtype} {tuple(media.shape)}."
                )
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate camera_key {duplicates}.")

    with_control = [view.get("control") is not None for view in views]
    if any(with_control) and not all(with_control):
        raise ValueError("control must be given for every camera or for none.")
    with_vision = [view.get("vision") is not None for view in views]
    if any(with_vision) and not all(with_vision):
        raise ValueError(
            "vision must be given for every camera or for none (view completion is not supported)."
        )
    if model_mode == "text2video":
        if any(with_vision):
            raise ValueError(
                "text2video does not use vision inputs; send model_mode='image2video' or "
                "'video2video' to condition on them."
            )
    elif not all(with_vision):
        media = "conditioning frame" if model_mode == "image2video" else "conditioning video"
        raise ValueError(f"{model_mode} needs a vision input ({media}) for every camera.")

    negative = value.get("per_view_negative_prompt")
    if negative is not None and not isinstance(negative, str):
        raise ValueError("per_view_negative_prompt must be a string.")
    control_guidance = value.get("control_guidance", SUPPORTED_CONTROL_GUIDANCE)
    if (
        isinstance(control_guidance, bool)
        or not isinstance(control_guidance, (int, float))
        or float(control_guidance) != SUPPORTED_CONTROL_GUIDANCE
    ):
        raise ValueError(
            f"control_guidance must be {SUPPORTED_CONTROL_GUIDANCE} (no separate control "
            f"guidance is defined for multiview RGB transfer), got {control_guidance!r}."
        )
    flow_shift = value.get("flow_shift", DEFAULT_FLOW_SHIFT)
    if (
        isinstance(flow_shift, bool)
        or not isinstance(flow_shift, (int, float))
        or not math.isfinite(flow_shift)
        or flow_shift <= 0
    ):
        raise ValueError(f"flow_shift must be a positive finite number, got {flow_shift!r}.")


def multiview_resolution(height: int, width: int) -> Tuple[str, str]:
    """``(tier, aspect-ratio label)`` of the :data:`MULTIVIEW_VIDEO_SIZES` bucket of a size.

    Raises:
        ValueError: if ``height`` x ``width`` is not a bucket.
    """
    for tier, sizes in MULTIVIEW_VIDEO_SIZES.items():
        for aspect_ratio, size in sizes.items():
            if size == (width, height):
                return tier, aspect_ratio
    supported = ", ".join(
        f"{h}x{w} ({tier}p {aspect_ratio.replace(',', ':')})"
        for tier, sizes in MULTIVIEW_VIDEO_SIZES.items()
        for aspect_ratio, (w, h) in sizes.items()
    )
    raise ValueError(
        f"Cosmos3 multiview does not support height x width {height}x{width}; supported "
        f"(height x width): {supported}."
    )


def round_up_num_frames(num_frames: int) -> int:
    """The smallest ``1 + TEMPORAL_COMPRESSION * k`` frame count not below ``num_frames``.

    Raises:
        ValueError: if ``num_frames`` is below 1.
    """
    if num_frames < 1:
        raise ValueError(f"Cosmos3 multiview: num_frames must be >= 1, got {num_frames}.")
    steps = math.ceil((num_frames - 1) / TEMPORAL_COMPRESSION)
    return steps * TEMPORAL_COMPRESSION + 1


def resolve_multiview_request(
    prompt: Any,
    params: Any,
    *,
    max_views: int = 1,
) -> Cosmos3MultiviewRequest:
    """Validate a request and resolve it into a :class:`Cosmos3MultiviewRequest`.

    ``prompt`` must be empty: an empty string, or a list or tuple holding one empty string (the
    form VisualGen passes a single prompt in). ``params`` carries ``VisualGenParams`` fields;
    ``None`` fields must already hold the pipeline defaults. ``num_frames`` is rounded up to the
    next ``1 + 4 * k``.

    Raises:
        ValueError: on any invalid or unsupported field (see
            :func:`validate_multiview_extra_param` for the per-camera rules), including a
            ``height`` x ``width`` outside :data:`MULTIVIEW_VIDEO_SIZES` or more than
            ``max_views`` cameras.
    """
    if isinstance(prompt, (list, tuple)):
        # VisualGen passes a single prompt as a one-element list.
        if len(prompt) != 1:
            raise ValueError(
                "Cosmos3 multiview generates one sample per request; got a prompt list of "
                f"{len(prompt)}."
            )
        prompt = prompt[0]
    if prompt:
        raise ValueError(
            "Cosmos3 multiview takes one caption per camera in extra_params['multiview'] "
            "views; the request prompt must be empty."
        )
    if getattr(params, "num_images_per_prompt", 1) != 1:
        raise ValueError("Cosmos3 multiview generates one sample per request (batch size 1).")
    if getattr(params, "negative_prompt", None) is not None:
        raise ValueError(
            "Cosmos3 multiview does not use negative_prompt; pass per_view_negative_prompt in "
            "extra_params['multiview'] (it applies to every camera)."
        )
    for field_name in ("image_reference", "video_reference", "audio_reference"):
        if getattr(params, field_name, None):
            raise ValueError(
                f"Cosmos3 multiview takes per-camera media in extra_params['multiview']; "
                f"{field_name} is not used."
            )
    block = (getattr(params, "extra_params", None) or {}).get(MULTIVIEW_EXTRA_PARAM)
    if block is None:
        raise ValueError("Cosmos3 multiview requires extra_params['multiview'].")
    try:
        validate_multiview_extra_param(block)
    except ValueError as exc:
        raise ValueError(f"Cosmos3 multiview extra_params['multiview']: {exc}") from exc

    fps = float(params.frame_rate) if params.frame_rate is not None else SUPPORTED_FPS
    if fps != SUPPORTED_FPS:
        raise ValueError(
            f"Cosmos3 multiview checkpoints are trained at {SUPPORTED_FPS:g} fps; got "
            f"frame_rate={params.frame_rate}."
        )
    guidance_scale = float(params.guidance_scale)
    if not 0.0 <= guidance_scale <= MAX_GUIDANCE:
        raise ValueError(f"guidance_scale must be in [0, {MAX_GUIDANCE:g}], got {guidance_scale}.")
    if params.num_inference_steps is None or int(params.num_inference_steps) < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {params.num_inference_steps}.")
    if params.seed is None:
        raise ValueError("Cosmos3 multiview requires a seed.")
    height, width = int(params.height), int(params.width)
    _, aspect_ratio = multiview_resolution(height, width)
    num_frames = round_up_num_frames(int(params.num_frames))
    if num_frames != int(params.num_frames):
        logger.info(
            f"Cosmos3 multiview: num_frames {params.num_frames} rounded up to {num_frames} "
            f"(1 + {TEMPORAL_COMPRESSION} * k)."
        )
    model_mode = block["model_mode"]
    condition_frames = CONDITION_LATENT_FRAMES[model_mode]
    latent_frames = (num_frames - 1) // TEMPORAL_COMPRESSION + 1
    if condition_frames and max(condition_frames) >= latent_frames:
        raise ValueError(
            f"{model_mode} conditions latent frames {list(condition_frames)} of every camera; "
            f"num_frames must be at least {max(condition_frames) * TEMPORAL_COMPRESSION + 1}, "
            f"got {params.num_frames}."
        )

    views = tuple(
        Cosmos3MultiviewView(
            camera_key=view["camera_key"],
            caption=view["caption"],
            control=view.get("control"),
            vision=view.get("vision"),
        )
        for view in block["views"]
    )
    if len(views) > max_views:
        raise ValueError(
            f"Cosmos3 multiview supports up to {max_views} camera view(s); got {len(views)}."
        )
    return Cosmos3MultiviewRequest(
        views=views,
        model_mode=model_mode,
        per_view_negative_prompt=block.get("per_view_negative_prompt") or None,
        flow_shift=float(block.get("flow_shift", DEFAULT_FLOW_SHIFT)),
        height=height,
        width=width,
        num_frames=num_frames,
        fps=fps,
        num_inference_steps=int(params.num_inference_steps),
        guidance_scale=guidance_scale,
        seed=int(params.seed),
        aspect_ratio=aspect_ratio,
    )


# ---------------------------------------------------------------------------
# Per-camera pixels
# ---------------------------------------------------------------------------


def resize_center_crop(frames_tchw: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Cover-resize (antialiased bilinear) and center-crop float ``[T, 3, h, w]`` frames."""
    import torchvision.transforms.functional as TF

    orig_h, orig_w = frames_tchw.shape[2], frames_tchw.shape[3]
    ratio = max(width / orig_w, height / orig_h)
    resize_h = int(math.ceil(ratio * orig_h))
    resize_w = int(math.ceil(ratio * orig_w))
    frames = TF.resize(
        frames_tchw,
        [resize_h, resize_w],
        interpolation=TF.InterpolationMode.BILINEAR,
        antialias=True,
    )
    return TF.center_crop(frames, [height, width])


def prepare_view_pixels(frames_thwc: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Decoded uint8 ``[T, h, w, 3]`` frames -> uint8 ``[3, T, height, width]`` model levels.

    Resize and crop in float, map to ``[-1, 1]``, then back to rounded uint8 levels.
    """
    if frames_thwc.dtype != torch.uint8 or frames_thwc.dim() != 4 or frames_thwc.shape[-1] != 3:
        raise ValueError(
            f"Cosmos3 multiview media must be uint8 [T, H, W, 3], got {frames_thwc.dtype} "
            f"{tuple(frames_thwc.shape)}."
        )
    if frames_thwc.shape[0] == 0:
        raise ValueError("Cosmos3 multiview media has no frames.")
    frames = frames_thwc.permute(0, 3, 1, 2).float()
    frames = resize_center_crop(frames, height, width)
    normalized = frames / 127.5 - 1.0
    levels = ((normalized + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return levels.permute(1, 0, 2, 3).contiguous()


def pad_view_frames(frames_cthw: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Keep the first ``num_frames`` frames, repeating the last one when there are fewer."""
    if frames_cthw.dim() != 4 or frames_cthw.shape[0] != 3 or frames_cthw.shape[1] == 0:
        raise ValueError(
            f"Cosmos3 multiview frames must be a non-empty [3, T, H, W] tensor, got "
            f"{tuple(frames_cthw.shape)}."
        )
    kept = frames_cthw[:, :num_frames]
    if kept.shape[1] < num_frames:
        tail = kept[:, -1:].expand(-1, num_frames - kept.shape[1], -1, -1)
        kept = torch.cat([kept, tail], dim=1)
    return kept.contiguous()


def load_view_media(
    media: Media,
    *,
    height: int,
    width: int,
    max_frames: int,
    decode: Callable[[bytes, int], torch.Tensor],
) -> torch.Tensor:
    """One camera's media -> uint8 ``[3, min(T, max_frames), height, width]`` model levels.

    ``decode(data, max_frames)`` turns encoded bytes into uint8 ``[T, h, w, 3]`` frames at the
    source resolution.
    """
    frames = decode(media, max_frames) if isinstance(media, bytes) else media[:max_frames]
    return prepare_view_pixels(frames, height, width)


def normalize_levels(levels_cthw: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 ``[3, T, H, W]`` levels -> float32 ``[1, 3, T, H, W]`` in ``[-1, 1]``."""
    video = levels_cthw.to(device=device).to(dtype=torch.float32)
    video.div_(127.5).sub_(1.0)
    return video.unsqueeze(0)


def frames_to_uint8(video_01: torch.Tensor) -> torch.Tensor:
    """float ``[C, T, H, W]`` in ``[0, 1]`` -> uint8 ``[T, H, W, C]``, truncating ``x * 255``."""
    return (video_01.float() * 255).to(torch.uint8).permute(1, 2, 3, 0).contiguous()


__all__ = [
    "CONDITION_LATENT_FRAMES",
    "MULTIVIEW_EXTRA_PARAM",
    "MULTIVIEW_VIDEO_SIZES",
    "Cosmos3MultiviewRequest",
    "Cosmos3MultiviewView",
    "frames_to_uint8",
    "load_view_media",
    "multiview_resolution",
    "normalize_levels",
    "pad_view_frames",
    "prepare_view_pixels",
    "resize_center_crop",
    "resolve_multiview_request",
    "round_up_num_frames",
    "validate_multiview_extra_param",
]
