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
        "control_guidance": 1.0,  # optional (None = default); only 1.0 is supported
        "flow_shift": 10.0,  # optional (None = default)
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

import functools
import json
import math
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Collection, Dict, Iterable, Mapping, Optional, Tuple, Union

import torch

from tensorrt_llm._torch.visual_gen.models.cosmos3.defaults import (
    COSMOS3_DEFAULTS,
    COSMOS3_T2I_SYSTEM_PROMPT,
    VIDEO_RES_SIZE_INFO,
    checkpoint_row,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
    _parse_json_object,
    check_rig_cameras,
    multiview_system_prompt,
    tokenize_caption,
)
from tensorrt_llm.inputs.media_io import sniff_media_kind
from tensorrt_llm.logger import logger
from tensorrt_llm.media.decoding import video_stream_info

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
    tier: VIDEO_RES_SIZE_INFO[tier] for tier in ("480", "720")
}

# Largest coded frame size (width * height, 4K UHD) of an encoded camera video; larger streams
# are rejected before any frame is decoded.
MAX_CAMERA_VIDEO_PIXELS = 3840 * 2160
# Largest cover-resize size (resize_h * resize_w, see cover_resize_size) of a camera's media,
# encoded video or uint8 tensor, at the request bucket; larger ones are rejected before any
# frame is decoded or resized (check_cover_resize_budget). It is the coded-size budget, so a
# resized frame holds no more pixels than the largest accepted coded frame. A source of aspect
# ratio a (width / height) wider than a bucket of height h resizes to h x ceil(h * a), one taller
# than a bucket of width w to ceil(w / a) x w; no bucket side is above 1280, so every source with
# 1/5 <= a <= 5 is admitted at every bucket (1280 * ceil(1280 * 5) = 8192000 <= 8294400). The
# largest resize of a 16:9 or 9:16 source (4K UHD, 1080p or the checkpoint's 1280x720 sample
# clips) is 1280 x 2276 = 2913280 pixels, at the 720p bucket of the other orientation.
MAX_CAMERA_RESIZE_PIXELS = MAX_CAMERA_VIDEO_PIXELS
# Most chat-template tokens a camera caption may take (see check_caption_tokens): the Cosmos3
# video default max_sequence_length of the Qwen3 trunk the multiview checkpoints share (the
# defaults row of a Qwen3 checkpoint without a rollout block: Nano, Super).
_QWEN3_DEFAULTS_ROW = checkpoint_row("qwen3", has_rollout=False)
MAX_CAPTION_TOKENS: int = COSMOS3_DEFAULTS[_QWEN3_DEFAULTS_ROW]["video"]["max_sequence_length"]
# Frames converted to float32 and resized at a time by prepare_view_pixels.
PIXEL_CHUNK_FRAMES = 8
# Frames of an encoded camera video decoded per batch; one prepare_view_pixels chunk, so a
# clip converted batch by batch is converted in the same chunks as a whole decoded clip.
CAMERA_DECODE_BATCH_FRAMES = PIXEL_CHUNK_FRAMES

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


@functools.lru_cache(maxsize=1)
def _camera_video_probe_available() -> bool:
    """Whether PyNvVideoCodec, whose CPU demuxer :func:`video_stream_info` uses, loads here.

    Its import raises ``ImportError`` when it is not installed and ``RuntimeError`` when the
    NVIDIA driver library it checks at import is missing or too old.
    """
    try:
        import PyNvVideoCodec  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    return True


def _probe_camera_video(media: bytes, name: str) -> None:
    """Demux an encoded camera video's container header on the CPU and check its frame size.

    Raises:
        ValueError: if the container cannot be demuxed or reports no usable frame size, or
            its coded frame size exceeds :data:`MAX_CAMERA_VIDEO_PIXELS`.
    """
    info = video_stream_info(media)
    if info is None:
        raise ValueError(
            f"{name} could not be demuxed: it is corrupt, truncated or not a supported video "
            "container, or reports no usable frame size."
        )
    pixels = info.width * info.height
    if pixels > MAX_CAMERA_VIDEO_PIXELS:
        raise ValueError(
            f"{name} is {info.width}x{info.height} ({pixels} pixels per frame); at most "
            f"{MAX_CAMERA_VIDEO_PIXELS} (3840x2160) are supported."
        )


def _check_view_count(num_views: int, max_views: int) -> None:
    """Reject a request with more than ``max_views`` cameras.

    Raises:
        ValueError: if ``num_views`` exceeds ``max_views``.
    """
    if num_views > max_views:
        raise ValueError(
            f"Cosmos3 multiview supports up to {max_views} camera view(s); got {num_views}."
        )


def caption_system_prompt(has_control: bool, vlm_use_system_prompt: bool) -> Optional[str]:
    """The system turn the pipeline tokenizes a request's camera captions after.

    With controls it is the AV multiview transfer prompt; without controls it is the default
    image system prompt when the checkpoint's ``vlm_config.use_system_prompt`` is true, else
    there is none.
    """
    if has_control:
        return multiview_system_prompt(None)
    return COSMOS3_T2I_SYSTEM_PROMPT if vlm_use_system_prompt else None


def max_token_bytes(tokenizer: Any) -> Optional[int]:
    """Most UTF-8 bytes of normalized text one token of ``tokenizer`` stands for.

    It is the longest entry of ``tokenizer.get_vocab()`` (added tokens included) in UTF-8
    bytes. A byte-level BPE entry spells each byte it covers with one character, so its UTF-8
    length is at least the bytes it covers. ``None`` (no bound) when the tokenizer has an
    unknown token, which may stand for text of any length, or an added token that absorbs
    the whitespace around it (``lstrip`` / ``rstrip``).
    """
    if getattr(tokenizer, "special_tokens_map", {}).get("unk_token") is not None:
        return None
    for token in getattr(tokenizer, "added_tokens_decoder", {}).values():
        if getattr(token, "lstrip", False) or getattr(token, "rstrip", False):
            return None
    return max(len(token.encode("utf-8")) for token in tokenizer.get_vocab())


def check_caption_tokens(
    captions: Iterable[Tuple[str, str]],
    tokenizer: Any,
    system_prompt: Optional[str],
    max_tokens: int,
    *,
    negative_prompt: Optional[str] = None,
    token_bytes: Optional[int] = None,
) -> None:
    """Reject a camera caption, or the negative prompt, longer than ``max_tokens`` tokens.

    ``captions`` holds ``(camera_key, caption)`` in request order. A text's count is the
    length of :func:`tokenize_caption` of the text after ``system_prompt``, so it includes
    the system turn and the chat-template tokens. A caption is counted stripped, before the
    camera header, metadata and control sentence are added. The ``per_view_negative_prompt``
    is counted before metadata is added (it gets no camera header or control sentence): as
    ``json.dumps`` of the object when it parses as a JSON object, the form
    :func:`decorate_caption` gives it, else stripped. Texts are never truncated.

    With ``token_bytes`` (:func:`max_token_bytes` of ``tokenizer``), a counted text whose NFC
    form is more than ``max_tokens * token_bytes`` UTF-8 bytes is rejected without being
    tokenized: the tokenizer NFC-normalizes the text and each token covers at most
    ``token_bytes`` bytes of it, so such a text takes more than ``max_tokens`` tokens.

    Raises:
        ValueError: naming the first text over ``max_tokens``, all byte lengths checked first.
    """
    texts = [
        (f"views[{index}] ({camera_key}) caption", caption.strip())
        for index, (camera_key, caption) in enumerate(captions)
    ]
    if negative_prompt:
        negative_obj = _parse_json_object(negative_prompt)
        negative_text = (
            negative_prompt.strip() if negative_obj is None else json.dumps(negative_obj)
        )
        texts.append(("per_view_negative_prompt", negative_text))
    if token_bytes is not None:
        byte_limit = max_tokens * token_bytes
        for name, text in texts:
            size = len(unicodedata.normalize("NFC", text).encode("utf-8", "surrogatepass"))
            if size > byte_limit:
                raise ValueError(
                    f"{name} is over the {max_tokens}-token limit: it is {size} bytes of "
                    f"UTF-8 in NFC form, and {max_tokens} tokens hold at most {byte_limit}."
                )
    for name, text in texts:
        count = len(tokenize_caption(text, tokenizer, system_prompt))
        if count > max_tokens:
            raise ValueError(f"{name} is {count} tokens; the limit is {max_tokens}.")


# The coordinator's caption tokenizers with their max_token_bytes, one per checkpoint; the
# monotonic time of each checkpoint's last failed load; and the lock that guards loading and
# these caches (never tokenization).
_CAPTION_TOKENIZER_LOCK = threading.Lock()
_CAPTION_TOKENIZERS: Dict[str, Tuple[Any, Optional[int]]] = {}
_CAPTION_TOKENIZER_FAILED_AT: Dict[str, float] = {}
# Seconds after a failed load before the next request loads the tokenizer again.
CAPTION_TOKENIZER_RETRY_SECONDS = 60.0


def _caption_tokenizer(checkpoint_dir: str) -> Optional[Tuple[Any, Optional[int]]]:
    """The checkpoint's ``text_tokenizer`` and its :func:`max_token_bytes`; ``None`` when it
    cannot be loaded here (the worker then makes the caption check).

    The tokenizer is loaded once per process and shared by every thread, and concurrent request
    validations tokenize with it without the lock. :func:`tokenize_caption` encodes without
    truncation or padding; on such an encode a fast tokenizer turns truncation and padding off
    only if they are set (``PreTrainedTokenizerFast.set_truncation_and_padding``). The
    checkpoint's ``text_tokenizer/tokenizer.json`` sets both to ``null``, so sharing the
    tokenizer changes no state. A failed load logs one warning and is tried again only after
    ``CAPTION_TOKENIZER_RETRY_SECONDS``.
    """
    loaded = _CAPTION_TOKENIZERS.get(checkpoint_dir)
    if loaded is not None:
        return loaded
    with _CAPTION_TOKENIZER_LOCK:
        loaded = _CAPTION_TOKENIZERS.get(checkpoint_dir)
        if loaded is None:
            failed_at = _CAPTION_TOKENIZER_FAILED_AT.get(checkpoint_dir)
            if (
                failed_at is not None
                and time.monotonic() - failed_at < CAPTION_TOKENIZER_RETRY_SECONDS
            ):
                return None
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    checkpoint_dir, subfolder="text_tokenizer", local_files_only=True
                )
            # ValueError: transformers' error for a tokenizer config it cannot resolve; it must
            # not be reported to the client as a request error.
            except (ImportError, OSError, ValueError) as exc:
                _CAPTION_TOKENIZER_FAILED_AT[checkpoint_dir] = time.monotonic()
                logger.warning(
                    f"Cosmos3 multiview: the caption tokenizer of {checkpoint_dir} cannot be "
                    f"loaded here ({exc}); caption lengths are checked when the request runs. "
                    f"The load is retried in {CAPTION_TOKENIZER_RETRY_SECONDS:g} s at the earliest."
                )
                return None
            _CAPTION_TOKENIZER_FAILED_AT.pop(checkpoint_dir, None)
            loaded = (tokenizer, max_token_bytes(tokenizer))
            _CAPTION_TOKENIZERS[checkpoint_dir] = loaded
    return loaded


def validate_multiview_extra_param(
    value: Any,
    probe_media: bool = True,
    *,
    max_views: Optional[int] = None,
    known_cameras: Optional[Collection[str]] = None,
    tokenizer_checkpoint: Optional[str] = None,
    max_caption_tokens: Optional[int] = None,
    vlm_use_system_prompt: Optional[bool] = None,
) -> None:
    """Check of ``extra_params["multiview"]``.

    With ``max_views`` and ``known_cameras`` (the checkpoint rig's size and camera keys, bound
    by the pipeline's extra-param spec), a request with more cameras, a LiDAR key or a camera
    outside the rig (:func:`check_rig_cameras`) is rejected before any camera media is checked.

    With ``tokenizer_checkpoint`` and ``max_caption_tokens`` (bound by the pipeline's
    extra-param spec), every camera caption and the ``per_view_negative_prompt`` are also
    counted with the checkpoint's ``text_tokenizer`` (:func:`check_caption_tokens`, after the
    system turn of :func:`caption_system_prompt`; a text too long in UTF-8 bytes to fit is
    rejected without being tokenized) once the rest of the block is valid. A request without
    controls is counted only when ``vlm_use_system_prompt`` is known. The check is skipped when
    the tokenizer cannot be loaded in this process; the worker then makes the same check.

    With ``probe_media`` (the default, used by the pipeline's extra-param spec on the
    coordinator side, before a request is queued), every camera video given as bytes is also
    demuxed on the CPU by :func:`video_stream_info` (no frame is decoded) and its coded frame
    size checked against :data:`MAX_CAMERA_VIDEO_PIXELS`. That probe is skipped when
    PyNvVideoCodec cannot be loaded in this process (``ImportError``, or ``RuntimeError`` when
    the NVIDIA driver library is missing); the worker's decode then makes the same checks. The
    cover-resize budget (:data:`MAX_CAMERA_RESIZE_PIXELS`) needs the request size and is checked
    only by the worker, as is any stream corruption that shows only when frames are decoded.

    Args:
        value: the ``extra_params["multiview"]`` block.
        probe_media: whether to demux camera video bytes (see above).
        max_views: the most cameras a request may name; ``None`` checks no count.
        known_cameras: the camera keys a request may name; ``None`` checks no rig.
        tokenizer_checkpoint: the checkpoint directory whose ``text_tokenizer`` counts the
            caption tokens; ``None`` counts none.
        max_caption_tokens: the most tokens a caption may take; ``None`` counts none.
        vlm_use_system_prompt: the checkpoint's ``vlm_config.use_system_prompt``.

    Raises:
        ValueError: on a malformed block, unknown keys, more than ``max_views`` cameras, a
            LiDAR key or a camera outside ``known_cameras``, a duplicate camera, a camera
            without a caption, empty media (``b""`` or an empty tensor), media bytes that are
            not an MP4 or AVI container (by their header), controls or conditioning media given
            for only some cameras, or media that contradicts ``model_mode``; with ``probe_media``,
            on camera video bytes that cannot be demuxed or whose coded frame size exceeds
            :data:`MAX_CAMERA_VIDEO_PIXELS`; with the caption check, on a caption or
            ``per_view_negative_prompt`` over ``max_caption_tokens`` tokens.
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
    if max_views is not None:
        _check_view_count(len(views), max_views)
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
    if known_cameras is not None:
        check_rig_cameras(keys, known_cameras)
    seen_keys = set()
    duplicate_keys = set()
    for key in keys:
        (duplicate_keys if key in seen_keys else seen_keys).add(key)
    duplicates = sorted(duplicate_keys)
    if duplicates:
        raise ValueError(f"duplicate camera_key {duplicates}.")
    for index, (camera_key, view) in enumerate(zip(keys, views)):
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
            if isinstance(media, bytes) and sniff_media_kind(media) != "video":
                raise ValueError(
                    f"views[{index}].{media_key} is not a recognized video container "
                    "(supported: MP4/AVI)."
                )
            if isinstance(media, bytes) and probe_media and _camera_video_probe_available():
                _probe_camera_video(media, f"views[{index}].{media_key}")
            if isinstance(media, torch.Tensor) and (
                media.dtype != torch.uint8 or media.dim() != 4 or media.shape[-1] != 3
            ):
                raise ValueError(
                    f"views[{index}].{media_key} must be a uint8 [T, H, W, 3] tensor, got "
                    f"{media.dtype} {tuple(media.shape)}."
                )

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
    # An explicit None means the default, as for every omitted optional key.
    control_guidance = value.get("control_guidance")
    if control_guidance is None:
        control_guidance = SUPPORTED_CONTROL_GUIDANCE
    if (
        isinstance(control_guidance, bool)
        or not isinstance(control_guidance, (int, float))
        or control_guidance != SUPPORTED_CONTROL_GUIDANCE
    ):
        raise ValueError(
            f"control_guidance must be {SUPPORTED_CONTROL_GUIDANCE} (no separate control "
            f"guidance is defined for multiview RGB transfer), got {control_guidance!r}."
        )
    flow_shift = value.get("flow_shift")
    if flow_shift is None:
        flow_shift = DEFAULT_FLOW_SHIFT
    if isinstance(flow_shift, bool) or not isinstance(flow_shift, (int, float)):
        finite = False
    else:
        try:
            finite = math.isfinite(flow_shift)
        except OverflowError:  # an int too large for a float
            finite = False
    if not finite or flow_shift <= 0:
        raise ValueError(f"flow_shift must be a positive finite number, got {flow_shift!r}.")

    if tokenizer_checkpoint is None or max_caption_tokens is None:
        return
    has_control = all(with_control)
    if not has_control and vlm_use_system_prompt is None:
        return
    loaded = _caption_tokenizer(tokenizer_checkpoint)
    if loaded is None:
        return
    tokenizer, token_bytes = loaded
    check_caption_tokens(
        ((view["camera_key"], view["caption"]) for view in views),
        tokenizer,
        caption_system_prompt(has_control, bool(vlm_use_system_prompt)),
        max_caption_tokens,
        negative_prompt=negative,
        token_bytes=token_bytes,
    )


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
    known_cameras: Optional[Collection[str]] = None,
) -> Cosmos3MultiviewRequest:
    """Validate a request and resolve it into a :class:`Cosmos3MultiviewRequest`.

    ``prompt`` must be empty: an empty string, or a list or tuple holding one empty string (the
    form VisualGen passes a single prompt in). ``params`` carries ``VisualGenParams`` fields;
    ``None`` fields must already hold the pipeline defaults. ``num_frames`` is rounded up to the
    next ``1 + 4 * k``. With ``known_cameras`` (the checkpoint rig's camera keys), a LiDAR key
    or a camera outside it is rejected here (:func:`check_rig_cameras`), before any guardrail
    or media work.

    Raises:
        ValueError: on any invalid or unsupported field (see
            :func:`validate_multiview_extra_param` for the per-camera rules), including a
            ``height`` x ``width`` outside :data:`MULTIVIEW_VIDEO_SIZES`, a negative seed,
            more than ``max_views`` cameras, a LiDAR key or a camera outside ``known_cameras``.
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
        # The worker's decode demuxes and checks every camera video itself.
        validate_multiview_extra_param(block, probe_media=False)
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
    if int(params.seed) < 0:
        raise ValueError(f"Cosmos3 multiview requires seed >= 0, got {params.seed}.")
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
    _check_view_count(len(views), max_views)
    if known_cameras is not None:
        check_rig_cameras((view.camera_key for view in views), known_cameras)
    return Cosmos3MultiviewRequest(
        views=views,
        model_mode=model_mode,
        per_view_negative_prompt=block.get("per_view_negative_prompt") or None,
        flow_shift=float(
            DEFAULT_FLOW_SHIFT if block.get("flow_shift") is None else block["flow_shift"]
        ),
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


def cover_resize_size(src_height: int, src_width: int, height: int, width: int) -> Tuple[int, int]:
    """``(resize_h, resize_w)`` the cover resize scales a ``src_height`` x ``src_width`` frame to
    before the ``height`` x ``width`` center crop: the larger of the two scale ratios, both sides
    rounded up."""
    ratio = max(width / src_width, height / src_height)
    return int(math.ceil(ratio * src_height)), int(math.ceil(ratio * src_width))


def check_cover_resize_budget(src_height: int, src_width: int, height: int, width: int) -> None:
    """Reject a ``src_height`` x ``src_width`` camera frame whose cover resize to ``height`` x
    ``width`` (:func:`cover_resize_size`) exceeds :data:`MAX_CAMERA_RESIZE_PIXELS`.

    Raises:
        ValueError: if the resized frame holds more than :data:`MAX_CAMERA_RESIZE_PIXELS` pixels.
    """
    resize_h, resize_w = cover_resize_size(src_height, src_width, height, width)
    if resize_h * resize_w > MAX_CAMERA_RESIZE_PIXELS:
        raise ValueError(
            f"Cosmos3 multiview camera media is {src_width}x{src_height}, which the "
            f"{width}x{height} output resizes to {resize_w}x{resize_h} "
            f"({resize_h * resize_w} pixels per frame) before cropping; at most "
            f"{MAX_CAMERA_RESIZE_PIXELS} are supported."
        )


def resize_center_crop(frames_tchw: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Cover-resize (antialiased bilinear) and center-crop float ``[T, 3, h, w]`` frames."""
    import torchvision.transforms.functional as TF

    resize_h, resize_w = cover_resize_size(
        frames_tchw.shape[2], frames_tchw.shape[3], height, width
    )
    frames = TF.resize(
        frames_tchw,
        [resize_h, resize_w],
        interpolation=TF.InterpolationMode.BILINEAR,
        antialias=True,
    )
    return TF.center_crop(frames, [height, width])


def prepare_view_pixels(
    frames_thwc: torch.Tensor,
    height: int,
    width: int,
    chunk_frames: int = PIXEL_CHUNK_FRAMES,
) -> torch.Tensor:
    """Decoded uint8 ``[T, h, w, 3]`` frames -> uint8 ``[3, T, height, width]`` model levels.

    Resize and crop in float, map to ``[-1, 1]``, then back to rounded uint8 levels. Every step
    acts on each frame on its own, so the frames are converted ``chunk_frames`` at a time and
    only one chunk is held in float32. The frame size is checked against the cover-resize budget
    (:func:`check_cover_resize_budget`) before anything is allocated or resized.

    Raises:
        ValueError: if ``frames_thwc`` is not a non-empty uint8 ``[T, H, W, 3]`` tensor, or if
            its cover resize to ``height`` x ``width`` exceeds :data:`MAX_CAMERA_RESIZE_PIXELS`.
    """
    if frames_thwc.dtype != torch.uint8 or frames_thwc.dim() != 4 or frames_thwc.shape[-1] != 3:
        raise ValueError(
            f"Cosmos3 multiview media must be uint8 [T, H, W, 3], got {frames_thwc.dtype} "
            f"{tuple(frames_thwc.shape)}."
        )
    num_frames, src_height, src_width = frames_thwc.shape[:3]
    if num_frames == 0:
        raise ValueError("Cosmos3 multiview media has no frames.")
    if src_height == 0 or src_width == 0:
        raise ValueError(f"Cosmos3 multiview media frames are empty ({src_width}x{src_height}).")
    check_cover_resize_budget(src_height, src_width, height, width)
    levels = torch.empty(
        (3, num_frames, height, width), dtype=torch.uint8, device=frames_thwc.device
    )
    for start in range(0, num_frames, chunk_frames):
        stop = min(start + chunk_frames, num_frames)
        frames = frames_thwc[start:stop].permute(0, 3, 1, 2).float()
        frames = resize_center_crop(frames, height, width)
        normalized = frames / 127.5 - 1.0
        chunk = ((normalized + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
        levels[:, start:stop] = chunk.permute(1, 0, 2, 3)
    return levels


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
    decode: Callable[[bytes, int, int, int], torch.Tensor],
) -> torch.Tensor:
    """One camera's media -> uint8 ``[3, min(T, max_frames), height, width]`` model levels.

    Encoded bytes are returned by ``decode(data, max_frames, height, width)`` as the levels
    themselves: the decoder resizes and crops each batch of frames as it decodes, so no whole
    clip is held at the source resolution. It rejects a stream whose coded frame size exceeds
    :data:`MAX_CAMERA_VIDEO_PIXELS` (3840 x 2160) or whose cover resize to ``height`` x ``width``
    exceeds :data:`MAX_CAMERA_RESIZE_PIXELS`. A uint8 ``[T, h, w, 3]`` tensor is converted
    with :func:`prepare_view_pixels`, which applies the same cover-resize budget before any
    frame is resized.
    """
    if isinstance(media, bytes):
        return decode(media, max_frames, height, width)
    return prepare_view_pixels(media[:max_frames], height, width)


def normalize_levels(levels_cthw: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 ``[3, T, H, W]`` levels -> float32 ``[1, 3, T, H, W]`` in ``[-1, 1]``."""
    video = levels_cthw.to(device=device).to(dtype=torch.float32)
    video.div_(127.5).sub_(1.0)
    return video.unsqueeze(0)


def frames_to_uint8(video_01: torch.Tensor) -> torch.Tensor:
    """float ``[C, T, H, W]`` in ``[0, 1]`` -> uint8 ``[T, H, W, C]``, truncating ``x * 255``."""
    return (video_01.float() * 255).to(torch.uint8).permute(1, 2, 3, 0).contiguous()


__all__ = [
    "CAMERA_DECODE_BATCH_FRAMES",
    "CAPTION_TOKENIZER_RETRY_SECONDS",
    "CONDITION_LATENT_FRAMES",
    "MAX_CAMERA_RESIZE_PIXELS",
    "MAX_CAMERA_VIDEO_PIXELS",
    "MAX_CAPTION_TOKENS",
    "MULTIVIEW_EXTRA_PARAM",
    "MULTIVIEW_VIDEO_SIZES",
    "PIXEL_CHUNK_FRAMES",
    "Cosmos3MultiviewRequest",
    "Cosmos3MultiviewView",
    "caption_system_prompt",
    "check_caption_tokens",
    "check_cover_resize_budget",
    "cover_resize_size",
    "frames_to_uint8",
    "load_view_media",
    "max_token_bytes",
    "multiview_resolution",
    "normalize_levels",
    "pad_view_frames",
    "prepare_view_pixels",
    "resize_center_crop",
    "resolve_multiview_request",
    "round_up_num_frames",
    "validate_multiview_extra_param",
]
