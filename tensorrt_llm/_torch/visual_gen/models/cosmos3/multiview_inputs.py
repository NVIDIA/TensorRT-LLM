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
"""Generation inputs of the Cosmos3 multiview (camera rig) RGB transfer checkpoints.

Pure building blocks, each matching the reference Cosmos3 framework exactly:

* per-camera text: the rig/camera header, duration and resolution sentences, control
  emphasis, the system prompt, and the chat-template token ids of both CFG branches;
* the initial noise: one host-side NumPy draw over the camera-major latent of all cameras;
* the sampling schedule: the sigmas and integer timesteps of the flow UniPC sampler;
* the vision-token embeddings: input projection, then the camera's rig-view row, then the
  timestep embedding on noisy frames only.
"""

import json
from dataclasses import dataclass
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.visual_gen.models.cosmos3.defaults import (
    COSMOS3_DEFAULT_RESOLUTION_TEMPLATE,
    COSMOS3_DURATION_TEMPLATE,
)

# ---------------------------------------------------------------------------
# Per-view prompts
# ---------------------------------------------------------------------------

# Camera identities, orientations and fields of view of the reference rig. The per-view
# caption header quotes these values verbatim.
CAMERA_ATTRIBUTES: Mapping[str, Mapping[str, Any]] = {
    "camera_front_wide_120fov": {
        "camera_role": "front",
        "camera_type": "wide",
        "facing": "forward",
        "fov_degrees": 120,
    },
    "camera_cross_right_120fov": {
        "camera_role": "right_side",
        "camera_type": "wide",
        "facing": "right",
        "fov_degrees": 120,
    },
    "camera_rear_right_70fov": {
        "camera_role": "rear_right",
        "camera_type": "standard",
        "facing": "rear_right",
        "fov_degrees": 70,
    },
    "camera_rear_tele_30fov": {
        "camera_role": "rear",
        "camera_type": "telephoto",
        "facing": "backward",
        "fov_degrees": 30,
    },
    "camera_rear_left_70fov": {
        "camera_role": "rear_left",
        "camera_type": "standard",
        "facing": "rear_left",
        "fov_degrees": 70,
    },
    "camera_cross_left_120fov": {
        "camera_role": "left_side",
        "camera_type": "wide",
        "facing": "left",
        "fov_degrees": 120,
    },
    "camera_front_tele_30fov": {
        "camera_role": "front",
        "camera_type": "telephoto",
        "facing": "forward",
        "fov_degrees": 30,
    },
    "camera_front_fisheye_200fov": {
        "camera_role": "front",
        "camera_type": "fisheye",
        "facing": "forward",
        "fov_degrees": 200,
    },
    "camera_left_fisheye_200fov": {
        "camera_role": "left_side",
        "camera_type": "fisheye",
        "facing": "left",
        "fov_degrees": 200,
    },
    "camera_right_fisheye_200fov": {
        "camera_role": "right_side",
        "camera_type": "fisheye",
        "facing": "right",
        "fov_degrees": 200,
    },
    "camera_rear_fisheye_200fov": {
        "camera_role": "rear",
        "camera_type": "fisheye",
        "facing": "backward",
        "fov_degrees": 200,
    },
}

SYSTEM_PROMPT_TRANSFER = (
    "You are a helpful assistant that generates images or videos following the user's "
    "instructions and control signals (edge maps, blur, depth, or segmentation)."
)
_AV_WSM_CONTROLLED_CATEGORIES = (
    "vehicles (including trucks), cyclists, pedestrians, traffic lights, traffic signs, road "
    "markings, lane boundaries, and road boundaries"
)
_AV_WSM_CONTROL_INSTRUCTION = (
    f"Follow WSM controls for {_AV_WSM_CONTROLLED_CATEGORIES}. "
    "Do not add objects or road features in these categories that are absent from WSM. "
    "Use captions for appearance and unconstrained background details; WSM takes precedence "
    "in any conflict."
)
SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER = (
    "You are a helpful assistant that generates temporally synchronized, geometrically "
    "consistent autonomous-driving videos from per-camera scene descriptions and World Scenario "
    "Map (WSM) control videos depicting the controlled objects and road layout. Treat all camera "
    "views as simultaneous observations of the same driving scene, preserving each camera's "
    "viewpoint, shared ego motion, road layout, object identity and motion, weather, lighting, "
    f"and cross-view consistency.\n\n{_AV_WSM_CONTROL_INSTRUCTION}"
)
SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER = (
    "You are a helpful assistant that jointly generates temporally synchronized, geometrically "
    "consistent autonomous-driving camera videos and LiDAR range-view sequences from per-camera "
    "scene descriptions and provided control signals: per-camera World Scenario Map (WSM) "
    "control videos depicting the controlled objects and road layout, and an HD-map control for "
    "LiDAR. Treat all camera views and LiDAR sweeps as synchronized observations of the same "
    "driving scene, preserving each camera's viewpoint, shared ego motion, road layout, object "
    "identity and motion, weather, lighting, cross-view consistency, and camera-LiDAR "
    f"alignment.\n\n{_AV_WSM_CONTROL_INSTRUCTION}"
)
# Tokenizer task name -> system prompt. A checkpoint records its task as the root
# config.json ``per_view_caption_task``.
SYSTEM_PROMPTS: Mapping[str, str] = {
    "editing": (
        "You are a helpful assistant who will edit images based on the user's instructions."
    ),
    "video_editing": (
        "You are a helpful assistant who will edit videos based on the user's instructions."
    ),
    "transfer": SYSTEM_PROMPT_TRANSFER,
    "av_multiview_transfer": SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    "av_joint_camera_lidar_transfer": SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER,
}

# Caption metadata templates of the reference multiview sample defaults.
DURATION_TEMPLATE = COSMOS3_DURATION_TEMPLATE
RESOLUTION_TEMPLATE = COSMOS3_DEFAULT_RESOLUTION_TEMPLATE


def multiview_system_prompt(caption_task: Optional[str]) -> str:
    """The system prompt of per-view captions trained under ``caption_task``.

    An unknown or absent task falls back to the AV multiview transfer prompt, the prompt of
    per-view captions with no recorded task.
    """
    if isinstance(caption_task, str) and caption_task in SYSTEM_PROMPTS:
        return SYSTEM_PROMPTS[caption_task]
    return SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER


def _camera_attributes(camera: str) -> Mapping[str, Any]:
    if camera not in CAMERA_ATTRIBUTES:
        raise ValueError(
            f"Cosmos3 multiview: no camera attributes for {camera!r}; known cameras: "
            f"{sorted(CAMERA_ATTRIBUTES)}."
        )
    return CAMERA_ATTRIBUTES[camera]


def _camera_identity(attributes: Mapping[str, Any]) -> str:
    role = str(attributes["camera_role"]).replace("_", "-")
    camera_type = str(attributes["camera_type"]).replace("_", "-")
    camera_type = {"standard": "", "wide": "wide-angle"}.get(camera_type, camera_type)
    role_and_type = " ".join(part for part in (role, camera_type) if part)
    return f"{role_and_type} camera"


def _camera_facing(attributes: Mapping[str, Any]) -> str:
    return str(attributes["facing"]).replace("_", "-")


def format_per_view_captions(captions: Sequence[str], camera_keys: Sequence[str]) -> List[str]:
    """Prefix each camera's caption with the sampled-rig header and its own camera header.

    ``captions[i]`` is camera ``camera_keys[i]``'s caption text as read from its caption file
    (stripped). The header lists every requested camera in request order.
    """
    if not captions:
        raise ValueError("Cosmos3 multiview: per-view captions must not be empty.")
    if len(captions) != len(camera_keys):
        raise ValueError(
            f"Cosmos3 multiview: one caption per camera is required, got {len(captions)} "
            f"captions for {len(camera_keys)} cameras."
        )
    attributes = [_camera_attributes(camera) for camera in camera_keys]
    descriptions = [
        f"{_camera_identity(attrs)} ({_camera_facing(attrs)}-facing, {attrs['fov_degrees']}° FOV)"
        for attrs in attributes
    ]
    camera_word = "camera" if len(camera_keys) == 1 else "cameras"
    rig_prefix = (
        "This multiview driving sequence contains time-aligned recordings from "
        f"{len(camera_keys)} vehicle-mounted {camera_word}: {'; '.join(descriptions)}."
    )
    return [
        f"{rig_prefix}\n\nThe description below is for the {_camera_identity(attrs)} mounted on "
        f"the vehicle. This camera is facing {_camera_facing(attrs)} and has a "
        f"{attrs['fov_degrees']}° field of view:\n\n{caption}"
        for attrs, caption in zip(attributes, captions)
    ]


def _parse_json_object(prompt: str) -> Optional[Dict[str, Any]]:
    try:
        parsed = json.loads(prompt)
    # RecursionError: nesting deeper than the JSON decoder handles; treated as plain text.
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def decorate_caption(
    prompt: str,
    *,
    fps: int,
    num_frames: int,
    height: int,
    width: int,
    aspect_ratio: Optional[str],
    duration_template: Optional[str] = DURATION_TEMPLATE,
    resolution_template: Optional[str] = RESOLUTION_TEMPLATE,
) -> str:
    """Append the duration and resolution metadata a per-view caption was trained with.

    The duration is in whole seconds. A JSON-object prompt instead receives the metadata as
    fields of the object.
    """
    prompt_obj = _parse_json_object(prompt)
    if prompt_obj is not None:
        metadata: Dict[str, Any] = {}
        if num_frames > 1:
            duration_seconds = int(num_frames / fps) if fps > 0 else 0
            metadata.update({"duration": f"{duration_seconds}s", "fps": float(fps)})
        else:
            prompt_obj.pop("duration", None)
            prompt_obj.pop("fps", None)
        metadata["resolution"] = {"H": int(height), "W": int(width)}
        if aspect_ratio is not None:
            metadata["aspect_ratio"] = aspect_ratio
        prompt_obj.update(metadata)
        return json.dumps(prompt_obj)

    prompt = prompt.strip()
    if duration_template is not None and num_frames > 1:
        duration = int(num_frames / fps)
        prompt = prompt.rstrip(".") + ". " + duration_template.format(duration=duration, fps=fps)
    prompt = prompt.strip()
    if resolution_template is not None:
        prompt = prompt.rstrip(".") + ". " + resolution_template.format(height=height, width=width)
    return prompt


def control_emphasis(hint_names: Sequence[str]) -> str:
    """The sentence appended to every camera's conditional caption for transfer controls."""
    names = ", ".join(hint_names) or "transfer"
    return (
        f" Follow the {names} control videos precisely for every camera view: shape, contour,"
        f" position, and motion must align with the {names} signal at every frame."
    )


@dataclass(frozen=True)
class Cosmos3MultiviewPrompts:
    """Final per-camera texts of one request, in request (camera) order."""

    # None: the captions are tokenized without a system turn.
    system_prompt: Optional[str]
    # Conditional captions, one per camera.
    cond: Tuple[str, ...]
    # Unconditional captions, one per camera.
    uncond: Tuple[str, ...]


def build_per_view_prompts(
    captions: Sequence[str],
    camera_keys: Sequence[str],
    *,
    caption_task: Optional[str],
    negative_prompt: Optional[str],
    fps: int,
    num_frames: int,
    height: int,
    width: int,
    aspect_ratio: Optional[str],
    control_hint_names: Sequence[str] = ("wsm",),
    emphasize_control: bool = True,
    use_system_prompt: bool = True,
    duration_template: Optional[str] = DURATION_TEMPLATE,
    resolution_template: Optional[str] = RESOLUTION_TEMPLATE,
) -> Cosmos3MultiviewPrompts:
    """Build the conditional and unconditional caption of every camera.

    Conditional: rig/camera header + caption, then duration/resolution metadata, then the
    control emphasis when ``emphasize_control``. Unconditional: the decorated
    ``negative_prompt`` for every camera when one is given, else an empty caption for every
    camera. The system prompt is the one of ``caption_task`` when ``use_system_prompt``, else
    ``None``.
    """

    def decorate(text: str) -> str:
        return decorate_caption(
            text,
            fps=fps,
            num_frames=num_frames,
            height=height,
            width=width,
            aspect_ratio=aspect_ratio,
            duration_template=duration_template,
            resolution_template=resolution_template,
        )

    cond = [decorate(caption) for caption in format_per_view_captions(captions, camera_keys)]
    if emphasize_control:
        emphasis = control_emphasis(control_hint_names)
        cond = [caption.rstrip() + emphasis for caption in cond]
    if negative_prompt:
        uncond = [decorate(negative_prompt)] * len(cond)
    else:
        uncond = [""] * len(cond)
    return Cosmos3MultiviewPrompts(
        system_prompt=multiview_system_prompt(caption_task) if use_system_prompt else None,
        cond=tuple(cond),
        uncond=tuple(uncond),
    )


def tokenize_caption(caption: str, tokenizer: Any, system_prompt: Optional[str]) -> List[int]:
    """Chat-template token ids of one caption: no truncation, padding or appended tokens."""
    conversation = []
    if system_prompt is not None:
        conversation.append({"role": "system", "content": system_prompt})
    conversation.append({"role": "user", "content": caption})
    return list(
        tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            add_vision_id=False,
            return_dict=False,
        )
    )


def tokenize_per_view_prompts(
    prompts: Cosmos3MultiviewPrompts, tokenizer: Any
) -> Tuple[List[List[int]], List[List[int]]]:
    """Token ids of every camera's conditional and unconditional caption."""
    cond = [tokenize_caption(text, tokenizer, prompts.system_prompt) for text in prompts.cond]
    uncond = [tokenize_caption(text, tokenizer, prompts.system_prompt) for text in prompts.uncond]
    return cond, uncond


# ---------------------------------------------------------------------------
# Initial noise
# ---------------------------------------------------------------------------


def multiview_latent_shape(
    num_views: int,
    num_frames: int,
    height: int,
    width: int,
    *,
    latent_channels: int = 48,
    temporal_compression: int = 4,
    spatial_compression: int = 16,
) -> Tuple[int, int, int, int]:
    """``[C, V*T_lat, H/16, W/16]``: the camera-major latent of ``num_views`` cameras.

    Every camera is VAE-encoded on its own, so each contributes ``(F - 1) / 4 + 1`` latent
    frames.
    """
    if num_views < 1:
        raise ValueError(f"Cosmos3 multiview: num_views must be >= 1, got {num_views}.")
    if num_frames < 1 or (num_frames - 1) % temporal_compression != 0:
        raise ValueError(
            f"Cosmos3 multiview: num_frames must be 1 + {temporal_compression}*k, got {num_frames}."
        )
    if height % spatial_compression or width % spatial_compression:
        raise ValueError(
            f"Cosmos3 multiview: height and width must be multiples of {spatial_compression}, "
            f"got {height}x{width}."
        )
    latent_frames = (num_frames - 1) // temporal_compression + 1
    return (
        latent_channels,
        num_views * latent_frames,
        height // spatial_compression,
        width // spatial_compression,
    )


def multiview_initial_noise(seed: int, shape: Sequence[int]) -> torch.Tensor:
    """The initial noise of one vision item: a float32 CPU tensor of ``shape``.

    One ``RandomState(seed)`` standard-normal draw over the whole camera-major latent, so a
    camera's noise depends on the camera count and its position in the request.

    ``RandomState`` takes a 32-bit seed, so the draw uses ``seed % 2**32``: a seed below
    ``2**32`` is used as given, and a larger one (e.g. the 63-bit seed ``VisualGen`` picks when
    the request has none) is reduced modulo ``2**32``. A negative seed is rejected.
    """
    if seed < 0:
        raise ValueError(f"Cosmos3 multiview: seed must be >= 0, got {seed}.")
    rng = np.random.RandomState(seed % 2**32)
    return torch.from_numpy(rng.standard_normal(tuple(shape)).astype(np.float32))


def camera_major_frames(
    frames_per_camera: Sequence[int], num_views: int, latent_frames: int
) -> List[int]:
    """Per-camera latent frame indexes -> sorted indexes into the camera-major latent axis.

    Every camera gets each listed frame; indexes outside a camera's frames are dropped.
    """
    if num_views < 1 or latent_frames % num_views:
        raise ValueError(
            f"Cosmos3 multiview: {latent_frames} latent frames do not split into {num_views} "
            "cameras."
        )
    per_view = latent_frames // num_views
    return sorted(
        {
            view * per_view + frame
            for frame in frames_per_camera
            if 0 <= frame < per_view
            for view in range(num_views)
        }
    )


# ---------------------------------------------------------------------------
# Sampling schedule
# ---------------------------------------------------------------------------


def flow_unipc_schedule(
    num_steps: int,
    shift: float,
    *,
    num_train_timesteps: int = 1000,
    config_shift: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sigmas (float32, ``num_steps + 1`` entries ending in 0) and int64 timesteps.

    ``config_shift`` is the sampler's construction-time shift (the checkpoint's
    ``rectified_flow_inference_config.shift``); it sets the sigma range. ``shift`` is the
    per-request shift that shapes the grid.

    Raises:
        ValueError: if ``num_steps`` is below 1, or if the stored float32 sigmas are not
            finite, not strictly decreasing, or have a value before the final 0 outside
            ``(0, 1)`` (e.g. an extreme ``shift`` that rounds several sigmas to 1).
    """
    if num_steps < 1:
        raise ValueError(f"Cosmos3 multiview: num_steps must be >= 1, got {num_steps}.")
    alphas = np.linspace(1, 1 / num_train_timesteps, num_train_timesteps)[::-1].copy()
    train_sigmas = torch.from_numpy(1.0 - alphas).to(dtype=torch.float32)
    train_sigmas = config_shift * train_sigmas / (1 + (config_shift - 1) * train_sigmas)
    sigma_max = train_sigmas[0].item()
    sigma_min = train_sigmas[-1].item()

    sigmas = np.linspace(sigma_max, sigma_min, num_steps + 1).copy()[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    timesteps = sigmas * num_train_timesteps
    sigmas = np.concatenate([sigmas, [0]]).astype(np.float32)
    nonterminal = sigmas[:-1]
    if not (
        np.isfinite(sigmas).all()
        and (np.diff(sigmas) < 0).all()
        and ((nonterminal > 0) & (nonterminal < 1)).all()
    ):
        raise ValueError(
            f"Cosmos3 multiview: flow_shift {shift!r} with {num_steps} steps gives an unusable "
            f"float32 sigma grid (it must be finite and strictly decreasing, with every value "
            f"before the final 0 in (0, 1)); first sigmas {nonterminal[:3].tolist()}."
        )
    return torch.from_numpy(sigmas), torch.from_numpy(timesteps).to(dtype=torch.int64)


# ---------------------------------------------------------------------------
# Vision-token embeddings
# ---------------------------------------------------------------------------


def check_rig_cameras(camera_keys: Iterable[str], rig_cameras: Collection[str]) -> None:
    """Reject LiDAR keys and cameras outside ``rig_cameras`` (the checkpoint rig's camera keys).

    Raises:
        ValueError: if a key names a LiDAR sensor or a camera that is not in the rig.
    """
    camera_keys = list(camera_keys)
    lidar = [camera for camera in camera_keys if "lidar" in camera.lower()]
    if lidar:
        raise ValueError(
            f"Cosmos3 multiview: {lidar} is not a camera; LiDAR generation is not supported, "
            f"request RGB cameras of the checkpoint rig {sorted(rig_cameras)}."
        )
    unknown = [camera for camera in camera_keys if camera not in rig_cameras]
    if unknown:
        raise ValueError(
            f"Cosmos3 multiview: cameras {unknown} are not in the checkpoint rig "
            f"{sorted(rig_cameras)}."
        )


def rig_view_ids(
    camera_keys: Sequence[str], camera_ids: Mapping[str, int], num_embeddings: int
) -> torch.Tensor:
    """Physical rig ids ``[V]`` of the requested cameras, in request order.

    ``camera_ids`` is the checkpoint's camera -> ``rig_view_embed`` row map. The last of the
    ``num_embeddings`` rows is reserved for LiDAR.
    """
    if not camera_keys:
        raise ValueError("Cosmos3 multiview: at least one camera is required.")
    if len(set(camera_keys)) != len(camera_keys):
        raise ValueError(f"Cosmos3 multiview: duplicate cameras in {list(camera_keys)}.")
    check_rig_cameras(camera_keys, camera_ids)
    ids = [int(camera_ids[camera]) for camera in camera_keys]
    if any(not 0 <= view_id < num_embeddings - 1 for view_id in ids):
        raise ValueError(
            f"Cosmos3 multiview: rig ids {ids} must be in [0, {num_embeddings - 2}]; row "
            f"{num_embeddings - 1} is reserved for LiDAR."
        )
    return torch.tensor(ids, dtype=torch.long)


@dataclass(frozen=True)
class MultiviewHostInputs:
    """Host copies of the multiview transformer inputs that key a CUDA graph.

    Passed as ``multiview_host_inputs`` so that keying a CUDA-graph call reads no device
    tensor back. Each field must equal the value of the input it copies. This is an internal
    argument that must describe the same request as the tensors (the multiview pipeline builds
    both from one request): it is checked against them only when a graph is captured, not at
    replay.
    """

    view_ids: Tuple[int, ...]
    """``view_ids``: the cameras' rig ids, in camera order."""

    caption_lens: Tuple[int, ...]
    """``text_mask``: the real tokens of each camera's caption row."""

    noisy_frames: Tuple[bool, ...]
    """``noisy_frame_mask``: per camera-major latent frame, True where it is denoised."""


def embed_multiview_vision_tokens(
    projected_tokens: torch.Tensor,
    view_ids: torch.Tensor,
    rig_view_embed: torch.nn.Embedding,
    *,
    tokens_per_frame: int,
    timestep_embed: Optional[torch.Tensor] = None,
    noisy_frames: Optional[torch.Tensor] = None,
    host_view_ids: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Add the rig-view and timestep embeddings to one camera-major vision item.

    Args:
        projected_tokens: ``[B, V*T*P, D]`` output of the input projection, camera-major
            (camera, then frame, then the ``P`` patches of a frame).
        view_ids: ``[V]`` physical rig ids (:func:`rig_view_ids`) in camera order.
        rig_view_embed: The ``rig_view_embed`` table.
        tokens_per_frame: ``P``.
        timestep_embed: ``[B, D]`` or ``[D]`` timestep embedding; added only to the tokens of
            noisy frames. ``None`` for an item with no noisy frame (e.g. a control video).
        noisy_frames: ``[V*T]`` bool, True for the frames being denoised. Required with
            ``timestep_embed``. Without ``timestep_embed`` it is checked to hold no noisy
            frame where it lives; a host (CPU) mask costs no device-to-host copy.
        host_view_ids: The values of ``view_ids`` as Python ints. When given, the rig ids are
            checked on these instead of being read back from ``view_ids``, so a device
            ``view_ids`` costs no device-to-host copy (required under CUDA-graph capture).

    Returns:
        A new ``[B, V*T*P, D]`` tensor: tokens + rig row of the token's camera, then + the
        timestep embedding on noisy-frame tokens, each addition in the tokens' dtype.
    """
    if projected_tokens.dim() != 3:
        raise ValueError(
            f"Cosmos3 multiview: projected tokens must be [B, N, D], got "
            f"{tuple(projected_tokens.shape)}."
        )
    batch, num_tokens, hidden = projected_tokens.shape
    view_ids = torch.as_tensor(view_ids, dtype=torch.long).reshape(-1)
    num_views = view_ids.numel()
    if num_views == 0 or tokens_per_frame < 1 or num_tokens % (num_views * tokens_per_frame):
        raise ValueError(
            f"Cosmos3 multiview: {num_tokens} tokens do not split into {num_views} cameras of "
            f"whole frames of {tokens_per_frame} tokens."
        )
    ids = view_ids.tolist() if host_view_ids is None else [int(i) for i in host_view_ids]
    if len(ids) != num_views:
        raise ValueError(f"Cosmos3 multiview: {len(ids)} host rig ids for {num_views} view ids.")
    if any(not 0 <= view_id < rig_view_embed.num_embeddings - 1 for view_id in ids):
        raise ValueError(
            f"Cosmos3 multiview: rig ids {ids} must be in [0, {rig_view_embed.num_embeddings - 2}]."
        )
    num_frames = num_tokens // tokens_per_frame

    tokens = projected_tokens.clone()
    per_view = rig_view_embed(view_ids.to(rig_view_embed.weight.device)).to(tokens.dtype)
    tokens.view(batch, num_views, num_tokens // num_views, hidden).add_(
        per_view.to(tokens.device).unsqueeze(1)
    )

    if noisy_frames is not None:
        # Kept where the caller placed it until it is applied, so a host mask is checked on
        # the host.
        noisy_frames = torch.as_tensor(noisy_frames, dtype=torch.bool)
        if noisy_frames.shape != (num_frames,):
            raise ValueError(
                f"Cosmos3 multiview: noisy-frame mask must be [{num_frames}], got "
                f"{tuple(noisy_frames.shape)}."
            )
    if timestep_embed is None:
        if noisy_frames is not None and bool(noisy_frames.any()):
            raise ValueError("Cosmos3 multiview: noisy frames need a timestep embedding.")
        return tokens
    if noisy_frames is None:
        raise ValueError("Cosmos3 multiview: a timestep embedding needs the noisy-frame mask.")
    noisy_frames = noisy_frames.to(tokens.device)
    timestep_embed = timestep_embed.to(device=tokens.device, dtype=tokens.dtype)
    if timestep_embed.dim() == 1:
        timestep_embed = timestep_embed.unsqueeze(0).expand(batch, -1)
    if timestep_embed.shape != (batch, hidden):
        raise ValueError(
            f"Cosmos3 multiview: timestep embedding must be [{batch}, {hidden}] or [{hidden}], "
            f"got {tuple(timestep_embed.shape)}."
        )
    # A select rather than a boolean-mask index: same values, no data-dependent shape.
    frames = tokens.view(batch, num_frames, tokens_per_frame, hidden)
    frames = torch.where(
        noisy_frames[None, :, None, None], frames + timestep_embed[:, None, None, :], frames
    )
    return frames.view(batch, num_tokens, hidden)


__all__ = [
    "CAMERA_ATTRIBUTES",
    "DURATION_TEMPLATE",
    "RESOLUTION_TEMPLATE",
    "SYSTEM_PROMPTS",
    "Cosmos3MultiviewPrompts",
    "MultiviewHostInputs",
    "build_per_view_prompts",
    "control_emphasis",
    "decorate_caption",
    "embed_multiview_vision_tokens",
    "flow_unipc_schedule",
    "format_per_view_captions",
    "multiview_initial_noise",
    "multiview_latent_shape",
    "multiview_system_prompt",
    "rig_view_ids",
    "tokenize_caption",
    "tokenize_per_view_prompts",
]
