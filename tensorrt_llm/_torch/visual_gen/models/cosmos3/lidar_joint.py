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
"""LiDAR stream of joint camera + LiDAR Cosmos3-Nano-Transfer-Auto generation.

Pure building blocks for the LiDAR items of a joint sample, whose generation stream is
``[camera control | camera target | LiDAR control | LiDAR target]``:

* the stream's layout, read from ``transformer/config.json::multiview`` (sweep rate, LiDAR VAE
  latent grid, token patch) (:class:`Cosmos3LidarStreamConfig`);
* tokens: one per latent cell of a sweep, sweep-major then row-major, each the ``C`` latent
  channels (:func:`pack_lidar_latent`);
* the rig-view row of LiDAR tokens (:func:`embed_lidar_tokens`);
* the initial noise of every LiDAR item, a host NumPy draw seeded per item from the request
  seed, and the LiDAR part of the flat sampler state (:func:`lidar_initial_state`);
* the per-camera captions of a joint request: the joint camera + LiDAR system prompt and the
  LiDAR control emphasis (:func:`build_joint_lidar_prompts`).

The LiDAR attention slot is :class:`multiview_attention.Cosmos3LidarAttentionSlot`; the LiDAR
mRoPE positions are ``transformer_cosmos3.compute_mrope_position_ids_lidar``.
"""

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .multiview_attention import Cosmos3LidarAttentionSlot
from .multiview_inputs import (
    SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER,
    Cosmos3MultiviewPrompts,
    build_per_view_prompts,
)

# Domain tag ("LIDA") separating the LiDAR noise streams from the camera noise of one seed.
LIDAR_NOISE_DOMAIN_TAG = 0x4C494441

# Appended to every camera's conditional caption of a joint request.
JOINT_LIDAR_CONTROL_EMPHASIS = (
    " Follow the wsm and lidar control videos precisely: every camera view must"
    " align with its world-scenario map, and the LiDAR rangemap must align with the"
    " HD-map rangemap, at every frame."
)
# Caption task of the joint per-view captions (selects the joint system prompt).
JOINT_CAPTION_TASK = "av_joint_camera_lidar_transfer"


# ---------------------------------------------------------------------------
# Stream layout
# ---------------------------------------------------------------------------


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Cosmos3 LiDAR config: {name} must be a positive integer, got {value!r}.")
    return value


def _int_pair(value: Any, name: str) -> Tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Cosmos3 LiDAR config: {name} must be two integers, got {value!r}.")
    return _positive_int(value[0], name), _positive_int(value[1], name)


@dataclass(frozen=True)
class Cosmos3LidarStreamConfig:
    """Layout of the LiDAR stream declared by ``transformer/config.json::multiview``."""

    # Sweeps per second.
    fps: float
    # Sweeps per LiDAR latent frame.
    temporal_compression_factor: int
    latent_channels: int
    # LiDAR VAE latent rows and columns of one sweep.
    latent_height: int
    latent_width: int
    # Latent cells per token along rows and columns.
    patch_hw: Tuple[int, int]

    @property
    def seconds_per_frame(self) -> float:
        """Capture time between two LiDAR latent frames."""
        return self.temporal_compression_factor / self.fps

    @property
    def tokens_per_frame(self) -> int:
        return (self.latent_height // self.patch_hw[0]) * (self.latent_width // self.patch_hw[1])

    @classmethod
    def from_multiview_config(cls, multiview: Mapping[str, Any]) -> "Cosmos3LidarStreamConfig":
        """Parse ``multiview.lidar`` and ``multiview.lidar_latent_patch_size_hw``.

        The latent grid is the range-view canvas (``native_height`` rows, ``model_width``
        columns) divided by the VAE's ``spatial_compression``.

        Raises:
            ValueError: if the block is absent, malformed, or describes a patch other than
                one latent cell per token.
        """
        lidar = multiview.get("lidar") if isinstance(multiview, Mapping) else None
        if not isinstance(lidar, Mapping):
            raise ValueError(
                "Cosmos3 LiDAR config: transformer config 'multiview.lidar' is absent."
            )
        fps = lidar.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not fps > 0:
            raise ValueError(f"Cosmos3 LiDAR config: lidar.fps must be positive, got {fps!r}.")
        if not math.isfinite(fps):
            raise ValueError(f"Cosmos3 LiDAR config: lidar.fps must be finite, got {fps!r}.")
        temporal = _positive_int(
            lidar.get("temporal_compression_factor"), "lidar.temporal_compression_factor"
        )
        channels = _positive_int(lidar.get("latent_channels"), "lidar.latent_channels")
        compression = _int_pair(lidar.get("spatial_compression"), "lidar.spatial_compression")
        projection = lidar.get("range_projection")
        if not isinstance(projection, Mapping):
            raise ValueError("Cosmos3 LiDAR config: lidar.range_projection must be an object.")
        canvas = (
            _positive_int(projection.get("native_height"), "range_projection.native_height"),
            _positive_int(projection.get("model_width"), "range_projection.model_width"),
        )
        if canvas[0] % compression[0] or canvas[1] % compression[1]:
            raise ValueError(
                f"Cosmos3 LiDAR config: the {canvas[0]}x{canvas[1]} range view is not divisible "
                f"by the spatial compression {compression}."
            )
        patch = _int_pair(
            multiview.get("lidar_latent_patch_size_hw"), "multiview.lidar_latent_patch_size_hw"
        )
        if patch != (1, 1):
            raise ValueError(
                f"Cosmos3 LiDAR config: only one latent cell per LiDAR token is supported, got "
                f"lidar_latent_patch_size_hw={list(patch)}."
            )
        return cls(
            fps=float(fps),
            temporal_compression_factor=temporal,
            latent_channels=channels,
            latent_height=canvas[0] // compression[0],
            latent_width=canvas[1] // compression[1],
            patch_hw=patch,
        )

    def attention_slot(
        self, num_sweeps: int, *, num_control_items: int = 1, attends_captions: bool = True
    ) -> Cosmos3LidarAttentionSlot:
        """The LiDAR slot of a joint sample's attention plan for ``num_sweeps`` latent sweeps."""
        return Cosmos3LidarAttentionSlot(
            frames=num_sweeps,
            tokens_per_frame=self.tokens_per_frame,
            seconds_per_frame=self.seconds_per_frame,
            num_control_items=num_control_items,
            attends_captions=attends_captions,
        )


def pack_lidar_latent(latent: torch.Tensor) -> torch.Tensor:
    """``[B, C, S, h, w]`` LiDAR latent -> ``[B, S*h*w, C]`` tokens, sweep-major then row-major."""
    if latent.dim() != 5:
        raise ValueError(
            f"Cosmos3 LiDAR: expected a [B, C, S, h, w] latent, got {tuple(latent.shape)}."
        )
    batch, channels = latent.shape[:2]
    return latent.permute(0, 2, 3, 4, 1).reshape(batch, -1, channels)


def unpack_lidar_tokens(tokens: torch.Tensor, latent_shape: Sequence[int]) -> torch.Tensor:
    """Inverse of :func:`pack_lidar_latent`: ``[B, S*h*w, C]`` -> ``[B, C, S, h, w]``."""
    batch, channels, sweeps, height, width = (int(size) for size in latent_shape)
    if tokens.shape != (batch, sweeps * height * width, channels):
        raise ValueError(
            f"Cosmos3 LiDAR: {tuple(tokens.shape)} tokens do not form a "
            f"{tuple(latent_shape)} latent."
        )
    return tokens.reshape(batch, sweeps, height, width, channels).permute(0, 4, 1, 2, 3)


def embed_lidar_tokens(
    projected_tokens: torch.Tensor,
    rig_view_embed: torch.nn.Embedding,
    lidar_id: int,
    *,
    tokens_per_frame: int,
) -> torch.Tensor:
    """Add the LiDAR rig row to one LiDAR item.

    Args:
        projected_tokens: ``[B, S*P, D]`` output of the LiDAR input projection.
        rig_view_embed: The ``rig_view_embed`` table.
        lidar_id: The table's LiDAR row (``rig_view_embedding.lidar_id``, its last row); every
            token of every LiDAR item, control and target, gets it.
        tokens_per_frame: ``P``, tokens of one latent sweep.

    Returns:
        A new ``[B, S*P, D]`` tensor: tokens + LiDAR row, added in the tokens' dtype. The
        timestep embedding of the noisy target sweeps is the caller's to add.
    """
    if projected_tokens.dim() != 3:
        raise ValueError(
            f"Cosmos3 LiDAR: projected tokens must be [B, N, D], got "
            f"{tuple(projected_tokens.shape)}."
        )
    num_tokens = projected_tokens.shape[1]
    if tokens_per_frame < 1 or num_tokens % tokens_per_frame:
        raise ValueError(
            f"Cosmos3 LiDAR: {num_tokens} tokens are not whole sweeps of {tokens_per_frame}."
        )
    if lidar_id != rig_view_embed.num_embeddings - 1:
        raise ValueError(
            f"Cosmos3 LiDAR: the LiDAR rig row must be the last of "
            f"{rig_view_embed.num_embeddings} rows, got {lidar_id}."
        )
    row = rig_view_embed.weight[lidar_id].to(device=projected_tokens.device)
    return projected_tokens + row.to(projected_tokens.dtype)


# ---------------------------------------------------------------------------
# Initial noise and state
# ---------------------------------------------------------------------------


def lidar_item_seed(seed: int, item_index: int) -> int:
    """Noise seed of LiDAR item ``item_index`` (0 = control, 1 = target) of a joint sample."""
    sequence = np.random.SeedSequence([seed, LIDAR_NOISE_DOMAIN_TAG, item_index])
    return int(sequence.generate_state(1)[0])


def lidar_initial_noise(seed: int, item_index: int, shape: Sequence[int]) -> torch.Tensor:
    """Initial noise of one LiDAR item: a float32 CPU tensor of ``shape``.

    One ``RandomState(lidar_item_seed(seed, item_index))`` standard-normal draw.
    """
    rng = np.random.RandomState(lidar_item_seed(seed, item_index))
    return torch.from_numpy(rng.standard_normal(tuple(shape)).astype(np.float32))


def lidar_condition_mask(
    num_sweeps: int, num_condition_sweeps: int, *, is_control: bool
) -> torch.Tensor:
    """float32 ``[S, 1, 1]``: 1 on the clean latent sweeps of one LiDAR item.

    A control is clean on every sweep; the target on its measured prefix ``[0, P)``.
    """
    if not 0 <= num_condition_sweeps < num_sweeps:
        raise ValueError(
            f"Cosmos3 LiDAR: {num_condition_sweeps} condition sweeps must leave at least one of "
            f"{num_sweeps} sweeps to generate."
        )
    mask = torch.zeros(num_sweeps, 1, 1, dtype=torch.float32)
    mask[: num_sweeps if is_control else num_condition_sweeps] = 1.0
    return mask


def lidar_initial_state(
    seed: int, items_x0: Sequence[torch.Tensor], num_condition_sweeps: int
) -> torch.Tensor:
    """Flat float32 ``[control | target]`` LiDAR sampler state.

    ``items_x0`` are the clean ``[1, C, S, h, w]`` float32 latents of the LiDAR items, controls
    first and the target last. Item ``j`` draws :func:`lidar_initial_noise` ``(seed, j)``;
    every sweep is ``mask * x0 + (1 - mask) * noise`` with :func:`lidar_condition_mask`.
    """
    if len(items_x0) < 1:
        raise ValueError("Cosmos3 LiDAR: at least one LiDAR item is required.")
    parts = []
    for index, x0 in enumerate(items_x0):
        if x0.dim() != 5 or x0.dtype != torch.float32:
            raise ValueError(
                f"Cosmos3 LiDAR: item latents must be float32 [1, C, S, h, w], got "
                f"{x0.dtype} {tuple(x0.shape)}."
            )
        mask = lidar_condition_mask(
            x0.shape[2], num_condition_sweeps, is_control=index < len(items_x0) - 1
        ).to(x0.device)
        noise = lidar_initial_noise(seed, index, tuple(x0.shape)).to(x0.device)
        parts.append((mask * x0 + (1.0 - mask) * noise).reshape(-1))
    return torch.cat(parts)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def build_joint_lidar_prompts(
    captions: Sequence[str],
    camera_keys: Sequence[str],
    *,
    negative_prompt: Optional[str],
    fps: int,
    num_frames: int,
    height: int,
    width: int,
    aspect_ratio: Optional[str],
) -> Cosmos3MultiviewPrompts:
    """Per-camera captions of a joint camera + LiDAR request.

    The captions are built like a camera-only request's, with the joint camera + LiDAR system
    prompt for both branches and :data:`JOINT_LIDAR_CONTROL_EMPHASIS` in place of the camera
    control emphasis on every conditional caption. The unconditional captions are the decorated ``negative_prompt`` per
    camera (empty without one) and carry no emphasis.
    """
    prompts = build_per_view_prompts(
        captions,
        camera_keys,
        caption_task=JOINT_CAPTION_TASK,
        negative_prompt=negative_prompt,
        fps=fps,
        num_frames=num_frames,
        height=height,
        width=width,
        aspect_ratio=aspect_ratio,
        emphasize_control=False,
    )
    if prompts.system_prompt != SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER:
        raise RuntimeError("Cosmos3 LiDAR: the joint caption task lost its system prompt.")
    cond = tuple(caption.rstrip() + JOINT_LIDAR_CONTROL_EMPHASIS for caption in prompts.cond)
    return Cosmos3MultiviewPrompts(
        system_prompt=prompts.system_prompt, cond=cond, uncond=prompts.uncond
    )


__all__ = [
    "JOINT_CAPTION_TASK",
    "JOINT_LIDAR_CONTROL_EMPHASIS",
    "LIDAR_NOISE_DOMAIN_TAG",
    "Cosmos3LidarStreamConfig",
    "build_joint_lidar_prompts",
    "embed_lidar_tokens",
    "lidar_condition_mask",
    "lidar_initial_noise",
    "lidar_initial_state",
    "lidar_item_seed",
    "pack_lidar_latent",
    "unpack_lidar_tokens",
]
