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
"""Configuration, chunk schedule and sampler of the causal Cosmos3 camera-rig checkpoints.

A causal camera-rig checkpoint (Cosmos3-Nano-Sim-Auto) generates the rig video chunk by chunk.
Its ``transformer/config.json`` carries no top-level ``multiview`` block; the rig and every
causal setting live under ``cosmos3_nano_sim_auto``:

* ``cameras``, ``rig_view_embedding`` and ``replay.cross_view_past_window_seconds`` describe the
  camera rig the same way a bidirectional checkpoint's ``multiview`` block does;
* ``chunk.frames_per_chunk`` latent frames are generated per chunk after the first, which holds
  only the conditioning latent frame;
* ``fixed_step_sampler_config`` is the few-step stochastic sampler run on every chunk;
* ``ring`` is the rolling key/value memory: the first chunk (sink) and the previous chunk;
* ``prompt`` and ``replay`` fix the caption layout and which keys every query reads;
* ``lidar`` and ``lidar_latent_patch_size_hw`` declare the LiDAR stream of joint camera + LiDAR
  generation, in the layout of a bidirectional checkpoint's ``multiview`` block.

Only the values this implementation runs are accepted; any other raises.
"""

import math
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Tuple

import torch

from .multiview_inputs import SYSTEM_PROMPTS

SIM_AUTO_CONFIG_KEY = "cosmos3_nano_sim_auto"

# Seed offsets of the per-step stochastic re-noising, as the reference sampler draws them:
# step ``i`` of a chunk with seed index ``k`` uses
# ``seed + k * SDE_FRAME_SEED_STRIDE + (i + 1) * SDE_STEP_SEED_STRIDE``. The seed index is the
# chunk's first latent frame for a camera-only rollout and the chunk index for a joint camera +
# LiDAR rollout.
SDE_FRAME_SEED_STRIDE = 1_000_003
SDE_STEP_SEED_STRIDE = 9_176


@dataclass(frozen=True)
class Cosmos3SimAutoConfig:
    """Causal generation settings of ``transformer/config.json::cosmos3_nano_sim_auto``."""

    # Latent frames generated per chunk after the first (conditioning) chunk.
    frames_per_chunk: int
    # Noise levels of the fixed-step sampler, ending with 0.0.
    sigmas: Tuple[float, ...]
    # Scheduler timesteps per unit noise level (the network timestep is sigma times this).
    num_train_timesteps: int
    # Leading caption tokens of every camera that its media queries read a second time.
    text_sink_tokens: int
    # System prompt key of camera-only captions (``multiview_inputs.SYSTEM_PROMPTS``).
    system_prompt_rgb: str
    # System prompt key of joint camera + LiDAR captions; None when the checkpoint names none.
    system_prompt_joint: Optional[str]
    # Whether captions end with the control emphasis sentence.
    emphasize_control_in_prompt: bool
    # Defaults of a request: guidance scales, frame rate and resolution label.
    default_guidance: float
    default_control_guidance: float
    default_fps: float
    default_resolution: str

    @property
    def num_steps(self) -> int:
        return len(self.sigmas) - 1


def _fail(message: str) -> None:
    raise ValueError(f"Cosmos3 Sim-Auto config: {message}")


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(f"{where} must be an object, got {value!r}.")
    return value


def _expect(where: str, actual: Any, supported: Any) -> None:
    if actual != supported or type(actual) is not type(supported):
        _fail(f"{where}={actual!r} is not supported; this implementation runs only {supported!r}.")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def sim_auto_block(pretrained_config: Any) -> Optional[Mapping[str, Any]]:
    """The ``cosmos3_nano_sim_auto`` block of a transformer config, or ``None``."""
    block = getattr(pretrained_config, SIM_AUTO_CONFIG_KEY, None)
    if block is None:
        return None
    return _mapping(block, SIM_AUTO_CONFIG_KEY)


def sim_auto_multiview_block(block: Mapping[str, Any]) -> Mapping[str, Any]:
    """The camera rig of a Sim-Auto block in the shape of a ``multiview`` block.

    The result is parsed by ``multiview.parse_multiview_rig_config``.
    """
    replay = _mapping(block.get("replay"), f"{SIM_AUTO_CONFIG_KEY}.replay")
    return {
        "cameras": block.get("cameras"),
        "rig_view_embedding": block.get("rig_view_embedding"),
        "cross_view_past_window_seconds": replay.get("cross_view_past_window_seconds"),
        "lidar": block.get("lidar"),
        "lidar_latent_patch_size_hw": block.get("lidar_latent_patch_size_hw"),
    }


def parse_sim_auto_config(block: Any, pretrained_config: Any) -> Cosmos3SimAutoConfig:
    """Parse and validate a ``cosmos3_nano_sim_auto`` block.

    ``pretrained_config`` is the whole transformer config; the block's mRoPE and latent
    settings must agree with its top-level fields.

    Raises:
        ValueError: if a field is malformed or a value this implementation does not run.
    """
    block = _mapping(block, SIM_AUTO_CONFIG_KEY)
    prefix = SIM_AUTO_CONFIG_KEY
    _expect(f"{prefix}.attention_mode", block.get("attention_mode"), "multiview")
    _expect(f"{prefix}.video_temporal_causal", block.get("video_temporal_causal"), True)

    chunk = _mapping(block.get("chunk"), f"{prefix}.chunk")
    frames_per_chunk = chunk.get("frames_per_chunk")
    if isinstance(frames_per_chunk, bool) or not isinstance(frames_per_chunk, int):
        _fail(f"{prefix}.chunk.frames_per_chunk must be an integer, got {frames_per_chunk!r}.")
    if frames_per_chunk < 1:
        _fail(f"{prefix}.chunk.frames_per_chunk must be >= 1, got {frames_per_chunk}.")

    sampler = _mapping(
        block.get("fixed_step_sampler_config"), f"{prefix}.fixed_step_sampler_config"
    )
    _expect(f"{prefix}.fixed_step_sampler_config.sample_type", sampler.get("sample_type"), "sde")
    t_list = sampler.get("t_list")
    if (
        not isinstance(t_list, (list, tuple))
        or not t_list
        or not all(_is_number(t) for t in t_list)
    ):
        _fail(
            f"{prefix}.fixed_step_sampler_config.t_list must be a list of numbers, got {t_list!r}."
        )
    sigmas = [float(t) for t in t_list]
    if sigmas[-1] != 0.0:
        sigmas.append(0.0)
    if len(sigmas) < 2 or not all(0.0 <= s <= 1.0 for s in sigmas):
        _fail(f"{prefix}.fixed_step_sampler_config.t_list must hold noise levels in [0, 1].")
    if any(nxt >= cur for cur, nxt in zip(sigmas[:-1], sigmas[1:])):
        _fail(f"{prefix}.fixed_step_sampler_config.t_list must be strictly decreasing.")
    num_train_timesteps = sampler.get("num_train_timesteps", 1000)
    if isinstance(num_train_timesteps, bool) or not isinstance(num_train_timesteps, int):
        _fail(f"{prefix}.fixed_step_sampler_config.num_train_timesteps must be an integer.")
    if num_train_timesteps < 1:
        _fail(f"{prefix}.fixed_step_sampler_config.num_train_timesteps must be positive.")

    # The rolling memory holds the first chunk and the chunk before the current one.
    ring = _mapping(block.get("ring"), f"{prefix}.ring")
    _expect(f"{prefix}.ring.cache_chunks", ring.get("cache_chunks"), 2)
    _expect(f"{prefix}.ring.sink_chunks", ring.get("sink_chunks"), 1)

    prompt = _mapping(block.get("prompt"), f"{prefix}.prompt")
    _expect(f"{prefix}.prompt.policy", prompt.get("policy"), "segmented")
    # One caption per camera for the whole rollout.
    _expect(f"{prefix}.prompt.use_first_chunk_only", prompt.get("use_first_chunk_only"), True)
    _expect(f"{prefix}.prompt.text_position_mode", prompt.get("text_position_mode"), "fixed")
    _expect(f"{prefix}.prompt.sink_age_cap_seconds", prompt.get("sink_age_cap_seconds"), None)
    _expect(f"{prefix}.prompt.media_text_extent", prompt.get("media_text_extent"), None)
    _expect(f"{prefix}.prompt.context_before", prompt.get("context_before", 0), 0)
    _expect(f"{prefix}.prompt.context_after", prompt.get("context_after", 0), 0)
    media_rope_scale = prompt.get("media_rope_scale", 1.0)
    if not _is_number(media_rope_scale) or float(media_rope_scale) != 1.0:
        _fail(f"{prefix}.prompt.media_rope_scale={media_rope_scale!r} is not supported; only 1.0.")
    sink_tokens = prompt.get("text_sink_tokens")
    if isinstance(sink_tokens, bool) or not isinstance(sink_tokens, int) or sink_tokens < 0:
        _fail(
            f"{prefix}.prompt.text_sink_tokens must be a non-negative integer, got {sink_tokens!r}."
        )
    system_prompt_rgb = prompt.get("system_prompt_rgb")
    if not isinstance(system_prompt_rgb, str) or system_prompt_rgb not in SYSTEM_PROMPTS:
        _fail(
            f"{prefix}.prompt.system_prompt_rgb={system_prompt_rgb!r} is not a known system "
            f"prompt ({sorted(SYSTEM_PROMPTS)})."
        )
    system_prompt_joint = prompt.get("system_prompt_joint")
    if system_prompt_joint is not None and (
        not isinstance(system_prompt_joint, str) or system_prompt_joint not in SYSTEM_PROMPTS
    ):
        _fail(
            f"{prefix}.prompt.system_prompt_joint={system_prompt_joint!r} is not a known system "
            f"prompt ({sorted(SYSTEM_PROMPTS)})."
        )
    _expect(f"{prefix}.prompt.fractional_duration", prompt.get("fractional_duration", False), False)
    emphasize = prompt.get("emphasize_control_in_prompt", False)
    if not isinstance(emphasize, bool):
        _fail(f"{prefix}.prompt.emphasize_control_in_prompt must be a boolean.")

    replay = _mapping(block.get("replay"), f"{prefix}.replay")
    _expect(f"{prefix}.replay.attention_scope", replay.get("attention_scope"), "decomposed")
    _expect(f"{prefix}.replay.clean_pass_causality", replay.get("clean_pass_causality"), "chunk")
    _expect(f"{prefix}.replay.control_visibility", replay.get("control_visibility"), "causal")
    _expect(
        f"{prefix}.replay.controls_read_strict_past_clean_rgb",
        replay.get("controls_read_strict_past_clean_rgb"),
        True,
    )
    _expect(f"{prefix}.replay.deduplicate_cross_view", replay.get("deduplicate_cross_view"), True)

    rgb = _mapping(block.get("rgb"), f"{prefix}.rgb")
    for name, expected in (
        ("latent_channels", getattr(pretrained_config, "latent_channel", None)),
        ("latent_patch_size", getattr(pretrained_config, "latent_patch_size", None)),
        (
            "temporal_compression_factor",
            getattr(pretrained_config, "temporal_compression_factor", None) or 4,
        ),
    ):
        if rgb.get(name) != expected:
            _fail(
                f"{prefix}.rgb.{name}={rgb.get(name)!r} contradicts the transformer ({expected!r})."
            )

    mrope = _mapping(block.get("mrope"), f"{prefix}.mrope")
    for name, top_level in (
        ("base_fps", "base_fps"),
        ("enable_fps_modulation", "enable_fps_modulation"),
        ("temporal_modality_margin", "unified_3d_mrope_temporal_modality_margin"),
        ("reset_spatial_ids", "unified_3d_mrope_reset_spatial_ids"),
    ):
        if mrope.get(name) != getattr(pretrained_config, top_level, None):
            _fail(
                f"{prefix}.mrope.{name}={mrope.get(name)!r} contradicts the transformer's "
                f"{top_level}={getattr(pretrained_config, top_level, None)!r}."
            )

    defaults = _mapping(block.get("inference_defaults", {}), f"{prefix}.inference_defaults")

    def default_number(name: str, fallback: float) -> float:
        value = defaults.get(name, fallback)
        if not _is_number(value):
            _fail(f"{prefix}.inference_defaults.{name} must be a number, got {value!r}.")
        return float(value)

    # The checkpoint is distilled without classifier-free or control guidance.
    for name in ("guidance", "control_guidance"):
        if default_number(name, 1.0) != 1.0:
            _fail(f"{prefix}.inference_defaults.{name} must be 1.0, got {defaults.get(name)!r}.")

    return Cosmos3SimAutoConfig(
        frames_per_chunk=frames_per_chunk,
        sigmas=tuple(sigmas),
        num_train_timesteps=num_train_timesteps,
        text_sink_tokens=sink_tokens,
        system_prompt_rgb=system_prompt_rgb,
        system_prompt_joint=system_prompt_joint,
        emphasize_control_in_prompt=emphasize,
        default_guidance=default_number("guidance", 1.0),
        default_control_guidance=default_number("control_guidance", 1.0),
        default_fps=default_number("fps", 30.0),
        default_resolution=str(defaults.get("resolution", "480")),
    )


@dataclass(frozen=True)
class CausalChunk:
    """One chunk of a causal rollout: latent frames ``[start, start + num_frames)`` and, in a
    joint camera + LiDAR rollout, LiDAR latent sweeps ``[lidar_start, lidar_start +
    lidar_num_sweeps)``."""

    index: int
    start: int
    num_frames: int
    lidar_start: int = 0
    lidar_num_sweeps: int = 0

    @property
    def stop(self) -> int:
        return self.start + self.num_frames

    @property
    def frames(self) -> range:
        return range(self.start, self.stop)

    @property
    def sweeps(self) -> range:
        return range(self.lidar_start, self.lidar_start + self.lidar_num_sweeps)


def causal_chunks(num_latent_frames: int, frames_per_chunk: int) -> List[CausalChunk]:
    """Chunks of a rollout: ``[0]``, then ``frames_per_chunk`` frames each, the last clipped."""
    if num_latent_frames < 1:
        raise ValueError(
            f"Cosmos3 causal rollout needs >= 1 latent frame, got {num_latent_frames}."
        )
    if frames_per_chunk < 1:
        raise ValueError(
            f"Cosmos3 causal rollout needs frames_per_chunk >= 1, got {frames_per_chunk}."
        )
    chunks = [CausalChunk(index=0, start=0, num_frames=1)]
    start = 1
    while start < num_latent_frames:
        count = min(frames_per_chunk, num_latent_frames - start)
        chunks.append(CausalChunk(index=len(chunks), start=start, num_frames=count))
        start += count
    return chunks


def joint_causal_chunks(
    num_latent_frames: int,
    num_sweeps: int,
    frames_per_chunk: int,
    *,
    camera_seconds_per_frame: float,
    lidar_seconds_per_frame: float,
) -> List[CausalChunk]:
    """Chunks of a joint camera + LiDAR rollout on the shared capture clock.

    The camera frames are split as by :func:`causal_chunks`. LiDAR sweep ``s`` belongs to chunk
    ``ceil(s * lidar_seconds_per_frame / (frames_per_chunk * camera_seconds_per_frame) - 1e-5)``
    (the reference's boundaries: sweep 0 with frame 0, then each chunk's sweeps up to its last
    camera frame's capture time).

    Raises:
        ValueError: on non-positive counts or periods, or when a chunk would hold frames of only
            one sensor (the horizons of the two sensors do not align).
    """
    chunks = causal_chunks(num_latent_frames, frames_per_chunk)
    if num_sweeps < 1:
        raise ValueError(f"Cosmos3 joint rollout needs >= 1 LiDAR sweep, got {num_sweeps}.")
    if not all(
        math.isfinite(period) and period > 0
        for period in (camera_seconds_per_frame, lidar_seconds_per_frame)
    ):
        raise ValueError(
            "Cosmos3 joint rollout needs finite positive sensor periods, got "
            f"{camera_seconds_per_frame} and {lidar_seconds_per_frame}."
        )
    chunk_seconds = frames_per_chunk * camera_seconds_per_frame
    sweeps_per_chunk = [0] * len(chunks)
    for sweep in range(num_sweeps):
        index = math.ceil(sweep * lidar_seconds_per_frame / chunk_seconds - 1e-5)
        if index >= len(chunks):
            raise ValueError(
                f"Cosmos3 joint rollout: LiDAR sweep {sweep} falls after the last camera chunk; "
                f"{num_sweeps} sweeps do not align with {num_latent_frames} latent frames."
            )
        sweeps_per_chunk[index] += 1
    if 0 in sweeps_per_chunk:
        raise ValueError(
            f"Cosmos3 joint rollout: chunk {sweeps_per_chunk.index(0)} holds no LiDAR sweep; "
            f"{num_sweeps} sweeps do not align with {num_latent_frames} latent frames."
        )
    starts = [sum(sweeps_per_chunk[:index]) for index in range(len(chunks))]
    return [
        CausalChunk(
            index=chunk.index,
            start=chunk.start,
            num_frames=chunk.num_frames,
            lidar_start=start,
            lidar_num_sweeps=count,
        )
        for chunk, start, count in zip(chunks, starts, sweeps_per_chunk)
    ]


def chunk_initial_noise(
    seed: int, seed_index: int, shape: Tuple[int, ...], device: torch.device
) -> torch.Tensor:
    """float32 noise a chunk starts from: one flat draw of a generator seeded ``seed + seed_index``.

    A joint camera + LiDAR chunk draws its camera and LiDAR noise as one flat state.
    """
    generator = torch.Generator(device=device).manual_seed(int(seed) + int(seed_index))
    numel = math.prod(shape)
    noise = torch.randn((1, numel), dtype=torch.float32, device=device, generator=generator)
    return noise.view(shape)


def sde_step_noise(seed: int, seed_index: int, step_index: int, like: torch.Tensor) -> torch.Tensor:
    """Noise re-injected after denoising step ``step_index`` of the chunk with ``seed_index``."""
    step_seed = (
        int(seed)
        + int(seed_index) * SDE_FRAME_SEED_STRIDE
        + (int(step_index) + 1) * SDE_STEP_SEED_STRIDE
    )
    generator = torch.Generator(device=like.device).manual_seed(step_seed)
    return torch.empty_like(like).normal_(generator=generator)


class FixedStepSDESampler:
    """Few-step stochastic flow sampler of a distilled causal checkpoint.

    Step ``i`` predicts ``x0 = x - sigma_i * v`` and moves to the next noise level by drawing
    fresh noise: ``x = (1 - sigma_{i+1}) * x0 + sigma_{i+1} * eps``. The last step returns
    ``x0``. The state, the velocity and every update are float32.
    """

    def __init__(self, sigmas: Tuple[float, ...], num_train_timesteps: int, device: torch.device):
        if len(sigmas) < 2 or sigmas[-1] != 0.0:
            raise ValueError(
                f"Cosmos3 fixed-step sampler needs sigmas ending with 0.0, got {sigmas}."
            )
        self.sigmas = tuple(float(sigma) for sigma in sigmas)
        self.num_train_timesteps = num_train_timesteps
        self._sigmas_device = torch.tensor(self.sigmas, dtype=torch.float32, device=device)

    @property
    def num_steps(self) -> int:
        return len(self.sigmas) - 1

    def timestep(self, step_index: int) -> float:
        """Scheduler timestep of step ``step_index`` (the network's raw timestep)."""
        return self.sigmas[step_index] * self.num_train_timesteps

    def step(
        self,
        x: torch.Tensor,
        velocity: torch.Tensor,
        step_index: int,
        *,
        seed: int,
        seed_index: int,
    ) -> torch.Tensor:
        x0 = x - self._sigmas_device[step_index] * velocity.float()
        if self.sigmas[step_index + 1] == 0.0:
            return x0
        sigma_next = self._sigmas_device[step_index + 1]
        noise = sde_step_noise(seed, seed_index, step_index, x0)
        return (1.0 - sigma_next) * x0 + sigma_next * noise
