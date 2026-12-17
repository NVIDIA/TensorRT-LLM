# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 policy episode: the session state of one robot episode, the window assembly and one policy call.

One call of :meth:`PraxisEpisode.step` turns an observation into the robot commands of one chunk. The
session builds the model inputs (anchor, clean context, proprio, prompt), the policy assembles the window
(noise, conditioning) and samples it, and the session decodes the actions into commands.

The layer holds no model code. The pipeline injects the video encoder, the text encoder and the DiT
velocity of a window (:func:`dit_velocity` adapts a DiT forward with the dtypes of the reference).

A first call (or a restart) has no context: its window is one chunk, its anchor the encoded current frame.
A later call appends the executed frames to the context stream and encodes the window once; the clean
chunks are that encode and the anchor is its first latent, which the causal video encoder computes from the
first frame alone.
"""

import contextlib
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, NamedTuple, Protocol

import numpy as np
import torch

from tensorrt_llm._utils import maybe_pin_memory

from .geometry import ACTION_CHUNK, MAX_CONTEXT_CHUNKS, N_CHUNKS, text_encoder_prompt
from .rig_droid import DroidRig, RigFrame
from .rig_yam import YamRig
from .sampler import (
    ACTION_SALT,
    VIDEO_SALT,
    SamplerSettings,
    Velocity,
    sample_window_joint,
    seeded_normal,
)
from .settings import PolicyLayout
from .stream import ContextStream, StreamState, StreamWindow

# Control law of the DROID commands.
CONTROL_MODE = "droid_impedance"
# Dtype of the window conditioning and of the video state the DiT reads.
WINDOW_DTYPE = torch.bfloat16

Observation = Mapping[str, Any]
Commands = list[dict[str, object]]


class RigObservation(Protocol):
    """One parsed observation of a rig."""

    @property
    def pose(self) -> np.ndarray:
        """Current pose rows in the model frame."""
        ...

    @property
    def frame(self) -> RigFrame | None:
        """Pose frame of the client that the commands go to (None when the rig needs none)."""
        ...

    @property
    def current(self) -> torch.Tensor:
        """``[1, 3, 1, H, W]`` uint8 CPU canvas of the current frames."""
        ...

    def executed(self, need: int) -> tuple[torch.Tensor, np.ndarray | None] | None:
        """Canvas ``[1, 3, need, H, W]`` (uint8, CPU) and model-frame pose rows of the executed raws.

        None when an image stack is missing or too short; the pose rows are None when they are missing.
        """
        ...


class Rig(Protocol):
    """What a session needs from an embodiment (:class:`~.rig_droid.DroidRig`, :class:`~.rig_yam.YamRig`)."""

    def observe(self, obs: Observation) -> RigObservation: ...

    def proprio(
        self, poses: np.ndarray, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def decode_actions(
        self, pred_action: torch.Tensor, depth: int
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def commands(
        self, rel: np.ndarray, pose_now: np.ndarray, frame: RigFrame | None
    ) -> Commands: ...


class ChunkInputs(NamedTuple):
    """Model inputs of one served chunk."""

    anchor: torch.Tensor
    """``[1, C, 1, h, w]`` latent of the window anchor frame."""
    clean: torch.Tensor | None
    """``[1, C, depth * L, h, w]`` latents of the clean context chunks, oldest first; None at depth 0."""
    boundary_poses: np.ndarray
    """``[depth + 1, D]`` float32 poses at the chunk starts (current last, model frame)."""
    proprio: torch.Tensor
    """``[1, 1, P]`` float32 normalized current pose."""
    proprio_all: torch.Tensor
    """``[1, depth + 1, P]`` float32 normalized boundary poses."""
    depth: int
    """Number of clean context chunks."""
    pose_now: np.ndarray
    """Current pose in the model frame; the actions are relative to it."""
    chunk_index: int
    """Calls finished in this episode before this one."""
    prompt: str
    """Text of the guided pass."""
    frame: RigFrame | None
    """Pose frame of the client that the commands go to."""


class SessionState(NamedTuple):
    """What :meth:`PraxisSession.snapshot` keeps of a session between calls."""

    prompt: str
    chunk_index: int
    restart_count: int
    has_context: bool
    poses: list[np.ndarray]
    stream: StreamState


class PraxisSession:
    """Observed-context state machine of one episode.

    :meth:`prepare` applies a reset or a prompt override, appends the executed frames of the previous chunk
    to the context stream and builds the window ``[anchor | depth cleans]`` with its proprio; :meth:`finish`
    turns the sampled actions into commands and advances the chunk counter. An image stack that is missing
    or too short restarts the context (a cold start at depth 0); so does ``exec_horizon`` below the chunk
    length or ``max_context_chunks=0``.

    Between calls the session keeps the chunk index, the prompt, whether the context is live, the current
    poses of the last ``max_context_chunks`` calls (the boundary poses when the pose stream is broken) and,
    from the stream, its raw count, whether its pose stream is intact, and the raws (uint8, on ``device``)
    and pose rows that a later window reads. With one context chunk that is no frame and no pose row.

    Calls of one session must not run concurrently.

    Args:
        rig: The embodiment.
        encode: Causal video encoder: ``[1, 3, T, H, W]`` float32 frames in [0, 255] on ``device`` to
            ``[1, C, 1 + (T - 1) // 4, h, w]`` latents; the first frame alone, then groups of 4.
        device: Device of the model inputs and of the retained frames.
        prompt: Initial prompt.
        max_context_chunks: Clean context chunks of a full window, capped at ``n_chunks - 1``.
        exec_horizon: Command rows a call returns; below the chunk length every call is a cold start.
        n_chunks: Chunks of the model's window.
    """

    def __init__(
        self,
        *,
        rig: Rig,
        encode: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device | str,
        prompt: str = "",
        max_context_chunks: int = MAX_CONTEXT_CHUNKS,
        exec_horizon: int | None = None,
        n_chunks: int = N_CHUNKS,
    ) -> None:
        self.rig = rig
        self.encode = encode
        self.device = device
        self.prompt = prompt
        self.exec_horizon = None if exec_horizon is None else int(exec_horizon)
        self.max_context_chunks = max(0, min(int(max_context_chunks), int(n_chunks) - 1))
        self.stateless = self.max_context_chunks == 0 or (
            self.exec_horizon is not None and self.exec_horizon < ACTION_CHUNK
        )
        self.stream = ContextStream(
            action_chunk=ACTION_CHUNK, max_context_chunks=max(self.max_context_chunks, 1)
        )
        self.chunk_index = 0
        self.restart_count = 0
        self._has_context = False
        self._poses: list[np.ndarray] = []

    def restart(self) -> None:
        """Drop the context; the next call is a cold start at depth 0."""
        self.restart_count += 1
        self._has_context = False
        self._poses = []
        self.stream.reset()

    def snapshot(self) -> SessionState:
        """The session's state, to :meth:`restore` when a call fails before it completes.

        Buffers are shared, not copied: a call replaces the session's poses and retained frames and
        never writes into them.
        """
        return SessionState(
            prompt=self.prompt,
            chunk_index=self.chunk_index,
            restart_count=self.restart_count,
            has_context=self._has_context,
            poses=list(self._poses),
            stream=self.stream.snapshot(),
        )

    def restore(self, state: SessionState) -> None:
        """Return to the state of a :meth:`snapshot`."""
        self.prompt = state.prompt
        self.chunk_index = state.chunk_index
        self.restart_count = state.restart_count
        self._has_context = state.has_context
        self._poses = list(state.poses)
        self.stream.restore(state.stream)

    def prepare(self, obs: Observation) -> ChunkInputs:
        """Model inputs of the call on ``obs``.

        ``obs`` holds the frame and pose stacks since the previous call, oldest first and the current
        frame last: one row on a first call, the executed chunk and the current row on a later call.
        ``reset_context`` restarts the context first; ``task`` or ``prompt`` replaces the prompt. Stacks
        too short for the executed chunk restart the context, as in the reference.

        Raises:
            ObservationError: An observation the rig cannot serve (see :mod:`.errors`).
        """
        if bool(obs.get("reset_context") or obs.get("__reset_context__")):
            self.restart()
        override = obs.get("task") or obs.get("prompt")
        if override:
            if isinstance(override, bytes):
                override = override.decode("utf-8", "replace")
            new = str(override).strip()
            if new and new != self.prompt:
                self.prompt = new
        view = self.rig.observe(obs)
        window: StreamWindow | None = None
        if self.stateless:
            self.restart()
        elif self._has_context:
            window = self._append_executed(view)
        boundary: np.ndarray | None = None
        if window is None:
            anchor = self._encode(view.current, latent_frames=1)
            clean, depth = None, 0
        else:
            depth, boundary = window.depth, window.boundary_poses
            clean = self._encode(window.clip, latent_frames=depth * self.stream.lat_per_chunk)
            anchor = clean[:, :, :1].contiguous()
        self._has_context = True
        poses = [*self._poses, view.pose][-(self.max_context_chunks + 1) :]
        window_poses = self._window_poses(depth, view.pose, boundary, poses)
        self._poses = poses[max(0, len(poses) - self.max_context_chunks) :]
        proprio, proprio_all = self.rig.proprio(window_poses, self.device)
        return ChunkInputs(
            anchor=anchor,
            clean=clean,
            boundary_poses=window_poses,
            proprio=proprio,
            proprio_all=proprio_all,
            depth=depth,
            pose_now=view.pose,
            chunk_index=self.chunk_index,
            prompt=text_encoder_prompt(self.prompt),
            frame=view.frame,
        )

    def finish(self, inputs: ChunkInputs, pred_action: torch.Tensor) -> tuple[Commands, np.ndarray]:
        """Commands of the chunk (cut to ``exec_horizon``) and its normalized action rows.

        Args:
            inputs: The inputs :meth:`prepare` returned for this call.
            pred_action: ``[1, L, F * A]`` sampled action tokens of the served chunk.

        Returns:
            The command dicts and the ``[21 or 24, A]`` normalized rows; advances the chunk counter.
        """
        rows, rel = self.rig.decode_actions(pred_action, inputs.depth)
        commands = self.rig.commands(rel, inputs.pose_now, inputs.frame)
        self.chunk_index += 1
        if self.exec_horizon is not None:
            commands = commands[: self.exec_horizon]
        return commands, rows

    def _append_executed(self, view: RigObservation) -> StreamWindow | None:
        need = self.stream.expected_next_rows
        executed = view.executed(need)
        if executed is None:
            self.restart()
            return None
        clip, rows = executed
        return self.stream.append(clip.to(self.device), rows)

    def _encode(self, clip: torch.Tensor, *, latent_frames: int) -> torch.Tensor:
        latents = self.encode(clip.to(self.device).float())
        if latents.shape[2] != latent_frames:
            raise ValueError(
                f"the video encoder made {latents.shape[2]} latent frames of {clip.shape[2]} frames, "
                f"expected {latent_frames}"
            )
        return latents

    @staticmethod
    def _window_poses(
        depth: int, pose: np.ndarray, boundary: np.ndarray | None, poses: list[np.ndarray]
    ) -> np.ndarray:
        if depth == 0:
            return pose[None].astype(np.float32)
        if boundary is not None:
            return np.concatenate([boundary, pose[None]], axis=0).astype(np.float32)
        n = min(depth + 1, len(poses))
        return np.stack(poses[-n:], axis=0).astype(np.float32)


class StepMarks(Protocol):
    """Phase boundaries of one call, for a caller that times it: the denoising loop runs between them."""

    def denoise_start(self) -> None: ...

    def post_start(self) -> None: ...


class Window(NamedTuple):
    """Conditioning of the window the sampler denoises, on the policy device."""

    anchor: torch.Tensor
    """``[1, C, 1, h, w]`` anchor latent in :data:`WINDOW_DTYPE`."""
    clean: torch.Tensor | None
    """``[1, C, depth * L, h, w]`` clean context latents in :data:`WINDOW_DTYPE`; None at depth 0."""
    proprio: torch.Tensor
    """``[1, num_chunks, P]`` float32 normalized boundary poses."""
    num_chunks: int
    """Chunks of the window: ``depth + 1``."""


VelocityFactory = Callable[[Window], Velocity]


class DitForward(Protocol):
    """Forward of the Praxis-1 DiT on one window (the calling convention of the reference transformer)."""

    def __call__(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        *,
        anchor: torch.Tensor,
        clean: torch.Tensor | None,
        noised_actions: torch.Tensor,
        action_timestep: torch.Tensor,
        proprio: torch.Tensor,
        decode: bool,
        act: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]: ...


def dit_velocity(
    forward: DitForward, window: Window, *, dtype: torch.dtype = WINDOW_DTYPE
) -> Velocity:
    """The velocity of a DiT forward on ``window``, with the dtypes of the reference.

    The video state and its ``[1, num_chunks]`` timestep go in ``dtype``, the noised actions as
    ``[1, frames, A]`` with a float32 timestep; both velocities come back in float32, the actions as
    ``[frames, A]``.
    """
    device = window.anchor.device
    chunks = window.num_chunks

    def velocity(
        text: torch.Tensor,
        x_video: torch.Tensor,
        x_action: torch.Tensor,
        t_cur: float,
        decode: bool,
        act: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        video, action = forward(
            x_video.to(dtype),
            text,
            torch.full((1, chunks), t_cur, dtype=dtype, device=device),
            anchor=window.anchor,
            clean=window.clean,
            noised_actions=x_action[None],
            action_timestep=torch.full((1, chunks), t_cur, dtype=torch.float32, device=device),
            proprio=window.proprio,
            decode=decode,
            act=act,
        )
        return (
            None if video is None else video.float(),
            None if action is None else action.float()[0],
        )

    return velocity


def _to_device(tensor: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Copy a small CPU tensor to ``device``; to a GPU through ``maybe_pin_memory``, without a host synchronize."""
    if torch.device(device).type != "cuda":
        return tensor.to(device)
    return maybe_pin_memory(tensor).to(device, non_blocking=True)


class StepResult(NamedTuple):
    """Outputs of one call."""

    commands: Commands
    """Robot commands of the chunk."""
    rows: np.ndarray
    """``[21 or 24, A]`` normalized action rows of the sampled chunk."""
    video: torch.Tensor | None
    """``[1, C, L, h, w]`` float32 predicted video latent of the served chunk; None when the call did not
    need it."""
    inputs: ChunkInputs


def make_rig(layout: PolicyLayout) -> Rig:
    """The rig of a checkpoint layout."""
    if layout.embodiment == "bimanual":
        return YamRig(
            stats=layout.stats, dims=layout.dims, fps=layout.fps, tile_size=layout.tile_size
        )
    return DroidRig(
        stats=layout.stats,
        dims=layout.dims,
        fps=layout.fps,
        control_mode=CONTROL_MODE,
        tile_size=layout.tile_size,
        aspect_tol=layout.aspect_tol,
        antialias=layout.antialias,
    )


class PraxisPolicy:
    """The policy layer of one loaded checkpoint: its layout and the injected model callables.

    Args:
        layout: What the policy reads from the checkpoint config.
        encode_video: Causal video encoder, see :class:`PraxisSession`.
        encode_text: Prompt to ``[1, S, D]`` states; caching per prompt is up to the encoder.
        velocity: Builds the DiT velocity of a window; :func:`dit_velocity` adapts a DiT forward.
        device: Device of the model inputs.
        decode_video: Video decoder of policy latents ``[1, C, t, h, w]`` to uint8 frames ``[T, 3, H, W]``;
            only :meth:`PraxisEpisode.decode_video` needs it.
    """

    def __init__(
        self,
        *,
        layout: PolicyLayout,
        encode_video: Callable[[torch.Tensor], torch.Tensor],
        encode_text: Callable[[str], torch.Tensor],
        velocity: VelocityFactory,
        device: torch.device | str,
        decode_video: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.layout = layout
        self.encode_video = encode_video
        self.encode_text = encode_text
        self.velocity = velocity
        self.device = device
        self.decode_video = decode_video

    def episode(
        self, *, seed: int, max_context_chunks: int, exec_horizon: int | None
    ) -> "PraxisEpisode":
        """A new episode of this policy."""
        return PraxisEpisode(
            policy=self,
            seed=seed,
            max_context_chunks=max_context_chunks,
            exec_horizon=exec_horizon,
        )

    def sample_chunk(
        self,
        *,
        text: torch.Tensor,
        text_uncond: torch.Tensor | None,
        inputs: ChunkInputs,
        seed: int,
        settings: SamplerSettings,
        steps: Iterable[int] | None = None,
        marks: StepMarks | None = None,
        need_video: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Denoise the window of the chunk at depth ``inputs.depth``.

        Args:
            steps: Indices of the Euler updates as the sampler runs them (a profiler's step
                iterator); ``range(settings.num_steps)`` by default.
            marks: Marked right before and right after the denoising loop.
            need_video: Return the video latent; without it the last update computes only the
                actions, which are the same.

        Returns:
            The ``[1, C, L, h, w]`` float32 video latent (None without ``need_video``) and the
            ``[1, L, A]`` float32 action tokens of the served chunk, the last of the window.
        """
        layout, device = self.layout, self.device
        depth = inputs.depth
        window = depth + 1
        if window > layout.num_chunks:
            raise ValueError(f"depth {depth} is out of range for {layout.num_chunks} chunks")
        proprio = inputs.proprio_all.to(device, torch.float32)
        if proprio.shape[:2] != (1, window):
            raise ValueError(f"proprio_all {tuple(proprio.shape)} for {window} chunks")
        anchor = inputs.anchor.to(device, WINDOW_DTYPE)
        clean = None if inputs.clean is None else inputs.clean.to(device, WINDOW_DTYPE)
        frames = window * layout.chunk_latents
        _, channels, _, height, width = anchor.shape
        noise_video = _to_device(
            seeded_normal(shape=(1, channels, frames, height, width), seed=seed, salt=VIDEO_SALT),
            device,
        )
        noise_action = _to_device(
            seeded_normal(shape=(frames, layout.action_dim), seed=seed, salt=ACTION_SALT),
            device,
        )
        velocity = self.velocity(
            Window(anchor=anchor, clean=clean, proprio=proprio, num_chunks=window)
        )
        text = text.to(device, WINDOW_DTYPE)
        text_uncond = None if text_uncond is None else text_uncond.to(device, WINDOW_DTYPE)
        if marks is not None:
            marks.denoise_start()
        video, actions = sample_window_joint(
            velocity=velocity,
            noise_video=noise_video,
            noise_action=noise_action,
            settings=settings,
            text=text,
            text_uncond=text_uncond,
            steps=steps,
            need_video=need_video,
        )
        if marks is not None:
            marks.post_start()
        start = depth * layout.chunk_latents
        served_video = None if video is None else video[:, :, start:].contiguous()
        return served_video, actions[start:].contiguous()[None]


class PraxisEpisode:
    """The context state of one robot episode and its policy calls.

    Args:
        policy: The policy of the checkpoint.
        seed: Noise seed of the episode; call ``k`` draws its noise with ``seed + k``.
        max_context_chunks: Clean context chunks of a full window.
        exec_horizon: Command rows a call returns.
    """

    def __init__(
        self,
        *,
        policy: PraxisPolicy,
        seed: int,
        max_context_chunks: int,
        exec_horizon: int | None,
    ) -> None:
        layout = policy.layout
        self._policy = policy
        self._lock = threading.Lock()
        self.seed = int(seed)
        self.session = PraxisSession(
            rig=make_rig(layout),
            encode=policy.encode_video,
            device=policy.device,
            max_context_chunks=max_context_chunks,
            exec_horizon=exec_horizon,
            n_chunks=layout.num_chunks,
        )

    @contextlib.contextmanager
    def call(self) -> Iterator["PraxisEpisode"]:
        """Hold the episode for one call: run :meth:`run`, and whatever must succeed with it, inside.

        Calls of one episode run one at a time, in the order they take the episode's lock. A call
        that raises inside leaves the episode as it was before (prompt, context, chunk index), so
        the client can send the same observation again.
        """
        with self._lock:
            saved = self.session.snapshot()
            try:
                yield self
            except BaseException:
                self.session.restore(saved)
                raise

    @torch.no_grad()
    def run(
        self,
        obs: Observation,
        settings: SamplerSettings,
        *,
        steps: Iterable[int] | None = None,
        marks: StepMarks | None = None,
        need_video: bool = True,
    ) -> StepResult:
        """One policy call on ``obs``, inside :meth:`call`: the commands of the chunk and its video latent.

        Args:
            obs: The observation of the call (see :meth:`PraxisSession.prepare`).
            settings: The sampler recipe.
            steps: The sampler's step iterator (see :meth:`PraxisPolicy.sample_chunk`).
            marks: Marked around the denoising loop; observation parsing, the video and text
                encodes and the window come before it, the action decode after it.
            need_video: Keep the predicted video latent for :meth:`decode_video`.
        """
        policy, session = self._policy, self.session
        inputs = session.prepare(obs)
        text = policy.encode_text(inputs.prompt)
        text_uncond = policy.encode_text(policy.layout.blank_caption) if settings.guided else None
        video, actions = policy.sample_chunk(
            text=text,
            text_uncond=text_uncond,
            inputs=inputs,
            seed=self.seed + inputs.chunk_index,
            settings=settings,
            steps=steps,
            marks=marks,
            need_video=need_video,
        )
        commands, rows = session.finish(inputs, actions)
        return StepResult(commands=commands, rows=rows, video=video, inputs=inputs)

    def step(self, obs: Observation, settings: SamplerSettings) -> StepResult:
        """One policy call on ``obs`` (:meth:`run` inside :meth:`call`)."""
        with self.call():
            return self.run(obs, settings)

    @torch.no_grad()
    def decode_video(self, result: StepResult) -> torch.Tensor:
        """uint8 frames ``[len(commands), 3, H, W]`` of the predicted video, one per command row.

        The decoder is causal over latents. With the clean context latents in front, the chunk gives
        one frame per command row; without context its first latent decodes to one frame.
        """
        decode = self._policy.decode_video
        if decode is None:
            raise ValueError("the policy has no video decoder")
        if result.video is None:
            raise ValueError("the call did not keep its predicted video: run it with need_video")
        clean = result.inputs.clean
        latent = result.video
        if clean is not None:
            latent = torch.cat([clean, latent.to(clean.device, clean.dtype)], dim=2)
        frames = decode(latent)
        return frames[-len(result.rows) :][: len(result.commands)]


__all__ = [
    "CONTROL_MODE",
    "WINDOW_DTYPE",
    "ChunkInputs",
    "DitForward",
    "PraxisEpisode",
    "PraxisPolicy",
    "PraxisSession",
    "Rig",
    "RigObservation",
    "SessionState",
    "StepMarks",
    "StepResult",
    "VelocityFactory",
    "Window",
    "dit_velocity",
    "make_rig",
]
