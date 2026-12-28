# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 window assembly and policy calls with stand-in models (CPU, no weights)."""

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import (
    episode,
    rig_droid,
    rig_yam,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.errors import ObservationError
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.geometry import NormStats
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.sampler import (
    SamplerSettings,
    sample_window_joint,
    seeded_normal,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import PolicyLayout

pytestmark = pytest.mark.cpu_only

_CHANNELS = 4


def _layout(embodiment: str) -> PolicyLayout:
    dim = rig_yam.ACTION_DIM if embodiment == "bimanual" else rig_droid.ACTION_DIM
    rng = np.random.default_rng(0)
    return PolicyLayout(
        embodiment=embodiment,
        stats=NormStats(
            action_q01=(rng.normal(size=dim) - 1).astype(np.float32),
            action_q99=(rng.normal(size=dim) + 1).astype(np.float32),
            proprio_mean=rng.normal(size=dim).astype(np.float32),
            proprio_std=np.abs(rng.normal(size=dim)).astype(np.float32),
        ),
        dims=rig_yam.Q99_DIMS if embodiment == "bimanual" else rig_droid.Q99_DIMS,
        fps=15.0,
        num_chunks=4,
        chunk_latents=6,
        action_dim=4 * dim,
        tile_size=(32, 64),
        aspect_tol=0.03,
        antialias=True,
        blank_caption=" ",
    )


def _encode(clip: torch.Tensor) -> torch.Tensor:
    """A causal stand-in for the video encoder: per-frame features, then a running mean over time."""
    x = clip[0, :, :, ::16, ::16] / 255.0
    feat = torch.cumsum(torch.cat([x, x[:1] - x[2:]]), dim=1)
    ends = [4 * k for k in range((x.shape[1] - 1) // 4 + 1)]
    return feat[:, ends].unsqueeze(0).to(torch.bfloat16)


def _forward(
    hidden_states,
    encoder_hidden_states,
    timestep,
    *,
    anchor,
    clean,
    noised_actions,
    action_timestep,
    proprio,
    decode,
    act,
):
    """A stand-in DiT forward that reads every input."""
    cond = encoder_hidden_states.float().mean() + anchor.float().mean() + proprio.mean()
    if clean is not None:
        cond = cond + 0.5 * clean.float().mean()
    video = hidden_states.float() * 0.9 - 0.1 * timestep.float().mean() + cond
    action = noised_actions * 0.8 + action_timestep.mean() + 0.5 * cond
    return (video.to(torch.bfloat16) if decode else None, action if act else None)


class _Texts:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> torch.Tensor:
        self.prompts.append(prompt)
        g = torch.Generator().manual_seed(len(prompt))
        return torch.randn(1, 3 + len(prompt) % 4, 16, generator=g)


class _Velocities:
    """A velocity factory over :func:`episode.dit_velocity` that records windows and first states.

    ``fail_next`` makes the next velocity call raise, as a failing DiT forward would.
    """

    def __init__(self, events: list[str] | None = None) -> None:
        self.windows: list[episode.Window] = []
        self.noise: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.fail_next = False
        self.events = events

    def __call__(self, window: episode.Window):
        self.windows.append(window)
        inner = episode.dit_velocity(_forward, window)
        first = True

        def velocity(text, x_video, x_action, t_cur, decode, act=True):
            nonlocal first
            if self.events is not None:
                self.events.append("velocity")
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("the DiT forward failed")
            if first:
                self.noise.append((x_video.clone(), x_action.clone()))
                first = False
            return inner(text, x_video, x_action, t_cur, decode, act)

        return velocity


def _policy(embodiment: str, velocities=None, texts=None, decode_video=None):
    return episode.PraxisPolicy(
        layout=_layout(embodiment),
        encode_video=_encode,
        encode_text=texts or _Texts(),
        velocity=velocities or _Velocities(),
        device="cpu",
        decode_video=decode_video,
    )


def _inputs(depth: int, chunk_index: int = 3) -> episode.ChunkInputs:
    g = torch.Generator().manual_seed(depth)
    return episode.ChunkInputs(
        anchor=torch.randn(1, _CHANNELS, 1, 2, 4, generator=g).to(torch.bfloat16),
        clean=None
        if depth == 0
        else torch.randn(1, _CHANNELS, 6 * depth, 2, 4, generator=g).to(torch.bfloat16),
        boundary_poses=np.zeros((depth + 1, 8), np.float32),
        proprio=torch.zeros(1, 1, 10),
        proprio_all=torch.randn(1, depth + 1, 10, generator=g),
        depth=depth,
        pose_now=np.zeros(8, np.float32),
        chunk_index=chunk_index,
        prompt="p",
        frame=None,
    )


@pytest.mark.parametrize("depth", [0, 1, 3])
def test_sample_chunk_builds_the_window_and_seeds_the_noise(depth: int) -> None:
    velocities = _Velocities()
    policy = _policy("single_arm", velocities=velocities)
    inputs = _inputs(depth)
    text, blank = torch.randn(1, 5, 16), torch.randn(1, 2, 16)
    settings = SamplerSettings()
    video, actions = policy.sample_chunk(
        text=text, text_uncond=blank, inputs=inputs, seed=11, settings=settings
    )
    (window,) = velocities.windows
    assert window.num_chunks == depth + 1
    assert window.anchor.dtype == torch.bfloat16 and torch.equal(window.anchor, inputs.anchor)
    assert (window.clean is None) == (depth == 0)
    assert window.proprio.dtype == torch.float32 and torch.equal(window.proprio, inputs.proprio_all)
    frames = 6 * (depth + 1)
    noise_video = seeded_normal(shape=(1, _CHANNELS, frames, 2, 4), seed=11, salt=0)
    noise_action = seeded_normal(shape=(frames, 40), seed=11, salt=1)
    assert torch.equal(velocities.noise[0][0], noise_video)
    assert torch.equal(velocities.noise[0][1], noise_action)
    want_video, want_actions = sample_window_joint(
        velocity=episode.dit_velocity(_forward, window),
        noise_video=noise_video,
        noise_action=noise_action,
        settings=settings,
        text=text.to(torch.bfloat16),
        text_uncond=blank.to(torch.bfloat16),
    )
    assert torch.equal(video, want_video[:, :, 6 * depth :])
    assert torch.equal(actions, want_actions[6 * depth :][None])
    assert video.dtype == actions.dtype == torch.float32


def test_sample_chunk_checks_the_window() -> None:
    policy = _policy("single_arm")
    kwargs = dict(text=torch.randn(1, 5, 16), text_uncond=None, seed=0, settings=SamplerSettings())
    with pytest.raises(ValueError, match="out of range"):
        policy.sample_chunk(inputs=_inputs(4), **kwargs)
    with pytest.raises(ValueError, match="proprio_all"):
        policy.sample_chunk(inputs=_inputs(1)._replace(proprio_all=torch.zeros(1, 3, 10)), **kwargs)


def test_dit_velocity_uses_the_reference_dtypes() -> None:
    seen = {}

    def forward(hidden_states, encoder_hidden_states, timestep, **kwargs):
        seen.update(hidden_states=hidden_states, timestep=timestep, **kwargs)
        return _forward(hidden_states, encoder_hidden_states, timestep, **kwargs)

    window = episode.Window(
        anchor=torch.zeros(1, 4, 1, 2, 2, dtype=torch.bfloat16),
        clean=None,
        proprio=torch.zeros(1, 2, 10),
        num_chunks=2,
    )
    x_video, x_action = torch.randn(1, 4, 12, 2, 2), torch.randn(12, 40)
    video, action = episode.dit_velocity(forward, window)(
        torch.randn(1, 3, 16), x_video, x_action, 0.75, True
    )
    assert seen["hidden_states"].dtype == torch.bfloat16
    assert seen["timestep"].dtype == torch.bfloat16 and seen["timestep"].shape == (1, 2)
    assert seen["action_timestep"].dtype == torch.float32
    assert torch.equal(seen["action_timestep"], torch.full((1, 2), 0.75))
    assert torch.equal(seen["noised_actions"], x_action[None]) and seen["act"]
    assert video.dtype == torch.float32 and video.shape == x_video.shape
    assert action.dtype == torch.float32 and action.shape == x_action.shape
    skipped = episode.dit_velocity(forward, window)(
        torch.randn(1, 3, 16), x_video, x_action, 0.75, False, act=False
    )
    assert skipped == (None, None)


def _droid_obs(rng: np.random.Generator, frames: int) -> dict:
    return {
        "image.exterior": rng.integers(0, 256, (frames, 72, 128, 3), dtype=np.uint8),
        "image.wrist": rng.integers(0, 256, (frames, 72, 128, 3), dtype=np.uint8),
        "robot_state.ee_pose": np.tile([0.4, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0], (frames, 1)),
        "grip": np.zeros(frames, np.float32),
        "task": "Put the red block in the bowl.",
    }


def _yam_obs(rng: np.random.Generator, frames: int) -> dict:
    obs = {
        rig_yam.VIEW_KEY_CANDIDATES[v][0]: rng.integers(0, 256, (frames, 40, 64, 3), dtype=np.uint8)
        for v in rig_yam.VIEWS
    }
    for side in rig_yam.SIDES:
        obs[f"robot_state.{side}.ee_pose"] = np.tile([0.4, 0.2, 0.35, 1.0, 0, 0, 0], (frames, 1))
        obs[f"grip.{side}"] = np.zeros(frames, np.float32)
    obs["task"] = "Pick up the pen"
    return obs


@pytest.mark.parametrize("embodiment", ["single_arm", "bimanual"])
def test_episode_calls(embodiment: str) -> None:
    """A first call returns 21 commands, later calls 24; call k draws its noise with seed + k."""
    velocities, texts = _Velocities(), _Texts()
    policy = _policy(embodiment, velocities=velocities, texts=texts)
    run = policy.episode(seed=11, max_context_chunks=1, exec_horizon=24)
    rng = np.random.default_rng(0)
    make_obs = _yam_obs if embodiment == "bimanual" else _droid_obs
    guided, plain = SamplerSettings(cfg_video_scale=4.0), SamplerSettings(cfg_video_scale=1.0)
    results = [
        run.step(make_obs(rng, frames), settings)
        for frames, settings in ((1, guided), (25, plain), (25, guided))
    ]
    action_dim = policy.layout.action_dim // 4
    assert [len(r.commands) for r in results] == [21, 24, 24]
    assert [r.rows.shape for r in results] == [(21, action_dim), (24, action_dim), (24, action_dim)]
    assert [r.inputs.depth for r in results] == [0, 1, 1]
    # Latent grid of the stand-in encoder: the canvas subsampled by 16 (2 or 3 tiles of 32x64).
    width = 8 if embodiment == "single_arm" else 12
    for k, (result, window) in enumerate(zip(results, velocities.windows, strict=True)):
        assert result.video.shape == (1, _CHANNELS, 6, 2, width)
        want = seeded_normal(shape=velocities.noise[k][0].shape, seed=11 + k, salt=0)
        assert torch.equal(velocities.noise[k][0], want)
        assert window.num_chunks == result.inputs.depth + 1
    prompt = "Put the red block in the bowl." if embodiment == "single_arm" else "Pick up the pen"
    assert texts.prompts == [prompt, " ", prompt, prompt, " "]
    if embodiment == "single_arm":
        mode = results[0].commands[0]["robot_command"]["mode"]
        assert mode == rig_droid.DROID_IMPEDANCE
    else:
        assert set(results[0].commands[0]) >= {"robot_command.left", "robot_command.right"}


@pytest.mark.parametrize("frames, depth", [(1, 0), (25, 1)])
def test_decode_video_puts_the_context_first(frames: int, depth: int) -> None:
    latents = []

    def decode(latent: torch.Tensor) -> torch.Tensor:
        latents.append(latent)
        t = 1 + 4 * (latent.shape[2] - 1)
        return torch.arange(t, dtype=torch.uint8).view(t, 1, 1, 1).expand(t, 3, 2, 2)

    policy = _policy("single_arm", decode_video=decode)
    run = policy.episode(seed=0, max_context_chunks=1, exec_horizon=24)
    rng = np.random.default_rng(1)
    if depth:
        run.step(_droid_obs(rng, 1), SamplerSettings())
    result = run.step(_droid_obs(rng, frames), SamplerSettings())
    frames_out = run.decode_video(result)
    assert frames_out.shape[0] == len(result.commands) == len(result.rows)
    (latent,) = latents
    if depth:
        assert torch.equal(latent[:, :, :6], result.inputs.clean)
        assert latent.dtype == result.inputs.clean.dtype and latent.shape[2] == 12
    else:
        assert torch.equal(latent, result.video)
    # The decoded frames are the last ones: one per command row.
    t = 1 + 4 * (latent.shape[2] - 1)
    assert int(frames_out[0, 0, 0, 0]) == t - len(result.rows)


def test_make_rig_follows_the_embodiment() -> None:
    assert isinstance(episode.make_rig(_layout("bimanual")), rig_yam.YamRig)
    droid = episode.make_rig(_layout("single_arm"))
    assert isinstance(droid, rig_droid.DroidRig)
    assert droid.mode == rig_droid.DROID_IMPEDANCE and droid.antialias
    with pytest.raises(ValueError, match="no video decoder"):
        run = _policy("single_arm").episode(seed=0, max_context_chunks=1, exec_horizon=24)
        run.decode_video(run.step(_droid_obs(np.random.default_rng(2), 1), SamplerSettings()))


def _state(run: episode.PraxisEpisode) -> tuple:
    """What a later call of ``run`` depends on."""
    session = run.session
    frames = session.stream.retained_frames
    return (
        session.prompt,
        session.chunk_index,
        session.restart_count,
        session._has_context,
        [pose.tolist() for pose in session._poses],
        session.stream.n_raws,
        None if frames is None else frames.clone(),
    )


def _assert_same_state(got: tuple, want: tuple) -> None:
    *head, frames = got
    *want_head, want_frames = want
    assert head == want_head
    assert (frames is None) == (want_frames is None)
    if frames is not None:
        assert torch.equal(frames, want_frames)


def _copy_obs(obs: dict) -> dict:
    return {
        key: value.copy() if isinstance(value, np.ndarray) else value for key, value in obs.items()
    }


@pytest.mark.parametrize("embodiment", ["single_arm", "bimanual"])
@pytest.mark.parametrize("max_context_chunks", [1, 3])
def test_a_failed_call_leaves_the_episode_as_it_was(embodiment: str, max_context_chunks: int):
    """A call that fails after preparing its window can be sent again: the retry matches a clean run."""
    make_obs = _yam_obs if embodiment == "bimanual" else _droid_obs
    rng = np.random.default_rng(5)
    observations = [make_obs(rng, frames) for frames in (1, 25, 25)]
    settings = SamplerSettings()

    control = _policy(embodiment).episode(
        seed=3, max_context_chunks=max_context_chunks, exec_horizon=24
    )
    expected = [control.step(_copy_obs(obs), settings) for obs in observations]

    velocities = _Velocities()
    run = _policy(embodiment, velocities=velocities).episode(
        seed=3, max_context_chunks=max_context_chunks, exec_horizon=24
    )
    got = [run.step(_copy_obs(observations[0]), settings)]
    for obs in observations[1:]:
        before = _state(run)
        velocities.fail_next = True
        with pytest.raises(RuntimeError, match="DiT forward failed"):
            run.step(_copy_obs(obs), settings)
        _assert_same_state(_state(run), before)
        got.append(run.step(_copy_obs(obs), settings))
    for result, want in zip(got, expected, strict=True):
        assert result.inputs.chunk_index == want.inputs.chunk_index
        assert result.inputs.depth == want.inputs.depth
        assert np.array_equal(result.rows, want.rows)
        assert len(result.commands) == len(want.commands)


@pytest.mark.parametrize("embodiment", ["single_arm", "bimanual"])
def test_a_refused_reset_keeps_the_prompt_and_the_context(embodiment: str):
    """A reset with a new task and a zero quaternion is refused before it changes the episode."""
    make_obs = _yam_obs if embodiment == "bimanual" else _droid_obs
    rng = np.random.default_rng(6)
    first, later = make_obs(rng, 1), make_obs(rng, 25)
    run = _policy(embodiment).episode(seed=0, max_context_chunks=1, exec_horizon=24)
    run.step(_copy_obs(first), SamplerSettings())
    before = _state(run)

    refused = _copy_obs(later)
    refused.update(reset_context=True, task="Wave instead.")
    pose_keys = [key for key in refused if key.endswith("ee_pose")]
    refused[pose_keys[0]] = refused[pose_keys[0]].copy()
    refused[pose_keys[0]][-1, 3:7] = 0.0
    with pytest.raises(ObservationError, match="quaternion"):
        run.step(refused, SamplerSettings())
    _assert_same_state(_state(run), before)
    # The context survived: the retry continues it (24 commands) rather than starting over (21).
    assert len(run.step(_copy_obs(later), SamplerSettings()).commands) == 24


def test_a_call_scope_rolls_back_work_after_the_run():
    """Work that must succeed with a call, such as decoding its video, runs inside its scope."""
    run = _policy("single_arm").episode(seed=0, max_context_chunks=1, exec_horizon=24)
    rng = np.random.default_rng(7)
    run.step(_droid_obs(rng, 1), SamplerSettings())
    before = _state(run)
    with pytest.raises(RuntimeError, match="decode failed"):
        with run.call():
            run.run(_droid_obs(rng, 25), SamplerSettings())
            raise RuntimeError("decode failed")
    _assert_same_state(_state(run), before)
    with run.call():
        run.run(_droid_obs(rng, 25), SamplerSettings())
    assert run.session.chunk_index == 2


class _Marks:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def denoise_start(self) -> None:
        self.events.append("denoise_start")

    def post_start(self) -> None:
        self.events.append("post_start")


@pytest.mark.parametrize("embodiment", ["single_arm", "bimanual"])
def test_marks_bracket_only_the_denoising_loop(embodiment: str):
    """Encoding the observation and the text comes before the denoise mark, the action decode after."""
    events: list[str] = []
    texts = _Texts()

    def encode_video(clip):
        events.append("encode_video")
        return _encode(clip)

    def encode_text(prompt):
        events.append("encode_text")
        return texts(prompt)

    policy = episode.PraxisPolicy(
        layout=_layout(embodiment),
        encode_video=encode_video,
        encode_text=encode_text,
        velocity=_Velocities(events),
        device="cpu",
    )
    run = policy.episode(seed=0, max_context_chunks=1, exec_horizon=24)
    rig = run.session.rig
    decode_actions = rig.decode_actions

    def recorded_decode(pred_action, depth):
        events.append("decode_actions")
        return decode_actions(pred_action, depth)

    rig.decode_actions = recorded_decode
    make_obs = _yam_obs if embodiment == "bimanual" else _droid_obs
    rng = np.random.default_rng(8)
    for frames in (1, 25):
        events.clear()
        with run.call():
            run.run(make_obs(rng, frames), SamplerSettings(), marks=_Marks(events))
        start, end = events.index("denoise_start"), events.index("post_start")
        assert set(events[:start]) == {"encode_video", "encode_text"}
        assert set(events[start + 1 : end]) == {"velocity"}
        assert events[end + 1 :] == ["decode_actions"]


def test_the_step_iterator_drives_the_euler_updates():
    """A profiler's step iterator is consumed once per Euler update."""
    seen: list[int] = []

    def steps(count: int):
        for index in range(count):
            seen.append(index)
            yield index

    run = _policy("single_arm").episode(seed=0, max_context_chunks=1, exec_horizon=24)
    settings = SamplerSettings(num_steps=3)
    with run.call():
        run.run(_droid_obs(np.random.default_rng(9), 1), settings, steps=steps(3))
    assert seen == [0, 1, 2]


def _coupled_forward(passes: list[tuple[bool, bool]]):
    """A stand-in DiT forward whose actions read the video state, recording ``(decode, act)`` per pass."""

    def forward(hidden_states, encoder_hidden_states, timestep, **kwargs):
        passes.append((kwargs["decode"], kwargs["act"]))
        video, action = _forward(hidden_states, encoder_hidden_states, timestep, **kwargs)
        if action is not None:
            action = action + 0.25 * hidden_states.float().mean()
        return video, action

    return forward


@pytest.mark.parametrize(
    "settings, passes_with_video, passes_without_video",
    [
        # Video guidance only (the DROID recipe): the last update skips the decoder and the
        # unguided pass.
        (SamplerSettings(num_steps=2, cfg_scale=1.0, cfg_video_scale=4.0), (4, 4), (3, 2)),
        # No guidance (the YAM recipe): the last update skips the decoder.
        (SamplerSettings(num_steps=2, cfg_scale=1.0, cfg_video_scale=1.0), (2, 2), (2, 1)),
        # Action guidance keeps the unguided pass of the last update, without its decoder.
        (SamplerSettings(num_steps=3, cfg_scale=2.0, cfg_video_scale=4.0), (6, 6), (6, 4)),
    ],
    ids=["video-guided", "unguided", "action-guided"],
)
def test_a_call_without_video_skips_only_the_unread_video(
    settings, passes_with_video, passes_without_video
):
    """The actions are the same bit for bit, and only the last update's video work is skipped."""
    window = episode.Window(
        anchor=torch.randn(1, 4, 1, 2, 2).to(torch.bfloat16),
        clean=torch.randn(1, 4, 6, 2, 2).to(torch.bfloat16),
        proprio=torch.randn(1, 2, 10),
        num_chunks=2,
    )
    noise = dict(noise_video=torch.randn(1, 4, 12, 2, 2), noise_action=torch.randn(12, 40))
    text = dict(
        text=torch.randn(1, 3, 16).to(torch.bfloat16),
        text_uncond=torch.randn(1, 2, 16).to(torch.bfloat16),
    )
    results, counts = [], []
    for need_video in (True, False):
        passes: list[tuple[bool, bool]] = []
        velocity = episode.dit_velocity(_coupled_forward(passes), window)
        results.append(
            sample_window_joint(
                velocity=velocity, settings=settings, need_video=need_video, **noise, **text
            )
        )
        counts.append((len(passes), sum(decode for decode, _ in passes)))
    (video, actions), (no_video, same_actions) = results
    assert no_video is None and video is not None
    assert torch.equal(actions, same_actions)
    # (passes, decoder passes) with and without the video.
    assert counts == [passes_with_video, passes_without_video]


def test_decode_video_needs_the_kept_video() -> None:
    run = _policy("single_arm", decode_video=lambda latent: latent).episode(
        seed=0, max_context_chunks=1, exec_horizon=24
    )
    with run.call():
        result = run.run(
            _droid_obs(np.random.default_rng(10), 1), SamplerSettings(), need_video=False
        )
    assert result.video is None
    with pytest.raises(ValueError, match="did not keep its predicted video"):
        run.decode_video(result)
