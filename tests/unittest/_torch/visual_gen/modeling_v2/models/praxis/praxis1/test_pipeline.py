# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis1Pipeline's request contract without weights (CPU).

Covers the action policy spec, the extra parameters the pipeline declares and what one call returns.
The pipeline gets the published checkpoint's settings and a stub policy, so only ``config.json`` of
each checkpoint under ``LLM_MODELS_ROOT`` is read; a test fails when its checkpoint is missing.
"""

import contextlib
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.action_policy import ActionPolicySpec
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.checkpoint import read_praxis_config
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_droid, rig_yam
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.request import (
    commands_to_actions,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import (
    RIGS,
    PolicyLayout,
    praxis_settings,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.praxis1.pipeline import (
    Praxis1Pipeline,
    PraxisRequestError,
)
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer
from tensorrt_llm.visual_gen.params import VisualGenParams

pytestmark = pytest.mark.cpu_only

CHECKPOINTS = {"bimanual": "praxis-1/praxis-1-yam", "single_arm": "praxis-1/praxis-1-droid"}
PRAXIS_PARAMS = {"guidance_scale_action"}
# Inputs of the DROID rig only.
DROID_PARAMS = {"descriptor", "robot_state.q"}


class _Episode:
    """Stands in for PraxisEpisode: returns fixed commands and records its calls and scopes.

    ``events`` records each call scope's outcome ("commit" or "rollback"); ``tuned`` records,
    for each warmup step, whether it ran inside the recording autotune context of a test.
    """

    def __init__(self, *, seed: int, exec_horizon: int, commands: list[dict], tuning) -> None:
        self.seed = seed
        self.exec_horizon = exec_horizon
        self.commands = commands
        self.calls: list = []
        self.events: list[str] = []
        self.steps_seen: list[list[int]] = []
        self.need_video: list[bool] = []
        self.tuned: list[bool] = []
        self._tuning = tuning
        self.decode_error: Exception | None = None

    @contextlib.contextmanager
    def call(self):
        try:
            yield self
        except BaseException:
            self.events.append("rollback")
            raise
        self.events.append("commit")

    def run(self, obs, sampler, *, steps=None, marks=None, need_video=True):
        self.calls.append((obs, sampler))
        self.need_video.append(need_video)
        if marks is not None:
            marks.denoise_start()
        self.steps_seen.append([] if steps is None else list(steps))
        if marks is not None:
            marks.post_start()
        return SimpleNamespace(commands=self.commands)

    def step(self, obs, sampler):
        self.tuned.append(self._tuning())
        with self.call():
            return self.run(obs, sampler)

    def decode_video(self, result):
        if self.decode_error is not None:
            raise self.decode_error
        return torch.zeros(len(result.commands), 3, 4, 4, dtype=torch.uint8)


class _Policy:
    """Stands in for PraxisPolicy: every episode returns the same commands and records its calls."""

    def __init__(self, commands: list[dict]):
        self.commands = commands
        self.episodes: list[_Episode] = []
        # Whether a test's recording autotune context is active.
        self.tuning = [False]

    def episode(self, *, seed: int, max_context_chunks: int, exec_horizon: int) -> _Episode:
        episode = _Episode(
            seed=seed,
            exec_horizon=exec_horizon,
            commands=self.commands,
            tuning=lambda: self.tuning[0],
        )
        self.episodes.append(episode)
        return episode


class _Profiler:
    """Records the denoise loops the pipeline enumerates through ``_profile_denoise_steps``."""

    def __init__(self) -> None:
        self.loops: list[list[int]] = []

    def steps(self, timesteps):
        loop: list[int] = []
        self.loops.append(loop)
        for index, value in enumerate(timesteps):
            loop.append(index)
            yield index, value


def _commands(embodiment: str, rows: int = 3) -> list[dict]:
    """Rig-format commands with distinct values, as the episode returns them."""
    commands = []
    for t in range(rows):
        if embodiment == "bimanual":
            command = {"timestamp": t / 15.0}
            for i, side in enumerate(rig_yam.SIDES):
                pose = np.arange(12, dtype=np.float32) + 100 * t + 50 * i
                command[f"robot_command.{side}"] = {"type": "cartesian_pos", "pose": pose}
                command[f"target_grip.{side}"] = 0.25 * (i + 1)
        else:
            pose = np.arange(12, dtype=np.float32) + 100 * t
            command = {
                "robot_command": {"type": "cartesian_pos", "pose": pose},
                "target_grip": 0.5,
                "timestamp": t / 15.0,
            }
        commands.append(command)
    return commands


def _pipeline(embodiment: str, policy: _Policy | None = None) -> Praxis1Pipeline:
    """A Praxis1Pipeline with the published checkpoint's settings and a stub policy, without weights."""
    from utils.llm_data import get_checkpoint

    pipeline = Praxis1Pipeline.__new__(Praxis1Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.praxis_config = read_praxis_config(get_checkpoint(CHECKPOINTS[embodiment]))
    pipeline.settings = praxis_settings(pipeline.praxis_config)
    pipeline.layout = PolicyLayout.from_config(pipeline.praxis_config)
    pipeline.policy = policy if policy is not None else _Policy(_commands(embodiment))
    # What BasePipeline.__init__ sets for the profiler's step iterator.
    pipeline._is_warmup = False
    pipeline._profiler = _Profiler()
    return pipeline


def _request_inputs(embodiment: str, *, step: int, stack: int) -> tuple[dict, np.ndarray]:
    """Request views and state rows from the rig's synthetic warmup observation."""
    rig = rig_yam if embodiment == "bimanual" else rig_droid
    obs = rig.warmup_obs(step=step, stack=stack)
    images = {key[len("image.") :]: value for key, value in obs.items() if key.startswith("image.")}
    if embodiment == "bimanual":
        parts = []
        for side in rig_yam.SIDES:
            parts.append(obs[rig_yam.pose_keys(side=side)[0]])
            parts.append(obs[rig_yam.grip_keys(side=side)[0]][:, None])
        return images, np.concatenate(parts, axis=1).astype(np.float32)
    state = np.concatenate([obs["robot_state.ee_pose"], obs["grip"][:, None]], axis=1)
    return images, state.astype(np.float32)


def _request(prompts: list[str], params: VisualGenParams | None = None, **extra_params):
    params = params if params is not None else VisualGenParams()
    params.extra_params = extra_params
    return SimpleNamespace(prompt=prompts, params=params)


@pytest.mark.parametrize("embodiment", ["bimanual", "single_arm"])
def test_action_policy_spec(embodiment):
    pipeline = _pipeline(embodiment)
    spec = pipeline.action_policy_spec
    rig = RIGS[embodiment]
    assert isinstance(spec, ActionPolicySpec)
    assert spec.policy_family == "praxis"
    assert spec.camera_keys == list(rig.image_keys)
    assert spec.state_dim == (16 if embodiment == "bimanual" else 8)
    assert spec.action_dim == (26 if embodiment == "bimanual" else 13)
    assert spec.action_horizon == pipeline.settings.chunk_size == 24
    assert spec.predicted_video
    # One name per value of a command row (an arm's names once for the bimanual rig).
    names = spec.action_layout.split("|")[0].strip("[] ").removeprefix("L: ").split(", ")
    assert len(names) == 13


@pytest.mark.parametrize("embodiment", ["bimanual", "single_arm"])
def test_extra_param_specs(embodiment):
    pipeline = _pipeline(embodiment)
    specs = pipeline.extra_param_specs
    rig_params = DROID_PARAMS if embodiment == "single_arm" else set()
    assert set(specs) == {"images", "state", "return_video"} | PRAXIS_PARAMS | rig_params
    # Specs reach the coordinator pickled in the READY handshake.
    assert set(pickle.loads(pickle.dumps(specs))) == set(specs)

    images, state = _request_inputs(embodiment, step=0, stack=1)
    specs["images"].validator(images)
    specs["state"].validator(state)
    with pytest.raises(ValueError, match="missing"):
        specs["images"].validator({key: images[key] for key in list(images)[1:]})
    with pytest.raises(ValueError, match="state rows"):
        specs["state"].validator(state[:, :-1])


@pytest.mark.parametrize("embodiment", ["bimanual", "single_arm"])
def test_infer_returns_actions_and_commands(embodiment):
    commands = _commands(embodiment)
    pipeline = _pipeline(embodiment, _Policy(commands))
    images, state = _request_inputs(embodiment, step=0, stack=1)

    output = pipeline.infer(_request(["pick up the pen"], images=images, state=state))

    assert output.action.dtype == torch.float32
    assert tuple(output.action.shape) == (1, 3, pipeline.action_policy_spec.action_dim)
    expected = commands_to_actions(commands=commands, embodiment=embodiment)
    np.testing.assert_array_equal(output.action[0].numpy(), expected)
    assert output.extras == {"commands": commands}
    assert output.video is None and output.frame_rate is None


def test_each_call_is_an_episode_of_its_own():
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    for step, stack, seed in ((0, 1, 5), (1, 25, 6)):
        images, state = _request_inputs("bimanual", step=step, stack=stack)
        pipeline.infer(_request(["pick"], VisualGenParams(seed=seed), images=images, state=state))
    images, state = _request_inputs("bimanual", step=0, stack=1)
    pipeline.infer(_request(["pick"], images=images, state=state))

    # Each call made its own episode with the call's seed, or the checkpoint's without one.
    assert [len(episode.calls) for episode in policy.episodes] == [1, 1, 1]
    assert [episode.seed for episode in policy.episodes] == [5, 6, pipeline.settings.seed]
    assert all(episode.exec_horizon == pipeline.settings.chunk_size for episode in policy.episodes)


def test_infer_rejects_two_prompts():
    pipeline = _pipeline("bimanual")
    images, state = _request_inputs("bimanual", step=0, stack=1)
    with pytest.raises(PraxisRequestError, match="one prompt") as error:
        pipeline.infer(_request(["a", "b"], images=images, state=state))
    assert pipeline.classify_request_failure(error.value) == "client"


def test_infer_names_the_missing_inputs():
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    images, _ = _request_inputs("bimanual", step=0, stack=1)
    request = _request(["pick"], images={"exterior": images["exterior"]})
    with pytest.raises(
        PraxisRequestError, match="wrist_left image, wrist_right image, state"
    ) as error:
        pipeline.infer(request)
    assert pipeline.classify_request_failure(error.value) == "client"
    assert policy.episodes == []


def test_torch_compile_keeps_the_dit_eager():
    pipeline = _pipeline("bimanual")
    pipeline.transformer = torch.nn.Linear(1, 1)
    dit = pipeline.transformer
    pipeline.torch_compile()
    assert pipeline.transformer is dit


@pytest.mark.parametrize("enable_autotune", [True, False])
def test_warmup_runs_both_windows_and_tunes_when_asked(monkeypatch, enable_autotune):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.praxis1 import pipeline as module

    tuned = []
    policy = _Policy(_commands("bimanual"))

    @contextlib.contextmanager
    def record_autotune(**kwargs):
        tuned.append(kwargs)
        policy.tuning[0] = True
        try:
            yield
        finally:
            policy.tuning[0] = False

    monkeypatch.setattr(module, "autotune", record_autotune)
    pipeline = _pipeline("bimanual", policy)
    pipeline.pipeline_config = SimpleNamespace(
        torch_compile=SimpleNamespace(enable_autotune=enable_autotune)
    )

    pipeline.warmup()

    # One episode: a first call (one frame) and a later call (the executed chunk and now).
    assert len(policy.episodes) == 1
    stacks = [len(obs["image.exterior"]) for obs, _ in policy.episodes[0].calls]
    assert stacks == [1, 25]
    assert [kwargs["skip_dynamic_tuning_buckets"] for kwargs in tuned] == (
        [True] if enable_autotune else []
    )
    # Both windows run inside the tuning context, so both get tuned tactics.
    assert policy.episodes[0].tuned == [enable_autotune, enable_autotune]


def test_a_call_fails_whole_when_its_output_cannot_be_built(monkeypatch):
    """A call whose video decode or timing fails rolls its episode back and raises."""
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    images, state = _request_inputs("bimanual", step=0, stack=1)
    request = _request(["pick"], images=images, state=state, return_video=True)

    def failing_once(method, message):
        failures = iter([RuntimeError(message)])

        def wrapper(self, *args):
            failure = next(failures, None)
            if failure is not None:
                raise failure
            return method(self, *args)

        return wrapper

    monkeypatch.setattr(
        _Episode, "decode_video", failing_once(_Episode.decode_video, "decode failed")
    )
    with pytest.raises(RuntimeError, match="decode failed"):
        pipeline.infer(request)
    output = pipeline.infer(request)
    assert output.video is not None and output.video.shape[0] == 1

    # Finishing the call's timings is part of the call too.
    monkeypatch.setattr(CudaPhaseTimer, "fill", failing_once(CudaPhaseTimer.fill, "timing failed"))
    with pytest.raises(RuntimeError, match="timing failed"):
        pipeline.infer(request)
    assert pipeline.infer(request).video is not None
    assert [episode.events for episode in policy.episodes] == [
        ["rollback"],
        ["commit"],
        ["rollback"],
        ["commit"],
    ]
    assert all(episode.need_video == [True] for episode in policy.episodes)


def test_the_profiler_follows_the_euler_updates():
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    params = VisualGenParams(num_inference_steps=3)
    images, state = _request_inputs("bimanual", step=0, stack=1)
    pipeline.infer(_request(["pick"], params, images=images, state=state))
    profiler = pipeline._profiler
    assert isinstance(profiler, _Profiler)
    assert profiler.loops == [[0, 1, 2]]
    assert policy.episodes[0].steps_seen == [[0, 1, 2]]


@pytest.mark.parametrize("negative_prompt", ["blurry", "a different caption"])
def test_a_negative_prompt_is_refused(negative_prompt):
    """The unguided pass always uses the blank caption, so a negative prompt would be ignored."""
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    params = VisualGenParams(negative_prompt=negative_prompt)
    images, state = _request_inputs("bimanual", step=0, stack=1)
    with pytest.raises(PraxisRequestError, match="no negative_prompt") as error:
        pipeline.infer(_request(["pick"], params, images=images, state=state))
    assert pipeline.classify_request_failure(error.value) == "client"
    assert policy.episodes == []


@pytest.mark.parametrize("negative_prompt", [None, "", "  "])
def test_no_negative_prompt_or_the_blank_caption_is_fine(negative_prompt):
    pipeline = _pipeline("bimanual")
    for value in (negative_prompt, pipeline.layout.blank_caption):
        params = VisualGenParams(negative_prompt=value)
        images, state = _request_inputs("bimanual", step=0, stack=1)
        pipeline.infer(_request(["pick"], params, images=images, state=state))


@pytest.mark.parametrize(
    "params",
    [
        VisualGenParams(guidance_scale=-1.0),
        VisualGenParams(num_inference_steps=-2),
        VisualGenParams(extra_params={"guidance_scale_action": float("nan")}),
    ],
    ids=["negative-video-guidance", "negative-steps", "nan-action-guidance"],
)
def test_a_recipe_the_sampler_refuses_is_a_client_error(params):
    """Refused before the call starts an episode."""
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    extra = dict(params.extra_params or {})
    call = params.model_copy(deep=True)
    images, state = _request_inputs("bimanual", step=0, stack=1)
    with pytest.raises(PraxisRequestError, match="cannot sample") as error:
        pipeline.infer(_request(["pick"], call, images=images, state=state, **extra))
    assert pipeline.classify_request_failure(error.value) == "client"
    assert policy.episodes == []
