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
"""The action policy declaration, the observation parameters it implies, and sessions.

An observation is validated by ``validate_visual_gen_params`` through these
parameter specs, which is what both ``VisualGen.generate`` and the action routes run.
A session opens and closes through ``VisualGen.open_action_session`` and
``close_action_session``, which reach the pipeline's hooks as session calls in the
request queue.
"""

import asyncio
import itertools
import pickle
import queue
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from tensorrt_llm._torch.visual_gen.action_policy import (
    IMAGES_PARAM,
    RETURN_VIDEO_PARAM,
    SESSION_ID_PARAM,
    STATE_PARAM,
    ActionPolicySpec,
    ActionSessionCall,
    action_observation_param_specs,
)
from tensorrt_llm._torch.visual_gen.batching import request_batch_key
from tensorrt_llm._torch.visual_gen.executor import (
    DiffusionExecutor,
    DiffusionRequest,
    DiffusionResponse,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, ExtraParamSchema
from tensorrt_llm.visual_gen.params import VisualGenParams, validate_visual_gen_params

pytestmark = pytest.mark.cpu_only

SPEC = ActionPolicySpec(
    policy_family="test",
    camera_keys=["exterior", "wrist"],
    state_dim=8,
    action_horizon=24,
    action_dim=13,
    sessions=True,
    predicted_video=True,
)


def _frames(frames: int = 1, dtype=np.uint8) -> np.ndarray:
    return np.zeros((frames, 4, 6, 3), dtype=dtype)


def _validate(extra_params: dict, specs=None) -> None:
    validate_visual_gen_params(
        VisualGenParams(extra_params=extra_params),
        declared_defaults={},
        extra_param_specs=specs if specs is not None else action_observation_param_specs(SPEC),
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"camera_keys": []},
        {"camera_keys": ["exterior", "exterior"]},
        {"camera_keys": [""]},
        {"action_dim": 0},
        {"action_horizon": -1},
        {"state_dim": 0},
        {"unknown": 1},
        {"action_dim": None},
        {"action_horizon": None, "action_dim": None},
        {"max_sessions": 0},
        {"session_idle_timeout_s": 0.0},
    ],
    ids=[
        "no-camera",
        "duplicate",
        "empty-name",
        "zero-dim",
        "negative-horizon",
        "zero-state",
        "extra",
        "horizon-without-dim",
        "no-actions-and-no-video",
        "no-sessions",
        "no-idle-time",
    ],
)
def test_spec_rejects_an_impossible_declaration(overrides):
    fields = dict(policy_family="test", camera_keys=["front"], action_horizon=4, action_dim=3)
    with pytest.raises(ValidationError):
        ActionPolicySpec(**{**fields, **overrides})


def test_a_policy_can_predict_only_video_and_session_limits_have_defaults():
    video_only = ActionPolicySpec(policy_family="test", camera_keys=["front"], predicted_video=True)
    assert (video_only.action_horizon, video_only.action_dim) == (None, None)
    assert (video_only.max_sessions, video_only.session_idle_timeout_s) == (32, 600.0)


def test_observation_parameters_follow_the_declaration():
    minimal = ActionPolicySpec(
        policy_family="test", camera_keys=["front"], action_horizon=4, action_dim=3
    )
    assert set(action_observation_param_specs(minimal)) == {IMAGES_PARAM}

    specs = action_observation_param_specs(SPEC)
    assert set(specs) == {IMAGES_PARAM, STATE_PARAM, SESSION_ID_PARAM, RETURN_VIDEO_PARAM}
    assert specs[SESSION_ID_PARAM].type == "str"
    assert specs[RETURN_VIDEO_PARAM].default is False
    assert all(spec.default is None for key, spec in specs.items() if key != RETURN_VIDEO_PARAM)
    assert "exterior, wrist" in specs[IMAGES_PARAM].description


def test_a_valid_observation_passes():
    _validate(
        {
            IMAGES_PARAM: {"exterior": _frames(25), "wrist": _frames(25, np.float32)},
            STATE_PARAM: np.zeros((25, 8), dtype=np.float32),
            SESSION_ID_PARAM: "episode-0",
            RETURN_VIDEO_PARAM: True,
        }
    )
    # Integer state rows are numbers too.
    _validate({STATE_PARAM: np.zeros((1, 8), dtype=np.int64)})


@pytest.mark.parametrize(
    "extra_params, message",
    [
        ({IMAGES_PARAM: [_frames()]}, "expected a mapping of camera name"),
        ({IMAGES_PARAM: {"exterior": _frames()}}, "missing ['wrist']"),
        (
            {IMAGES_PARAM: {"exterior": _frames(), "wrist": _frames(), "top": _frames()}},
            "unknown ['top']",
        ),
        ({IMAGES_PARAM: {"exterior": _frames().tolist(), "wrist": _frames()}}, "got list"),
        ({IMAGES_PARAM: {"exterior": _frames()[0], "wrist": _frames()}}, "got shape [4, 6, 3]"),
        (
            {IMAGES_PARAM: {"exterior": np.zeros((1, 4, 6, 4), np.uint8), "wrist": _frames()}},
            "frame stack [T, H, W, 3]",
        ),
        ({IMAGES_PARAM: {"exterior": _frames(0), "wrist": _frames()}}, "got shape [0, 4, 6, 3]"),
        ({IMAGES_PARAM: {"exterior": _frames(1, np.int16), "wrist": _frames()}}, "int16"),
        ({STATE_PARAM: np.zeros((1, 7), np.float32)}, "expected state rows [T, 8]"),
        ({STATE_PARAM: np.zeros(8, np.float32)}, "got shape [8]"),
        ({STATE_PARAM: [[0.0] * 8]}, "numpy array"),
        ({STATE_PARAM: np.array([["a"] * 8])}, "numeric state rows"),
        ({SESSION_ID_PARAM: 7}, "expected type 'str'"),
        ({RETURN_VIDEO_PARAM: "yes"}, "expected type 'bool'"),
    ],
    ids=[
        "images-not-a-mapping",
        "missing-camera",
        "unknown-camera",
        "frames-as-list",
        "single-frame",
        "four-channels",
        "no-frames",
        "int16-frames",
        "state-width",
        "state-row",
        "state-as-list",
        "state-strings",
        "session-not-str",
        "return-video-not-bool",
    ],
)
def test_an_invalid_observation_is_rejected(extra_params, message):
    with pytest.raises(ValueError, match="Parameter validation failed") as exc_info:
        _validate(extra_params)
    assert message in str(exc_info.value)


def test_declaration_and_parameters_survive_the_ready_handshake():
    """Both travel pickled from the worker to the coordinator, validators included."""
    ready = DiffusionResponse(
        request_id=-1,
        output={
            "status": "READY",
            "action_policy_spec": SPEC,
            "extra_param_specs": action_observation_param_specs(SPEC),
        },
    )
    payload = pickle.loads(pickle.dumps(ready)).output
    assert payload["action_policy_spec"] == SPEC
    specs = payload["extra_param_specs"]
    _validate({IMAGES_PARAM: {"exterior": _frames(), "wrist": _frames()}}, specs)
    with pytest.raises(ValueError, match="missing"):
        _validate({IMAGES_PARAM: {"exterior": _frames()}}, specs)


def test_pipelines_are_not_action_policies_by_default():
    assert BasePipeline.action_policy_spec.fget(None) is None


def test_base_pipeline_session_hooks_serve_the_declaration():
    policy = SimpleNamespace(action_policy_spec=SPEC)
    assert BasePipeline.open_action_session(policy, "s", VisualGenParams()) is SPEC
    assert BasePipeline.close_action_session(policy, "s") is None
    with pytest.raises(ValueError, match="not an action policy"):
        BasePipeline.open_action_session(
            SimpleNamespace(action_policy_spec=None), "s", VisualGenParams()
        )


def test_visual_gen_exposes_the_declaration():
    from tensorrt_llm.visual_gen.visual_gen import ActionPolicySpec as Exported
    from tensorrt_llm.visual_gen.visual_gen import VisualGen

    assert Exported is ActionPolicySpec
    with patch.object(VisualGen, "__init__", lambda self, *args, **kwargs: None):
        visual_gen = VisualGen.__new__(VisualGen)
    visual_gen.executor = SimpleNamespace(action_policy_spec=SPEC)
    try:
        assert visual_gen.action_policy_spec is SPEC
    finally:
        # VisualGen.__del__ shuts the executor down; this one has nothing to stop.
        visual_gen.executor = None


# ---------------------------------------------------------------------------
# Sessions: VisualGen -> the request queue -> the pipeline's hooks
# ---------------------------------------------------------------------------


class _SessionPipeline:
    """A pipeline that records its session hooks; it refuses the robot 'unknown'."""

    def __init__(self, spec: ActionPolicySpec | None) -> None:
        self.action_policy_spec = spec
        self.opened: list[tuple[str, VisualGenParams]] = []
        self.closed: list[str] = []

    def open_action_session(self, session_id: str, params: VisualGenParams) -> ActionPolicySpec:
        robot = (params.extra_params or {}).get("robot")
        if robot == "unknown":
            raise ValueError("no such robot")
        if robot == "broken":
            raise RuntimeError("the episode could not be built")
        self.opened.append((session_id, params))
        return BasePipeline.open_action_session(self, session_id, params)

    def close_action_session(self, session_id: str) -> None:
        self.closed.append(session_id)

    def classify_request_failure(self, exc: BaseException) -> str | None:
        return "client" if isinstance(exc, ValueError) else None


class _OneRankExecutor:
    """A ``DiffusionRemoteClient`` stand-in whose one rank runs session calls in process.

    Requests and responses are pickled on the way, as they cross a process boundary in
    a real deployment.
    """

    def __init__(self, pipeline: _SessionPipeline) -> None:
        self.worker = DiffusionExecutor.__new__(DiffusionExecutor)
        self.worker.pipeline = pipeline
        self.worker.rank = 0
        self.worker.device_id = 0
        self.worker.response_queue = queue.Queue()
        self.default_generation_params = {"num_inference_steps": 4}
        self.extra_param_specs = {"robot": ExtraParamSchema(type="str")}
        self.ref_slot_specs = {}
        self.action_policy_spec = pipeline.action_policy_spec
        self.requests: list[DiffusionRequest] = []
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    @property
    def _event_loop(self):
        return self._loop

    def enqueue_requests(self, requests):
        for request in requests:
            request = pickle.loads(pickle.dumps(request))
            self.requests.append(request)
            self.worker._process_action_session(request)
        return [request.request_id for request in requests]

    async def await_responses(self, request_id, timeout=None):
        response = self.worker.response_queue.get_nowait()
        assert response.request_id == request_id
        return pickle.loads(pickle.dumps(response))

    def stop(self):
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=2.0)


@pytest.fixture
def one_rank():
    """A VisualGen whose pipeline is a ``_SessionPipeline`` declaring ``SPEC``."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGen

    pipeline = _SessionPipeline(SPEC)
    executor = _OneRankExecutor(pipeline)
    with patch.object(VisualGen, "__init__", lambda self, *args, **kwargs: None):
        visual_gen = VisualGen.__new__(VisualGen)
    visual_gen.executor = executor
    visual_gen._req_counter = itertools.count()
    yield visual_gen, pipeline, executor
    executor.stop()
    # VisualGen.__del__ shuts the executor down; this one has nothing to stop.
    visual_gen.executor = None


def test_a_session_opens_and_closes_on_the_workers(one_rank):
    visual_gen, pipeline, executor = one_rank
    spec = visual_gen.open_action_session(
        "episode-0", VisualGenParams(extra_params={"robot": "droid"})
    )
    assert spec == SPEC
    ((session_id, params),) = pipeline.opened
    assert session_id == "episode-0"
    # Validated and seeded on the coordinator, as a generation's parameters are.
    assert isinstance(params.seed, int) and params.extra_params == {"robot": "droid"}
    (request,) = executor.requests
    assert request.action_session == ActionSessionCall(
        op="open", session_id="episode-0", params=params
    )
    # A session call carries no generation parameters, so it is never batched.
    assert (request.params, request.prompt) == (None, [])
    assert request_batch_key(request) is None

    assert visual_gen.close_action_session("episode-0") is None
    assert pipeline.closed == ["episode-0"]
    assert executor.requests[-1].action_session == ActionSessionCall(
        op="close", session_id="episode-0"
    )


def test_async_session_calls_resolve_on_await(one_rank):
    visual_gen, pipeline, _ = one_rank

    async def _open_and_close():
        spec = await visual_gen.open_action_session_async("a", VisualGenParams(seed=3))
        closed = await visual_gen.close_action_session_async("a")
        return spec, closed

    assert asyncio.run(_open_and_close()) == (SPEC, None)
    assert pipeline.opened[0][1].seed == 3 and pipeline.closed == ["a"]


def test_session_failures_raise_by_their_class(one_rank):
    visual_gen, pipeline, executor = one_rank
    with pytest.raises(ValueError, match="Action session open failed: no such robot"):
        visual_gen.open_action_session("s", VisualGenParams(extra_params={"robot": "unknown"}))
    with pytest.raises(RuntimeError, match="the episode could not be built"):
        visual_gen.open_action_session("s", VisualGenParams(extra_params={"robot": "broken"}))
    # Refused on the coordinator, before any request.
    sent = len(executor.requests)
    with pytest.raises(ValueError, match="Unknown extra_params"):
        visual_gen.open_action_session("s", VisualGenParams(extra_params={"nope": 1}))
    with pytest.raises(ValueError, match="non-empty string"):
        visual_gen.open_action_session("")
    executor.action_policy_spec = None
    with pytest.raises(ValueError, match="not an action policy"):
        visual_gen.open_action_session("s")
    assert len(executor.requests) == sent and pipeline.opened == []


def test_only_rank_zero_answers_a_session_call():
    pipeline = _SessionPipeline(SPEC)
    worker = DiffusionExecutor.__new__(DiffusionExecutor)
    worker.pipeline, worker.rank, worker.device_id = pipeline, 1, 1
    worker.response_queue = queue.Queue()
    request = DiffusionRequest(
        request_id=5, prompt=[], action_session=ActionSessionCall(op="close", session_id="s")
    )
    worker._process_action_session(request)
    assert pipeline.closed == ["s"] and worker.response_queue.empty()
