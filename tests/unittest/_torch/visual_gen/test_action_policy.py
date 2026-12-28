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
"""The action policy declaration, the observation parameters it implies, and two
executor guarantees a policy call relies on.

An observation is validated by ``validate_visual_gen_params`` through these
parameter specs, which every ``VisualGen.generate`` call runs. A request whose output
cannot be received still gets an answer, and a request that races shutdown is refused.
"""

import asyncio
import json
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
    STATE_PARAM,
    ActionPolicySpec,
    action_observation_param_specs,
)
from tensorrt_llm._torch.visual_gen.executor import (
    OUTPUT_LOST,
    DiffusionExecutor,
    DiffusionRemoteClient,
    DiffusionRequest,
    DiffusionResponse,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm.visual_gen.params import VisualGenParams, validate_visual_gen_params

pytestmark = pytest.mark.cpu_only

SPEC = ActionPolicySpec(
    policy_family="test",
    camera_keys=["exterior", "wrist"],
    state_dim=8,
    action_horizon=24,
    action_dim=13,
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
    ],
)
def test_spec_rejects_an_impossible_declaration(overrides):
    fields = dict(policy_family="test", camera_keys=["front"], action_horizon=4, action_dim=3)
    with pytest.raises(ValidationError):
        ActionPolicySpec(**{**fields, **overrides})


def test_a_policy_can_predict_only_video():
    video_only = ActionPolicySpec(policy_family="test", camera_keys=["front"], predicted_video=True)
    assert (video_only.action_horizon, video_only.action_dim) == (None, None)


def test_observation_parameters_follow_the_declaration():
    minimal = ActionPolicySpec(
        policy_family="test", camera_keys=["front"], action_horizon=4, action_dim=3
    )
    assert set(action_observation_param_specs(minimal)) == {IMAGES_PARAM}

    specs = action_observation_param_specs(SPEC)
    assert set(specs) == {IMAGES_PARAM, STATE_PARAM, RETURN_VIDEO_PARAM}
    assert specs[RETURN_VIDEO_PARAM].default is False
    assert all(spec.default is None for key, spec in specs.items() if key != RETURN_VIDEO_PARAM)
    assert "exterior, wrist" in specs[IMAGES_PARAM].description


def test_a_call_returns_video_when_the_declaration_says_so():
    assert not SPEC.returns_video(None)
    assert not SPEC.returns_video({RETURN_VIDEO_PARAM: False})
    assert SPEC.returns_video({RETURN_VIDEO_PARAM: True})
    actions_only = ActionPolicySpec(
        policy_family="test", camera_keys=["front"], action_horizon=4, action_dim=3
    )
    assert not actions_only.returns_video({RETURN_VIDEO_PARAM: True})
    video_only = ActionPolicySpec(policy_family="test", camera_keys=["front"], predicted_video=True)
    assert video_only.returns_video(None)


def test_a_call_that_returns_actions_asks_for_a_tensor_payload():
    """trtllm-serve reads this declaration: no video container carries action rows."""
    specs = action_observation_param_specs(SPEC)
    assert specs[IMAGES_PARAM].requires_tensor_output
    assert not specs[STATE_PARAM].requires_tensor_output
    assert not specs[RETURN_VIDEO_PARAM].requires_tensor_output
    video_only = ActionPolicySpec(policy_family="test", camera_keys=["front"], predicted_video=True)
    assert not action_observation_param_specs(video_only)[IMAGES_PARAM].requires_tensor_output


def test_a_valid_observation_passes():
    _validate(
        {
            IMAGES_PARAM: {"exterior": _frames(25), "wrist": _frames(25, np.float32)},
            STATE_PARAM: np.zeros((25, 8), dtype=np.float32),
            RETURN_VIDEO_PARAM: True,
        }
    )
    # Integer state rows are numbers too.
    _validate({STATE_PARAM: np.zeros((1, 8), dtype=np.int64)})
    # Float frames may reach both ends of [0, 1].
    edges = np.zeros((2, 4, 6, 3), dtype=np.float64)
    edges[1] = 1.0
    _validate({IMAGES_PARAM: {"exterior": edges, "wrist": edges.astype(np.float16)}})
    # Integer frames of any width are valid while they lie in [0, 255].
    _validate(
        {IMAGES_PARAM: {"exterior": _frames(1, np.int16) + 255, "wrist": _frames(1, np.int64)}}
    )


def test_a_json_observation_passes():
    """Nested lists of numbers, the form a JSON request carries, are an observation too."""
    observation = {
        IMAGES_PARAM: {
            "exterior": np.full((2, 4, 6, 3), 255, np.uint8).tolist(),
            "wrist": np.full((1, 4, 6, 3), 0.5, np.float32).tolist(),
        },
        STATE_PARAM: np.zeros((2, 8), np.float32).tolist(),
    }
    _validate(json.loads(json.dumps(observation)))


@pytest.mark.parametrize(
    "extra_params, message",
    [
        ({IMAGES_PARAM: [_frames()]}, "expected a mapping of camera name"),
        ({IMAGES_PARAM: {"exterior": _frames()}}, "missing ['wrist']"),
        (
            {IMAGES_PARAM: {"exterior": _frames(), "wrist": _frames(), "top": _frames()}},
            "unknown ['top']",
        ),
        ({IMAGES_PARAM: {"exterior": _frames()[0], "wrist": _frames()}}, "got shape [4, 6, 3]"),
        (
            {IMAGES_PARAM: {"exterior": np.zeros((1, 4, 6, 4), np.uint8), "wrist": _frames()}},
            "frame stack [T, H, W, 3]",
        ),
        ({IMAGES_PARAM: {"exterior": _frames(0), "wrist": _frames()}}, "got shape [0, 4, 6, 3]"),
        (
            {IMAGES_PARAM: {"exterior": _frames(1, np.int16) - 1, "wrist": _frames()}},
            "integer frames must lie in [0, 255]",
        ),
        (
            {IMAGES_PARAM: {"exterior": np.full((1, 4, 6, 3), 256).tolist(), "wrist": _frames()}},
            "integer frames must lie in [0, 255]",
        ),
        (
            {IMAGES_PARAM: {"exterior": _frames(1, bool), "wrist": _frames()}},
            "of numbers, got bool",
        ),
        (
            {IMAGES_PARAM: {"exterior": [[[["a", "b", "c"]]]], "wrist": _frames()}},
            "of numbers, got <U1",
        ),
        (
            {IMAGES_PARAM: {"exterior": [[[[0, 0, 0]], [[0, 0]]]], "wrist": _frames()}},
            "nested lists of one shape",
        ),
        (
            {IMAGES_PARAM: {"exterior": "frames", "wrist": _frames()}},
            "as a numpy array or nested lists, got str",
        ),
        (
            {IMAGES_PARAM: {"exterior": _frames(1, np.float32) + 255.0, "wrist": _frames()}},
            "finite and in [0, 1]",
        ),
        (
            {IMAGES_PARAM: {"exterior": _frames(1, np.float32) - 0.5, "wrist": _frames()}},
            "finite and in [0, 1]",
        ),
        (
            {IMAGES_PARAM: {"exterior": _frames(1, np.float32) * np.nan, "wrist": _frames()}},
            "finite and in [0, 1]",
        ),
        (
            {IMAGES_PARAM: {"exterior": _frames(1, np.float64) + np.inf, "wrist": _frames()}},
            "finite and in [0, 1]",
        ),
        ({STATE_PARAM: np.zeros((1, 7), np.float32)}, "expected state rows [T, 8]"),
        ({STATE_PARAM: np.zeros(8, np.float32)}, "got shape [8]"),
        ({STATE_PARAM: [[0.0] * 8, [0.0] * 7]}, "nested lists of one shape"),
        ({STATE_PARAM: "rows"}, "as a numpy array or nested lists, got str"),
        ({STATE_PARAM: np.array([["a"] * 8])}, "of numbers, got <U1"),
        ({RETURN_VIDEO_PARAM: "yes"}, "expected type 'bool'"),
    ],
    ids=[
        "images-not-a-mapping",
        "missing-camera",
        "unknown-camera",
        "single-frame",
        "four-channels",
        "no-frames",
        "negative-integer-frames",
        "list-frames-above-255",
        "bool-frames",
        "string-frames",
        "ragged-frames",
        "frames-not-numbers",
        "float-frames-in-0-255",
        "negative-float-frames",
        "nan-frames",
        "infinite-frames",
        "state-width",
        "state-row",
        "ragged-state-rows",
        "state-not-numbers",
        "state-strings",
        "return-video-not-bool",
    ],
)
def test_an_invalid_observation_is_rejected(extra_params, message):
    with pytest.raises(ValueError, match="Parameter validation failed") as exc_info:
        _validate(extra_params)
    assert message in str(exc_info.value)


def test_declaration_and_parameters_survive_the_ready_handshake():
    """The worker's READY payload reaches the client pickled, validators included."""
    worker = DiffusionExecutor.__new__(DiffusionExecutor)
    worker.pipeline = SimpleNamespace(
        default_generation_params={"num_inference_steps": 4},
        extra_param_specs=action_observation_param_specs(SPEC),
        supports_image_edit=False,
        supports_dynamic_batching=False,
        ref_slot_specs={},
        action_policy_spec=SPEC,
    )
    ready = DiffusionResponse(request_id=-1, output=worker._ready_payload())
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._worker_failure = None
    client.worker_processes = []
    client._ext_worker_thread = None
    client.completed_responses = {-1: pickle.loads(pickle.dumps(ready))}

    async def wait_ready():
        client.lock = asyncio.Lock()
        client.response_event = asyncio.Event()
        await asyncio.wait_for(client._wait_ready_async(), 30)

    asyncio.run(wait_ready())
    assert client.action_policy_spec == SPEC
    assert client.default_generation_params == {"num_inference_steps": 4}
    specs = client.extra_param_specs
    _validate({IMAGES_PARAM: {"exterior": _frames(), "wrist": _frames()}}, specs)
    with pytest.raises(ValueError, match="missing"):
        _validate({IMAGES_PARAM: {"exterior": _frames()}}, specs)


def test_pipelines_are_not_action_policies_by_default():
    assert BasePipeline.action_policy_spec.fget(None) is None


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


def test_a_request_is_refused_once_shutdown_starts():
    """A request whose submission races shutdown is refused and released, not queued unseen."""
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._worker_failure = None
    client._shutdown_lock = threading.Lock()
    client._shutdown_started = False
    client.pending_requests = queue.Queue()
    client._iter_stats = SimpleNamespace(record_enqueue=lambda queued: None)
    first = DiffusionRequest(request_id=7, prompt=["a cup"])
    late = DiffusionRequest(request_id=8, prompt=["a cup"])
    assert client.enqueue_requests([first]) == [7]
    client._shutdown_started = True
    discarded = []
    with patch.object(DiffusionRemoteClient, "_discard_unsent_request", discarded.append):
        with pytest.raises(RuntimeError, match="shutting down; the request was not queued"):
            client.enqueue_requests([late])
    assert discarded == [late]
    assert [request.request_id for request in client.pending_requests.queue] == [7]


def test_an_output_the_client_cannot_receive_still_answers_its_request():
    """Rebuilding a response's tensors fails: its request is answered, not left waiting.

    A CE single-flight request's failed handoff still raises, so that the receive loop
    ends the worker group.
    """
    from tensorrt_llm._torch.visual_gen.output import PipelineOutput

    class _Unreceivable(PipelineOutput):
        def to_tensor(self) -> None:
            raise MemoryError("cannot allocate the clone")

    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    received = client._received(DiffusionResponse(request_id=7, output=_Unreceivable()))
    assert (received.request_id, received.output, received.error_type) == (7, None, OUTPUT_LOST)
    assert received.error_msg == (
        "the workers' output could not be received: cannot allocate the clone"
    )
    answered = DiffusionResponse(request_id=8, output=PipelineOutput())
    assert client._received(answered) is answered

    client._ce_pending_response_ids = {9}
    with pytest.raises(MemoryError, match="cannot allocate the clone"):
        client._received(DiffusionResponse(request_id=9, output=_Unreceivable()))


def test_a_lost_output_raises_with_output_lost_set():
    """The workers ran the request although its caller got no output; others did not."""
    from tensorrt_llm.visual_gen.output import VisualGenOutput
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    for error_type, lost in ((OUTPUT_LOST, True), (None, False)):
        result = VisualGenResult(7, None)
        result._resolved = VisualGenOutput(request_id=7, error="the output could not be received")
        result._error_type = error_type
        with pytest.raises(RuntimeError, match="could not be received") as failure:
            result._resolved_value()
        assert getattr(failure.value, "output_lost") is lost
