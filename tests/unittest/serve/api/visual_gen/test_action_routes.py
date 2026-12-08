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
"""The action session routes of the VisualGen server, ``/v1/actions/*``.

The server is built through the real constructor with a scripted action policy
(``FakeActionPolicy``), so a request runs the production handler down to
``VisualGen.open_action_session_async``, ``generate_async`` and
``close_action_session_async``. The assertions on the fake's ``opened``, ``calls`` and
``closed`` pin what the routes hand the engine: the calls an offline session makes.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus

import msgpack
import numpy as np
import pytest
import torch
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes_visual_gen import FAKE_POLICY_SPEC, FakeActionPolicy, GatedResult

from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve import openai_action_routes
from tensorrt_llm.serve.visual_gen_action_utils import pack_msgpack, unpack_msgpack
from tensorrt_llm.serve.visual_gen_metrics import SERVER_TIMING_HEADER
from tensorrt_llm.visual_gen.output import VisualGenMetrics, VisualGenOutput
from tensorrt_llm.visual_gen.params import VisualGenParams

pytestmark = pytest.mark.cpu_only

METADATA = "/v1/actions/metadata"
SESSIONS = "/v1/actions/sessions"
MSGPACK_HEADERS = {"Content-Type": "application/msgpack", "Accept": "application/msgpack"}
TASK = "Put the red block in the bowl."
POSE = [0.4, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 0.0]
META = {
    "policy_family": "fake",
    "cameras": ["exterior", "wrist"],
    "state_dim": 8,
    "state_layout": "[x, y, z, qw, qx, qy, qz, grip]",
    "action_horizon": 4,
    "action_dim": 3,
    "action_layout": "[x, y, z]",
    "predicted_video": True,
}
# A world-model session: predicted video only, no actions.
VIDEO_ONLY_SPEC = FAKE_POLICY_SPEC.model_copy(update={"action_horizon": None, "action_dim": None})


@pytest.fixture
def policy(tmp_path):
    """A client of a server whose model is an action policy, and that policy."""
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(
            AggConfig(role=ServerRole.VISUAL_GEN, model_name="fake-policy", visual_gen_policy=True)
        )
        yield env.client(server.app), server.generator


@pytest.fixture
def clock(monkeypatch):
    """The routes' idle clock, as a one-item list the test advances in seconds."""
    now = [1000.0]
    monkeypatch.setattr(openai_action_routes, "_monotonic", lambda: now[0])
    return now


def _observation(frames: int = 1) -> dict:
    view = np.zeros((frames, 4, 6, 3), dtype=np.uint8)
    return {
        "images": {"exterior": view, "wrist": view + 1},
        "state": np.tile(np.float32(POSE), (frames, 1)),
    }


def _step_body(observation=None, **parameters) -> dict:
    return {"task": TASK, "observation": observation or _observation(), "parameters": parameters}


def _open(client, **settings) -> str:
    response = client.post(SESSIONS, json={"settings": settings})
    assert response.status_code == HTTPStatus.CREATED, response.text
    return response.json()["id"]


def _step(client, session_id: str, body: dict | None = None):
    return client.post(
        f"{SESSIONS}/{session_id}/steps",
        content=pack_msgpack(body or _step_body()),
        headers=MSGPACK_HEADERS,
    )


def _error_message(response) -> str:
    body = response.json()
    assert body["object"] == "error", body
    return body["message"]


# ---------------------------------------------------------------------------
# GET /v1/actions/metadata
# ---------------------------------------------------------------------------


def test_metadata_reports_the_policy_declaration(policy):
    client, _ = policy
    response = client.get(METADATA)
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {
        "object": "action.metadata",
        "model": "fake-policy",
        "meta": META,
        # The pipeline's default generation parameters and non-null extra defaults.
        "defaults": {
            "num_inference_steps": 2,
            "guidance_scale": 4.0,
            "return_video": False,
            "guidance_scale_action": 1.0,
        },
        # Every extra parameter but the observation keys and the session id.
        "parameters": {
            "return_video": {
                "type": "bool",
                "default": False,
                "description": "Also decode the predicted video into VisualGenOutput.video.",
            },
            "guidance_scale_action": {
                "type": "float",
                "default": 1.0,
                "description": "Text guidance on the actions.",
            },
        },
        "sessions": {"max_sessions": 2, "idle_timeout_s": 60.0, "open_sessions": 0},
    }


def test_a_model_that_is_not_an_action_policy_answers_501(tmp_path):
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(role=ServerRole.VISUAL_GEN))
        client = env.client(server.app)
        for response in (
            client.get(METADATA),
            client.post(SESSIONS, json={}),
            client.get(f"{SESSIONS}/as_0"),
            client.delete(f"{SESSIONS}/as_0"),
            _step(client, "as_0"),
        ):
            assert response.status_code == HTTPStatus.NOT_IMPLEMENTED
            assert "not an action policy" in _error_message(response)


# ---------------------------------------------------------------------------
# A session: open, steps, status, delete
# ---------------------------------------------------------------------------


def test_a_session_maps_onto_the_offline_session_calls(policy, clock):
    client, fake = policy
    response = client.post(
        SESSIONS,
        json={"settings": {"seed": 7, "num_inference_steps": 3, "guidance_scale_action": 1.5}},
    )
    assert response.status_code == HTTPStatus.CREATED, response.text
    session = response.json()
    session_id = session["id"]
    assert session_id.startswith("as_")
    assert session.pop("created_at") > 0 and session.pop("expires_at") >= time.time() + 59
    assert session == {
        "id": session_id,
        "object": "action.session",
        "model": "fake-policy",
        "status": "idle",
        "steps": 0,
        "idle_timeout_s": 60.0,
        "settings": {"seed": 7, "num_inference_steps": 3, "guidance_scale_action": 1.5},
        "meta": META,
    }
    # The open is VisualGen.open_action_session with the settings as params.
    ((opened_id, settings),) = fake.opened
    assert opened_id == session_id
    assert (settings.seed, settings.num_inference_steps) == (7, 3)
    assert settings.extra_params == {"guidance_scale_action": 1.5}

    observation = _observation(frames=25)
    response = _step(client, session_id, _step_body(observation, return_video=True))
    assert response.status_code == HTTPStatus.OK, response.content
    assert response.headers["content-type"] == "application/msgpack"
    # A step is VisualGen.generate with the settings, its parameters, its observation
    # and the session's id.
    prompt, params = fake.calls[-1]
    assert prompt == TASK
    assert (params.seed, params.num_inference_steps, params.guidance_scale) == (7, 3, None)
    assert set(params.extra_params) == {
        "images",
        "state",
        "session_id",
        "guidance_scale_action",
        "return_video",
    }
    assert params.extra_params["session_id"] == session_id
    assert params.extra_params["guidance_scale_action"] == 1.5
    assert params.extra_params["return_video"] is True
    for view in ("exterior", "wrist"):
        np.testing.assert_array_equal(
            params.extra_params["images"][view], observation["images"][view]
        )
    np.testing.assert_array_equal(params.extra_params["state"], observation["state"])

    out = unpack_msgpack(response.content)
    assert out["object"] == "action.step"
    assert out["id"].startswith("astep_")
    assert (out["session_id"], out["index"], out["model"]) == (session_id, 0, "fake-policy")
    assert out["action"].dtype == np.float32 and out["action"].shape == (4, 3)
    # The predicted video is one frame stack [T, H, W, 3].
    assert out["video"].shape == (2, 4, 4, 3)
    assert out["extras"] == {"commands": [{"row": row} for row in range(4)]}
    timings = out["timings"]
    assert timings["policy_ms"] == pytest.approx(250.0)
    assert timings["denoise_ms"] == pytest.approx(125.0)
    assert timings["total_ms"] >= 0.0
    assert "generation;dur=250.000000" in response.headers[SERVER_TIMING_HEADER]

    clock[0] += 10.0
    second = unpack_msgpack(_step(client, session_id).content)
    assert second["index"] == 1 and "video" not in second
    clock[0] += 5.0
    status = client.get(f"{SESSIONS}/{session_id}").json()
    assert (status["status"], status["steps"]) == ("idle", 2)
    assert status["expires_at"] >= time.time() + 54
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 1

    response = client.delete(f"{SESSIONS}/{session_id}")
    assert response.status_code == HTTPStatus.NO_CONTENT and response.content == b""
    assert fake.closed == [session_id]
    for response in (
        client.get(f"{SESSIONS}/{session_id}"),
        _step(client, session_id),
        client.delete(f"{SESSIONS}/{session_id}"),
    ):
        assert response.status_code == HTTPStatus.NOT_FOUND
        assert f"Action session {session_id} not found" in _error_message(response)
    assert len(fake.calls) == 2 and fake.closed == [session_id]


def test_a_session_draws_its_seed_once_and_every_step_uses_it(policy):
    client, fake = policy
    response = client.post(SESSIONS, content=pack_msgpack({}), headers=MSGPACK_HEADERS)
    assert response.status_code == HTTPStatus.CREATED, response.text
    session = response.json()
    seed = session["settings"]["seed"]
    assert isinstance(seed, int) and fake.opened[0][1].seed == seed
    for _ in range(2):
        assert _step(client, session["id"]).status_code == HTTPStatus.OK
    assert [params.seed for _, params in fake.calls] == [seed, seed]


def test_json_step_takes_and_returns_nested_lists(policy):
    client, fake = policy
    session_id = _open(client)
    body = {
        "task": TASK,
        "observation": {
            "images": {"exterior": [[[[0, 0, 0]]]], "wrist": [[[[255, 128, 0]]]]},
            "state": [POSE],
        },
        "parameters": {"num_inference_steps": 3, "guidance_scale": 1.0},
    }
    response = client.post(f"{SESSIONS}/{session_id}/steps", json=body)
    assert response.status_code == HTTPStatus.OK, response.text
    assert response.headers["content-type"] == "application/json"

    _, params = fake.calls[-1]
    assert (params.num_inference_steps, params.guidance_scale) == (3, 1.0)
    wrist = params.extra_params["images"]["wrist"]
    assert wrist.dtype == np.uint8 and wrist.tolist() == [[[[255, 128, 0]]]]
    assert params.extra_params["state"].shape == (1, 8)
    assert response.json()["action"] == [[0.0] * 3] * 4


def test_response_options_and_msgpack_negotiation(policy):
    client, _ = policy
    session_id = _open(client)
    body = {**_step_body(return_video=True), "output_format": "list", "return_timing": False}
    response = _step(client, session_id, body)
    assert response.status_code == HTTPStatus.OK, response.content
    out = msgpack.unpackb(response.content)
    assert "timings" not in out
    assert out["action"] == [[0.0] * 3] * 4
    assert np.asarray(out["video"]).shape == (2, 4, 4, 3)

    # A JSON step that accepts msgpack gets msgpack.
    json_body = {
        "observation": {"images": {"exterior": [[[[0, 0, 0]]]], "wrist": [[[[0, 0, 0]]]]}},
    }
    response = client.post(
        f"{SESSIONS}/{session_id}/steps", json=json_body, headers={"Accept": "application/msgpack"}
    )
    assert response.status_code == HTTPStatus.OK, response.content
    assert response.headers["content-type"] == "application/msgpack"
    assert isinstance(unpack_msgpack(response.content)["action"], np.ndarray)


def test_scripted_outputs_are_encoded_for_the_wire(policy):
    client, fake = policy
    session_id = _open(client)
    fake.script(
        VisualGenOutput(
            action=torch.arange(6, dtype=torch.float64).reshape(2, 3),
            extras={"commands": [{"pose": torch.ones(2, dtype=torch.bfloat16)}]},
            metrics=VisualGenMetrics(generation=0.5),
        )
    )
    response = _step(client, session_id)
    assert response.status_code == HTTPStatus.OK, response.content
    out = unpack_msgpack(response.content)
    # Unbatched actions are one chunk, and every chunk is float32 on the wire.
    assert out["action"].dtype == np.float32 and out["action"].tolist() == [[0, 1, 2], [3, 4, 5]]
    pose = out["extras"]["commands"][0]["pose"]
    assert pose.dtype == np.float32 and pose.tolist() == [1.0, 1.0]


def test_a_session_meta_comes_from_the_pipeline_and_may_have_no_actions(policy):
    client, fake = policy
    fake.script_open(VIDEO_ONLY_SPEC)
    response = client.post(SESSIONS, json={})
    assert response.status_code == HTTPStatus.CREATED, response.text
    session = response.json()
    assert session["meta"] == {**META, "action_horizon": None, "action_dim": None}

    video = torch.zeros(1, 2, 4, 4, 3, dtype=torch.uint8)
    fake.script(VisualGenOutput(video=video, metrics=VisualGenMetrics(generation=0.1)))
    response = _step(client, session["id"], _step_body(return_video=True))
    assert response.status_code == HTTPStatus.OK, response.content
    out = unpack_msgpack(response.content)
    assert "action" not in out and out["video"].shape == (2, 4, 4, 3)

    # A session that declares actions must get them.
    session_id = _open(client)
    fake.script(VisualGenOutput(video=video, metrics=VisualGenMetrics()))
    response = _step(client, session_id)
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert "returned no action" in _error_message(response)


# ---------------------------------------------------------------------------
# Session rules: the limit, the idle timeout, one step at a time
# ---------------------------------------------------------------------------


def test_opening_beyond_max_sessions_answers_429(policy):
    client, fake = policy
    first, _ = _open(client), _open(client)
    response = client.post(SESSIONS, json={})
    assert response.status_code == HTTPStatus.TOO_MANY_REQUESTS
    assert "2 action sessions are open" in _error_message(response)
    assert len(fake.opened) == 2

    assert client.delete(f"{SESSIONS}/{first}").status_code == HTTPStatus.NO_CONTENT
    _open(client)
    assert len(fake.opened) == 3


def test_an_idle_session_times_out_and_its_state_is_freed(policy, clock):
    client, fake = policy
    idle, busy = _open(client), _open(client)
    clock[0] += 50.0
    assert _step(client, busy).status_code == HTTPStatus.OK
    clock[0] += 11.0  # idle: 61 s without a step; busy: 11 s since its step
    response = client.get(f"{SESSIONS}/{idle}")
    assert response.status_code == HTTPStatus.NOT_FOUND
    assert "timed out" in _error_message(response)
    assert client.get(f"{SESSIONS}/{busy}").status_code == HTTPStatus.OK
    # The pipeline closes the expired session in the background.
    deadline = time.monotonic() + 10
    while idle not in fake.closed and time.monotonic() < deadline:
        client.get(METADATA)
    assert fake.closed == [idle]
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 1


def test_an_overlapping_step_answers_409_and_delete_waits_for_the_running_step(policy):
    client, fake = policy
    session_id = _open(client)
    gated = GatedResult(
        VisualGenOutput(action=torch.zeros(1, 4, 3), metrics=VisualGenMetrics(generation=0.1))
    )
    fake.script(gated)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(_step, client, session_id)
        assert gated.started.wait(30)
        assert client.get(f"{SESSIONS}/{session_id}").json()["status"] == "running"
        response = _step(client, session_id)
        assert response.status_code == HTTPStatus.CONFLICT
        assert "is running a step" in _error_message(response)

        deleting = pool.submit(client.delete, f"{SESSIONS}/{session_id}")
        deadline = time.monotonic() + 30
        while client.get(f"{SESSIONS}/{session_id}").status_code != HTTPStatus.NOT_FOUND:
            assert time.monotonic() < deadline, "the delete never took the session out"
        # Out of the table, but its state is freed only after the running step.
        assert fake.closed == []
        gated.release()
        assert running.result(30).status_code == HTTPStatus.OK
        assert deleting.result(30).status_code == HTTPStatus.NO_CONTENT
    assert fake.closed == [session_id]
    assert len(fake.calls) == 1


# ---------------------------------------------------------------------------
# Rejected requests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body, status, message",
    [
        (
            {"settings": {}, "ttl": 5},
            422,
            "Unknown request field 'ttl'. Send the session's parameters in 'settings'.",
        ),
        ({"settings": {"seed": "abc"}}, 422, "seed"),
        ({"settings": {"cfg_scale": 2.0}}, 400, "Unknown extra_params ['cfg_scale']"),
        ({"settings": {"session_id": "mine"}}, 400, "the server names the session"),
        ({"settings": {"images": {}}}, 400, "send it in each step's observation"),
        ({"settings": {"image_reference": "x.png"}}, 400, "not accepted by the action routes"),
    ],
    ids=["unknown-field", "bad-seed", "unknown-parameter", "session-id", "observation", "media"],
)
def test_invalid_sessions_are_rejected_before_opening(policy, body, status, message):
    client, fake = policy
    response = client.post(SESSIONS, json=body)
    assert response.status_code == status, response.content
    assert message in _error_message(response)
    assert fake.opened == []


def _without_wrist():
    observation = _observation()
    del observation["images"]["wrist"]
    return observation


@pytest.mark.parametrize(
    "body, status, message",
    [
        (
            {**_step_body(), "stream": True},
            422,
            "Unknown request field 'stream'. Send observation keys in 'observation'",
        ),
        ({**_step_body(), "observation": [1]}, 422, "observation"),
        (_step_body(seed="abc"), 422, "seed"),
        (_step_body(_without_wrist()), 400, "missing ['wrist']"),
        (
            _step_body({**_observation(), "state": np.zeros((1, 2), dtype=np.float32)}),
            400,
            "expected state rows [T, 8]",
        ),
        (_step_body(cfg_scale=2.0), 400, "Unknown extra_params ['cfg_scale']"),
        (_step_body({**_observation(), "seed": 3}, seed=4), 400, "set both in observation"),
        (_step_body(image_reference="x.png"), 400, "not accepted by the action routes"),
        (_step_body({**_observation(), "session_id": "other"}), 400, "set by the server"),
    ],
    ids=[
        "unknown-field",
        "observation-not-a-map",
        "bad-seed",
        "missing-camera",
        "bad-state",
        "unknown-parameter",
        "duplicate-key",
        "media-reference",
        "session-id",
    ],
)
def test_invalid_steps_are_rejected_before_generation(policy, body, status, message):
    client, fake = policy
    session_id = _open(client)
    response = _step(client, session_id, body)
    assert response.status_code == status, response.content
    assert message in _error_message(response)
    assert fake.calls == []
    # The session survives a rejected step.
    assert client.get(f"{SESSIONS}/{session_id}").json()["steps"] == 0


@pytest.mark.parametrize(
    "content, headers, status, message",
    [
        (b"\xc1", {"Content-Type": "application/msgpack"}, 400, "not valid msgpack"),
        (b"[1, 2]", {"Content-Type": "application/json"}, 422, "valid dictionary"),
        (b"{", {"Content-Type": "application/json"}, 400, ""),
        (
            b"--x\r\n\r\n--x--\r\n",
            {"Content-Type": "multipart/form-data; boundary=x"},
            400,
            "not multipart/form-data",
        ),
    ],
    ids=["bad-msgpack", "not-an-object", "bad-json", "multipart"],
)
def test_undecodable_bodies_are_rejected(policy, content, headers, status, message):
    client, fake = policy
    session_id = _open(client)
    for path in (SESSIONS, f"{SESSIONS}/{session_id}/steps"):
        response = client.post(path, content=content, headers=headers)
        assert response.status_code == status, (path, response.content)
        assert message in _error_message(response)
    assert len(fake.opened) == 1 and fake.calls == []


# ---------------------------------------------------------------------------
# Engine-side failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result, status",
    [
        (ValueError("Generation failed: the episode has no context"), 400),
        (MemoryError("Generation failed: out of memory"), 503),
        (RuntimeError("Generation failed: worker died"), 500),
    ],
    ids=["client", "capacity", "server"],
)
def test_engine_failures_map_to_their_status(policy, result, status):
    client, fake = policy
    session_id = _open(client)
    fake.script(result)
    response = _step(client, session_id)
    assert response.status_code == status, response.content
    assert str(result) in _error_message(response)
    # A failed step leaves the session open.
    assert client.get(f"{SESSIONS}/{session_id}").json()["status"] == "idle"

    fake.script_open(result)
    response = client.post(SESSIONS, json={})
    assert response.status_code == status, response.content
    assert str(result) in _error_message(response)
    # A failed open holds no place in the session limit.
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 1
    _open(client)


# ---------------------------------------------------------------------------
# The fake itself
# ---------------------------------------------------------------------------


def test_fake_action_policy_validates_and_replays_like_the_engine():
    fake = FakeActionPolicy()
    assert fake.action_policy_spec is FAKE_POLICY_SPEC
    with pytest.raises(ValueError, match="Unknown extra_params"):
        fake.generate_async("t", VisualGenParams(extra_params={"nope": 1}))
    with pytest.raises(ValueError, match="images"):
        fake.generate_async("t", VisualGenParams(extra_params={"images": {"exterior": 1}}))
    with pytest.raises(ValueError, match="Unknown extra_params"):
        fake.open_action_session_async("s", VisualGenParams(extra_params={"nope": 1}))
    assert fake.calls == [] and fake.opened == []

    scripted = VisualGenOutput(request_id=41)
    fake.script(scripted)
    assert fake.generate_async("first", VisualGenParams()).result() is scripted
    default = fake.generate_async("second", VisualGenParams()).result()
    assert default.action.shape == (1, 4, 3) and default.video is None
    with_video = fake.generate_async(
        "third", VisualGenParams(extra_params={"return_video": True})
    ).result()
    assert with_video.video.shape == (1, 2, 4, 4, 3)
    assert [prompt for prompt, _ in fake.calls] == ["first", "second", "third"]

    in_session = VisualGenParams(extra_params={"session_id": "s"})
    with pytest.raises(ValueError, match="no open session 's'"):
        fake.generate_async("t", in_session).result()
    assert fake.open_action_session_async("s").result() is FAKE_POLICY_SPEC
    assert fake.generate_async("t", in_session).result().action is not None
    assert fake.close_action_session_async("s").result() is None
    assert fake.open_sessions == set() and fake.closed == ["s"]
    fake.shutdown()
    assert fake.executor is None
