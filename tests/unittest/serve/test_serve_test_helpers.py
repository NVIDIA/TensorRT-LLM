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
"""Self-tests of the serve test seam: the helpers other serve tests build on."""

import asyncio
import functools
import json
import os
import subprocess
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import APIRouter, FastAPI
from prometheus_client import REGISTRY
from test_common.serve import cpu_tests
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.cpu_tests import select_entries
from test_common.serve.fakes import (
    FakeLLM,
    FakeLlmArgs,
    ScriptedOutput,
    ScriptedStep,
    UserProbeMiddleware,
)
from test_common.serve.middleware import middleware_snapshot
from test_common.serve.routes import _records_conflict, compare, effective_routes, snapshot_routes

import tensorrt_llm._utils
from tensorrt_llm.executor.utils import RequestError, RequestRejectedError
from tensorrt_llm.inputs.media_io import BaseMediaIO
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve import openai_server
from tensorrt_llm.usage import usage_lib

# threadleak is off: the scripted-generation tests create TestClients and run
# requests inside the test body, so the client's portal thread and the fake
# server's worker-pool threads are still alive when the leak check runs; the
# serve_env fixture closes them in its teardown, which runs after that check
# (precedent: tests/unittest/llmapi/apps/test_serve_lazy_import.py).
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

REPO_ROOT = Path(__file__).resolve().parents[3]
_MISSING = object()

# ---------------------------------------------------------------------------
# effective_routes
# ---------------------------------------------------------------------------


def test_effective_routes_flattens_included_routers():
    app = FastAPI()
    app.add_api_route("/direct", lambda: None, methods=["GET"])
    router = APIRouter()
    router.add_api_route("/from_router", lambda: None, methods=["POST"])
    app.include_router(router)
    prefixed = APIRouter()
    prefixed.add_api_route("/suffix", lambda: None, methods=["GET"])
    app.include_router(prefixed, prefix="/pre")
    paths = [path for path, _ in effective_routes(app)]
    assert "/direct" in paths
    assert "/from_router" in paths, (
        "effective_routes must walk into included routers; FastAPI 0.139 keeps them as "
        "objects without a path attribute (duck-typed on original_router and "
        "include_context in test_common/serve/routes.py)."
    )
    assert "/pre/suffix" in paths, "an include_router prefix must be applied to the leaf paths"


def test_effective_routes_matches_app_routes_without_includes():
    app = FastAPI()
    app.add_api_route("/only", lambda: None, methods=["GET"])
    assert [route for _, route in effective_routes(app)] == list(app.routes)


# ---------------------------------------------------------------------------
# compare and the conflict rule
# ---------------------------------------------------------------------------


def test_compare_reports_each_difference_kind():
    expected = [
        "GET /a _MsgspecRoute",
        "GET /metrics _MsgspecRoute #get_iteration_stats",
        "GET /metrics _MsgspecRoute #metrics",
        "POST /v1/chat/completions _MsgspecRoute",
    ]
    actual = [
        "GET /metrics _MsgspecRoute #metrics",
        "GET /metrics _MsgspecRoute #get_iteration_stats",
        "POST /v1/chat/completions APIRoute",
        "POST /new _MsgspecRoute",
    ]
    differences = compare(expected, actual)
    assert any(d.startswith("added:") and "/new" in d for d in differences)
    assert any(d.startswith("removed:") and "GET /a" in d for d in differences)
    assert any(
        "route class changed" in d
        and "_MsgspecRoute -> APIRoute" in d
        and "(a plain APIRouter breaks msgpack bodies from the disaggregated frontend)" in d
        for d in differences
    )
    assert any("order changed" in d and "#get_iteration_stats" in d for d in differences)


def test_compare_ignores_order_of_non_conflicting_routes():
    expected = ["GET /a APIRoute", "GET /b APIRoute"]
    assert compare(expected, ["GET /b APIRoute", "GET /a APIRoute"]) == []
    assert compare(expected, list(expected)) == []


# The first six rows use records of the real apps, the rest are synthetic.
@pytest.mark.parametrize(
    "record_a,record_b,conflict",
    [
        (
            "GET /metrics _MsgspecRoute #get_iteration_stats",
            "GET /metrics _MsgspecRoute #metrics",
            True,
        ),
        (
            "GET /v1/responses/{response_id} _MsgspecRoute",
            "DELETE /v1/responses/{response_id} _MsgspecRoute",
            False,
        ),
        (
            "GET /v1/messages/batches _MsgspecRoute",
            "GET /v1/messages/batches/{batch_id} _MsgspecRoute",
            False,
        ),
        (
            "GET /v1/images/{image_id}/content _MsgspecRoute",
            "GET /v1/videos/{video_id}/content _MsgspecRoute",
            False,
        ),
        ("MOUNT /prometheus/metrics Mount", "GET /metrics _MsgspecRoute", False),
        ("GET,HEAD /docs Route", "GET,HEAD /docs/oauth2-redirect Route", False),
        ("GET /v1/models _MsgspecRoute", "GET /v1/{name} APIRoute", True),
        ("GET,HEAD /openapi.json Route", "GET /openapi.json APIRoute", True),
        ("GET /files/{rest:path} APIRoute", "GET /files/a/b APIRoute", True),
        ("MOUNT /prometheus/metrics Mount", "POST /prometheus/metrics/x APIRoute", True),
    ],
)
def test_conflict_rule(record_a, record_b, conflict):
    assert _records_conflict(record_a, record_b) is conflict


# ---------------------------------------------------------------------------
# middleware_snapshot format
# ---------------------------------------------------------------------------


def test_middleware_snapshot_format():
    from tensorrt_llm.serve.middleware.arrival_time import ServerArrivalTimeMiddleware

    app = FastAPI()
    app.add_middleware(ServerArrivalTimeMiddleware, adjusted_clock=None)
    app.add_middleware(UserProbeMiddleware)  # added last, so outermost
    snapshot = middleware_snapshot(app)
    assert snapshot == [
        {"class": "UserProbeMiddleware"},  # not a tensorrt_llm class: name only
        {"class": "ServerArrivalTimeMiddleware", "kwargs": ["adjusted_clock"]},
    ]


# ---------------------------------------------------------------------------
# isolated_serve_env
# ---------------------------------------------------------------------------


def test_isolated_serve_env_restores_global_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An inherited embeddings limit must not reach the server under test.
    monkeypatch.setenv("TRTLLM_MM_EMBEDS_MAX_BYTES", "1")
    environ_before = dict(os.environ)
    media_executor_before = BaseMediaIO._executor
    prometheus_dir_before = getattr(tensorrt_llm._utils, "prometheus_multiproc_dir", _MISSING)
    session_before = usage_lib._SESSION
    collectors_before = set(REGISTRY._collector_to_names.keys())

    with isolated_serve_env(tmp_path) as env:
        env.build_openai_server(AggConfig(return_perf_metrics=True))
        assert "TRTLLM_MM_EMBEDS_MAX_BYTES" not in os.environ
        os.environ["A2_RESTORE_SENTINEL"] = "1"
        sink = env.record_terminations()
        assert usage_lib._SESSION is not None and sink == []

    assert dict(os.environ) == environ_before
    assert os.environ["TRTLLM_MM_EMBEDS_MAX_BYTES"] == "1"
    assert BaseMediaIO._executor is media_executor_before
    prometheus_dir_after = getattr(tensorrt_llm._utils, "prometheus_multiproc_dir", _MISSING)
    if prometheus_dir_before is _MISSING:
        assert prometheus_dir_after is _MISSING, (
            "isolated_serve_env must delete tensorrt_llm._utils.prometheus_multiproc_dir "
            "when it did not exist before entry"
        )
    else:
        assert prometheus_dir_after is prometheus_dir_before
    assert usage_lib._SESSION is session_before
    assert set(REGISTRY._collector_to_names.keys()) == collectors_before, (
        "isolated_serve_env must unregister every Prometheus collector the build added"
    )


def test_isolated_serve_env_rejects_use_without_with(tmp_path):
    with pytest.raises(AttributeError):
        # pyrefly: ignore [missing-attribute]
        isolated_serve_env(tmp_path).build_openai_server(AggConfig())


def test_isolated_serve_env_joins_worker_pools(tmp_path: Path) -> None:
    """Environment exit retires test-owned threads before the leak guard runs."""
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig())
        workers = [
            pool.submit(threading.current_thread).result(timeout=1)
            for pool in (
                server._input_proc_executor,
                server._media_load_executor,
                server._metrics_stats_executor,
            )
        ]
        assert all(worker.is_alive() for worker in workers)
    assert all(not worker.is_alive() for worker in workers)


def test_checkpoint_factory_has_read_only_native_boundary(tmp_path: Path) -> None:
    """Build real lifecycle routes without pretending to implement native mutations."""
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(checkpoint=True))
        status = server.checkpoint_lifecycle.get_lifecycle_status()
        assert status.profile.ranks == [0]
        assert status.readiness.admission_open
        routes = [
            record
            for record in snapshot_routes(server.app)
            if record.split()[1] == "/ready" or record.split()[1].startswith("/checkpoint/")
        ]
        assert routes == [
            "GET /ready _MsgspecRoute",
            "GET /checkpoint/status _MsgspecRoute",
            "POST /checkpoint/prepare_capture _MsgspecRoute",
            "POST /checkpoint/validate_runtime _MsgspecRoute",
            "POST /checkpoint/activate _MsgspecRoute",
            "POST /checkpoint/abort_operation _MsgspecRoute",
        ]
        assert isinstance(server.generator, FakeLLM)
        with pytest.raises(NotImplementedError, match="only supports.*checkpoint profile"):
            server.generator._collective_rpc("checkpoint_step", non_block=True)


# ---------------------------------------------------------------------------
# cpu_tests selection
# ---------------------------------------------------------------------------


def test_cpu_tests_selection():
    kept, _ = select_entries()
    targets = [target for entry in kept for target in entry.targets]
    expected_new_files = [
        "unittest/api_stability/test_serve_routes.py",
        "unittest/serve/test_agents_md.py",
        "unittest/serve/test_layering.py",
        "unittest/serve/test_middleware_order.py",
        "unittest/serve/test_no_object_new.py",
        "unittest/serve/test_serve_test_helpers.py",
        "unittest/serve/test_shim_identity.py",
        "unittest/serve/api/ops/system/test_system_endpoints.py",
        "unittest/serve/api/visual_gen/test_ops_system_visual_gen.py",
        "unittest/serve/api/visual_gen/test_routes_visual_gen.py",
        "unittest/serve/api/visual_gen/test_shim_identity_visual_gen.py",
    ]
    for target in expected_new_files:
        assert target in targets, f"the serve CPU runner must select {target}"
        assert targets.count(target) == 1, f"the serve CPU runner selects {target} twice"
    assert "unittest/llmapi/apps/test_anthropic_routes.py" in targets
    for target in targets:
        file_part = target.split("::")[0]
        text = (REPO_ROOT / "tests" / file_part).read_text(errors="replace")
        assert "pytest.mark.cpu_only" in text, (
            f"{file_part} is selected but carries no cpu_only marker; the CPU stage would "
            "collect nothing from it"
        )


def test_cpu_tests_selection_keeps_node_ids(tmp_path):
    # A node-id entry stays a node id: only that node runs, never the whole file.
    node = "unittest/serve/test_serve_test_helpers.py::test_cpu_tests_selection"
    cpu_list = tmp_path / "l0_cpu.yml"
    cpu_list.write_text(f"l0_cpu:\n- tests:\n  - {node}\n")
    kept, notes = select_entries(cpu_list)
    assert [entry.targets for entry in kept] == [(node,)], kept
    assert not notes, notes

    for ignore in (
        "--ignore=unittest/serve/api/visual_gen",
        "--ignore unittest/serve/api/visual_gen",
    ):
        cpu_list.write_text(f"l0_cpu:\n- tests:\n  - unittest/serve {ignore}\n")
        kept, notes = select_entries(cpu_list)
        targets = [target for entry in kept for target in entry.targets]
        assert "unittest/serve/test_agents_md.py" in targets
        assert not any(target.startswith("unittest/serve/api/visual_gen/") for target in targets)
        assert not notes, notes


@pytest.mark.parametrize(
    "outcomes, expected",
    [((0, None, 5), 124), ((7, None, 0), 7), ((0, 0, 0), 0)],
    ids=["timeout-continues", "first-failure", "success"],
)
def test_serve_cpu_runner_bounds_each_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    outcomes: tuple[int | None, ...],
    expected: int,
) -> None:
    targets = [f"unittest/serve/test_{index}.py" for index in range(3)]
    serve_directory = tmp_path / "tests" / "unittest" / "serve"
    serve_directory.mkdir(parents=True)
    for target in targets:
        (tmp_path / "tests" / target).write_text(
            "import pytest\npytestmark = pytest.mark.cpu_only\n"
        )
    cpu_list = tmp_path / "l0_cpu.yml"
    cpu_list.write_text("tests:\n" + "".join(f"  - {target}\n" for target in targets))
    monkeypatch.setattr(cpu_tests, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cpu_tests, "select_entries", functools.partial(select_entries, cpu_list))
    monkeypatch.setenv("LLM_MODELS_ROOT", str(tmp_path))
    calls = []

    def run_entry(
        command: list[str], *, cwd: Path, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        index = len(calls)
        calls.append(command)
        assert command[-2:] == [targets[index], "-q"]
        assert cwd == tmp_path / "tests"
        assert env["LLM_MODELS_ROOT"] == str(tmp_path)
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "tests" / "unittest")
        assert timeout == 3600
        returncode = outcomes[index]
        if returncode is None:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(cpu_tests.subprocess, "run", run_entry)
    assert cpu_tests.main(["-q"]) == expected
    assert len(calls) == len(targets)
    assert ("timed out after 3600 seconds" in capfd.readouterr().err) == (None in outcomes)


# ---------------------------------------------------------------------------
# Scripted generation through the production handlers
# ---------------------------------------------------------------------------

_CHAT_BODY = {
    "model": "fake-model",
    "messages": [{"role": "user", "content": "hi"}],
    "cache_salt": "salted",
}


def test_scripted_chat_non_streaming(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)
    response = client.post("/v1/chat/completions", json=_CHAT_BODY)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "ok"  # the default scripted text
    generator = server.generator
    assert len(generator.preprocess_calls) == 1
    call = generator.generate_calls[0]
    assert isinstance(call.sampling_params, SamplingParams)
    assert call.kwargs["streaming"] is False
    assert call.kwargs["cache_salt"] == "salted"


def test_scripted_chat_streaming(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(
        ScriptedOutput(
            steps=(
                ScriptedStep(text="he", token_ids=(6,)),
                ScriptedStep(text="llo", token_ids=(6,), finish_reason="stop"),
            )
        )
    )
    client = serve_env.client(server.app)
    with client.stream(
        "POST", "/v1/chat/completions", json={**_CHAT_BODY, "stream": True}
    ) as response:
        assert response.status_code == 200
        lines = [line for line in response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    deltas = [json.loads(line[len("data: ") :]) for line in lines[:-1]]
    text = "".join(
        choice["delta"].get("content") or "" for delta in deltas for choice in delta["choices"]
    )
    assert text == "hello"
    assert server.generator.generate_calls[0].kwargs["streaming"] is True


def test_scripted_completion_through_real_input_processor(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(
        ScriptedOutput(steps=(ScriptedStep(text="done", token_ids=(7,), finish_reason="stop"),))
    )
    client = serve_env.client(server.app)
    response = client.post("/v1/completions", json={"model": "fake-model", "prompt": "hello hi"})
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["text"] == "done"
    call = server.generator.generate_calls[0]
    # A text prompt goes through the real DefaultInputProcessor, which
    # tokenizes with the fake tokenizer: "hello hi" -> ids 6 and 5.
    assert call.inputs == {"prompt_token_ids": [6, 5]}


def test_postprocess_worker_path_answers_through_postprocess_result(serve_env):
    server = serve_env.build_openai_server(AggConfig(num_postprocess_workers=1))
    client = serve_env.client(server.app)
    response = client.post("/v1/chat/completions", json=_CHAT_BODY)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "ok"
    promise = server.generator.generate_calls[0].result
    assert promise.outputs[0]._postprocess_result is not None
    with client.stream(
        "POST", "/v1/chat/completions", json={**_CHAT_BODY, "stream": True}
    ) as streaming_response:
        lines = [line for line in streaming_response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    assert any('"content"' in line for line in lines[:-1])


_COMPLETION_BODY = {"model": "fake-model", "prompt": "hi"}
_RESPONSES_BODY = {"model": "fake-model", "input": "hi", "store": False}


_SECRET = "scripted failure TRTLLM_SH1"  # carries an opaque-state marker


def _remote_rejection(message: str) -> RequestError:
    """A remote (gRPC) engine's refusal of a request."""
    from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineRequestError, pb

    return EngineRequestError(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT, message)


def _validation_rejection(message: str) -> RequestError:
    """A remote engine's frontend refusing a request before submitting it (also a ValueError)."""
    from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineValidationError

    return EngineValidationError(message)


@pytest.mark.parametrize(
    "error_type, config, path, body, message",
    [
        (RuntimeError, AggConfig(), "/v1/chat/completions", _CHAT_BODY, "scripted failure"),
        (RuntimeError, AggConfig(), "/v1/chat/completions", _CHAT_BODY, _SECRET),
        (RequestRejectedError, AggConfig(), "/v1/chat/completions", _CHAT_BODY, "scripted failure"),
        (RequestRejectedError, AggConfig(), "/v1/chat/completions", _CHAT_BODY, _SECRET),
        (
            RequestRejectedError,
            AggConfig(),
            "/v1/completions",
            _COMPLETION_BODY,
            "scripted failure",
        ),
        (RequestRejectedError, AggConfig(), "/v1/responses", _RESPONSES_BODY, "scripted failure"),
        (
            RequestRejectedError,
            AggConfig(model_type="gpt_oss"),
            "/v1/chat/completions",
            _CHAT_BODY,
            "scripted failure",
        ),
        (
            _remote_rejection,
            AggConfig(model_type="gpt_oss"),
            "/v1/chat/completions",
            _CHAT_BODY,
            "scripted failure",
        ),
        (
            _validation_rejection,
            AggConfig(),
            "/v1/chat/completions",
            _CHAT_BODY,
            "scripted failure",
        ),
        (
            _validation_rejection,
            AggConfig(),
            "/v1/completions",
            _COMPLETION_BODY,
            "scripted failure",
        ),
        (
            _validation_rejection,
            AggConfig(model_type="gpt_oss"),
            "/v1/chat/completions",
            _CHAT_BODY,
            "scripted failure",
        ),
        # An ordinary invalid request is answered without a log line.
        (ValueError, AggConfig(), "/v1/chat/completions", _CHAT_BODY, "scripted failure"),
        (
            ValueError,
            AggConfig(model_type="gpt_oss"),
            "/v1/chat/completions",
            _CHAT_BODY,
            "scripted failure",
        ),
        (
            RequestRejectedError,
            AggConfig(role=ServerRole.MM_ENCODER),
            "/v1/chat/completions",
            _CHAT_BODY,
            "scripted failure",
        ),
        # Any other request error keeps its traceback on every route.
        (RequestError, AggConfig(), "/v1/completions", _COMPLETION_BODY, "scripted failure"),
        (RequestError, AggConfig(), "/v1/responses", _RESPONSES_BODY, "scripted failure"),
        (
            RequestError,
            AggConfig(model_type="gpt_oss"),
            "/v1/chat/completions",
            _CHAT_BODY,
            "scripted failure",
        ),
        (
            RequestError,
            AggConfig(role=ServerRole.MM_ENCODER),
            "/v1/chat/completions",
            _CHAT_BODY,
            "scripted failure",
        ),
    ],
    ids=[
        "chat-error",
        "chat-error-secret",
        "chat",
        "chat-secret",
        "completions",
        "responses",
        "harmony",
        "harmony-remote",
        "chat-validation",
        "completions-validation",
        "harmony-validation",
        "chat-value",
        "harmony-value",
        "mm_encoder",
        "completions-error",
        "responses-error",
        "harmony-error",
        "mm_encoder-error",
    ],
)
def test_raise_on_call_returns_400_and_records_the_call(
    serve_env, monkeypatch, error_type, config, path, body, message
):
    server = serve_env.build_openai_server(config)
    if server.use_harmony:
        # A stub adapter, so the case loads no Harmony vocab file.
        server.harmony_adapter = Mock(spec=openai_server.HarmonyAdapter)
        server.harmony_adapter.openai_to_harmony_tokens.return_value = [5]
        server.harmony_adapter.get_stop_tokens.return_value = [1]
    server.generator.script(ScriptedOutput(raise_on_call=error_type(message)))
    logged = []
    for level in ("error", "warning"):
        monkeypatch.setattr(
            openai_server.logger,
            level,
            # Rendered as logging would, so arguments are checked too.
            lambda msg, *args, level=level: logged.append((level, msg % args if args else msg)),
        )
    debugged = []
    monkeypatch.setattr(
        openai_server.logger,
        "debug",
        lambda msg, *args: debugged.append(msg % args if args else msg),
    )
    client = serve_env.client(server.app)
    response = client.post(path, json=body)
    assert response.status_code == 400
    # A message with an opaque-state marker is redacted in the reply and logs.
    shown = "[REDACTED]" if message == _SECRET else message
    if error_type in (_remote_rejection, _validation_rejection):
        shown = f"[ERROR_CODE_INVALID_ARGUMENT] {shown}"
    rejected = error_type in (RequestRejectedError, _remote_rejection, _validation_rejection)
    assert response.json()["message"] == shown
    # Harmony types any other error as internal, as on main.
    harmony_other = server.use_harmony and not rejected and error_type is not ValueError
    err_type = "internal_error" if harmony_other else "BadRequestError"
    assert (response.json()["type"], response.json()["code"]) == (err_type, 400)
    if rejected:
        # A rejected request is a client error: one warning line, no traceback.
        assert logged == [("warning", f"Request rejected: {shown}")]
        assert not any("Traceback" in msg for msg in debugged)
    elif error_type is ValueError:
        assert logged == []
        assert not any("Traceback" in msg for msg in debugged)
    elif message == _SECRET:
        assert logged == [("error", "[REDACTED]")]
    elif server.use_harmony:
        # Harmony logs any other error as one line, its traceback at debug.
        assert logged == [("error", f"Error in harmony chat completion: {message}")]
        (detail,) = [msg for msg in debugged if "Traceback" in msg]
        assert 'File "' in detail
        assert detail.rstrip().endswith(f"{error_type.__name__}: {message}")
    else:
        # Any other error keeps its whole traceback: frames, type and message.
        ((level, msg),) = logged
        assert level == "error" and msg.startswith("Traceback") and 'File "' in msg
        assert msg.rstrip().endswith(f"{error_type.__name__}: {message}")
    assert not any("TRTLLM_SH1" in msg for msg in [msg for _, msg in logged] + debugged)
    call = server.generator.generate_calls[0]
    assert call.result is None  # recorded before the scripted exception fired
    if config.role is not ServerRole.MM_ENCODER:  # the encoder samples nothing
        assert isinstance(call.sampling_params, SamplingParams)


def test_raise_after_steps_ends_a_stream_with_the_scripted_error(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(
        ScriptedOutput(
            steps=(ScriptedStep(text="partial", token_ids=(5,)),),
            raise_after_steps=RuntimeError("stream exploded"),
        )
    )
    client = serve_env.client(server.app)
    received = []
    with pytest.raises(RuntimeError, match="stream exploded"):
        with client.stream(
            "POST", "/v1/chat/completions", json={**_CHAT_BODY, "stream": True}
        ) as response:
            for line in response.iter_lines():
                received.append(line)
    assert any("partial" in line for line in received), (
        "the first scripted chunk must reach the client before the scripted error"
    )


def test_hold_after_steps_release_and_cancellation():
    async def scenario():
        llm = FakeLLM(args=FakeLlmArgs(model="unused"))
        llm.script(
            ScriptedOutput(
                steps=(ScriptedStep(text="first", token_ids=(5,)),), hold_after_steps=True
            )
        )
        promise = llm.generate_async({"prompt_token_ids": [1, 2]}, SamplingParams())
        first = await promise.__anext__()
        assert first.outputs[0].text == "first"
        assert not promise.finished

        rest = []

        async def consume_rest():
            async for item in promise:
                rest.append(
                    (item.finished, item.outputs[0].finish_reason, item.outputs[0].text_diff)
                )

        consumer = asyncio.create_task(consume_rest())
        await asyncio.sleep(0)  # the consumer reaches the hold
        promise.release()
        # release ends the wait with a finished result
        await asyncio.wait_for(consumer, timeout=1.0)
        assert rest == [(True, "stop", "")]
        assert promise.finished

        # A pre-existing finish_reason/stop_reason is preserved across release(),
        # and aresult() finishes with "stop" on release() when unset.
        llm.script(
            ScriptedOutput(
                steps=(
                    ScriptedStep(
                        text="cut", token_ids=(5,), finish_reason="length", stop_reason="max_tokens"
                    ),
                ),
                hold_after_steps=True,
            ),
            ScriptedOutput(
                steps=(ScriptedStep(text="wait", token_ids=(5,)),), hold_after_steps=True
            ),
            ScriptedOutput(steps=(ScriptedStep(text="ab", token_ids=(5,)),), hold_after_steps=True),
        )
        preserved = llm.generate_async({"prompt_token_ids": [1]}, SamplingParams())
        await preserved.__anext__()
        preserved_rest = []

        async def consume_preserved():
            async for item in preserved:
                preserved_rest.append(
                    (item.finished, item.outputs[0].finish_reason, item.outputs[0].stop_reason)
                )

        t_preserved = asyncio.create_task(consume_preserved())
        await asyncio.sleep(0)
        preserved.release()
        await asyncio.wait_for(t_preserved, timeout=1.0)
        assert preserved_rest == [(True, "length", "max_tokens")]

        awaited = llm.generate_async({"prompt_token_ids": [1]}, SamplingParams())
        t_awaited = asyncio.create_task(awaited.aresult())
        await asyncio.sleep(0)
        awaited.release()
        awaited_result = await asyncio.wait_for(t_awaited, timeout=1.0)
        assert awaited_result.finished and awaited_result.outputs[0].finish_reason == "stop"

        aborted = llm.generate_async({"prompt_token_ids": [1]}, SamplingParams())
        await aborted.__anext__()
        aborted_rest = []

        async def consume_aborted():
            async for item in aborted:
                aborted_rest.append(item)

        t_aborted = asyncio.create_task(consume_aborted())
        await asyncio.sleep(0)
        aborted.abort()
        await asyncio.wait_for(t_aborted, timeout=1.0)
        assert aborted_rest == []
        assert aborted.finished and aborted.outputs[0].finish_reason == "cancelled"

        llm.script(
            ScriptedOutput(steps=(ScriptedStep(text="x", token_ids=(5,)),), hold_after_steps=True)
        )
        held = llm.generate_async({"prompt_token_ids": [1]}, SamplingParams())
        await held.__anext__()
        hanging = asyncio.create_task(held.__anext__())
        await asyncio.sleep(0)
        hanging.cancel()  # a client disconnect cancels the consuming task
        with pytest.raises(asyncio.CancelledError):
            await hanging

    asyncio.run(scenario())
