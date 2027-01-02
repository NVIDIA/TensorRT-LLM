# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke tests for trtllm-serve /start_profile and /stop_profile endpoints.

These tests bind the unbound handler methods from ``OpenAIServer`` to a
lightweight mock instance so they can run without GPUs or model weights.
They verify that (a) the endpoints parse their request bodies correctly,
(b) default values are applied, and (c) the underlying ``generator``
object receives the expected ``start_profile`` / ``stop_profile`` calls
with the right arguments.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm.executor.request import PROFILE_START_TIMEOUT, PROFILE_STOP_TIMEOUT
from tensorrt_llm.executor.rpc import RPCError
from tensorrt_llm.serve.openai_protocol import StartProfileRequest


def _extract_json(response) -> dict:
    """Decode a FastAPI ``JSONResponse`` body into a dict."""
    return json.loads(response.body.decode("utf-8"))


@pytest.fixture
def server_with_mock_generator():
    """Build a minimal mock ``OpenAIServer`` instance with only the bits
    needed for the profile handlers. Avoids the heavy real __init__.
    """
    # Importing here so a missing optional dep in the server module only
    # fails the test, not collection of the whole test file.
    from tensorrt_llm.serve.openai_server import OpenAIServer

    server = SimpleNamespace(generator=MagicMock())
    server.start_profile = OpenAIServer.start_profile.__get__(server)
    server.stop_profile = OpenAIServer.stop_profile.__get__(server)
    return server


def test_start_profile_defaults(server_with_mock_generator):
    server = server_with_mock_generator
    response = asyncio.run(server.start_profile(StartProfileRequest()))

    assert response.status_code == 200
    assert _extract_json(response) == {"message": "Profiling started"}
    server.generator.start_profile.assert_called_once_with(
        output_dir=None,
        num_steps=None,
        start_step=0,
        activities=["CPU", "GPU"],
        with_stack=False,
        record_shapes=True,
        profile_memory=False,
        profile_prefix=None,
    )


def test_start_profile_none_body_uses_defaults(server_with_mock_generator):
    server = server_with_mock_generator
    # FastAPI passes ``None`` if the request body is empty; the handler
    # must accept that and fall back to the default StartProfileRequest.
    response = asyncio.run(server.start_profile(None))

    assert response.status_code == 200
    server.generator.start_profile.assert_called_once_with(
        output_dir=None,
        num_steps=None,
        start_step=0,
        activities=["CPU", "GPU"],
        with_stack=False,
        record_shapes=True,
        profile_memory=False,
        profile_prefix=None,
    )


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
def test_start_profile_custom_args(server_with_mock_generator, tmp_path, monkeypatch, relative):
    server = server_with_mock_generator
    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(tmp_path))
    custom_dir = tmp_path / "my_traces"
    request = StartProfileRequest(
        output_dir="my_traces" if relative else str(custom_dir),
        num_steps=10,
        start_step=3,
        activities=["CPU", "MEM"],
        with_stack=True,
        record_shapes=False,
        profile_memory=True,
        profile_prefix="capture",
    )
    response = asyncio.run(server.start_profile(request))

    assert response.status_code == 200
    server.generator.start_profile.assert_called_once_with(
        output_dir=str(custom_dir.resolve()),
        num_steps=10,
        start_step=3,
        activities=["CPU", "MEM"],
        with_stack=True,
        record_shapes=False,
        profile_memory=True,
        profile_prefix="capture",
    )


def test_unsigned_start_profile_resolves_symlink_inside_root(
    server_with_mock_generator: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = server_with_mock_generator
    root = tmp_path / "traces"
    target = root / "captures"
    target.mkdir(parents=True)
    (root / "link").symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(root))

    response = asyncio.run(server.start_profile(StartProfileRequest(output_dir="link/run")))

    assert response.status_code == 200
    server.generator.start_profile.assert_called_once()
    assert server.generator.start_profile.call_args.kwargs["output_dir"] == str(
        (target / "run").resolve()
    )


def test_unsigned_start_profile_accepts_canonical_path_under_symlinked_root(
    server_with_mock_generator, tmp_path, monkeypatch
) -> None:
    server = server_with_mock_generator
    real_root = tmp_path / "real_traces"
    real_root.mkdir()
    link_root = tmp_path / "traces_link"
    link_root.symlink_to(real_root, target_is_directory=True)
    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(link_root))

    canonical_target = str((real_root / "run").resolve())
    response = asyncio.run(server.start_profile(StartProfileRequest(output_dir=canonical_target)))

    assert response.status_code == 200
    server.generator.start_profile.assert_called_once()
    assert server.generator.start_profile.call_args.kwargs["output_dir"] == str(link_root / "run")


def test_unsigned_start_profile_resolves_symlink_before_parent_traversal(
    server_with_mock_generator, tmp_path, monkeypatch
) -> None:
    server = server_with_mock_generator
    root = tmp_path / "traces"
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    (root / "link").symlink_to(nested, target_is_directory=True)
    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(root))

    response = asyncio.run(server.start_profile(StartProfileRequest(output_dir="link/../run")))

    assert response.status_code == 200
    server.generator.start_profile.assert_called_once()
    assert server.generator.start_profile.call_args.kwargs["output_dir"] == str(root / "a" / "run")


@pytest.mark.parametrize("path_kind", ["absolute", "parent", "symlink", "loop"])
def test_unsigned_start_profile_rejects_paths_outside_root(
    server_with_mock_generator, tmp_path, monkeypatch, path_kind
):
    server = server_with_mock_generator
    root = tmp_path / "traces"
    root.mkdir()
    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(root))
    outside = tmp_path / "traces-other"
    if path_kind == "symlink":
        outside.mkdir()
        (root / "link").symlink_to(outside, target_is_directory=True)
        output_dir = "link/capture"
    elif path_kind == "loop":
        outside.mkdir()
        (root / "out_link").symlink_to(outside, target_is_directory=True)
        (root / "lp").symlink_to("lp/../out_link")
        output_dir = "lp/x"
    elif path_kind == "parent":
        output_dir = "../traces-other"
    else:
        output_dir = str(outside)
    response = asyncio.run(server.start_profile(StartProfileRequest(output_dir=output_dir)))

    assert response.status_code == 400
    assert _extract_json(response) == {
        "success": False,
        "message": (
            "output_dir must stay within TLLM_TORCH_PROFILER_DIR when request signing is disabled"
        ),
    }
    server.generator.start_profile.assert_not_called()


def test_resolve_unsigned_profile_output_dir_rejects_overlong_path(tmp_path, monkeypatch):
    from tensorrt_llm.serve.openai_server import _resolve_unsigned_profile_output_dir

    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="at most 4096 characters"):
        _resolve_unsigned_profile_output_dir("a" * 4097)


def test_resolve_unsigned_profile_output_dir_bounds_metadata_ops(tmp_path, monkeypatch):
    import os

    from tensorrt_llm.serve.openai_server import _resolve_unsigned_profile_output_dir

    root = tmp_path / "traces"
    existing = root
    for _ in range(10):
        existing = existing / "a"
    existing.mkdir(parents=True)
    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(root))

    real_lstat = os.lstat
    lstat_calls = 0

    def counting_lstat(path, *args, **kwargs):
        nonlocal lstat_calls
        lstat_calls += 1
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", counting_lstat)
    deep_missing = "a/" * 10 + "b/" * 200
    resolved = _resolve_unsigned_profile_output_dir(deep_missing)

    assert resolved == str(root / Path(*(["a"] * 10 + ["b"] * 200)))
    # Resolving root + 10 existing dirs + 1 missing dir must not re-stat prefixes per missing leaf.
    assert lstat_calls <= len(root.parts) + 15


@pytest.mark.parametrize("root", [None, ""], ids=["unset", "empty"])
def test_unsigned_start_profile_requires_root(server_with_mock_generator, monkeypatch, root):
    server = server_with_mock_generator
    if root is None:
        monkeypatch.delenv("TLLM_TORCH_PROFILER_DIR", raising=False)
    else:
        monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", root)
    response = asyncio.run(server.start_profile(StartProfileRequest(output_dir="my_traces")))

    assert response.status_code == 400
    assert _extract_json(response) == {
        "success": False,
        "message": "output_dir needs runtime-control request signing or TLLM_TORCH_PROFILER_DIR",
    }
    server.generator.start_profile.assert_not_called()


def test_stop_profile(server_with_mock_generator):
    server = server_with_mock_generator
    response = asyncio.run(server.stop_profile())

    assert response.status_code == 200
    assert _extract_json(response) == {"message": "Profiling stopped"}
    server.generator.stop_profile.assert_called_once_with()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (RuntimeError("boom"), 500),
        (RuntimeError("Failed to create profile output directory at /logs/pending"), 500),
        (RuntimeError("Profiling is already in progress (a pending start exists)"), 409),
        (OSError("cannot create output_dir"), 500),
        (ValueError("profile_memory requires a torch activity or MEM"), 400),
        (RPCError("remote validation error", cause=ValueError("invalid option")), 400),
        (RPCError("remote conflict", cause=RuntimeError("Profiling is already in progress")), 409),
        (TimeoutError("worker ack timed out"), 500),
    ],
)
def test_start_profile_maps_backend_errors(server_with_mock_generator, error, status):
    server = server_with_mock_generator
    server.generator.start_profile.side_effect = error
    response = asyncio.run(server.start_profile(StartProfileRequest()))

    assert response.status_code == status
    cause = error.cause if isinstance(error, RPCError) else error
    assert _extract_json(response) == {"success": False, "message": str(cause)}


@pytest.fixture
def profile_client(tmp_path):
    from test_common.serve.app_factory import AggConfig, isolated_serve_env

    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig())
        server.generator.start_profile = MagicMock()
        server.generator.stop_profile = MagicMock()
        yield env.client(server.app, lifespan=False), server


@pytest.mark.parametrize(
    "payload",
    [
        {"profile_prefix": "one..two"},
        {"activities": []},
        {"activities": "CPU"},
        {"activities": ["unknown"]},
        {"num_steps": True},
        {"start_step": True},
        {"with_stack": "yes"},
        {"output_dir": ""},
        {"output_dir": "a/" * 2049},
    ],
)
def test_invalid_profile_options_rejected_by_http_schema(
    profile_client, payload, tmp_path, monkeypatch
):
    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(tmp_path))
    client, server = profile_client
    response = client.post("/start_profile", json=payload)
    assert response.status_code == 400
    if payload == {"output_dir": "a/" * 2049}:
        body = response.json()
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["param"] == "output_dir"
        assert "at most 4096 characters" in body["error"]["message"]
    server.generator.start_profile.assert_not_called()


def test_profile_routes_enforce_runtime_control_auth_when_key_configured(tmp_path, monkeypatch):
    from test_common.serve.app_factory import AggConfig, isolated_serve_env

    from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers

    key = "test-profile-control-key"
    monkeypatch.setenv("TLLM_TORCH_PROFILER_DIR", str(tmp_path / "root"))
    output_dir = str(tmp_path / "outside")
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(env=(("TRTLLM_RUNTIME_CONTROL_API_KEY", key),)))
        server.generator.start_profile = MagicMock()
        server.generator.stop_profile = MagicMock()
        client = env.client(server.app, lifespan=False)

        assert client.post("/start_profile", json={}).status_code == 401
        assert client.post("/stop_profile").status_code == 401
        server.generator.start_profile.assert_not_called()
        server.generator.stop_profile.assert_not_called()

        body = json.dumps({"output_dir": output_dir}).encode("utf-8")
        start_headers = build_runtime_control_auth_headers(key, "POST", "/start_profile", body)
        assert (
            client.post(
                "/start_profile",
                content=body,
                headers={**start_headers, "content-type": "application/json"},
            ).status_code
            == 200
        )
        stop_headers = build_runtime_control_auth_headers(key, "POST", "/stop_profile", b"")
        assert client.post("/stop_profile", headers=stop_headers).status_code == 200
        server.generator.start_profile.assert_called_once()
        assert server.generator.start_profile.call_args.kwargs["output_dir"] == output_dir
        server.generator.stop_profile.assert_called_once()


def test_http_normalizes_all_profile_activities(profile_client):
    client, server = profile_client
    response = client.post(
        "/start_profile", json={"activities": ["cpu", "gPu", "cuda", "mem", "cuda_profiler"]}
    )
    assert response.status_code == 200
    assert server.generator.start_profile.call_args.kwargs["activities"] == [
        "CPU",
        "GPU",
        "CUDA",
        "MEM",
        "CUDA_PROFILER",
    ]


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (RuntimeError(PROFILE_START_TIMEOUT), 504),
        (RPCError("remote start timeout", cause=RuntimeError(PROFILE_START_TIMEOUT)), 504),
        (TimeoutError("start ack timed out"), 500),
    ],
)
def test_start_profile_maps_timeout_errors(server_with_mock_generator, exc, status):
    server = server_with_mock_generator
    server.generator.start_profile.side_effect = exc
    response = asyncio.run(server.start_profile(StartProfileRequest()))

    assert response.status_code == status
    cause = exc.cause if isinstance(exc, RPCError) else exc
    assert _extract_json(response) == {"success": False, "message": str(cause)}


def test_start_profile_unexpected_error_propagates(server_with_mock_generator):
    """Unlisted exception types must not be swallowed as a generic 500.

    They propagate to FastAPI's middleware so the server log keeps a
    real stack trace.
    """
    server = server_with_mock_generator
    server.generator.start_profile.side_effect = KeyError("unexpected")

    with pytest.raises(KeyError):
        asyncio.run(server.start_profile(StartProfileRequest()))


def test_stop_profile_backend_error_returns_500(server_with_mock_generator):
    server = server_with_mock_generator
    server.generator.stop_profile.side_effect = RuntimeError("nope")
    response = asyncio.run(server.stop_profile())

    assert response.status_code == 500
    body = _extract_json(response)
    assert "nope" in body["error"]


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (OSError("trace flush failed"), 500),
        (TimeoutError("stop ack timed out"), 500),
        (RuntimeError(PROFILE_STOP_TIMEOUT), 504),
        (RPCError("remote timeout", cause=RuntimeError(PROFILE_STOP_TIMEOUT)), 504),
        (ValueError("invalid stop"), 400),
    ],
)
def test_stop_profile_maps_non_runtime_errors(server_with_mock_generator, exc, status):
    server = server_with_mock_generator
    server.generator.stop_profile.side_effect = exc
    response = asyncio.run(server.stop_profile())

    assert response.status_code == status
    cause = exc.cause if isinstance(exc, RPCError) else exc
    assert _extract_json(response) == {"error": str(cause)}


def test_stop_profile_unexpected_error_propagates(server_with_mock_generator):
    """Unlisted exception types propagate instead of becoming a 500."""
    server = server_with_mock_generator
    server.generator.stop_profile.side_effect = KeyError("unexpected")

    with pytest.raises(KeyError):
        asyncio.run(server.stop_profile())


def _async_loop_block_test(handler_call, backend_block_s: float = 0.3) -> float:
    """Helper: run ``handler_call`` (an async lambda invoking
    ``server.start_profile()`` or ``server.stop_profile()``) while
    concurrently ticking every 10 ms in the same event loop.

    Returns the maximum gap (in seconds) between consecutive ticker
    timestamps. A gap >> 10 ms means the handler blocked the loop.
    """
    import time

    async def _body():
        ticks = []
        stop_event = asyncio.Event()

        async def _ticker():
            while not stop_event.is_set():
                ticks.append(time.monotonic())
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=0.01)
                except asyncio.TimeoutError:
                    pass

        ticker_task = asyncio.create_task(_ticker())
        # Warm up the ticker before invoking the handler so we have a
        # cadence baseline.
        await asyncio.sleep(0.05)
        await handler_call()
        await asyncio.sleep(0.05)
        stop_event.set()
        await ticker_task

        max_gap = max(b - a for a, b in zip(ticks, ticks[1:])) if len(ticks) > 1 else 0.0
        return max_gap

    return asyncio.run(_body())


def test_stop_profile_does_not_block_event_loop(server_with_mock_generator):
    """Regression for PR review §2.5: the HTTP handler must not freeze
    the asyncio event loop while the (potentially slow) backend
    ``stop_profile`` call runs. We give the mocked generator a 300 ms
    blocking ``time.sleep`` and assert the event loop kept ticking.
    """
    import time

    server = server_with_mock_generator
    backend_block_s = 0.3

    def slow_backend_stop():
        time.sleep(backend_block_s)

    server.generator.stop_profile.side_effect = slow_backend_stop

    async def _call():
        await server.stop_profile()

    max_gap = _async_loop_block_test(_call, backend_block_s=backend_block_s)
    # Allow generous margin (the ticker only fires every 10 ms; threading
    # round-trip adds ~5 ms). The bug produced gaps of >300 ms.
    assert max_gap < 0.1, (
        f"event loop blocked for {max_gap * 1000:.1f}ms during stop_profile "
        f"(backend blocked for {backend_block_s * 1000:.1f}ms). The handler "
        f"must run the blocking call via asyncio.to_thread."
    )


def test_start_profile_does_not_block_event_loop(server_with_mock_generator):
    """Regression for PR review §2.5 — same as the stop_profile case
    but for /start_profile. On the IPC-proxy path the start can block
    for up to ~60s waiting for the worker ack."""
    import time

    server = server_with_mock_generator
    backend_block_s = 0.3

    def slow_backend_start(**_):
        time.sleep(backend_block_s)

    server.generator.start_profile.side_effect = slow_backend_start

    async def _call():
        await server.start_profile(StartProfileRequest())

    max_gap = _async_loop_block_test(_call, backend_block_s=backend_block_s)
    assert max_gap < 0.1, f"event loop blocked for {max_gap * 1000:.1f}ms during start_profile"
