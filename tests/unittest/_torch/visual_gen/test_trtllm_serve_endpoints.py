# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""trtllm-serve visual_gen endpoints tests.

Tests all endpoints of the VISUAL_GEN server role, served by ``ImageServing``
and ``VideoServing`` in ``tensorrt_llm/serve/api/visual_gen/``:

    POST /v1/images/generations
    POST /v1/images/edits
    POST /v1/videos/sync          (sync)
    POST /v1/videos               (async)
    GET  /v1/videos               (list)
    GET  /v1/videos/{video_id}    (metadata)
    GET  /v1/videos/{video_id}/content  (download)
    DELETE /v1/videos/{video_id}  (delete)
"""

import asyncio
import base64
import contextlib
import errno
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import weakref
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional
from unittest.mock import MagicMock, create_autospec, patch

import httpx
import pytest
import pytest_asyncio
import torch
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from test_common.interface_checks import mock_target

from tensorrt_llm._utils import AdjustedSteadyClock
from tensorrt_llm.media import encoding as media_encoding
from tensorrt_llm.media.decoding import VideoStreamInfo
from tensorrt_llm.serve.api.visual_gen.metrics import SERVER_TIMING_HEADER
from tensorrt_llm.serve.api.visual_gen.protocol import ImageGenerationRequest, VideoJob
from tensorrt_llm.serve.api.visual_gen.server import VisualGenServer
from tensorrt_llm.serve.api.visual_gen.serving_images import _normalize_image_output
from tensorrt_llm.serve.api.visual_gen.utils import VIDEO_STORE
from tensorrt_llm.visual_gen.output import VisualGenMetrics, VisualGenOutput
from tensorrt_llm.visual_gen.params import (
    VisualGenParams,
    prepare_reference_slots,
    validate_visual_gen_params,
)

if TYPE_CHECKING:
    from tensorrt_llm.serve.api.visual_gen.protocol import ImageEditRequest, VideoGenerationRequest
    from tensorrt_llm.serve.api.visual_gen.serving_base import VisualGenBaseServing

pytestmark = pytest.mark.cpu_only

# The real encoder entry points, taken before the autouse fixture replaces them, for the one
# test that encodes an MP4.
_REAL_SAVE_ENCODED_VIDEO = media_encoding._save_encoded_video
_REAL_CHECK_FFMPEG_AVAILABLE = media_encoding._check_ffmpeg_available


def _ffmpeg_with_libx264() -> Optional[str]:
    """The path of an ffmpeg that has the libx264 encoder, or None."""
    if not _REAL_CHECK_FFMPEG_AVAILABLE():
        return None
    ffmpeg = media_encoding._get_ffmpeg_path()
    encoders = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return ffmpeg if "libx264" in encoders.stdout else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_llm_envelope(
    body: dict,
    *,
    code: int,
    err_type: str = "BadRequestError",
    message_contains: Optional[str] = None,
) -> None:
    """Assert *body* is the visual-gen LLM-style error envelope.

    The envelope's wire shape is ``{"object": "error", "message": str,
    "type": str, "code": int}`` with optional ``"param": str | None``.
    ``object`` and ``param`` are returned by Pydantic's
    ``ErrorResponse.model_dump`` and are stable across all visual-gen
    error paths.
    """
    assert set(body.keys()) == {"object", "message", "type", "param", "code"}, body
    assert body["object"] == "error"
    assert body["type"] == err_type
    assert body["code"] == code
    assert isinstance(body["message"], str) and body["message"]
    if message_contains is not None:
        assert message_contains in body["message"], body["message"]


_V2V_FIXTURE_MP4 = Path(__file__).parent / "test_data" / "cosmos3_v2v_ref_9f_bframes.mp4"


def _make_dummy_image_tensor(height: int = 64, width: int = 64) -> torch.Tensor:
    """Create a small dummy uint8 image tensor (H, W, C)."""
    return torch.randint(0, 256, (height, width, 3), dtype=torch.uint8)


def _make_dummy_video_tensor(
    num_frames: int = 4, height: int = 64, width: int = 64
) -> torch.Tensor:
    """Create a small dummy uint8 video tensor (T, H, W, C)."""
    return torch.randint(0, 256, (num_frames, height, width, 3), dtype=torch.uint8)


def _make_dummy_audio_tensor(length: int = 16000) -> torch.Tensor:
    """Create a small dummy float32 audio tensor."""
    return torch.randn(1, length, dtype=torch.float32)


def _b64_white_png_1x1() -> str:
    """Return a base64-encoded 1x1 white PNG for image edit tests."""
    buf = BytesIO()
    Image.new("RGB", (1, 1), (255, 255, 255)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _run_async(coro):
    """Run an async coroutine in a new event loop (for test helpers)."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _make_dummy_metrics() -> VisualGenMetrics:
    return VisualGenMetrics(
        generation=1.25,
        pre_denoise=0.125,
        denoise=0.75,
        post_denoise=0.375,
    )


def _assert_visual_gen_server_timing(headers) -> None:
    server_timing = headers[SERVER_TIMING_HEADER]
    assert "generation;dur=1250.000000" in server_timing
    assert "denoise;dur=750.000000" in server_timing


def _server_timing_ms(headers, name: str) -> float:
    """Parse the ``dur`` (ms) of one metric out of the Server-Timing header."""
    server_timing = headers[SERVER_TIMING_HEADER]
    for part in server_timing.split(","):
        part = part.strip()
        if part.startswith(f"{name};dur="):
            return float(part[len(f"{name};dur=") :])
    raise AssertionError(f"{name!r} not in Server-Timing: {server_timing!r}")


def _set_deterministic_server_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold the clock at 10 until mock generation starts, then advance to 15."""
    current_time = 10.0
    original_generate_async = MockVisualGen.generate_async

    def now(_self: AdjustedSteadyClock) -> float:
        return current_time

    def generate_async(self, inputs=None, params=None) -> "MockVisualGenResult":
        nonlocal current_time
        current_time = 15.0
        return original_generate_async(self, inputs=inputs, params=params)

    monkeypatch.setattr(AdjustedSteadyClock, "now", now)
    monkeypatch.setattr(MockVisualGen, "generate_async", generate_async)


def _drive_job_to_completion(client, video_id, timeout: float = 5.0):
    """Poll ``GET /v1/videos/{id}`` until the job reaches a terminal state.

    Returns the terminal status (``"completed"``/``"failed"``) or ``None`` on
    timeout. Shared by the async-video tests so the polling deadline lives in
    one place.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(f"/v1/videos/{video_id}").json().get("status")
        if status in ("completed", "failed"):
            return status
        time.sleep(0.05)
    return None


def _work_records(info, prefix: str) -> list[dict]:
    """The JSON objects of the logged lines that start with ``prefix``."""
    return [
        json.loads(call.args[0][len(prefix) :])
        for call in info.call_args_list
        if call.args and isinstance(call.args[0], str) and call.args[0].startswith(prefix)
    ]


async def _adrive_job_to_completion(client, video_id, timeout: float = 10.0):
    """Async counterpart of :func:`_drive_job_to_completion` for the httpx
    ``AsyncClient`` — awaits polls on the live loop so the background task's
    offloaded encode can progress to a terminal state.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = await client.get(f"/v1/videos/{video_id}")
        status = resp.json().get("status")
        if status in ("completed", "failed"):
            return status
        await asyncio.sleep(0.05)
    return None


# ---------------------------------------------------------------------------
# Mock VisualGen
# ---------------------------------------------------------------------------


class MockVisualGen:
    """Lightweight stand-in for VisualGen that avoids GPU / model loading.

    When *batch_aware* is True (default), ``generate()`` and
    ``generate_async()`` inspect ``params.num_images_per_prompt`` and expand
    the stored single-item tensors into batched tensors ``(N, ...)`` so
    callers can test batch handling end-to-end.
    """

    def __init__(
        self,
        image_output: Optional[torch.Tensor] = None,
        video_output: Optional[torch.Tensor] = None,
        audio_output: Optional[torch.Tensor] = None,
        action_output: Optional[torch.Tensor] = None,
        should_fail: bool = False,
        batch_aware: bool = True,
        validation_error: Optional[ValueError] = None,
        generate_error: Optional[BaseException] = None,
        extra_param_specs: Optional[dict] = None,
        model: str = "test-model",
        supports_image_edit: bool = False,
        ref_slot_specs: Optional[dict] = None,
    ):
        from types import SimpleNamespace

        from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema

        self._image = image_output
        self._video = video_output
        self._audio = audio_output
        self._action = action_output
        self._should_fail = should_fail
        self._batch_aware = batch_aware
        self._validation_error = validation_error
        # Raised out of generate(): models an engine-side failure class,
        # where validation_error models a coordinator preflight rejection.
        self._generate_error = generate_error
        self._extra_param_specs = extra_param_specs or {}
        self._model = model
        self._healthy = True
        self._req_counter = 0
        # Captured arguments of the most recent generate / generate_async call,
        # used by tests to assert forwarded VisualGenParams fields.
        # ``last_params`` is the engine's snapshot; ``last_route_params`` is the
        # object the route passed in, which the route may change afterwards.
        self.last_inputs = None
        self.last_params: Optional[VisualGenParams] = None
        self.last_route_params = None
        # Resolved reference bytes per slot, recorded at generation time.
        self.last_ref_bytes = {}
        # Stand-in for the coordinator-side executor proxy. The async video
        # route reads ``default_generation_params`` / ``extra_param_specs``
        # directly off this attribute when running synchronous pre-flight
        # validation. ``default_generation_params`` declares the universal
        # fields the mock pipeline accepts so the validator doesn't
        # reject legitimate width/height/num_frames/... requests;
        # ``extra_param_specs`` lists a single known key so tests can
        # exercise both the accept-known and reject-unknown paths.
        from tensorrt_llm._torch.visual_gen.pipeline import RefSlotSpec, RoleSpec

        self.executor = SimpleNamespace(
            default_generation_params={
                "height": 64,
                "width": 64,
                "num_inference_steps": 20,
                "guidance_scale": 5.0,
                "max_sequence_length": 64,
                "num_frames": 8,
                "frame_rate": 8.0,
            },
            extra_param_specs=extra_param_specs
            or {"stg_scale": ExtraParamSchema(type="float", default=1.0)},
            supports_image_edit=supports_image_edit,
            ref_slot_specs=ref_slot_specs
            if ref_slot_specs is not None
            else {
                "image_reference": RefSlotSpec(
                    modality="image", roles=[RoleSpec(role="first_frame", min=0, max=1)]
                ),
                "video_reference": RefSlotSpec(
                    modality="video", roles=[RoleSpec(role="reference", min=0, max=1)]
                ),
            },
        )

    def _maybe_batch(self, tensor, n):
        """Replicate a single tensor along a new leading batch dimension."""
        if tensor is None or n <= 1 or not self._batch_aware:
            return tensor
        return tensor.unsqueeze(0).expand(n, *tensor.shape).contiguous()

    # --- VisualGen interface ---

    def _snapshot_refs(self, params) -> None:
        # Record what each slot resolved to, so tests can assert byte-identity
        # against the payload the client sent.
        self.last_ref_bytes = {}
        for field in ("image_reference", "video_reference", "audio_reference"):
            refs = getattr(params, field, None) or []
            self.last_ref_bytes[field] = [ref.content for ref in refs]

    def generate(self, inputs=None, params=None) -> VisualGenOutput:
        return self.generate_async(inputs=inputs, params=params).result()

    def generate_async(self, inputs=None, params=None) -> "MockVisualGenResult":
        self.last_inputs = inputs
        self.last_route_params = params
        # Mirror the engine: work on a snapshot, not the caller's object.
        if params is not None:
            params = params.model_copy(deep=True)
        self.last_params = params
        if self._validation_error is not None:
            raise self._validation_error
        # Mirror the real engine entry: validate against the pipeline metadata
        # (unknown extra_params / undeclared fields / ref arity) before doing any
        # work, so the route's synchronous 400 path is exercised end-to-end.
        if params is not None:
            validate_visual_gen_params(
                params,
                declared_defaults=self.executor.default_generation_params,
                extra_param_specs=self.executor.extra_param_specs,
                ref_slot_specs=self.executor.ref_slot_specs,
            )
        # Mirror the engine: resolve every reference to bytes at the coordinator.
        req_id = self._next_request_id()
        prepare_reference_slots(params)
        self._snapshot_refs(params)
        n = getattr(params, "num_images_per_prompt", 1) if params else 1
        return MockVisualGenResult(
            request_id=req_id,
            image=self._maybe_batch(self._image, n),
            video=self._maybe_batch(self._video, n),
            audio=self._audio,
            action=self._maybe_batch(self._action, n),
            should_fail=self._should_fail,
            generate_error=self._generate_error,
        )

    def _next_request_id(self) -> int:
        rid = self._req_counter
        self._req_counter += 1
        return rid

    @property
    def default_params(self):
        """Stand-in for VisualGen.default_params — parse_visual_gen_params
        seeds request params from this, so it must return a fresh instance."""
        from tensorrt_llm.visual_gen import VisualGenParams

        kwargs = dict(self.executor.default_generation_params)
        if self.extra_param_specs:
            kwargs["extra_params"] = {
                key: spec.default for key, spec in self.extra_param_specs.items()
            }
        return VisualGenParams(**kwargs)

    @property
    def extra_param_specs(self):
        """Stand-in for VisualGen.extra_param_specs — empty by default so
        every request ``extra_params`` key reaches the executor as
        ``unknown_extra_param`` (matches a pipeline with no model-specific
        knobs declared, like Flux or Wan 2.1)."""
        return self._extra_param_specs

    @property
    def model(self):
        """Stand-in for VisualGen.model — used by warn-on-set logic."""
        return self._model

    def _check_health(self) -> bool:
        return self._healthy

    async def get_stats_async(self, timeout: int):
        return

    def shutdown(self):
        pass


class MockVisualGenResult:
    """Mock future-like result for generate_async.

    Mirrors the real :class:`VisualGenResult` surface enough for the server:
    ``__await__``, ``aresult``, and a sync ``result``. Resolves to a
    :class:`VisualGenOutput` (single-prompt path).
    """

    def __init__(
        self,
        request_id: int = 0,
        image: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        should_fail: bool = False,
        generate_error: Optional[BaseException] = None,
    ):
        self.request_id = request_id
        self._image = image
        self._video = video
        self._audio = audio
        self._action = action
        self._should_fail = should_fail
        # Engine-side failure surfaced through the result (capacity/client),
        # distinct from a coordinator preflight rejection.
        self._generate_error = generate_error

    def _resolve(self) -> VisualGenOutput:
        if self._generate_error is not None:
            raise self._generate_error
        if self._should_fail:
            raise RuntimeError("Async generation intentionally failed")
        return VisualGenOutput(
            request_id=self.request_id,
            image=self._image,
            video=self._video,
            audio=self._audio,
            action=self._action,
            metrics=_make_dummy_metrics(),
        )

    def __await__(self):
        return self.aresult().__await__()

    async def aresult(self, timeout=None):
        return self._resolve()

    def result(self, timeout=None):
        return self._resolve()


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------


class _ThreadSettlingTestClient(TestClient):
    """TestClient that outwaits starlette's FileResponse reader thread.

    pytest-threadleak samples running threads at the end of a test's call
    phase. ``FileResponse`` reads the download on an anyio pool thread
    ("AnyIO worker thread") that is told to stop when the request's portal
    closes but exits a few milliseconds later -- inside the sampling window,
    so any file-shipping test in this module can fail as a phantom leak
    (pipeline #52355 did). Joining here, still in the call phase, waits out
    those milliseconds deterministically; stop is already queued, so the
    deadline is a guard, not an expected wait.
    """

    mock_gen: MockVisualGen

    def request(self, *args, **kwargs):
        response = super().request(*args, **kwargs)
        deadline = time.monotonic() + 10.0
        for thread in threading.enumerate():
            if thread.name == "AnyIO worker thread":
                thread.join(max(0.0, deadline - time.monotonic()))
        return response


def _create_server(
    generator: MockVisualGen,
    model_name: str = "test-model",
) -> _ThreadSettlingTestClient:
    """Instantiate a standalone VisualGenServer with a mocked generator."""
    server = VisualGenServer(
        generator=generator,
        model=model_name,
        metadata_server_cfg=None,
    )
    client = _ThreadSettlingTestClient(server.app)
    # Expose the mock so tests can assert captured generate() arguments.
    client.mock_gen = generator
    return client


def _create_async_server(
    generator: MockVisualGen, model_name: str = "test-model", **server_kwargs
) -> tuple[VisualGenServer, httpx.AsyncClient]:
    """Build the supported server and client so tests can enter its lifespan."""
    server = VisualGenServer(
        generator=generator,
        model=model_name,
        metadata_server_cfg=None,
        **server_kwargs,
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app), base_url="http://testserver"
    )
    return server, client


def _create_async_client(
    generator: MockVisualGen, model_name: str = "test-model", **server_kwargs
) -> httpx.AsyncClient:
    """Run requests on the caller's live loop so background tasks can progress."""
    return _create_async_server(generator, model_name, **server_kwargs)[1]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def image_client(tmp_path):
    """TestClient backed by a MockVisualGen that produces images."""
    gen = MockVisualGen(image_output=_make_dummy_image_tensor())
    os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
    client = _create_server(gen)
    yield client
    os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


@pytest.fixture()
def video_client(tmp_path):
    """TestClient backed by a MockVisualGen that produces videos."""
    gen = MockVisualGen(video_output=_make_dummy_video_tensor())
    os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
    client = _create_server(gen)
    yield client
    os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


@pytest_asyncio.fixture()
async def async_video_client(tmp_path):
    """Async httpx client over the video server — drives the async
    ``/v1/videos`` background task (incl. its offloaded encode) on a live loop.
    """
    gen = MockVisualGen(video_output=_make_dummy_video_tensor())
    os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
    client = _create_async_client(gen)
    try:
        yield client
    finally:
        await client.aclose()
        os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


@pytest.fixture()
def action_video_client(tmp_path):
    """Video client whose pipeline declares a tensor-only extra param.

    Stands in for Cosmos3 action: the route must learn "this result needs a
    tensor payload" from the spec, never from the parameter's name.
    """
    from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema

    specs = {
        "action_mode": ExtraParamSchema(type="str", default=None, requires_tensor_output=True),
    }
    gen = MockVisualGen(video_output=_make_dummy_video_tensor(), extra_param_specs=specs)
    os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
    client = _create_server(gen)
    yield client
    os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


@pytest.fixture()
def checkpoint_policy_video_client(tmp_path):
    """Video client modeling a checkpoint that selects Policy internally."""
    from tensorrt_llm._torch.visual_gen.models.cosmos3.defaults import COSMOS3_EXTRA_SPECS

    specs = dict(COSMOS3_EXTRA_SPECS)
    specs["action_mode"] = specs["action_mode"].model_copy(update={"default": "policy"})
    gen = MockVisualGen(
        video_output=_make_dummy_video_tensor(),
        action_output=torch.zeros((32, 8), dtype=torch.float32),
        extra_param_specs=specs,
        model="nvidia/Cosmos3-Edge-Policy-DROID",
    )
    os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
    client = _create_server(gen, model_name="nvidia/Cosmos3-Edge-Policy-DROID")
    yield client
    os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


@pytest.fixture()
def video_audio_client(tmp_path):
    """TestClient backed by a MockVisualGen that produces videos with audio."""
    gen = MockVisualGen(
        video_output=_make_dummy_video_tensor(),
        audio_output=_make_dummy_audio_tensor(),
    )
    os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
    client = _create_server(gen)
    yield client
    os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


@pytest.fixture()
def failing_client(tmp_path):
    """TestClient backed by a MockVisualGen that always fails."""
    gen = MockVisualGen(should_fail=True)
    os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
    client = _create_server(gen)
    yield client
    os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


@pytest.fixture(autouse=True)
def _clear_video_store():
    """Reset the global VIDEO_STORE before each test."""
    VIDEO_STORE._items.clear()
    yield
    VIDEO_STORE._items.clear()


@pytest.fixture(autouse=True)
def _mock_video_encoding():
    """Mock video encoding to avoid ffmpeg dependency in unit tests.

    Replaces ``tensorrt_llm.media.encoding._save_encoded_video`` with a stub
    that writes a small dummy file so FileResponse can serve it; also mocks
    ffmpeg availability so ``resolve_video_format`` always resolves to mp4.
    """

    def _dummy_save_encoded_video(
        video: torch.Tensor,
        audio: torch.Tensor | None,
        output_path: str,
        frame_rate: float,
        audio_sample_rate: int = 24000,
    ) -> str:
        os.makedirs(os.path.dirname(str(output_path)) or ".", exist_ok=True)
        with open(str(output_path), "wb") as f:
            f.write(b"\x00\x00\x00\x1cftypisom" + b"\x00" * 32)
        return str(output_path)

    with (
        patch("tensorrt_llm.media.encoding._save_encoded_video", _dummy_save_encoded_video),
        patch("tensorrt_llm.media.encoding._check_ffmpeg_available", return_value=True),
    ):
        yield


@pytest.mark.parametrize(
    "endpoint,payload",
    [
        ("/v1/images/generations", {"prompt": "cat", "response_format": "path"}),
        (
            "/v1/videos/sync",
            {
                "prompt": "cat",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
                "response_format": "path",
            },
        ),
        (
            "/v1/videos",
            {
                "prompt": "cat",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
                "response_format": "path",
            },
        ),
    ],
)
def test_response_format_path_rejected_when_disabled(tmp_path, monkeypatch, endpoint, payload):
    """With ``TRTLLM_MEDIA_DISABLE_PATH_RESPONSE=1``, ``response_format='path'``
    is rejected with 400 on the image and video (sync + async) endpoints."""
    monkeypatch.setenv("TRTLLM_MEDIA_DISABLE_PATH_RESPONSE", "1")
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    gen = MockVisualGen(
        image_output=_make_dummy_image_tensor(),
        video_output=_make_dummy_video_tensor(),
    )
    client = _create_server(gen)
    resp = client.post(endpoint, json=payload, headers={"content-type": "application/json"})
    assert resp.status_code == 400
    body = resp.json()
    _assert_llm_envelope(body, code=400)
    assert "path" in body["message"] and "disabled" in body["message"]


def test_the_default_media_storage_path_is_timestamped(tmp_path, monkeypatch):
    """Without ``TRTLLM_MEDIA_STORAGE_PATH`` each server gets its own
    timestamped directory under the working directory, so servers running side
    by side do not write their media into a shared one."""
    monkeypatch.delenv("TRTLLM_MEDIA_STORAGE_PATH", raising=False)
    # The default is relative to the working directory, so move off the
    # checkout rather than leaving a directory in it on every run.
    monkeypatch.chdir(tmp_path)
    server = VisualGenServer(
        generator=MockVisualGen(image_output=_make_dummy_image_tensor()),
        model="test-model",
        metadata_server_cfg=None,
    )

    assert server.media_storage_path.parent == Path.cwd() / "trtllm_generated"
    # Raises if the directory name is not a yymmdd-hhmmss stamp.
    datetime.strptime(server.media_storage_path.name, "%y%m%d-%H%M%S")


def test_a_server_starts_from_a_working_directory_it_cannot_write_to(tmp_path, monkeypatch):
    """Some deployments start the server from a read-only directory. Media has
    to land somewhere else rather than the server failing to come up, since the
    caller may never ask for any."""
    if os.geteuid() == 0:
        # root writes through the mode bits, so the directory this test needs
        # cannot exist.
        pytest.skip("cannot make a directory unwritable for root")

    monkeypatch.delenv("TRTLLM_MEDIA_STORAGE_PATH", raising=False)
    # The fallback creates a real directory, so point it inside tmp_path for
    # pytest to remove. Setting TMPDIR would not reach it: tempfile caches the
    # directory on first use, and this process has already used it.
    monkeypatch.setattr(tempfile, "tempdir", (str(tmp_path)))
    read_only = tmp_path / "read_only"
    read_only.mkdir()
    read_only.chmod(0o555)
    monkeypatch.chdir(read_only)
    try:
        server = VisualGenServer(
            generator=MockVisualGen(image_output=_make_dummy_image_tensor()),
            model="test-model",
            metadata_server_cfg=None,
        )
        resolved = server.media_storage_path
    finally:
        read_only.chmod(0o755)

    assert resolved.is_dir()
    assert resolved.parent == Path(tempfile.gettempdir())
    assert resolved.name.startswith("trtllm_generated-")
    assert list(read_only.iterdir()) == []


def test_servers_starting_in_the_same_second_get_separate_directories(tmp_path):
    """The stamp has one-second resolution, so two servers that start together
    would otherwise share a directory and interleave their media."""
    from tensorrt_llm.serve.api.visual_gen.media import _new_media_dir

    with patch("tensorrt_llm.serve.api.visual_gen.media.datetime") as clock:
        clock.now.return_value = datetime(2026, 9, 15, 7, 12, 38)
        first = _new_media_dir(tmp_path)
        second = _new_media_dir(tmp_path)

    assert first.name == "260915-071238"
    assert second.name == "260915-071238-2"
    assert first.is_dir() and second.is_dir()


# =========================================================================
# POST /v1/images/generations
# =========================================================================


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestImageGeneration:
    def test_basic_image_generation_b64(self, image_client):
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "A cat sitting on a mat",
                "response_format": "b64_json",
                "size": "64x64",
            },
        )
        assert resp.status_code == 200
        _assert_visual_gen_server_timing(resp.headers)
        data = resp.json()
        assert "data" in data
        assert len(data["data"]) >= 1
        img_obj = data["data"][0]
        assert img_obj["b64_json"] is not None
        # Verify it decodes to valid bytes
        decoded = base64.b64decode(img_obj["b64_json"])
        assert len(decoded) > 0
        assert img_obj["revised_prompt"] == "A cat sitting on a mat"

    def test_image_generation_server_timing_has_total(self, image_client):
        """The Server-Timing header carries generation, denoise, and ``total``
        (full server time; real wall-clock, so only checked > 0)."""
        resp = image_client.post(
            "/v1/images/generations",
            json={"prompt": "timing", "response_format": "b64_json", "size": "64x64"},
        )
        assert resp.status_code == 200
        assert _server_timing_ms(resp.headers, "generation") == 1250.0
        assert _server_timing_ms(resp.headers, "denoise") == 750.0
        assert _server_timing_ms(resp.headers, "total") > 0

    def test_image_generation_total_anchored_to_server_arrival(self, image_client, monkeypatch):
        """``total`` uses the shared adjusted clock from arrival to completion."""
        _set_deterministic_server_clock(monkeypatch)
        # An unrelated read must not advance the clock before request arrival.
        assert AdjustedSteadyClock().now() == 10.0

        resp = image_client.post(
            "/v1/images/generations",
            json={"prompt": "timing", "response_format": "b64_json", "size": "64x64"},
        )
        assert resp.status_code == 200
        assert _server_timing_ms(resp.headers, "total") == 5000.0

    def test_image_generation_with_optional_params(self, image_client):
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "Sunset over ocean",
                "response_format": "b64_json",
                "size": "128x64",
                "num_inference_steps": 20,
                "guidance_scale": 7.5,
                "seed": 123,
                "negative_prompt": "blurry",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["size"] == "128x64"

        # Verify openai_server/parse_visual_gen_params forwarded every field.
        params = image_client.mock_gen.last_params
        assert image_client.mock_gen.last_inputs == "Sunset over ocean"
        assert params.width == 128
        assert params.height == 64
        assert params.num_inference_steps == 20
        assert params.guidance_scale == 7.5
        assert params.negative_prompt == "blurry"

    def test_image_generation_url_returns_fetchable_urls(self, image_client):
        """``response_format='url'`` writes each generated image to
        media storage and surfaces a server-relative HTTP URL pointing
        at ``GET /v1/images/{id}/content?i=N``. The URL fetches the
        image bytes back through the API instead of leaking the
        on-disk path."""
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "A dog",
                "response_format": "url",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["data"]) >= 1
        url = body["data"][0]["url"]
        # URL is an HTTP URL through the API content endpoint.
        assert "/v1/images/" in url and "/content" in url
        # Fetch via the same client to verify it works.
        path = url.split("//", 1)[-1].split("/", 1)[1]
        content = image_client.get("/" + path)
        assert content.status_code == 200
        # PNG bytes start with the standard magic header.
        assert content.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert content.headers["content-type"] == "image/png"

    def test_image_generation_safetensors_b64(self, image_client):
        """Tensor formats return base64-encoded raw bytes; loading the
        payload yields the engine tensors back."""
        from safetensors.torch import load as load_safetensors

        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "Tensor cat",
                "response_format": "b64_json",
                "format": "safetensors",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["data"]) == 1
        b64 = body["data"][0]["b64_json"]
        loaded = load_safetensors(base64.b64decode(b64))
        assert "image" in loaded

    def test_image_generation_pt_url(self, image_client):
        """Tensor formats under ``response_format='url'`` write each
        per-item payload to media storage and surface a fetchable
        HTTP URL through the image content endpoint."""
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "Tensor dog",
                "response_format": "url",
                "format": "pt",
            },
        )
        assert resp.status_code == 200
        url = resp.json()["data"][0]["url"]
        assert "/v1/images/" in url and "/content" in url
        path = url.split("//", 1)[-1].split("/", 1)[1]
        content = image_client.get("/" + path)
        assert content.status_code == 200
        assert content.headers["content-type"] == "application/octet-stream"
        loaded = torch.load(BytesIO(content.content), weights_only=True)
        assert "image" in loaded

    def test_image_generation_path_returns_output_path(self, image_client):
        """``response_format='path'`` writes each image to media storage and
        surfaces its on-disk path per ``data[]`` item; ``n>1`` fans out to one
        object per image (distinct path); ``url``/``b64_json`` stay unset."""
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "A dog",
                "response_format": "path",
                "n": 2,
            },
        )
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert len(data) == 2
        assert len({obj["path"] for obj in data}) == 2  # one distinct path per image
        for obj in data:
            assert obj["url"] is None and obj["b64_json"] is None
            assert obj["path"] is not None and os.path.exists(obj["path"])
        with open(data[0]["path"], "rb") as fh:
            assert fh.read().startswith(b"\x89PNG\r\n\x1a\n")

    def test_image_generation_pt_path(self, image_client):
        """Tensor formats under ``response_format='path'`` persist each
        per-item payload and return its on-disk path."""
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "Tensor dog",
                "response_format": "path",
                "format": "pt",
            },
        )
        assert resp.status_code == 200
        obj = resp.json()["data"][0]
        assert obj["path"] is not None and obj["url"] is None and obj["b64_json"] is None
        assert os.path.exists(obj["path"])
        with open(obj["path"], "rb") as fh:
            loaded = torch.load(BytesIO(fh.read()), weights_only=True)
        assert "image" in loaded

    def test_image_generation_auto_size(self, image_client):
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "A tree",
                "response_format": "b64_json",
                "size": "auto",
            },
        )
        assert resp.status_code == 200

    def test_image_generation_failure(self, failing_client):
        """Engine-side ``RuntimeError`` (non-validation) surfaces as HTTP 500;
        the LLM envelope carries the error message."""
        resp = failing_client.post(
            "/v1/images/generations",
            json={
                "prompt": "A bird",
                "response_format": "b64_json",
            },
        )
        assert resp.status_code == 500
        _assert_llm_envelope(resp.json(), code=500, err_type="InternalServerError")

    def test_image_generation_invalid_size(self, image_client):
        """Invalid size triggers a Pydantic ``RequestValidationError``;
        the visual-gen-scoped handler emits the LLM-style 422 envelope."""
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "A mountain",
                "response_format": "b64_json",
                "size": "invalid",
            },
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422, message_contains="size")

    def test_image_generation_null_output(self, tmp_path):
        """Generator returns VisualGenOutput with image=None."""
        gen = MockVisualGen(image_output=None)
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        client = _create_server(gen)
        resp = client.post(
            "/v1/images/generations",
            json={
                "prompt": "null image",
                "response_format": "b64_json",
            },
        )
        assert resp.status_code == 500
        os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)

    def test_image_generation_multiple_n(self, image_client):
        """Request n=2 images in one call."""
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "Flowers",
                "response_format": "b64_json",
                "size": "64x64",
                "n": 2,
            },
        )
        assert resp.status_code == 200

    def test_image_generation_hd_quality(self, image_client):
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "HD landscape",
                "response_format": "b64_json",
                "quality": "hd",
            },
        )
        assert resp.status_code == 200

    def test_missing_prompt_image_generation(self, image_client):
        """Missing required field surfaces as a Pydantic
        ``RequestValidationError`` and the visual-gen-scoped handler
        returns the LLM-style 422 envelope."""
        resp = image_client.post(
            "/v1/images/generations",
            json={},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422, message_contains="prompt")

    def test_image_generation_b64_no_save_image_no_disk_write(self, image_client, tmp_path):
        """Regression guard for NVBug 6064029.

        The b64_json hot path must not call ``save_image()``, which caused a
        redundant PNG encode plus an unnecessary disk write before fix #12903.
        """
        with patch("tensorrt_llm.media.encoding.save_image") as mock_save:
            resp = image_client.post(
                "/v1/images/generations",
                json={
                    "prompt": "A cat sitting on a mat",
                    "response_format": "b64_json",
                    "size": "64x64",
                },
            )
        assert resp.status_code == 200
        mock_save.assert_not_called()
        assert list(tmp_path.glob("*.png")) == []

    def test_image_generation_b64_with_4d_batch_pipeline_output(self, tmp_path):
        """NVBug 6064029: when the pipeline returns a 4D (B, H, W, C)
        tensor (e.g. FLUX2), all B images must be expanded, encoded once
        each, and returned in order. Pre-fix, save_image silently kept
        only image[0], so the response would drop every batch entry but
        the first."""
        # Use deterministic distinct images (all-zeros vs all-255) so
        # we can verify per-image output mapping, not just call counts.
        from tensorrt_llm.media.encoding import image_to_bytes

        img0 = torch.zeros((64, 64, 3), dtype=torch.uint8)
        img1 = torch.full((64, 64, 3), 255, dtype=torch.uint8)
        batch = torch.stack([img0, img1])  # (2, H, W, C)
        expected_b64 = [
            base64.b64encode(image_to_bytes(img)).decode("utf-8") for img in (img0, img1)
        ]

        gen = MockVisualGen(image_output=batch)
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        try:
            client = _create_server(gen)
            with (
                patch(
                    "tensorrt_llm.serve.api.visual_gen.serving_images.image_to_bytes",
                    wraps=image_to_bytes,
                ) as mock_cvt,
                patch("tensorrt_llm.media.encoding.save_image") as mock_save,
            ):
                resp = client.post(
                    "/v1/images/generations",
                    json={
                        "prompt": "two cats",
                        "response_format": "b64_json",
                        "size": "64x64",
                    },
                )
            assert resp.status_code == 200
            data = resp.json()["data"]
            assert len(data) == 2
            assert mock_cvt.call_count == 2
            mock_save.assert_not_called()
            # Content + order match: proves each batch entry maps to
            # its own b64 output, not just "encoded twice on image[0]".
            assert [entry["b64_json"] for entry in data] == expected_b64
        finally:
            os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


# =========================================================================
# POST /v1/images/edits
# =========================================================================


class TestImageEdit:
    """``/v1/images/edits`` support is gated by the loaded visual model."""

    def _generator(
        self,
        *,
        image_output: Optional[torch.Tensor] = None,
        extra_param_specs: Optional[dict] = None,
        model: str = "Qwen/Qwen-Image-Layered",
        should_fail: bool = False,
        supports_image_edit: bool = True,
        ref_slot_specs: Optional[dict] = None,
    ) -> MockVisualGen:
        from tensorrt_llm._torch.visual_gen.pipeline import RefSlotSpec, RoleSpec

        return MockVisualGen(
            image_output=image_output if image_output is not None else _make_dummy_image_tensor(),
            extra_param_specs=extra_param_specs,
            model=model,
            should_fail=should_fail,
            supports_image_edit=supports_image_edit,
            # Edit pipelines take joint conditioning images, not a first frame;
            # mirrors Qwen-Image-Edit's own slot declaration.
            ref_slot_specs=(
                ref_slot_specs
                if ref_slot_specs is not None
                else {
                    "image_reference": RefSlotSpec(
                        modality="image", roles=[RoleSpec(role="reference", min=1, max=None)]
                    ),
                }
            ),
        )

    def _client(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        **generator_kwargs: Any,
    ) -> tuple[TestClient, MockVisualGen]:
        gen = self._generator(**generator_kwargs)
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        return _create_server(gen, model_name=gen._model), gen

    @pytest.mark.parametrize(
        ("model", "supports_image_edit", "expected_status"),
        [
            ("not-a-canonical-edit-model-id", True, 200),
            ("Qwen/Qwen-Image-Layered", False, 501),
        ],
    )
    def test_image_edit_support_uses_loaded_pipeline_capability(
        self, tmp_path, monkeypatch, model, supports_image_edit, expected_status
    ):
        client, gen = self._client(
            tmp_path,
            monkeypatch,
            model=model,
            supports_image_edit=supports_image_edit,
        )

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "Make it red",
                "image": _b64_white_png_1x1(),
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == expected_status
        if expected_status == 501:
            assert gen.last_params is None

    def test_image_edit_accepts_json_base64_image(self, tmp_path, monkeypatch):
        """JSON edit requests materialize inputs and map OpenAI-shaped fields."""
        client, gen = self._client(
            tmp_path,
            monkeypatch,
            image_output=_make_dummy_image_tensor(4, 4),
        )

        resp = client.post(
            "/v1/images/edits",
            content=json.dumps(
                {
                    "prompt": "split layers",
                    "image": _b64_white_png_1x1(),
                    "n": 2,
                    "output_format": "webp",
                    "response_format": "b64_json",
                }
            ),
            headers={"content-type": "Application/JSON"},
        )

        assert resp.status_code == 200
        assert gen.last_params is not None
        assert isinstance(gen.last_params.image_reference, list)
        assert gen.last_params.image_reference[0].format == "bytes"
        assert isinstance(gen.last_params.image_reference[0].content, bytes)
        assert gen.last_params.num_images_per_prompt == 2
        body = resp.json()
        assert body["output_format"] == "webp"
        assert body["size"] == "4x4"
        assert len(body["data"]) == 2

    @pytest.mark.parametrize(
        ("size", "expected_dimensions"),
        [
            ("auto", (None, None)),
            ("32x48", (32, 48)),
        ],
    )
    def test_image_edit_auto_size_allows_reference_size_derivation(
        self, tmp_path, monkeypatch, size, expected_dimensions
    ):
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "use reference dimensions",
                "image": _b64_white_png_1x1(),
                "size": size,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 200
        assert gen.last_params is not None
        assert (gen.last_params.width, gen.last_params.height) == expected_dimensions

    @pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
    def test_image_edit_default_url_returns_fetchable_output(self, tmp_path, monkeypatch):
        """The default edit response writes a fetchable image content URL."""
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image": _b64_white_png_1x1(),
            },
        )

        assert resp.status_code == 200
        body = resp.json()
        url = body["data"][0]["url"]
        assert "/v1/images/" in url and "/content" in url
        assert gen.last_params is not None
        assert isinstance(gen.last_params.image_reference, list)
        assert gen.last_params.image_reference[0].format == "bytes"
        assert isinstance(gen.last_params.image_reference[0].content, bytes)

        path = url.split("//", 1)[-1].split("/", 1)[1]
        content = client.get("/" + path)
        assert content.status_code == 200
        assert content.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert content.headers["content-type"] == "image/png"

    def test_image_edit_server_timing_has_total(self, tmp_path, monkeypatch):
        """The edit route reports ``total`` using the shared adjusted clock."""
        client, _ = self._client(tmp_path, monkeypatch)
        _set_deterministic_server_clock(monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "timing",
                "image": _b64_white_png_1x1(),
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 200
        assert _server_timing_ms(resp.headers, "generation") == 1250.0
        assert _server_timing_ms(resp.headers, "denoise") == 750.0
        assert _server_timing_ms(resp.headers, "total") == 5000.0

    def test_image_edit_response_format_path_returns_on_disk_path(self, tmp_path, monkeypatch):
        """``response_format='path'`` returns the server-side output path
        instead of a fetchable URL, matching ``/v1/images/generations``."""
        client, _ = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image": _b64_white_png_1x1(),
                "response_format": "path",
            },
        )

        assert resp.status_code == 200
        item = resp.json()["data"][0]
        assert item["url"] is None
        assert item["path"].startswith(str(tmp_path))
        assert os.path.exists(item["path"])

    def test_image_edit_response_format_path_rejected_when_disabled(self, tmp_path, monkeypatch):
        """``TRTLLM_MEDIA_DISABLE_PATH_RESPONSE=1`` gates the edit route too,
        so the path transport cannot leak server-side paths on shared
        deployments."""
        client, _ = self._client(tmp_path, monkeypatch)
        monkeypatch.setenv("TRTLLM_MEDIA_DISABLE_PATH_RESPONSE", "1")

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image": _b64_white_png_1x1(),
                "response_format": "path",
            },
        )

        assert resp.status_code == 400
        body = resp.json()
        _assert_llm_envelope(body, code=400)
        assert "path" in body["message"] and "disabled" in body["message"]

    def test_image_edit_rejects_json_array_body(self, tmp_path, monkeypatch):
        """Non-object JSON bodies are client errors, not server errors."""
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            content=json.dumps(
                [
                    {
                        "prompt": "split layers",
                        "image": _b64_white_png_1x1(),
                    }
                ]
            ),
            headers={"content-type": "application/json"},
        )

        assert resp.status_code == 400
        assert "must be an object" in resp.json()["message"]
        assert gen.last_params is None

    def test_image_edit_rejects_file_extra_params(self, tmp_path, monkeypatch):
        """Multipart extra_params must be a JSON string field."""
        client, gen = self._client(tmp_path, monkeypatch)

        image_bytes = BytesIO(base64.b64decode(_b64_white_png_1x1()))
        resp = client.post(
            "/v1/images/edits",
            data={
                "prompt": "split layers",
                "response_format": "b64_json",
            },
            files={
                "image": ("input.png", image_bytes, "image/png"),
                "extra_params": ("extra.json", b"{}", "application/json"),
            },
        )

        assert resp.status_code == 400
        assert "extra_params" in resp.json()["message"]
        assert gen.last_params is None

    @pytest.mark.parametrize(
        ("extra_fields", "expected_message"),
        [
            ({"image": []}, "image"),
            ({"image_reference": []}, "image_reference"),
            ({}, "exactly one of 'image' or 'image_reference'"),
            (
                {
                    "image": _b64_white_png_1x1(),
                    "image_reference": {"content": _b64_white_png_1x1(), "format": "base64"},
                },
                "exactly one of 'image' or 'image_reference'",
            ),
        ],
        ids=["empty-image", "empty-image-reference", "missing-both", "both-set"],
    )
    def test_image_edit_rejects_invalid_input_image_selection(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        extra_fields: dict[str, Any],
        expected_message: str,
    ) -> None:
        """Missing, empty, or dual input image fields fail request validation."""
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                **extra_fields,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422, message_contains=expected_message)
        assert gen.last_params is None
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "source",
        ["image-base64", "image_reference-base64", "image_reference-path"],
    )
    def test_image_edit_rejects_non_image_input(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        source: str,
    ) -> None:
        """Image-edit bytes must be a valid PNG/JPEG image for every input form."""
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        client, gen = self._client(output_dir, monkeypatch)
        encoded = base64.b64encode(b"not an image").decode("utf-8")
        if source == "image-base64":
            input_fields: dict[str, Any] = {"image": encoded}
        elif source == "image_reference-base64":
            input_fields = {"image_reference": {"content": encoded, "format": "base64"}}
        else:
            input_dir = tmp_path / "in"
            input_dir.mkdir()
            bad_file = input_dir / "bad.bin"
            bad_file.write_bytes(b"not an image")
            monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(input_dir))
            input_fields = {"image_reference": {"content": str(bad_file), "format": "path"}}

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                **input_fields,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400
        _assert_llm_envelope(
            resp.json(),
            code=400,
            message_contains="image edit input is not a PNG/JPEG image",
        )
        assert gen.last_params is None
        assert list(output_dir.iterdir()) == []

    def test_image_edit_rejects_non_image_upload_input(self, tmp_path, monkeypatch):
        """Multipart image-edit bytes are sniffed before materialization."""
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            data={
                "prompt": "split layers",
                "response_format": "b64_json",
            },
            files={"image": ("input.png", BytesIO(b"not an image"), "image/png")},
        )

        assert resp.status_code == 400
        _assert_llm_envelope(
            resp.json(),
            code=400,
            message_contains="image edit input is not a PNG/JPEG image",
        )
        assert gen.last_params is None
        assert list(tmp_path.iterdir()) == []

    def test_image_edit_rejects_mask_with_clear_error(self, tmp_path, monkeypatch):
        """Mask is OpenAI-shaped but not implemented by TRTLLM image edit yet."""
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image": _b64_white_png_1x1(),
                "mask": _b64_white_png_1x1(),
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400
        assert "mask input is not supported" in resp.json()["message"]
        assert gen.last_params is None

    @pytest.mark.parametrize("field", ["image", "image_reference"])
    def test_image_edit_rejects_too_many_input_images(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
    ) -> None:
        """Input image count is capped before files are materialized."""
        client, gen = self._client(tmp_path, monkeypatch)
        item: Any = _b64_white_png_1x1()
        if field == "image_reference":
            item = {"content": item, "format": "base64"}

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                field: [item] * 17,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400
        assert "at most 16 input images" in resp.json()["message"]
        assert gen.last_params is None
        assert list(tmp_path.iterdir()) == []

    def test_image_edit_allows_max_input_images_without_output_fanout(self, tmp_path, monkeypatch):
        """Multiple edit inputs are joint conditioning, not output fan-out."""
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image": [_b64_white_png_1x1()] * 16,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 200
        assert gen.last_params is not None
        assert isinstance(gen.last_params.image_reference, list)
        assert len(gen.last_params.image_reference) == 16
        assert len(resp.json()["data"]) == 1
        assert list(tmp_path.iterdir()) == []

    def test_image_edit_rejects_excessive_output_fanout(self, tmp_path, monkeypatch):
        """Layered output fan-out is capped before files are materialized."""
        from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema

        client, gen = self._client(
            tmp_path,
            monkeypatch,
            extra_param_specs={
                "layers": ExtraParamSchema(type="int", default=4, range=(1, 16)),
            },
        )

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image": _b64_white_png_1x1(),
                "n": 5,
                "extra_params": {"layers": 16},
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400
        assert "at most 64 output images" in resp.json()["message"]
        assert gen.last_params is None
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("image", "A" * 13),
            ("image_reference", {"content": "A" * 13, "format": "base64"}),
            (
                "image_reference",
                {"content": f"data:image/png;base64,{'A' * 13}", "format": "base64"},
            ),
        ],
        ids=["image", "image_reference-raw", "image_reference-data-uri"],
    )
    def test_image_edit_rejects_oversized_base64_image_before_decode(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        field: str,
        value: Any,
    ) -> None:
        """Base64 image size is capped before allocating decoded bytes."""
        from tensorrt_llm.serve.api.visual_gen import utils as visual_gen_utils

        client, gen = self._client(tmp_path, monkeypatch)
        monkeypatch.setattr(visual_gen_utils, "IMAGE_EDIT_MAX_IMAGE_BYTES", 8)
        monkeypatch.setattr(
            visual_gen_utils.base64,
            "b64decode",
            (lambda *args, **kwargs: pytest.fail("oversized payload was decoded")),
        )

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                field: value,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400
        assert "per-image byte limit" in resp.json()["message"]
        assert gen.last_params is None
        assert list(tmp_path.iterdir()) == []

    def test_image_edit_cleans_inputs_when_generation_fails(self, tmp_path, monkeypatch):
        """Temporary edit inputs are removed even when generation raises."""
        client, gen = self._client(
            tmp_path,
            monkeypatch,
            should_fail=True,
        )

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image": _b64_white_png_1x1(),
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 500
        assert gen.last_params is not None
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "image_value",
        [
            "/tmp/server-local-image.png",
            "file:///tmp/server-local-image.png",
            "https://example.com/server-local-image.png",
        ],
    )
    def test_image_edit_rejects_json_path_or_url_image(self, tmp_path, monkeypatch, image_value):
        """Serving image-edit input strings must be base64, not server paths or URLs."""
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image": image_value,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400
        assert gen.last_params is None

    @pytest.mark.parametrize("reference_kind", ["path", "base64", "data-uri"])
    def test_image_edit_reference_reaches_the_engine_as_its_bytes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        reference_kind: str,
    ) -> None:
        """Each supported ``image_reference`` form resolves to bytes and preserves role."""
        from tensorrt_llm.serve.api.visual_gen.protocol import ImageEditRequest
        from tensorrt_llm.serve.api.visual_gen.utils import request_reads_files

        png = _write_reference_png(tmp_path)
        raw_b64 = base64.b64encode(png.read_bytes()).decode("utf-8")
        ref_item = {
            "path": {"content": str(png), "format": "path", "role": "reference"},
            "base64": {"content": raw_b64, "format": "base64", "role": "reference"},
            "data-uri": {
                "content": f"data:image/png;base64,{raw_b64}",
                "format": "base64",
                "role": "reference",
            },
        }[reference_kind]
        assert request_reads_files(
            ImageEditRequest(prompt="split layers", image_reference=ref_item)
        ) is (reference_kind == "path")
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image_reference": ref_item,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 200, resp.text
        assert gen.last_route_params is not None
        assert gen.last_route_params.image_reference is not None
        assert gen.last_route_params.image_reference[0].format == "bytes"
        assert gen.last_route_params.image_reference[0].role == "reference"
        assert gen.last_ref_bytes["image_reference"] == [png.read_bytes()]

    def test_image_edit_rejects_non_base64_data_uri_reference(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``image_reference`` data URIs must declare ``;base64``."""
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image_reference": {"content": "data:image/png,abc", "format": "base64"},
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400, resp.text
        assert "only base64 data: URIs" in resp.json()["message"]
        assert gen.last_params is None

    @pytest.mark.parametrize("with_path_prefix", [False, True], ids=["single-url", "path-then-url"])
    def test_image_edit_rejects_url_image_reference_before_io(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        with_path_prefix: bool,
    ) -> None:
        """``format='url'`` is rejected with HTTP 400 without fetching URLs or reading paths."""
        from tensorrt_llm.serve.api.visual_gen import utils as visual_gen_utils
        from tensorrt_llm.serve.api.visual_gen.protocol import ImageEditRequest

        png = _write_reference_png(tmp_path)
        url_item = {"content": "https://example.com/ref.png", "format": "url"}
        image_ref: Any = (
            [{"content": str(png), "format": "path"}, url_item] if with_path_prefix else url_item
        )
        if not with_path_prefix:
            assert (
                visual_gen_utils.request_reads_files(
                    ImageEditRequest(prompt="split layers", image_reference=url_item)
                )
                is False
            )
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
        monkeypatch.setattr(
            "tensorrt_llm.visual_gen.params._safe_request_get",
            lambda *args, **kwargs: pytest.fail("URL fetch must not run for image edits"),
        )
        monkeypatch.setattr(
            visual_gen_utils,
            "read_allowed_local_media",
            lambda *args, **kwargs: pytest.fail("path read must not run when url is present"),
        )
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image_reference": image_ref,
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400, resp.text
        assert "format='url'" in resp.json()["message"]
        assert gen.last_params is None

    def test_image_edit_path_reference_is_refused_without_an_input_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", raising=False)
        client, gen = self._client(tmp_path, monkeypatch)

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image_reference": {
                    "content": str(_write_reference_png(tmp_path)),
                    "format": "path",
                },
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400, resp.text
        assert "Local media paths are not accepted" in resp.json()["message"]
        assert gen.last_params is None

    def test_image_edit_path_reference_enforces_byte_limits(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Path references enforce both the per-image cap (before reading) and total cap."""
        from tensorrt_llm.inputs import media_io
        from tensorrt_llm.serve.api.visual_gen import utils as visual_gen_utils

        png = _write_reference_png(tmp_path)
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
        client, gen = self._client(tmp_path, monkeypatch)
        path_item = {"content": str(png), "format": "path"}

        with monkeypatch.context() as ctx:
            ctx.setattr(visual_gen_utils, "IMAGE_EDIT_MAX_IMAGE_BYTES", 8)
            ctx.setattr(
                media_io,
                "_read_open_media",
                lambda *args, **kwargs: pytest.fail("oversized path file was read"),
            )
            resp = client.post(
                "/v1/images/edits",
                json={
                    "prompt": "split layers",
                    "image_reference": path_item,
                    "response_format": "b64_json",
                },
            )
        assert resp.status_code == 400, resp.text
        assert "maximum allowed size of 8 bytes" in resp.json()["message"]
        assert gen.last_params is None

        monkeypatch.setattr(
            visual_gen_utils, "IMAGE_EDIT_MAX_TOTAL_IMAGE_BYTES", 2 * png.stat().st_size - 1
        )
        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image_reference": [path_item, path_item],
                "response_format": "b64_json",
            },
        )
        assert resp.status_code == 400, resp.text
        assert "total byte limit" in resp.json()["message"]
        assert gen.last_params is None

    def test_image_edit_rejects_excess_refs_against_pipeline_slot_spec_before_reading(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pipeline ``ref_slot_specs`` caps reject excess edit images before disk reads."""
        from tensorrt_llm._torch.visual_gen.pipeline import RefSlotSpec, RoleSpec
        from tensorrt_llm.serve.api.visual_gen import utils as visual_gen_utils

        png = _write_reference_png(tmp_path)
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
        monkeypatch.setattr(
            visual_gen_utils,
            "read_allowed_local_media",
            lambda *args, **kwargs: pytest.fail("path read must not run past slot max"),
        )
        client, gen = self._client(
            tmp_path,
            monkeypatch,
            ref_slot_specs={
                "image_reference": RefSlotSpec(
                    modality="image", roles=[RoleSpec(role="reference", min=1, max=1)]
                ),
            },
        )
        path_item = {"content": str(png), "format": "path"}

        resp = client.post(
            "/v1/images/edits",
            json={
                "prompt": "split layers",
                "image_reference": [path_item, path_item],
                "response_format": "b64_json",
            },
        )

        assert resp.status_code == 400, resp.text
        assert "accepts at most 1 references, got 2" in resp.json()["message"]
        assert gen.last_params is None

    async def _probe_health_during_edit(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        gen: MockVisualGen,
        reached: threading.Event,
        release: threading.Event,
        still_pending: Callable[[asyncio.Task[httpx.Response]], bool],
        reach_failure_msg: str,
    ) -> tuple[httpx.Response, httpx.Response, bool]:
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        client = _create_async_client(gen, model_name=gen._model)
        try:
            edit_task = asyncio.create_task(
                client.post(
                    "/v1/images/edits",
                    json={
                        "prompt": "split layers",
                        "image": _b64_white_png_1x1(),
                        "response_format": "b64_json",
                    },
                )
            )
            try:
                assert await asyncio.to_thread(reached.wait, 5), reach_failure_msg
                health = await asyncio.wait_for(client.get("/health"), timeout=5)
                answered_while_pending = still_pending(edit_task)
            finally:
                release.set()
                resp = await edit_task
        finally:
            await client.aclose()
        return health, resp, answered_while_pending

    @pytest.mark.threadleak(enabled=False)  # generate_async runs on a worker thread
    @pytest.mark.asyncio
    async def test_image_edit_does_not_block_the_event_loop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """While an edit generates, the loop still answers other requests.

        The handler must submit the edit off the event loop and await the
        handle, as image generation does; calling the blocking ``generate()``
        on the loop would serialize every other request of the process
        (``/health``, video polling, other edits) behind the running edit.
        """
        gen = self._generator()
        entered = threading.Event()
        release = threading.Event()
        returned = threading.Event()
        original = gen.generate_async

        def _blocking_generate_async(
            inputs: str | None = None, params: VisualGenParams | None = None
        ) -> MockVisualGenResult:
            entered.set()
            try:
                # Models a long generation; self-releases so a failure cannot
                # hang the test. 5 s stalls the loop long enough for /health
                # to observe the block without slowing the passing path.
                release.wait(timeout=5)
                return original(inputs=inputs, params=params)
            finally:
                returned.set()

        monkeypatch.setattr(gen, "generate_async", _blocking_generate_async)
        health, resp, answered_while_generating = await self._probe_health_during_edit(
            tmp_path,
            monkeypatch,
            gen,
            entered,
            release,
            lambda _edit_task: not returned.is_set(),
            "the edit request never reached generate_async",
        )

        assert health.status_code == 200
        assert resp.status_code == 200
        assert answered_while_generating, (
            "GET /health was answered only after the image edit's generation "
            "returned: openai_image_edit blocks the event loop. Submit with "
            "await asyncio.to_thread(self.generator.generate_async, ...) and "
            "await handle.aresult(), as openai_image_generation does."
        )

    @pytest.mark.threadleak(enabled=False)  # the gated result waits on a worker thread
    @pytest.mark.asyncio
    async def test_image_edit_waits_for_its_result_without_blocking_the_event_loop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """While an edit waits for its result, the loop still answers other requests.

        Submission returns at once here, and the handle resolves only after
        ``/health`` has been answered. A handler that waits with the blocking
        ``handle.result()`` (or ``generate()``) on the loop holds the loop
        until that wait gives up, so ``/health`` is answered only afterwards.
        """
        gen = self._generator()
        waiting = threading.Event()
        health_answered = threading.Event()
        resolved = threading.Event()
        original = gen.generate_async

        class _GatedResult:
            """Result handle whose generation finishes once ``/health`` has answered."""

            def __init__(self, inner: MockVisualGenResult) -> None:
                self.request_id = inner.request_id
                self._inner = inner

            def __await__(self) -> Generator[object, None, VisualGenOutput]:
                return self.aresult().__await__()

            async def aresult(self, timeout: float | None = None) -> VisualGenOutput:
                waiting.set()
                try:
                    await asyncio.to_thread(health_answered.wait, 5)
                    return await self._inner.aresult()
                finally:
                    resolved.set()

            def result(self, timeout: float | None = None) -> VisualGenOutput:
                waiting.set()
                try:
                    # Self-releases so a handler that blocks the loop here
                    # cannot hang the test.
                    health_answered.wait(5)
                    return self._inner.result()
                finally:
                    resolved.set()

        def _gated_generate_async(
            inputs: str | None = None, params: VisualGenParams | None = None
        ) -> _GatedResult:
            return _GatedResult(original(inputs=inputs, params=params))

        monkeypatch.setattr(gen, "generate_async", _gated_generate_async)
        health, resp, answered_while_waiting = await self._probe_health_during_edit(
            tmp_path,
            monkeypatch,
            gen,
            waiting,
            health_answered,
            lambda edit_task: not resolved.is_set() and not edit_task.done(),
            "the edit request never waited for its generation result",
        )

        assert health.status_code == 200
        assert resp.status_code == 200
        assert answered_while_waiting, (
            "GET /health was answered only after the image edit's result "
            "resolved: openai_image_edit waits for generation on the event "
            "loop. Await handle.aresult() instead of calling handle.result()."
        )

    @pytest.mark.threadleak(enabled=False)  # edit submission uses a worker thread
    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancel_at", ["submit", "aresult", "timeout", None])
    @pytest.mark.parametrize("fails", [False, True], ids=["success", "result-error"])
    async def test_image_edit_consumes_result_after_cancellation(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        cancel_at: Literal["submit", "aresult", "timeout"] | None,
        fails: bool,
    ) -> None:
        """A cancelled edit still owns its submission and eventual result.

        Only weak references escape the pending result: forcing GC while it
        waits also checks that the server retains the generation task. Both a
        late output and a late failure must be consumed without an unobserved
        task exception, and the completed task must not stay on the server.
        """
        gen = self._generator(should_fail=fails)
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        entered = threading.Event()
        release_submit = threading.Event()
        waiting = asyncio.Event()
        consumed = asyncio.Event()
        futures: list[weakref.ReferenceType[asyncio.Future[None]]] = []
        tasks: list[weakref.ReferenceType[asyncio.Task[VisualGenOutput]]] = []
        original = gen.generate_async

        class _PendingResult:
            def __init__(self, inner: MockVisualGenResult) -> None:
                self._inner = inner

            async def aresult(self, timeout: float | None = None) -> VisualGenOutput:
                future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
                task = asyncio.current_task()
                assert task is not None
                futures.append(weakref.ref(future))
                tasks.append(weakref.ref(task))
                waiting.set()
                await future
                consumed.set()
                return await self._inner.aresult(timeout=timeout)

        def _submit(
            inputs: str | None = None, params: VisualGenParams | None = None
        ) -> _PendingResult:
            entered.set()
            if cancel_at == "submit":
                assert release_submit.wait(5), "submission gate was never released"
            return _PendingResult(original(inputs=inputs, params=params))

        monkeypatch.setattr(gen, "generate_async", _submit)
        loop = asyncio.get_running_loop()
        previous_handler = loop.get_exception_handler()
        unobserved: list[dict[str, object]] = []

        def _exception_handler(
            _loop: asyncio.AbstractEventLoop, context: dict[str, object]
        ) -> None:
            unobserved.append(context)

        loop.set_exception_handler(_exception_handler)
        client = _create_async_client(gen, model_name="Qwen/Qwen-Image-Layered")
        request_task = asyncio.create_task(
            client.post(
                "/v1/images/edits",
                json={
                    "prompt": "split layers",
                    "image": _b64_white_png_1x1(),
                    "response_format": "b64_json",
                },
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            if cancel_at != "submit":
                await asyncio.wait_for(waiting.wait(), 5)
            if cancel_at == "timeout":
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(request_task, timeout=0.01)
            elif cancel_at is not None:
                request_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(request_task, 5)
            release_submit.set()
            await asyncio.wait_for(waiting.wait(), 5)
            gc.collect()
            future = futures[0]()
            assert future is not None and not future.cancelled(), (
                "cancelling the edit lost or cancelled its result waiter"
            )
            future.set_result(None)
            del future
            await asyncio.wait_for(consumed.wait(), 5)
            if cancel_at is None:
                response = await asyncio.wait_for(request_task, 5)
                assert response.status_code == (500 if fails else 200)
            # Flush the task's completion callbacks before checking lifetime.
            for _ in range(3):
                await asyncio.sleep(0)
            gc.collect()
            generation_task = tasks[0]()
            if cancel_at is not None:
                assert generation_task is None, "server retained a completed edit task"
            del generation_task
            assert not unobserved, unobserved
        finally:
            release_submit.set()
            for reference in futures:
                future = reference()
                if future is not None and not future.done():
                    future.set_result(None)
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)
            await client.aclose()
            loop.set_exception_handler(previous_handler)

    @pytest.mark.threadleak(enabled=False)  # finite off-loop submit and fake executor
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "case",
        [
            "cancelled-aresult",
            "cancelled-delayed-unwind",
            "normal",
            "no-edits",
            "finite-submit",
            "finite-submit-failure",
        ],
    )
    async def test_image_edit_lifespan_settles_owned_tasks(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        case: Literal[
            "cancelled-aresult",
            "cancelled-delayed-unwind",
            "normal",
            "no-edits",
            "finite-submit",
            "finite-submit-failure",
        ],
    ) -> None:
        """Lifespan settles the edit owner before closing its result loop."""
        from tensorrt_llm._torch.visual_gen.executor import DiffusionRemoteClient, DiffusionResponse
        from tensorrt_llm._torch.visual_gen.output import PipelineOutput
        from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

        class _DelayedUnwindEvent:
            def __init__(self, inner: asyncio.Event) -> None:
                self._inner = inner
                self.cancel_armed = threading.Event()
                self.unwind_entered = threading.Event()
                self.release_unwind = asyncio.Event()
                self.unwound = False

            def set(self) -> None:
                self._inner.set()

            def clear(self) -> None:
                self._inner.clear()

            async def wait(self) -> bool:
                try:
                    return await self._inner.wait()
                except asyncio.CancelledError:
                    if self.cancel_armed.is_set():
                        self.unwind_entered.set()
                        await self.release_unwind.wait()
                        self.unwound = True
                    raise

        class _ResultExecutor(DiffusionRemoteClient):
            def __init__(self, delayed_unwind: bool = False) -> None:
                self._event_loop = asyncio.new_event_loop()
                self._stop = threading.Event()
                self._ready = threading.Event()
                self.waiting = threading.Event()
                self._delayed_unwind = delayed_unwind
                self.completed_responses: dict[int, DiffusionResponse] = {}
                self._worker_failure = None
                self._active_response_waiters = {}
                self._waiter_exit_callbacks = {}
                self._deferred_exit_callbacks = []
                self.waiters: list[weakref.ReferenceType[asyncio.Task]] = []
                self.response: DiffusionResponse | None = None
                self.pending_at_close = -1
                self.thread = threading.Thread(target=self._run, daemon=True)
                self.thread.start()
                assert self._ready.wait(5)

            async def _serve(self) -> None:
                base_event = asyncio.Event()
                self.response_event = (
                    _DelayedUnwindEvent(base_event) if self._delayed_unwind else base_event
                )
                self.lock = asyncio.Lock()
                self._ready.set()
                while not self._stop.is_set():
                    # Match the executor's poll cadence, not a cancellation ack.
                    await asyncio.sleep(0.001)

            def _run(self) -> None:
                asyncio.set_event_loop(self._event_loop)
                try:
                    self._event_loop.run_until_complete(self._serve())
                finally:
                    self.pending_at_close = sum(
                        (waiter := ref()) is not None and not waiter.done() for ref in self.waiters
                    )
                    self._cleanup_response_waiters()
                    self._event_loop.close()

            async def await_responses(
                self, request_id: int, timeout: float | None = None
            ) -> DiffusionResponse:
                task = asyncio.current_task()
                assert task is not None
                self.waiters.append(weakref.ref(task))
                self.waiting.set()
                return await super().await_responses(request_id, timeout=timeout)

            def publish_response(self) -> None:
                assert self.response is not None
                self.completed_responses[self.response.request_id] = self.response
                self.response_event.set()

            def shutdown(self) -> None:
                if isinstance(self.response_event, _DelayedUnwindEvent):
                    try:
                        self._event_loop.call_soon_threadsafe(
                            self.response_event.release_unwind.set
                        )
                    except RuntimeError:
                        pass
                self._stop.set()
                self.thread.join(5)
                assert not self.thread.is_alive()

        gen = self._generator()
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        if case == "cancelled-delayed-unwind":
            monkeypatch.setattr("tensorrt_llm._torch.visual_gen.executor.AWAIT_TIMEOUT", 60.0)
        executor = _ResultExecutor(delayed_unwind=case == "cancelled-delayed-unwind")
        submit_entered = threading.Event()
        submit_finished = threading.Event()
        release_submit = threading.Event()
        finite_submit = case in {"finite-submit", "finite-submit-failure"}
        errors: list[str] = []
        monkeypatch.setattr(
            "tensorrt_llm.serve.api.visual_gen.serving_images.logger.error", errors.append
        )
        original = gen.generate_async

        def _submit(
            inputs: str | None = None, params: VisualGenParams | None = None
        ) -> VisualGenResult:
            submit_entered.set()
            try:
                if finite_submit:
                    assert release_submit.wait(5), "submission gate was never released"
                if case == "finite-submit-failure":
                    raise ValueError("synthetic submission failure")
                inner = original(inputs=inputs, params=params)
                executor.response = DiffusionResponse(
                    request_id=inner.request_id,
                    output=PipelineOutput(image=inner.result().image),
                )
                return VisualGenResult(inner.request_id, executor)
            finally:
                submit_finished.set()

        monkeypatch.setattr(gen, "generate_async", _submit)
        server, client = _create_async_server(gen, model_name="Qwen/Qwen-Image-Layered")
        edits_at_generator_shutdown: list[int] = []
        cleanup_entered = asyncio.Event()
        images = server.app.state.visual_gen_serving_images
        cleanup = images._shutdown_image_edit_tasks

        async def _observe_cleanup() -> None:
            cleanup_entered.set()
            await cleanup()

        monkeypatch.setattr(images, "_shutdown_image_edit_tasks", _observe_cleanup)

        def _shutdown() -> None:
            if case != "no-edits":
                assert submit_finished.is_set(), "executor released before submission settled"
            assert not images._image_edit_submissions
            edits_at_generator_shutdown.append(len(images._image_edit_tasks))
            executor.shutdown()

        monkeypatch.setattr(gen, "shutdown", _shutdown)
        request_task: asyncio.Task[httpx.Response] | None = None
        exit_task: asyncio.Task[bool | None] | None = None
        lifespan = server.app.router.lifespan_context(server.app)
        entered = False
        exited = False
        try:
            await lifespan.__aenter__()
            entered = True
            if case != "no-edits":
                request_task = asyncio.create_task(
                    client.post(
                        "/v1/images/edits",
                        json={
                            "prompt": "split layers",
                            "image": _b64_white_png_1x1(),
                            "response_format": "b64_json",
                        },
                    )
                )
                assert await asyncio.to_thread(submit_entered.wait, 5)
                if not finite_submit:
                    assert await asyncio.to_thread(executor.waiting.wait, 5)
                if case == "normal":
                    executor._event_loop.call_soon_threadsafe(executor.publish_response)
                    assert (await asyncio.wait_for(request_task, 5)).status_code == 200
                else:
                    if case == "cancelled-delayed-unwind":
                        assert isinstance(executor.response_event, _DelayedUnwindEvent)
                        executor.response_event.cancel_armed.set()
                    request_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(request_task, 5)
            exit_task = asyncio.create_task(lifespan.__aexit__(None, None, None))
            if case == "cancelled-delayed-unwind":
                assert isinstance(executor.response_event, _DelayedUnwindEvent)
                await asyncio.wait_for(cleanup_entered.wait(), 5)
                assert await asyncio.to_thread(executor.response_event.unwind_entered.wait, 5)
                await asyncio.sleep(0.02)
                assert not exit_task.done()
                assert not edits_at_generator_shutdown
                assert not executor.response_event.unwound
                executor._event_loop.call_soon_threadsafe(
                    executor.response_event.release_unwind.set
                )
            if finite_submit:
                await asyncio.wait_for(cleanup_entered.wait(), 5)
                await asyncio.sleep(0)
                assert not exit_task.done()
                assert not edits_at_generator_shutdown
                assert not submit_finished.is_set()
                release_submit.set()
            await asyncio.wait_for(exit_task, 5)
            exited = True
            assert edits_at_generator_shutdown == [0]
            assert not images._image_edit_tasks
            assert not images._image_edit_submissions
            assert executor.pending_at_close == 0
            if case == "cancelled-delayed-unwind":
                assert isinstance(executor.response_event, _DelayedUnwindEvent)
                assert executor.response_event.unwound
            if case == "finite-submit-failure":
                assert any("synthetic submission failure" in message for message in errors), errors
        finally:
            release_submit.set()
            if isinstance(executor.response_event, _DelayedUnwindEvent):
                try:
                    executor._event_loop.call_soon_threadsafe(
                        executor.response_event.release_unwind.set
                    )
                except RuntimeError:
                    pass
            try:
                if entered and not exited:
                    if exit_task is None:
                        exit_task = asyncio.create_task(lifespan.__aexit__(None, None, None))
                    await asyncio.wait_for(exit_task, 5)
            finally:
                try:
                    if request_task is not None:
                        if not request_task.done():
                            request_task.cancel()
                        await asyncio.gather(request_task, return_exceptions=True)
                    if submit_entered.is_set():
                        assert await asyncio.to_thread(submit_finished.wait, 5)
                finally:
                    try:
                        executor.shutdown()
                    finally:
                        await client.aclose()

    @pytest.mark.cpu_only
    @pytest.mark.threadleak(enabled=False)  # fake executor thread stalls until finally
    @pytest.mark.asyncio
    async def test_image_edit_shutdown_warns_and_cancels_stalled_waiter(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Shutdown logs a warning and cancels a task whose executor loop stopped polling."""
        from tensorrt_llm._torch.visual_gen.executor import DiffusionRemoteClient, DiffusionResponse
        from tensorrt_llm._torch.visual_gen.output import PipelineOutput
        from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

        class _StallingResultExecutor(DiffusionRemoteClient):
            def __init__(self) -> None:
                self._event_loop = asyncio.new_event_loop()
                self._stop = threading.Event()
                self._ready = threading.Event()
                self.waiting = threading.Event()
                self.stalled = threading.Event()
                self.release_stall = threading.Event()
                self.completed_responses: dict[int, DiffusionResponse] = {}
                self._worker_failure = None
                self._active_response_waiters = {}
                self._waiter_exit_callbacks = {}
                self._deferred_exit_callbacks = []
                self.response: DiffusionResponse | None = None
                self.thread = threading.Thread(target=self._run, daemon=True)
                self.thread.start()

            async def _serve(self) -> None:
                self.response_event = asyncio.Event()
                self.lock = asyncio.Lock()
                self._ready.set()
                while not self._stop.is_set():
                    if self.waiting.is_set() and not self.release_stall.is_set():
                        # Block the executor loop thread directly so queued
                        # call_soon_threadsafe cancellation callbacks cannot run.
                        self.stalled.set()
                        assert self.release_stall.wait(10), "stall gate was never released"
                    await asyncio.sleep(0.001)

            def _run(self) -> None:
                asyncio.set_event_loop(self._event_loop)
                try:
                    self._event_loop.run_until_complete(self._serve())
                finally:
                    pending = asyncio.all_tasks(self._event_loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        self._event_loop.run_until_complete(
                            asyncio.gather(*pending, return_exceptions=True)
                        )
                    self._flush_waiter_exit_callbacks()
                    self._event_loop.close()

            async def await_responses(
                self, request_id: int, timeout: float | None = None
            ) -> DiffusionResponse:
                self.waiting.set()
                return await super().await_responses(request_id, timeout=timeout)

            def shutdown(self) -> None:
                self.release_stall.set()
                self._stop.set()
                self.thread.join(5)
                assert not self.thread.is_alive()

        gen = self._generator()
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        executor = _StallingResultExecutor()
        try:
            assert await asyncio.to_thread(executor._ready.wait, 5)
            warnings: list[str] = []
            monkeypatch.setattr(
                "tensorrt_llm.serve.api.visual_gen.serving_images.logger.warning",
                warnings.append,
            )
            original = gen.generate_async

            def _submit(
                inputs: str | None = None, params: VisualGenParams | None = None
            ) -> VisualGenResult:
                inner = original(inputs=inputs, params=params)
                executor.response = DiffusionResponse(
                    request_id=inner.request_id,
                    output=PipelineOutput(image=inner.result().image),
                )
                return VisualGenResult(inner.request_id, executor)

            monkeypatch.setattr(gen, "generate_async", _submit)
            with _build_visual_gen_server(gen, model_name="Qwen/Qwen-Image-Layered") as server:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=server.app), base_url="http://testserver"
                ) as client:
                    images = server.app.state.visual_gen_serving_images
                    request_task: asyncio.Task[httpx.Response] | None = None
                    try:
                        request_task = asyncio.create_task(
                            client.post(
                                "/v1/images/edits",
                                json={
                                    "prompt": "split layers",
                                    "image": _b64_white_png_1x1(),
                                    "response_format": "b64_json",
                                },
                            )
                        )
                        assert await asyncio.to_thread(executor.waiting.wait, 5)
                        assert await asyncio.to_thread(executor.stalled.wait, 5)
                        (gen_task,) = tuple(images._image_edit_tasks)

                        await asyncio.wait_for(images._shutdown_image_edit_tasks(), 5)
                        await asyncio.wait_for(
                            asyncio.gather(gen_task, return_exceptions=True),
                            5,
                        )

                        assert any(
                            "still pending at shutdown" in message for message in warnings
                        ), warnings
                        assert gen_task.cancelled()
                        assert not images._image_edit_tasks
                    finally:
                        executor.release_stall.set()
                        if request_task is not None:
                            if not request_task.done():
                                request_task.cancel()
                            await asyncio.gather(request_task, return_exceptions=True)
                        if images._image_edit_submissions or images._image_edit_tasks:
                            await asyncio.wait_for(images._shutdown_image_edit_tasks(), 5)
        finally:
            executor.release_stall.set()
            executor.shutdown()


# =========================================================================
# _normalize_image_output helper (NVBug 6064029)
# =========================================================================


class TestNormalizeImageOutput:
    """Coverage for the helper added by the NVBug 6064029 fix."""

    def test_list_input_passthrough(self):
        t1 = _make_dummy_image_tensor()
        t2 = _make_dummy_image_tensor()
        out = _normalize_image_output([t1, t2])
        assert len(out) == 2
        assert out[0] is t1 and out[1] is t2

    def test_3d_tensor_wrapped_as_single(self):
        t = _make_dummy_image_tensor()  # (H, W, C)
        assert t.dim() == 3
        out = _normalize_image_output(t)
        assert len(out) == 1 and out[0] is t

    def test_4d_batch_tensor_expanded(self):
        batch = torch.stack([_make_dummy_image_tensor() for _ in range(3)])
        assert batch.dim() == 4 and batch.shape[0] == 3
        out = _normalize_image_output(batch)
        assert len(out) == 3
        for i in range(3):
            assert torch.equal(out[i], batch[i])


# =========================================================================
# POST /v1/videos/sync  (synchronous)
# =========================================================================


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVideoGenerationSync:
    def test_basic_sync_video_generation(self, video_client):
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "A rocket launching",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "video/mp4"
        _assert_visual_gen_server_timing(resp.headers)

    def test_sync_video_server_timing_has_total(self, video_client, monkeypatch):
        """The sync Server-Timing header carries generation, denoise, and the
        full server time from the shared adjusted clock."""
        _set_deterministic_server_clock(monkeypatch)
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "timing",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "avi",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 200
        assert _server_timing_ms(resp.headers, "generation") == 1250.0
        assert _server_timing_ms(resp.headers, "denoise") == 750.0
        assert _server_timing_ms(resp.headers, "total") == 5000.0
        assert len(resp.content) > 0

    def test_deprecated_generations_alias_routes_to_sync(self, video_client):
        """The pre-rename /v1/videos/generations route is kept as a deprecated
        alias of /v1/videos/sync (upstream back-compat) — same handler, so it
        returns the video bytes rather than 404/405."""
        resp = video_client.post(
            "/v1/videos/generations",
            json={
                "prompt": "A rocket launching",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "video/mp4"
        assert len(resp.content) > 0

    @pytest.mark.parametrize("removed", ["url", "b64_json"])
    def test_removed_response_format_names_replacement(self, video_client, removed):
        """Legacy video response_format values (url/b64_json) are rejected with
        a 422 whose message names the replacement, not the generic
        "Input should be 'file' or 'path'"."""
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "x",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
                "response_format": removed,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
        body = resp.json()
        _assert_llm_envelope(body, code=422, message_contains=removed)
        assert "removed" in body["message"] and "file" in body["message"], body["message"]

    def test_sync_video_generation_with_params(self, video_client):
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "Ocean waves",
                "size": "64x64",
                "seconds": 2.0,
                "fps": 8,
                "num_inference_steps": 10,
                "guidance_scale": 5.0,
                "seed": 42,
                "negative_prompt": "blurry",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 200
        assert len(resp.content) > 0

        params = video_client.mock_gen.last_params
        assert video_client.mock_gen.last_inputs == "Ocean waves"
        assert params.width == 64
        assert params.height == 64
        assert params.num_inference_steps == 10
        assert params.guidance_scale == 5.0
        assert params.seed == 42
        assert params.negative_prompt == "blurry"
        assert params.frame_rate == 8
        assert params.num_frames == int(2.0 * 8)

    def test_sync_video_generation_multipart(self, video_client, tmp_path):
        """Multipart sync request with a real ``image_reference`` file."""
        ref_path = tmp_path / "ref.png"
        Image.new("RGB", (4, 4), (64, 64, 64)).save(str(ref_path))
        with open(ref_path, "rb") as f:
            resp = video_client.post(
                "/v1/videos/sync",
                data={
                    "prompt": "Mountain sunrise",
                    "size": "64x64",
                    "seconds": "1.0",
                    "fps": "8",
                },
                files={"image_reference": ("ref.png", f, "image/png")},
            )
        assert resp.status_code == 200
        assert len(resp.content) > 0

    def test_sync_video_generation_multipart_with_reference(self, video_client, tmp_path):
        # Create a dummy reference image file
        ref_path = tmp_path / "ref.png"
        Image.new("RGB", (4, 4), (128, 128, 128)).save(str(ref_path))

        with open(ref_path, "rb") as f:
            resp = video_client.post(
                "/v1/videos/sync",
                data={
                    "prompt": "Animate this image",
                    "size": "64x64",
                    "seconds": "1.0",
                    "fps": "8",
                },
                files={"image_reference": ("ref.png", f, "image/png")},
            )
        assert resp.status_code == 200
        assert len(resp.content) > 0

        # image_reference reaches the engine as a MediaRef carrying raw bytes.
        params = video_client.mock_gen.last_params
        assert params.image_reference[0].content == ref_path.read_bytes()
        assert params.image_reference[0].format == "bytes"

    def test_sync_video_generation_multipart_with_video_reference(self, video_client):
        """A ``video_reference`` upload reaches the engine byte-identical (V2V) —
        serve never decodes video; the worker demuxes/NVDEC-decodes it. A
        checked-in H.264/MP4 fixture drives the boundary directly.
        """
        payload = _V2V_FIXTURE_MP4.read_bytes()
        with open(_V2V_FIXTURE_MP4, "rb") as f:
            resp = video_client.post(
                "/v1/videos/sync",
                data={
                    "prompt": "Continue the same scene",
                    "size": "64x64",
                    "seconds": "1.0",
                    "fps": "8",
                },
                files={"video_reference": ("ref.mp4", f, "video/mp4")},
            )
        assert resp.status_code == 200
        assert len(resp.content) > 0

        # Video conditioning reaches the engine as raw bytes, byte-identical to
        # the upload, and no image_reference is set.
        params = video_client.mock_gen.last_params
        assert params.image_reference is None
        assert params.video_reference[0].format == "bytes"
        assert video_client.mock_gen.last_ref_bytes["video_reference"] == [payload]

    def test_sync_video_generation_undecodable_reference_400(self, video_client):
        """Content matching no image or video container signature is rejected
        at the boundary."""
        resp = video_client.post(
            "/v1/videos/sync",
            data={"prompt": "x"},
            files={"image_reference": ("doc.txt", BytesIO(b"not media"), "text/plain")},
        )
        assert resp.status_code == 400
        assert "not a recognized image" in resp.text

    def test_sync_video_failure(self, failing_client):
        resp = failing_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "Should fail",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 500

    def test_sync_video_null_output(self, tmp_path):
        """Generator returns VisualGenOutput with video=None."""
        gen = MockVisualGen(video_output=None)
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        client = _create_server(gen)
        resp = client.post(
            "/v1/videos/sync",
            json={"prompt": "null video", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 500
        os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)

    def test_sync_video_capacity_failure_is_503(self, tmp_path, monkeypatch):
        """A valid request the deployment cannot fit is retryable (503).

        The engine signals capacity with ``MemoryError`` — a built-in, so the
        error contract carries no VisualGen-specific exception type — and the
        route must not fold it into the generic 500.
        """
        gen = MockVisualGen(
            generate_error=MemoryError("Out of device memory while preparing generation")
        )
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        client = _create_server(gen)
        resp = client.post(
            "/v1/videos/sync",
            json={"prompt": "big", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 503
        assert "Out of device memory" in resp.text

    def test_sync_video_client_failure_is_400(self, tmp_path, monkeypatch):
        """Engine-side client errors stay 400, distinct from capacity.

        The detail rides in the message — that is what a primitive exception
        type buys instead of a taxonomy — so it must reach the client.
        """
        gen = MockVisualGen(generate_error=ValueError("reference has no decodable frames"))
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        client = _create_server(gen)
        resp = client.post(
            "/v1/videos/sync",
            json={"prompt": "bad ref", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400
        assert "no decodable frames" in resp.text

    def test_sync_video_unsupported_content_type(self, video_client):
        resp = video_client.post(
            "/v1/videos/sync",
            content=b"some raw bytes",
            headers={"content-type": "text/plain"},
        )
        assert resp.status_code == 400

    def test_sync_video_missing_prompt_json(self, video_client):
        """Missing required ``prompt`` surfaces the visual-gen 422 envelope."""
        resp = video_client.post(
            "/v1/videos/sync",
            json={"size": "64x64"},
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422, message_contains="prompt")

    def test_sync_video_missing_prompt_multipart(self, video_client):
        """Multipart body with a missing required field surfaces the
        same LLM envelope as JSON so the wire contract is identical."""
        dummy_file = BytesIO(b"")
        resp = video_client.post(
            "/v1/videos/sync",
            data={"size": "64x64"},
            files={"_dummy": ("dummy", dummy_file, "application/octet-stream")},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422)

    def test_sync_video_multipart_rejects_unknown_field(self, video_client):
        """Strict multipart parsing rejects any form field that is not
        on :class:`VideoGenerationRequest` with the same 422 envelope as
        the JSON path."""
        dummy_file = BytesIO(b"")
        resp = video_client.post(
            "/v1/videos/sync",
            data={
                "prompt": "Strict multipart",
                "size": "64x64",
                "seconds": "1.0",
                "fps": "8",
                "output_format": "mp4",
            },
            files={"_dummy": ("dummy", dummy_file, "application/octet-stream")},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422, message_contains="output_format")

    def test_sync_video_rejects_top_level_n(self, video_client):
        """Sync video has no top-level ``n``; it's rejected with 422."""
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "Batch rockets",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
                "n": 2,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422)


# =========================================================================
# POST /v1/videos  (asynchronous)
# =========================================================================


class TestVideoGenerationAsync:
    def test_async_video_returns_202(self, video_client):
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "A dancing robot",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "queued"
        assert data["object"] == "video"
        assert data["prompt"] == "A dancing robot"
        assert data["id"].startswith("video_")

    def test_async_video_job_metadata_fields(self, video_client):
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "Starry night",
                "size": "64x64",
                "seconds": 2.0,
                "fps": 12,
            },
            headers={"content-type": "application/json"},
        )
        data = resp.json()
        assert "created_at" in data
        assert data["duration"] == 2.0
        assert data["fps"] == 12
        assert data["size"] == "64x64"

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    async def test_async_video_status_transitions_generating_then_postprocessing(
        self, async_video_client, monkeypatch
    ):
        """queued -> generating -> postprocessing -> completed, in order, so
        clients can detect when generation finishes before postprocessing."""
        seen = []
        original_upsert = VIDEO_STORE.upsert

        async def _spy_upsert(video_id, job):
            seen.append(job.status)
            return await original_upsert(video_id, job)

        monkeypatch.setattr(VIDEO_STORE, "upsert", _spy_upsert)

        resp = await async_video_client.post(
            "/v1/videos",
            json={"prompt": "lifecycle", "size": "32x32", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        video_id = resp.json()["id"]

        status = await _adrive_job_to_completion(async_video_client, video_id)
        assert status == "completed"

        assert "generating" in seen and "postprocessing" in seen
        assert seen.index("generating") < seen.index("postprocessing") < seen.index("completed")

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    async def test_async_postprocessing_state_observable_during_encode(
        self, async_video_client, monkeypatch
    ):
        """The encode is offloaded to a thread, so the event loop stays
        responsive and a poll observes ``postprocessing`` while the file is
        written — not just ``generating`` then ``completed``."""
        import threading

        release = threading.Event()
        original_save = VisualGenOutput.save

        def _blocking_save(self, *args, **kwargs):
            # Runs in the executor thread; hold until the test sees the state.
            release.wait(timeout=5)
            return original_save(self, *args, **kwargs)

        monkeypatch.setattr(VisualGenOutput, "save", _blocking_save)

        resp = await async_video_client.post(
            "/v1/videos",
            json={
                "prompt": "observe postprocessing",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "auto",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        video_id = resp.json()["id"]

        observed = None
        deadline = time.time() + 5
        while time.time() < deadline:
            poll = await async_video_client.get(f"/v1/videos/{video_id}")
            observed = poll.json().get("status")
            if observed in ("postprocessing", "completed", "failed"):
                break
            await asyncio.sleep(0.02)
        release.set()  # never leave the encoder blocked
        assert observed == "postprocessing", (
            f"GET never observed 'postprocessing' (saw {observed!r})"
        )

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    async def test_delete_during_encode_leaves_no_output_behind(
        self, async_video_client, tmp_path, monkeypatch
    ):
        """DELETE issued mid-encode leaves nothing on disk.

        Cancelling the task does not stop a callable the executor has already
        started, so the delete has to outwait it: ``output_paths`` is still
        empty at that point and the route's cleanup would find nothing.
        """
        import threading

        entered = threading.Event()
        release = threading.Event()
        wrote = threading.Event()
        original_save = VisualGenOutput.save

        def _blocking_save(self, *args, **kwargs):
            entered.set()
            release.wait(timeout=5)
            try:
                return original_save(self, *args, **kwargs)
            finally:
                wrote.set()

        seen = []
        original_upsert = VIDEO_STORE.upsert

        async def _spy_upsert(video_id, job):
            seen.append(job.status)
            return await original_upsert(video_id, job)

        monkeypatch.setattr(VisualGenOutput, "save", _blocking_save)
        monkeypatch.setattr(VIDEO_STORE, "upsert", _spy_upsert)

        resp = await async_video_client.post(
            "/v1/videos",
            json={
                "prompt": "delete during encode",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "auto",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        video_id = resp.json()["id"]

        # The thread has to be inside the save already: a cancel that lands
        # before the executor picks the callable up writes nothing at all, and
        # the closing assertion would then hold without the cleanup running.
        assert await asyncio.to_thread(entered.wait, 5)

        deleting = asyncio.ensure_future(async_video_client.delete(f"/v1/videos/{video_id}"))
        await asyncio.sleep(0.05)  # let DELETE reach the cancel while the save is held
        release.set()
        assert (await deleting).status_code == 200

        assert await asyncio.to_thread(wrote.wait, 5)
        assert "completed" not in seen  # the delete cancelled the encode
        assert list(tmp_path.glob(f"{video_id}*")) == []

    def test_async_video_multipart(self, video_client, tmp_path):
        """Multipart async request with a real ``image_reference`` file."""
        ref_path = tmp_path / "ref.png"
        Image.new("RGB", (4, 4), (16, 16, 16)).save(str(ref_path))
        with open(ref_path, "rb") as f:
            resp = video_client.post(
                "/v1/videos",
                data={
                    "prompt": "A sunset",
                    "size": "64x64",
                    "seconds": "1.0",
                    "fps": "8",
                },
                files={"image_reference": ("ref.png", f, "image/png")},
            )
        assert resp.status_code == 202

    def test_async_video_rejects_top_level_n(self, video_client):
        """Video has no top-level ``n``; it's rejected with 422 by ``extra=forbid``."""
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "Batch fireworks",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
                "n": 2,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422)

    def test_async_video_rejects_top_level_guidance_rescale(self, video_client):
        """``guidance_rescale`` is per-model; must travel via ``extra_params``."""
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "Bad knob",
                "seconds": 1.0,
                "size": "64x64",
                "fps": 8,
                "guidance_rescale": 0.7,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422)

    def test_async_video_rejects_output_format(self, video_client):
        """``output_format`` has been renamed to ``format``."""
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "Bad name",
                "seconds": 1.0,
                "size": "64x64",
                "fps": 8,
                "output_format": "mp4",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422)

    def test_async_video_accepts_request_with_params(self, video_client):
        """The async ``/v1/videos`` route accepts the full request shape and
        returns 202 with a queued job. Per-field forwarding is asserted
        only against the *sync* routes — the async path deep-copies the
        request before enqueuing and the background task runs out-of-order
        with the test, so ``mock_gen.last_params`` is not a reliable
        capture point for merge-semantics here. Direct conversion-helper
        tests cover the field-by-field overlay instead.
        """
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "Rainy street",
                "size": "128x64",
                "seconds": 2.0,
                "fps": 10,
                "num_inference_steps": 12,
                "guidance_scale": 6.0,
                "seed": 7,
                "negative_prompt": "noise",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "queued"
        assert data["object"] == "video"
        assert data["prompt"] == "Rainy street"
        assert data["id"].startswith("video_")

    def test_async_video_accepts_extra_params(self, video_client):
        """Per-model overflow travels through ``extra_params``."""
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "Stylized fireworks",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
                "extra_params": {"stg_scale": 1.5},
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "queued"
        assert data["id"].startswith("video_")

    def test_async_video_accepts_deprecated_cosmos3_view_point(
        self, checkpoint_policy_video_client
    ):
        resp = checkpoint_policy_video_client.post(
            "/v1/videos",
            json={
                "prompt": "Pick up the block",
                "size": "64x64",
                "seconds": 1.0,
                "fps": 8,
                "extra_params": {"view_point": "ego_view"},
            },
            headers={"content-type": "application/json"},
        )

        assert resp.status_code == 202
        assert resp.json()["status"] == "queued"


# =========================================================================
# GET /v1/videos  (list)
# =========================================================================


class TestListVideos:
    def test_list_videos_empty(self, video_client):
        resp = video_client.get("/v1/videos")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert data["data"] == []

    def test_list_videos_after_creation(self, video_client):
        # Create two video jobs
        video_client.post(
            "/v1/videos",
            json={"prompt": "First video", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        video_client.post(
            "/v1/videos",
            json={"prompt": "Second video", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )

        resp = video_client.get("/v1/videos")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["data"]) == 2
        # Status-only listing: the internal path fields never appear on the wire.
        for item in data["data"]:
            assert "output_path" not in item and "output_paths" not in item


# =========================================================================
# GET /v1/videos/{video_id}  (metadata)
# =========================================================================


class TestGetVideoMetadata:
    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    async def test_get_video_metadata_success(self, async_video_client):
        create_resp = await async_video_client.post(
            "/v1/videos",
            json={"prompt": "Space walk", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        video_id = create_resp.json()["id"]

        # Drive to completion so output_path/output_paths are populated on the
        # job, then confirm the status endpoint returns status only (no leak).
        await _adrive_job_to_completion(async_video_client, video_id)

        resp = await async_video_client.get(f"/v1/videos/{video_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == video_id
        assert data["object"] == "video"
        assert data["prompt"] == "Space walk"
        assert data["status"] == "completed"
        # Status-only: the internal server path(s) are not leaked here.
        assert "output_path" not in data and "output_paths" not in data

    def test_get_video_metadata_not_found(self, video_client):
        resp = video_client.get("/v1/videos/video_nonexistent")
        assert resp.status_code == 404


# =========================================================================
# GET /v1/videos/{video_id}/content  (download)
# =========================================================================


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestGetVideoContent:
    def _insert_video_job(self, video_id: str, status: str = "queued"):
        job = VideoJob(
            created_at=int(time.time()),
            id=video_id,
            model="test-model",
            prompt="test prompt",
            status=status,
        )
        _run_async(VIDEO_STORE.upsert(video_id, job))

    def test_get_video_content_success(self, tmp_path):
        gen = MockVisualGen(video_output=_make_dummy_video_tensor())
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        client = _create_server(gen)

        video_id = "video_testcontent"
        self._insert_video_job(video_id, status="completed")

        # Write a dummy mp4 file so FileResponse can serve it
        video_path = tmp_path / f"{video_id}.mp4"
        video_path.write_bytes(b"\x00\x00\x00\x1cftyp" + b"\x00" * 16)

        resp = client.get(f"/v1/videos/{video_id}/content")
        assert resp.status_code == 200
        assert "video/mp4" in resp.headers.get("content-type", "")
        assert len(resp.content) > 0
        os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)

    def test_get_video_content_not_found(self, video_client):
        resp = video_client.get("/v1/videos/video_nonexistent/content")
        assert resp.status_code == 404

    def test_get_video_content_not_ready(self, tmp_path):
        """A queued video should return 400 when its content is requested."""
        gen = MockVisualGen(video_output=_make_dummy_video_tensor())
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        client = _create_server(gen)

        video_id = "video_notready"
        self._insert_video_job(video_id, status="queued")

        resp = client.get(f"/v1/videos/{video_id}/content")
        assert resp.status_code == 400
        os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)

    @pytest.mark.parametrize("status", ["generating", "postprocessing"])
    def test_get_video_content_not_ready_in_flight(self, tmp_path, status):
        """A generating/postprocessing job is not downloadable yet → 400."""
        gen = MockVisualGen(video_output=_make_dummy_video_tensor())
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        client = _create_server(gen)

        video_id = f"video_{status}"
        self._insert_video_job(video_id, status=status)

        resp = client.get(f"/v1/videos/{video_id}/content")
        assert resp.status_code == 400
        os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)

    def test_get_video_content_completed_but_file_missing(self, tmp_path):
        """Video marked completed but file deleted from disk → 404."""
        gen = MockVisualGen(video_output=_make_dummy_video_tensor())
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        client = _create_server(gen)

        video_id = "video_nofile"
        self._insert_video_job(video_id, status="completed")
        # Do NOT write a file

        resp = client.get(f"/v1/videos/{video_id}/content")
        assert resp.status_code == 404
        os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


# =========================================================================
# DELETE /v1/videos/{video_id}
# =========================================================================


class TestDeleteVideo:
    _BODY = {"prompt": "Delete me", "size": "64x64", "seconds": 1.0, "fps": 8}
    _HEADERS = {"content-type": "application/json"}

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    async def test_delete_video_success(self, async_video_client, tmp_path):
        resp = await async_video_client.post("/v1/videos", json=self._BODY, headers=self._HEADERS)
        video_id = resp.json()["id"]
        assert await _adrive_job_to_completion(async_video_client, video_id) == "completed"
        assert list(tmp_path.glob(f"{video_id}*"))  # the job wrote its output

        resp = await async_video_client.delete(f"/v1/videos/{video_id}")
        assert resp.status_code == 200
        assert resp.json()["deleted"] is True

        resp = await async_video_client.get(f"/v1/videos/{video_id}")
        assert resp.status_code == 404
        assert list(tmp_path.glob(f"{video_id}*")) == []

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    async def test_a_failed_delete_names_no_server_path(
        self, async_video_client, tmp_path, monkeypatch
    ):
        resp = await async_video_client.post("/v1/videos", json=self._BODY, headers=self._HEADERS)
        video_id = resp.json()["id"]
        assert await _adrive_job_to_completion(async_video_client, video_id) == "completed"

        def remove(path):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))

        monkeypatch.setattr(os, "remove", remove)
        resp = await async_video_client.delete(f"/v1/videos/{video_id}")
        assert resp.status_code == 500
        assert "could not be deleted" in resp.text
        assert str(tmp_path) not in resp.text

    @pytest.mark.asyncio
    async def test_delete_during_generation_keeps_a_file_the_job_did_not_write(
        self, async_video_client, tmp_path, monkeypatch
    ):
        generating, finish = asyncio.Event(), asyncio.Event()
        resolve = MockVisualGenResult.aresult

        async def held_aresult(self, timeout=None):
            generating.set()
            await finish.wait()
            return await resolve(self, timeout)

        monkeypatch.setattr(MockVisualGenResult, "aresult", held_aresult)
        resp = await async_video_client.post("/v1/videos", json=self._BODY, headers=self._HEADERS)
        assert resp.status_code == 202, resp.text
        video_id = resp.json()["id"]
        await asyncio.wait_for(generating.wait(), 30)
        # A file at the job's default name that the job never wrote.
        earlier = tmp_path / f"{video_id}_0.mp4"
        earlier.write_bytes(b"earlier")

        resp = await async_video_client.delete(f"/v1/videos/{video_id}")
        assert resp.status_code == 200 and resp.json() == {"deleted": True}
        assert earlier.read_bytes() == b"earlier"

    def test_delete_video_not_found(self, video_client):
        resp = video_client.delete("/v1/videos/video_nonexistent")
        assert resp.status_code == 404

    def test_delete_video_without_file_on_disk(self, video_client):
        """Delete a video job that exists in the store but has no file on disk."""
        create_resp = video_client.post(
            "/v1/videos",
            json={"prompt": "No file", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        video_id = create_resp.json()["id"]

        resp = video_client.delete(f"/v1/videos/{video_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["deleted"] is True

    def test_delete_video_then_list_empty(self, video_client):
        """After deleting the only video, the list should be empty."""
        create_resp = video_client.post(
            "/v1/videos",
            json={"prompt": "Ephemeral", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        video_id = create_resp.json()["id"]

        video_client.delete(f"/v1/videos/{video_id}")

        resp = video_client.get("/v1/videos")
        assert resp.status_code == 200
        assert resp.json()["data"] == []


# =========================================================================
# Test video generation failure handling (async)
# =========================================================================


class TestAsyncVideoFailureHandling:
    def test_async_video_null_output_updates_job_status(self, tmp_path):
        """When output.video is None in async generation, job status should be set to failed."""
        import time

        gen = MockVisualGen(video_output=None)
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        client = _create_server(gen)

        # Create async video job
        create_resp = client.post(
            "/v1/videos",
            json={"prompt": "null video", "size": "64x64", "seconds": 1.0, "fps": 8},
            headers={"content-type": "application/json"},
        )
        assert create_resp.status_code == 202
        video_id = create_resp.json()["id"]

        # Wait briefly for background task to complete
        time.sleep(0.5)

        # Check job status
        resp = client.get(f"/v1/videos/{video_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "failed"
        assert "error" in data
        assert "output.video is None" in data["error"]

        os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


# =========================================================================
# Route-level engine-validation-error handling
# =========================================================================


def _make_validation_error(param: str = "stg_sclae"):
    """Build the kind of stock ``ValueError`` ``validate_visual_gen_params``
    raises when extra_params contains an unknown key. Tests inject this
    onto the mock so the routes' ``except ValueError`` arm fires the same
    way it would in production."""
    return ValueError(
        f"Parameter validation failed:\n  - Unknown extra_params ['{param}']. Supported: []"
    )


class TestRouteEngineValidationError:
    """When the engine raises ``ValueError`` (request-shape problem), the
    image and sync-video routes return HTTP 400 with the LLM envelope
    built from the exception message. The async-video route runs the
    same check synchronously via ``validate_visual_gen_params`` so an
    unknown ``extra_params`` key surfaces as 400 immediately instead of
    becoming a queued 202 whose background task later fails."""

    def test_image_route_renders_validation_error_at_400(self, tmp_path):
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        try:
            gen = MockVisualGen(
                image_output=_make_dummy_image_tensor(),
                validation_error=_make_validation_error(),
            )
            client = _create_server(gen)
            resp = client.post(
                "/v1/images/generations",
                json={
                    "prompt": "trigger validation error",
                    "response_format": "b64_json",
                    "extra_params": {"stg_sclae": 1.0},
                },
            )
            assert resp.status_code == 400
            _assert_llm_envelope(
                resp.json(),
                code=400,
                message_contains="stg_sclae",
            )
        finally:
            os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)

    def test_sync_video_route_renders_validation_error_at_400(self, tmp_path):
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        try:
            gen = MockVisualGen(
                video_output=_make_dummy_video_tensor(),
                validation_error=_make_validation_error(),
            )
            client = _create_server(gen)
            resp = client.post(
                "/v1/videos/sync",
                json={
                    "prompt": "trigger validation error",
                    "size": "64x64",
                    "seconds": 1.0,
                    "fps": 8,
                    "extra_params": {"stg_sclae": 1.0},
                },
                headers={"content-type": "application/json"},
            )
            assert resp.status_code == 400
            _assert_llm_envelope(
                resp.json(),
                code=400,
                message_contains="stg_sclae",
            )
        finally:
            os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)

    def test_image_route_serialization_value_error_returns_500(self, tmp_path, monkeypatch):
        """Server-side serialization failures map to 500, not 400.

        ``infer_batch_size`` / ``serialize_visual_gen_output`` raise
        ``ValueError`` for conditions on the server's own output
        (no media tensor, inconsistent multi-modal batch). The image
        route must render those as 500 — the client's request was
        valid; the server failed to serialize its own output.
        """
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        try:
            gen = MockVisualGen(image_output=_make_dummy_image_tensor())

            def _raise_server_side(*args, **kwargs):
                raise ValueError("Cannot infer batch size: carries no media tensor.")

            # Force the tensor-format branch to hit a server-side ValueError
            # in the serialization region (outside the pre-generation try).
            monkeypatch.setattr(
                "tensorrt_llm.media.tensor_payload.infer_batch_size",
                _raise_server_side,
            )
            client = _create_server(gen)
            resp = client.post(
                "/v1/images/generations",
                json={
                    "prompt": "trigger serialization failure",
                    "response_format": "b64_json",
                    "format": "safetensors",
                },
            )
            assert resp.status_code == 500
        finally:
            os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)

    def test_async_video_route_rejects_validation_error_synchronously(self, tmp_path):
        """``/v1/videos`` calls ``validate_visual_gen_params`` against the
        mock's executor metadata before queuing; the mock's
        ``extra_param_specs={}`` causes any unknown extra to be rejected
        with a stock ``ValueError`` which the route's ``except ValueError``
        arm renders as HTTP 400."""
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = str(tmp_path)
        try:
            gen = MockVisualGen(video_output=_make_dummy_video_tensor())
            client = _create_server(gen)
            resp = client.post(
                "/v1/videos",
                json={
                    "prompt": "trigger validation error",
                    "size": "64x64",
                    "seconds": 1.0,
                    "fps": 8,
                    "extra_params": {"stg_sclae": 1.0},
                },
                headers={"content-type": "application/json"},
            )
            assert resp.status_code == 400
            _assert_llm_envelope(
                resp.json(),
                code=400,
                message_contains="stg_sclae",
            )
        finally:
            os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


# =========================================================================
# The visual-gen validation-error envelope (both entry points)
# =========================================================================


class TestVisualGenValidationErrorRendering:
    """Characterize the visual-gen 422 envelope at both entry points.

    Routes with a declared request model fail with FastAPI's
    ``RequestValidationError``; handlers that build their own request
    model (video sync/async, image edit, multipart) fail with pydantic's
    ``ValidationError``. Every path must render the same JSON body.
    These tests pin the full JSON body across both entry points.
    """

    # The exact envelope every unknown-field request below must produce.
    _UNKNOWN_FIELD_BODY = {
        "object": "error",
        "message": "Unknown request field 'not_a_field'. Pass model-specific "
        "parameters via 'extra_params' instead.",
        "type": "BadRequestError",
        "param": None,
        "code": 422,
    }

    def test_route_level_unknown_field_body_is_exact(self, image_client):
        """``POST /v1/images/generations`` declares its request model, so an
        unknown field arrives as a ``RequestValidationError``; the body is
        pinned in full."""
        resp = image_client.post(
            "/v1/images/generations",
            json={"prompt": "a cat", "not_a_field": 1},
        )
        assert resp.status_code == 422
        assert resp.json() == self._UNKNOWN_FIELD_BODY

    def test_route_level_type_error_names_the_field(self, image_client: TestClient) -> None:
        """Name the field without hard-coding Pydantic's type-error wording."""
        payload = {"prompt": "a cat", "seed": "abc"}
        with pytest.raises(ValidationError) as exc_info:
            ImageGenerationRequest.model_validate(payload)
        expected_msg = exc_info.value.errors()[0]["msg"]

        resp = image_client.post("/v1/images/generations", json=payload)
        assert resp.status_code == 422
        body = resp.json()
        _assert_llm_envelope(body, code=422)
        assert body["message"] == f"seed: {expected_msg}"

    def test_route_level_multiple_errors_are_joined(self, image_client: TestClient) -> None:
        """Join every error with a semicolon and a space."""
        payload = {"prompt": "a cat", "seed": "abc", "not_a_field": 1}
        with pytest.raises(ValidationError) as exc_info:
            ImageGenerationRequest.model_validate(payload)
        errors = exc_info.value.errors()
        assert [error["loc"] for error in errors] == [("seed",), ("not_a_field",)]
        expected_message = f"seed: {errors[0]['msg']}; {self._UNKNOWN_FIELD_BODY['message']}"

        resp = image_client.post("/v1/images/generations", json=payload)
        assert resp.status_code == 422
        assert resp.json() == {**self._UNKNOWN_FIELD_BODY, "message": expected_message}

    def test_route_level_model_error_has_no_location_prefix(self, image_client: TestClient) -> None:
        """Render a model-validator error without an empty location prefix."""
        payload = {"prompt": "a cat", "width": 64}
        with pytest.raises(ValidationError) as exc_info:
            ImageGenerationRequest.model_validate(payload)
        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert errors[0]["loc"] == ()

        resp = image_client.post("/v1/images/generations", json=payload)
        assert resp.status_code == 422
        assert resp.json() == {**self._UNKNOWN_FIELD_BODY, "message": errors[0]["msg"]}

    @pytest.mark.parametrize("url", ("/v1/videos/sync", "/v1/videos"))
    def test_video_handler_level_body_matches_route_level(
        self, video_client: TestClient, url: str
    ) -> None:
        """Both video handlers return the route-level 422 JSON body."""
        resp = video_client.post(url, json={"prompt": "a cat", "not_a_field": 1})
        assert resp.status_code == 422, resp.text
        assert resp.json() == self._UNKNOWN_FIELD_BODY

    def test_image_edit_handler_level_body_matches_route_level(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Image-edit validation returns the route-level 422 JSON body."""
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        edit_client = _create_server(
            MockVisualGen(
                image_output=_make_dummy_image_tensor(),
                supports_image_edit=True,
            )
        )
        resp = edit_client.post(
            "/v1/images/edits",
            json={"prompt": "a cat", "image": _b64_white_png_1x1(), "not_a_field": 1},
        )
        assert resp.status_code == 422, resp.text
        assert resp.json() == self._UNKNOWN_FIELD_BODY

    def test_multipart_handler_level_body_is_exact(self, video_client):
        """The multipart path funnels through the same pydantic model and
        renders the same envelope. The unknown field is sent as a plain
        multipart text part (no filename) so it is the only validation
        error and the JSON body matches the route-level one."""
        resp = video_client.post(
            "/v1/videos/sync",
            data={"prompt": "a cat"},
            files={"not_a_field": (None, "1")},
        )
        assert resp.status_code == 422, resp.text
        assert resp.json() == self._UNKNOWN_FIELD_BODY


# =========================================================================
# Tensor-format response coverage on the video routes
# =========================================================================


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVideoTensorResponse:
    """The sync route emits tensor payloads as a single file under
    ``response_format='file'`` and as a server-side path JSON under
    ``response_format='path'``. The async route persists the
    payload to media storage; ``GET /v1/videos/{id}/content`` serves
    the file with ``application/octet-stream``."""

    def _post_sync(self, video_client, fmt: str, response_format: str):
        return video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": f"tensor video {fmt}",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": fmt,
                "response_format": response_format,
            },
            headers={"content-type": "application/json"},
        )

    @pytest.mark.parametrize("fmt", ["safetensors", "pt"])
    def test_sync_tensor_file_returns_file_with_correct_suffix(self, video_audio_client, fmt):
        resp = self._post_sync(video_audio_client, fmt, "file")
        assert resp.status_code == 200
        ext = f".{fmt}"
        # The content-disposition header carries the on-disk filename.
        disp = resp.headers.get("content-disposition", "")
        assert ext in disp, disp
        # And the payload itself round-trips.
        if fmt == "safetensors":
            from safetensors.torch import load as load_safetensors

            loaded = load_safetensors(resp.content)
        else:
            loaded = torch.load(BytesIO(resp.content), weights_only=True)
        assert "video" in loaded

    @pytest.mark.parametrize("fmt", ["safetensors", "pt"])
    def test_sync_tensor_path_returns_readable_output_path(
        self, video_audio_client, fmt, monkeypatch
    ):
        _set_deterministic_server_clock(monkeypatch)
        resp = self._post_sync(video_audio_client, fmt, "path")
        assert resp.status_code == 200
        # path responses carry the Server-Timing metrics too.
        _assert_visual_gen_server_timing(resp.headers)
        assert _server_timing_ms(resp.headers, "total") == 5000.0
        data = resp.json()
        assert set(data) >= {"id", "output_path"}
        # Co-located client reads the returned server-side path directly.
        assert os.path.exists(data["output_path"])
        with open(data["output_path"], "rb") as fh:
            raw = fh.read()
        if fmt == "safetensors":
            from safetensors.torch import load as load_safetensors

            loaded = load_safetensors(raw)
        else:
            loaded = torch.load(BytesIO(raw), weights_only=True)
        assert "video" in loaded

    @pytest.mark.parametrize("fmt", ["safetensors", "pt"])
    def test_async_tensor_persists_and_serves(self, video_audio_client, fmt, tmp_path):
        client = video_audio_client
        resp = client.post(
            "/v1/videos",
            json={
                "prompt": f"async tensor {fmt}",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": fmt,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        video_id = resp.json()["id"]

        # Drive the background task to completion via polling.
        _drive_job_to_completion(client, video_id)

        content = client.get(f"/v1/videos/{video_id}/content")
        assert content.status_code == 200
        # The server returns ``application/octet-stream`` for tensor payloads.
        assert content.headers["content-type"] == "application/octet-stream"
        if fmt == "safetensors":
            from safetensors.torch import load as load_safetensors

            loaded = load_safetensors(content.content)
        else:
            loaded = torch.load(BytesIO(content.content), weights_only=True)
        assert "video" in loaded


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVideoEncoderResponse:
    """The sync video route's encoder branch (``mp4``/``avi``/``auto``)
    honors ``response_format='path'`` by returning the server-side output
    path(s) as JSON; ``response_format='file'`` keeps the
    ``FileResponse`` download."""

    def test_sync_encoder_path_returns_output_path(self, video_client):
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "encoded path",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "avi",
                "response_format": "path",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 200
        # path responses carry the Server-Timing metrics too.
        _assert_visual_gen_server_timing(resp.headers)
        body = resp.json()
        assert set(body) >= {"id", "output_path"}
        # The returned server-side path points at non-empty encoded bytes.
        assert os.path.exists(body["output_path"])
        assert os.path.getsize(body["output_path"]) > 0

    def test_sync_encoder_file_keeps_file_response(self, video_client):
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "encoded file",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "avi",
                "response_format": "file",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 200
        # FileResponse for an AVI carries ``video/x-msvideo``.
        assert resp.headers["content-type"] == "video/x-msvideo"


class TestVideoRequestX264:
    """``x264_preset`` / ``x264_crf`` on a video request reach the MP4 save of
    both video routes; unset fields leave the server's settings, and a request
    whose output is not an MP4 is rejected."""

    @pytest.fixture
    def saves(self, monkeypatch, tmp_path):
        """Record each save's keywords."""
        calls = []

        @mock_target("tensorrt_llm.visual_gen.output:VisualGenOutput.save")
        def save(
            self: VisualGenOutput,
            path: "str | Path | list[str | Path]",
            *,
            format: Optional[str] = None,
            frame_rate: Optional[float] = None,
            audio_sample_rate: Optional[int] = None,
            quality: int = 95,
            x264_preset: Optional[media_encoding.X264Preset] = None,
            x264_crf: Optional[int] = None,
        ) -> "Path | list[Path]":
            calls.append({"format": format, "x264_preset": x264_preset, "x264_crf": x264_crf})
            paths = [Path(f"{p}.mp4") for p in path] if isinstance(path, list) else [Path(path)]
            for written in paths:
                written.write_bytes(b"mp4")
            return paths if isinstance(path, list) else paths[0]

        monkeypatch.setattr(VisualGenOutput, "save", save)
        return calls

    @staticmethod
    def _body(**fields):
        return {"prompt": "x264", "size": "32x32", "seconds": 1.0, "fps": 8, **fields}

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            ({}, (None, None)),
            ({"x264_preset": "ultrafast", "x264_crf": 18}, ("ultrafast", 18)),
            ({"x264_crf": 0}, (None, 0)),
        ],
        ids=["unset", "both", "crf-only"],
    )
    def test_sync_route_passes_the_request_settings_to_save(
        self, video_client, saves, fields, expected
    ):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        with patch.object(openai_video_routes.logger, "info") as info:
            resp = video_client.post(
                "/v1/videos/sync",
                json=self._body(format="mp4", response_format="path", **fields),
                headers={"content-type": "application/json"},
            )
        [record] = _work_records(info, "visual_gen_request: ")
        assert record["job_id"].startswith("video_") and isinstance(record["request_id"], int)
        assert resp.status_code == 200, resp.text
        assert [(c["format"], c["x264_preset"], c["x264_crf"]) for c in saves] == [
            ("mp4", *expected)
        ]

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    async def test_async_route_passes_the_request_settings_to_save(self, async_video_client, saves):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        # The background job needs a live loop; see async_video_client.
        with patch.object(openai_video_routes.logger, "info") as info:
            resp = await async_video_client.post(
                "/v1/videos",
                json=self._body(format="mp4", x264_preset="veryfast", x264_crf=30),
                headers={"content-type": "application/json"},
            )
        assert resp.status_code == 202, resp.text
        [record] = _work_records(info, "visual_gen_request: ")
        assert record["job_id"] == resp.json()["id"] and isinstance(record["request_id"], int)
        status = await _adrive_job_to_completion(async_video_client, resp.json()["id"])
        assert status == "completed"
        assert [(c["format"], c["x264_preset"], c["x264_crf"]) for c in saves] == [
            ("mp4", "veryfast", 30)
        ]

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    async def test_async_route_encodes_an_mp4_with_the_request_settings(
        self, tmp_path, monkeypatch
    ):
        """A real encode: the request's preset and CRF reach ffmpeg, and the downloaded MP4
        decodes to the frames the pipeline returned."""
        ffmpeg = _ffmpeg_with_libx264()
        if ffmpeg is None:
            pytest.skip("needs ffmpeg with the libx264 encoder")
        num_frames, height, width = 6, 32, 48
        levels = [16 + 32 * i for i in range(num_frames)]
        video = torch.stack(
            [torch.full((height, width, 3), level, dtype=torch.uint8) for level in levels]
        )
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        client = _create_async_client(MockVisualGen(video_output=video))
        try:
            with (
                patch.object(media_encoding, "_save_encoded_video", _REAL_SAVE_ENCODED_VIDEO),
                patch.object(
                    media_encoding, "_check_ffmpeg_available", _REAL_CHECK_FFMPEG_AVAILABLE
                ),
                patch.object(media_encoding.subprocess, "Popen", wraps=subprocess.Popen) as popen,
            ):
                resp = await client.post(
                    "/v1/videos",
                    json=self._body(
                        size=f"{width}x{height}", format="mp4", x264_preset="ultrafast", x264_crf=0
                    ),
                    headers={"content-type": "application/json"},
                )
                assert resp.status_code == 202, resp.text
                video_id = resp.json()["id"]
                assert (
                    await _adrive_job_to_completion(client, video_id, timeout=60.0) == "completed"
                )
                content = await client.get(f"/v1/videos/{video_id}/content")
        finally:
            await client.aclose()
        assert content.status_code == 200
        assert content.headers["content-type"] == "video/mp4"

        [cmd] = [call.args[0] for call in popen.call_args_list if "-crf" in call.args[0]]
        assert (cmd[cmd.index("-preset") + 1], cmd[cmd.index("-crf") + 1]) == ("ultrafast", "0")

        downloaded = tmp_path / "downloaded.mp4"
        downloaded.write_bytes(content.content)
        decode = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-i",
                str(downloaded),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
            check=True,
            timeout=120,
        )
        # The stream's own size, as ffmpeg reports the input: "Video: h264 (...), ..., 48x32".
        stream = re.search(r"Input #0.*?Video: h264.*?, (\d+)x(\d+)", decode.stderr.decode(), re.S)
        assert stream is not None, decode.stderr.decode()
        assert (int(stream.group(1)), int(stream.group(2))) == (width, height)
        frames = torch.frombuffer(bytearray(decode.stdout), dtype=torch.uint8).reshape(
            -1, height, width, 3
        )
        assert frames.shape[0] == num_frames
        # CRF 0 is lossless in YUV; the RGB round trip moves a flat level by a step or two.
        means = frames.float().mean(dim=(1, 2, 3))
        assert torch.allclose(means, torch.tensor(levels, dtype=torch.float32), atol=2.0)

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fields", "env", "expected"),
        [
            ({"x264_preset": "veryfast", "x264_crf": 30}, None, ("veryfast", "30")),
            ({}, "ultrafast", ("ultrafast", "23")),
        ],
        ids=["request", "server-variable"],
    )
    async def test_async_route_hands_the_settings_to_the_ffmpeg_command(
        self, tmp_path, monkeypatch, fields, env, expected
    ):
        """Without an ffmpeg: the request's or the server's settings reach the libx264
        command the real save and encoder build."""
        if env is None:
            monkeypatch.delenv("TRTLLM_VIDEO_ENCODING_X264_PRESET", raising=False)
        else:
            monkeypatch.setenv("TRTLLM_VIDEO_ENCODING_X264_PRESET", env)
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        monkeypatch.setenv(media_encoding._PIPE_MODE_ENV, "serial")
        commands = []

        def popen(cmd, **_kwargs):
            commands.append(cmd)
            Path(cmd[-1]).write_bytes(b"")  # the output file ffmpeg would write, for publication
            process = MagicMock(returncode=0)
            process.communicate.return_value = (b"", b"")
            return process

        client = _create_async_client(MockVisualGen(video_output=_make_dummy_video_tensor()))
        try:
            with (
                patch.object(media_encoding, "_save_encoded_video", _REAL_SAVE_ENCODED_VIDEO),
                patch.object(
                    media_encoding,
                    "_get_video_encoder",
                    return_value=media_encoding._FfmpegCliEncoder(),
                ),
                patch.object(media_encoding, "_get_ffmpeg_path", return_value="ffmpeg"),
                patch.object(media_encoding.subprocess, "Popen", side_effect=popen),
            ):
                resp = await client.post(
                    "/v1/videos",
                    json=self._body(format="mp4", **fields),
                    headers={"content-type": "application/json"},
                )
                assert resp.status_code == 202, resp.text
                status = await _adrive_job_to_completion(client, resp.json()["id"])
        finally:
            await client.aclose()
        assert status == "completed"
        [cmd] = commands
        assert (cmd[cmd.index("-preset") + 1], cmd[cmd.index("-crf") + 1]) == expected

    @staticmethod
    def _multipart(**fields):
        # (None, text) parts make a multipart form without a file upload.
        return {
            key: (None, str(value)) for key, value in TestVideoRequestX264._body(**fields).items()
        }

    def test_multipart_integer_text_crf_is_accepted(self, video_client, saves):
        resp = video_client.post(
            "/v1/videos/sync",
            files=self._multipart(
                format="mp4", response_format="path", x264_preset="slow", x264_crf="28"
            ),
        )
        assert resp.status_code == 200, resp.text
        assert [(c["x264_preset"], c["x264_crf"]) for c in saves] == [("slow", 28)]

    @pytest.mark.parametrize("crf", ["18.0", "18.5", "abc", "52"])
    def test_multipart_crf_that_is_not_an_integer_in_range_is_rejected(
        self, video_client, saves, crf
    ):
        resp = video_client.post(
            "/v1/videos/sync", files=self._multipart(format="mp4", x264_crf=crf)
        )
        assert resp.status_code == 422, resp.text
        _assert_llm_envelope(resp.json(), code=422, message_contains="x264_crf")
        assert saves == []

    @pytest.mark.parametrize("route", ["/v1/videos/sync", "/v1/videos"])
    @pytest.mark.parametrize("fmt", ["avi", "safetensors"])
    def test_settings_on_a_non_mp4_output_are_rejected(self, video_client, route, fmt):
        resp = video_client.post(
            route,
            json=self._body(format=fmt, x264_crf=18),
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400
        _assert_llm_envelope(resp.json(), code=400, message_contains="MP4 output only")

    @pytest.mark.parametrize("route", ["/v1/videos/sync", "/v1/videos"])
    def test_the_refusal_names_the_tensor_format_an_auto_request_resolves_to(
        self, action_video_client, route
    ):
        # format "auto" with a tensor-only parameter resolves to safetensors.
        resp = action_video_client.post(
            route,
            json=self._body(x264_crf=18, extra_params={"action_mode": "policy"}),
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400
        _assert_llm_envelope(resp.json(), code=400, message_contains="output is 'safetensors'")

    @pytest.mark.parametrize(
        "fields",
        [
            {"x264_preset": "turbo"},
            {"x264_crf": 52},
            {"x264_crf": -1},
            {"x264_crf": True},
            {"x264_crf": 1.5},
            {"x264_crf": 18.0},
            {"x264_crf": "18"},
            {"x264_crf": "18.0"},
        ],
        ids=[
            "preset",
            "crf-high",
            "crf-low",
            "crf-bool",
            "crf-float",
            "crf-whole-float",
            "crf-string",
            "crf-float-string",
        ],
    )
    def test_invalid_settings_are_rejected(self, video_client, fields):
        resp = video_client.post(
            "/v1/videos/sync",
            json=self._body(format="mp4", **fields),
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422, message_contains=next(iter(fields)))


class TestFailedEncodeLeavesNoFiles:
    """An encode that fails after writing bytes (ffmpeg exits nonzero once its input is fed)
    leaves none of the request's files behind on either video route; other files stay."""

    @pytest.fixture
    def encodes(self):
        """Every encode writes its file; the call numbered ``fail_on`` then raises."""
        state = {"fail_on": None, "calls": 0}

        def encode(video, audio, output_path, frame_rate, audio_sample_rate=24000):
            state["calls"] += 1
            with open(output_path, "wb") as f:
                f.write(b"\x00\x00\x00\x1cftypisom partial")
            if state["calls"] == state["fail_on"]:
                raise RuntimeError("ffmpeg encoding failed: No space left on device")
            return output_path

        with patch.object(media_encoding, "_save_encoded_video", encode):
            yield state

    _BODY = {"prompt": "cleanup", "size": "64x64", "seconds": 1.0, "fps": 8}
    _HEADERS = {"content-type": "application/json"}
    # (videos the pipeline returns, encode call that fails)
    _CASES = pytest.mark.parametrize(
        ("batch", "fail_on"), [(1, 1), (2, 2)], ids=["only_file", "second_file"]
    )

    @staticmethod
    def _generator(batch):
        # A (B, T, H, W, C) tensor as returned, so a batch of two needs no request field.
        return MockVisualGen(
            video_output=_make_dummy_video_tensor().repeat(batch, 1, 1, 1, 1), batch_aware=False
        )

    @_CASES
    def test_sync_route(self, tmp_path, monkeypatch, encodes, batch, fail_on):
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        (tmp_path / "unrelated.mp4").write_bytes(b"keep")
        client = _create_server(self._generator(batch))
        encodes["fail_on"] = fail_on
        resp = client.post("/v1/videos/sync", json=self._BODY, headers=self._HEADERS)
        assert resp.status_code == 500, resp.text
        assert encodes["calls"] == fail_on
        assert sorted(p.name for p in tmp_path.iterdir()) == ["unrelated.mp4"]

        encodes["fail_on"] = None
        resp = client.post("/v1/videos/sync", json=self._BODY, headers=self._HEADERS)
        assert resp.status_code == 200, resp.text
        assert resp.content.startswith(b"\x00\x00\x00\x1cftypisom")

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    @_CASES
    async def test_async_route(self, tmp_path, monkeypatch, encodes, batch, fail_on):
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        (tmp_path / "unrelated.mp4").write_bytes(b"keep")
        client = _create_async_client(self._generator(batch))
        try:
            encodes["fail_on"] = fail_on
            resp = await client.post("/v1/videos", json=self._BODY, headers=self._HEADERS)
            assert resp.status_code == 202, resp.text
            assert await _adrive_job_to_completion(client, resp.json()["id"]) == "failed"
            assert encodes["calls"] == fail_on
            assert sorted(p.name for p in tmp_path.iterdir()) == ["unrelated.mp4"]

            encodes["fail_on"] = None
            resp = await client.post("/v1/videos", json=self._BODY, headers=self._HEADERS)
            video_id = resp.json()["id"]
            assert await _adrive_job_to_completion(client, video_id) == "completed"
            content = await client.get(f"/v1/videos/{video_id}/content")
        finally:
            await client.aclose()
        assert content.status_code == 200
        assert content.content.startswith(b"\x00\x00\x00\x1cftypisom")

    @pytest.mark.parametrize("entry", ["file", "symlink", "dangling_symlink"])
    def test_an_occupied_request_path_is_refused_before_any_encode(
        self, tmp_path, monkeypatch, encodes, entry
    ):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes
        from tensorrt_llm.serve.api.visual_gen.serving_videos import _save_video_files

        logged = MagicMock()
        monkeypatch.setattr(openai_video_routes, "logger", logged)

        target = tmp_path / "target.bin"
        occupied = tmp_path / "vid_1.mp4"
        if entry == "file":
            occupied.write_bytes(b"earlier")
        else:
            if entry == "symlink":
                target.write_bytes(b"earlier")
            occupied.symlink_to(target)
        before = sorted(p.name for p in tmp_path.iterdir())
        output = VisualGenOutput(
            video=_make_dummy_video_tensor().repeat(2, 1, 1, 1, 1), frame_rate=8
        )
        with pytest.raises(FileExistsError, match="already exists") as refused:
            _save_video_files(output, [tmp_path / "vid_0", tmp_path / "vid_1"], {"format": "mp4"})
        assert "vid_1" not in str(refused.value)  # the path goes to the server log only
        assert any(str(occupied) in str(c.args[0]) for c in logged.error.call_args_list)
        assert encodes["calls"] == 0
        assert sorted(p.name for p in tmp_path.iterdir()) == before
        if entry == "file":
            assert occupied.read_bytes() == b"earlier"
        elif entry == "symlink":
            assert occupied.is_symlink() and target.read_bytes() == b"earlier"
        else:
            assert occupied.is_symlink() and not target.exists()

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    @pytest.mark.parametrize("when", ["after_the_job_failed", "while_the_save_refuses"])
    async def test_deleting_a_job_refused_for_an_occupied_path_keeps_that_file(
        self, tmp_path, monkeypatch, encodes, when
    ):
        from types import SimpleNamespace

        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        monkeypatch.setattr(
            openai_video_routes,
            "uuid",
            SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="fixed")),
        )
        occupied = tmp_path / "video_fixed_0.mp4"
        occupied.write_bytes(b"earlier")
        # "while_the_save_refuses": the save thread waits until a DELETE has cancelled the job,
        # then refuses the occupied path, so the refusal reaches the job's cancellation drain.
        entered, release = threading.Event(), threading.Event()
        cancelled = asyncio.Event()
        statuses = []
        if when == "while_the_save_refuses":
            save = openai_video_routes._save_video_files

            def held_save(*args):
                entered.set()
                assert release.wait(30)
                return save(*args)

            monkeypatch.setattr(openai_video_routes, "_save_video_files", held_save)

            async def signalling_shield(inner):
                # The job awaits the save through this shield, so the DELETE's
                # cancellation reaching the job raises here.
                try:
                    return await asyncio.shield(inner)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

            routes_asyncio = SimpleNamespace(**{**vars(asyncio), "shield": signalling_shield})
            monkeypatch.setattr(openai_video_routes, "asyncio", routes_asyncio)
            upsert = VIDEO_STORE.upsert

            async def recording_upsert(video_id, job):
                statuses.append(job.status)
                return await upsert(video_id, job)

            monkeypatch.setattr(VIDEO_STORE, "upsert", recording_upsert)
        client = _create_async_client(self._generator(1))
        try:
            resp = await client.post("/v1/videos", json=self._BODY, headers=self._HEADERS)
            assert resp.status_code == 202, resp.text
            video_id = resp.json()["id"]
            assert video_id == "video_fixed"
            if when == "after_the_job_failed":
                assert await _adrive_job_to_completion(client, video_id) == "failed"
                deleted = await client.delete(f"/v1/videos/{video_id}")
            else:
                assert await asyncio.to_thread(entered.wait, 30)
                delete = asyncio.create_task(client.delete(f"/v1/videos/{video_id}"))
                await asyncio.wait_for(cancelled.wait(), 30)
                assert not delete.done()  # the DELETE waits on the cancelled job's held save
                release.set()
                deleted = await delete
                # The refusal reached the cancellation drain, not the failure path.
                assert "failed" not in statuses
            after = await client.get(f"/v1/videos/{video_id}")
        finally:
            release.set()
            await client.aclose()
        assert deleted.status_code == 200 and deleted.json() == {"deleted": True}
        assert after.status_code == 404
        assert encodes["calls"] == 0
        assert occupied.read_bytes() == b"earlier"


class TestTensorSaveKeepsOtherFiles:
    """A tensor-format save refuses an occupied path and removes what it wrote when it fails,
    on either video route; other files stay."""

    _BODY = {"prompt": "tensor", "size": "64x64", "seconds": 1.0, "fps": 8, "format": "pt"}
    _HEADERS = {"content-type": "application/json"}
    _CASES = pytest.mark.parametrize("case", ["failed_save", "occupied_path"])

    @pytest.fixture
    def saves(self, tmp_path, monkeypatch):
        """Every save writes each of its files; with ``fail`` set it then raises."""
        from types import SimpleNamespace

        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        monkeypatch.setattr(
            openai_video_routes,
            "uuid",
            SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="fixed")),
        )
        state = {"fail": False, "calls": 0}

        def save(output, path, format=None, **kwargs):
            state["calls"] += 1
            for p in path:
                Path(p).write_bytes(b"partial")
            if state["fail"]:
                raise RuntimeError("tensor save failed")
            return [Path(p) for p in path]

        monkeypatch.setattr(VisualGenOutput, "save", save)
        return state

    @staticmethod
    def _arrange(tmp_path, saves, case):
        """Set up the case; return the files the directory must hold afterwards."""
        expected = {"unrelated.pt": b"keep"}
        if case == "occupied_path":
            # The second item's path, so the check covers every path of the batch.
            expected["video_fixed_1.pt"] = b"earlier"
        else:
            saves["fail"] = True
        for name, data in expected.items():
            (tmp_path / name).write_bytes(data)
        return expected

    @staticmethod
    def _generator():
        return MockVisualGen(
            video_output=_make_dummy_video_tensor().repeat(2, 1, 1, 1, 1), batch_aware=False
        )

    @_CASES
    def test_sync_route(self, tmp_path, saves, case):
        expected = self._arrange(tmp_path, saves, case)
        client = _create_server(self._generator())
        resp = client.post("/v1/videos/sync", json=self._BODY, headers=self._HEADERS)
        assert resp.status_code == 500, resp.text
        assert saves["calls"] == (1 if case == "failed_save" else 0)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == expected

    @pytest.mark.asyncio
    @_CASES
    async def test_async_route(self, tmp_path, saves, case):
        expected = self._arrange(tmp_path, saves, case)
        client = _create_async_client(self._generator())
        try:
            resp = await client.post("/v1/videos", json=self._BODY, headers=self._HEADERS)
            assert resp.status_code == 202, resp.text
            video_id = resp.json()["id"]
            assert await _adrive_job_to_completion(client, video_id) == "failed"
            deleted = await client.delete(f"/v1/videos/{video_id}")
        finally:
            await client.aclose()
        assert deleted.status_code == 200
        assert saves["calls"] == (1 if case == "failed_save" else 0)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == expected


@pytest.mark.parametrize("kind", ["mp4", "pt"], ids=["encoded", "tensor"])
class TestStagedSave:
    """Route saves are staged privately and published without replacing any entry."""

    @staticmethod
    def _save(kind, tmp_path, save, n=2):
        from types import SimpleNamespace

        from tensorrt_llm.serve.api.visual_gen.serving_videos import (
            _save_tensor_files,
            _save_video_files,
        )

        output = SimpleNamespace(save=lambda paths, **_: save(paths))
        if kind == "mp4":
            paths = [tmp_path / f"vid_{i}" for i in range(n)]
            return _save_video_files(output, paths, {"format": "mp4"})
        return _save_tensor_files(output, [tmp_path / f"vid_{i}.pt" for i in range(n)], "pt")

    @staticmethod
    def _temporary_directory(monkeypatch, path):
        """Point only the routes module's temporary-directory lookup at ``path``, which exists."""
        from types import SimpleNamespace

        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        assert os.path.isdir(path)
        monkeypatch.setattr(
            openai_video_routes,
            "tempfile",
            SimpleNamespace(gettempdir=lambda: str(path), mkdtemp=tempfile.mkdtemp),
        )

    @staticmethod
    def _write(paths, kind):
        written = [Path(f"{p}.mp4") if kind == "mp4" else Path(p) for p in paths]
        for path in written:
            path.write_bytes(b"ours")
        return written

    def test_a_save_publishes_its_files_and_leaves_no_staging(self, tmp_path, kind):
        saved = self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        names = [f"vid_0.{kind}", f"vid_1.{kind}"]
        assert [(p.parent, p.name) for p in saved] == [(tmp_path, n) for n in names]
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == dict.fromkeys(names, b"ours")

    def test_a_failed_save_keeps_a_file_another_writer_created(self, tmp_path, kind):
        other = tmp_path / f"vid_1.{kind}"

        def save(paths):
            self._write(paths[:1], kind)
            other.write_bytes(b"other")  # after the pre-check, while item 0 fails
            raise RuntimeError("encode failed")

        with pytest.raises(RuntimeError, match="encode failed"):
            self._save(kind, tmp_path, save)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {other.name: b"other"}

    def test_a_name_taken_after_an_earlier_item_published_is_refused(
        self, tmp_path, monkeypatch, kind
    ):
        other = tmp_path / f"vid_1.{kind}"
        link, item0_published = os.link, []

        def linking(src, dst):
            if Path(dst) == other:
                item0_published.append((tmp_path / f"vid_0.{kind}").exists())
            return link(src, dst)

        monkeypatch.setattr(os, "link", linking)

        def save(paths):
            written = self._write(paths, kind)
            other.write_bytes(b"other")
            return written

        with pytest.raises(FileExistsError, match="already exists") as refused:
            self._save(kind, tmp_path, save)
        assert str(tmp_path) not in str(refused.value)
        # Item 0 was published before item 1 collided; only item 0 is withdrawn.
        assert item0_published == [True]
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {other.name: b"other"}

    def test_a_staging_directory_that_cannot_be_made_names_no_path(
        self, tmp_path, monkeypatch, kind
    ):
        def mkdtemp(prefix, dir):
            raise PermissionError(errno.EACCES, "Permission denied", f"{dir}/{prefix}x")

        monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
        calls = []
        with pytest.raises(OSError, match="could not be written") as failed:
            self._save(kind, tmp_path, lambda paths: calls.append(paths) or [])
        assert str(tmp_path) not in str(failed.value) and calls == []
        assert list(tmp_path.iterdir()) == []

    def test_an_output_directory_removed_after_startup_is_made_again(self, tmp_path, kind):
        gone = tmp_path / "removed"
        saved = self._save(kind, gone, lambda paths: self._write(paths, kind))
        assert [p.parent for p in saved] == [gone, gone]
        assert sorted(p.name for p in gone.iterdir()) == [f"vid_0.{kind}", f"vid_1.{kind}"]

    def test_a_staging_directory_left_behind_is_logged(self, tmp_path, monkeypatch, kind):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        logged = MagicMock()
        monkeypatch.setattr(openai_video_routes, "logger", logged)
        monkeypatch.setattr(shutil, "rmtree", lambda path, ignore_errors=False: None)
        self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        assert any("left behind" in str(c.args[0]) for c in logged.warning.call_args_list)

    def test_a_failed_staged_write_names_no_path(self, tmp_path, kind):
        def save(paths):
            raise PermissionError(errno.EACCES, "Permission denied", str(paths[0]))

        with pytest.raises(OSError, match="could not be written") as failed:
            self._save(kind, tmp_path, save)
        assert str(tmp_path) not in str(failed.value)
        assert list(tmp_path.iterdir()) == []

    def test_an_ffmpeg_failure_keeps_its_reason_without_the_staging_directory(self, tmp_path, kind):
        def save(paths):
            target = f"{paths[0]}.mp4" if kind == "mp4" else paths[0]
            raise RuntimeError(f"ffmpeg encoding failed: {target}: Is a directory")

        with pytest.raises(RuntimeError) as failed:
            self._save(kind, tmp_path, save)
        assert str(failed.value) == (
            f"ffmpeg encoding failed: <output-dir>/vid_0.{kind}: Is a directory"
        )
        assert list(tmp_path.iterdir()) == []

    def test_a_failed_staged_write_logs_its_traceback(self, tmp_path, monkeypatch, kind):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        # The autospec keeps the logger's own signature, so a keyword it does not take fails.
        logged = create_autospec(openai_video_routes.logger, spec_set=True)
        monkeypatch.setattr(openai_video_routes, "logger", logged)

        def save(paths):
            raise PermissionError(errno.EACCES, "Permission denied", str(paths[0]))

        with pytest.raises(OSError, match="could not be written"):
            self._save(kind, tmp_path, save)
        [message] = [c.args[0] for c in logged.error.call_args_list]
        assert "Traceback" in message and "PermissionError" in message

    def test_an_ffmpeg_failure_keeps_no_temporary_directory(self, tmp_path, monkeypatch, kind):
        real = tmp_path / "real-tmp"
        real.mkdir()
        (tmp_path / "tmp").symlink_to(real)
        self._temporary_directory(monkeypatch, tmp_path / "tmp")
        out = tmp_path / "out"

        def save(paths):
            raise RuntimeError(
                f"ffmpeg encoding failed: {tmp_path}/tmp/tmpa/audio.wav: No space left on device"
                f" ({os.path.realpath(real)}/tmpa/audio.wav)"
            )

        with pytest.raises(RuntimeError) as failed:
            self._save(kind, out, save)
        assert str(failed.value) == (
            "ffmpeg encoding failed: <temp-dir>/tmpa/audio.wav: No space left on device"
            " (<temp-dir>/tmpa/audio.wav)"
        )

    @pytest.mark.parametrize("temp", ["root", "sibling"])
    def test_an_ffmpeg_failure_masks_whole_directories_only(
        self, tmp_path, monkeypatch, kind, temp
    ):
        root = tmp_path / "tmp"
        root.mkdir()
        self._temporary_directory(monkeypatch, "/" if temp == "root" else root)

        def save(paths):
            target = f"{paths[0]}.mp4" if kind == "mp4" else paths[0]
            raise RuntimeError(
                f"ffmpeg encoding failed: {target}: I/O error ({root}-other/x /srv{root}/y)"
            )

        with pytest.raises(RuntimeError) as failed:
            self._save(kind, tmp_path / "out", save)
        assert str(failed.value) == (
            f"ffmpeg encoding failed: <output-dir>/vid_0.{kind}: I/O error ({root}-other/x /srv{root}/y)"
        )

    def test_an_ffmpeg_failure_masks_the_default_temporary_directory_once(
        self, tmp_path, monkeypatch, kind
    ):
        self._temporary_directory(monkeypatch, "/tmp")

        def save(paths):
            target = f"{paths[0]}.mp4" if kind == "mp4" else paths[0]
            raise RuntimeError(
                f"ffmpeg encoding failed: {target}: /tmp/tmpabc/audio.wav: I/O error"
                " (/tmp-other/preset)"
            )

        with pytest.raises(RuntimeError) as failed:
            self._save(kind, tmp_path / "out", save)
        assert str(failed.value) == (
            f"ffmpeg encoding failed: <output-dir>/vid_0.{kind}: <temp-dir>/tmpabc/audio.wav:"
            " I/O error (/tmp-other/preset)"
        )

    def test_an_ffmpeg_failure_naming_the_staging_directory_in_another_form_is_withheld(
        self, tmp_path, kind
    ):
        # ffmpeg prints a control character in a path as "?", so the literal path does not match.
        out = tmp_path / "stable-\atenant"

        def save(paths):
            target = f"{paths[0]}.mp4" if kind == "mp4" else str(paths[0])
            raise RuntimeError(f"ffmpeg encoding failed: {target.replace(chr(7), '?')}: too large")

        with pytest.raises(RuntimeError) as failed:
            self._save(kind, out, save)
        assert str(failed.value) == "ffmpeg encoding failed; the reason is in the server log."

    def test_an_ffmpeg_failure_masks_directories_with_pattern_characters(
        self, tmp_path, monkeypatch, kind
    ):
        temp = tmp_path / "tmp.*+?"
        temp.mkdir()
        self._temporary_directory(monkeypatch, temp)

        def save(paths):
            target = f"{paths[0]}.mp4" if kind == "mp4" else paths[0]
            raise RuntimeError(f"ffmpeg encoding failed: {target}: {temp}/a.wav: I/O error")

        with pytest.raises(RuntimeError) as failed:
            self._save(kind, tmp_path / "out[1]^$", save)
        assert str(failed.value) == (
            f"ffmpeg encoding failed: <output-dir>/vid_0.{kind}: <temp-dir>/a.wav: I/O error"
        )

    def test_an_ffmpeg_failure_masks_directories_after_brackets_and_marks(
        self, tmp_path, monkeypatch, kind
    ):
        temp = tmp_path / "tmp"
        temp.mkdir()
        self._temporary_directory(monkeypatch, temp)

        def save(paths):
            target = f"{paths[0]}.mp4" if kind == "mp4" else paths[0]
            raise RuntimeError(
                f"ffmpeg encoding failed: [{target}] <{temp}/a> `{temp}/b` |{temp}/c @{temp}/d"
            )

        with pytest.raises(RuntimeError) as failed:
            self._save(kind, tmp_path / "out", save)
        assert str(failed.value) == (
            f"ffmpeg encoding failed: [<output-dir>/vid_0.{kind}] <<temp-dir>/a>"
            " `<temp-dir>/b` |<temp-dir>/c @<temp-dir>/d"
        )

    def test_another_save_error_is_unchanged(self, tmp_path, kind):
        def save(paths):
            raise RuntimeError("Async generation intentionally failed")

        with pytest.raises(RuntimeError, match="^Async generation intentionally failed$"):
            self._save(kind, tmp_path, save)

    def test_a_failed_link_rolls_back_and_names_no_path(self, tmp_path, monkeypatch, kind):
        link = os.link

        def failing_second_link(src, dst):
            if Path(dst).name.startswith("vid_1"):
                raise OSError(errno.EIO, "Input/output error", str(src), None, str(dst))
            return link(src, dst)

        monkeypatch.setattr(os, "link", failing_second_link)
        with pytest.raises(OSError, match="could not be written") as failed:
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        assert str(tmp_path) not in str(failed.value)
        assert list(tmp_path.iterdir()) == []  # item 0 withdrawn, no staging left

    @staticmethod
    def _without_hard_links(monkeypatch):
        def no_link(src, dst):
            raise PermissionError(errno.EPERM, "Operation not permitted", str(src), None, str(dst))

        monkeypatch.setattr(os, "link", no_link)

    @staticmethod
    def _track_descriptors(monkeypatch):
        """Return the descriptors ``os.open`` hands out from now on and ``os.close`` has not closed."""
        open_, close = os.open, os.close
        held = set()

        def opening(*args, **kwargs):
            fd = open_(*args, **kwargs)
            held.add(fd)
            return fd

        def closing(fd):
            held.discard(fd)
            return close(fd)

        monkeypatch.setattr(os, "open", opening)
        monkeypatch.setattr(os, "close", closing)
        return held

    def test_without_hard_links_a_save_publishes_its_files(self, tmp_path, monkeypatch, kind):
        self._without_hard_links(monkeypatch)
        held = self._track_descriptors(monkeypatch)
        saved = self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        names = [f"vid_0.{kind}", f"vid_1.{kind}"]
        assert [(p.parent, p.name) for p in saved] == [(tmp_path, n) for n in names]
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == dict.fromkeys(names, b"ours")
        assert held == set()

    def test_without_hard_links_a_name_taken_during_the_save_is_refused(
        self, tmp_path, monkeypatch, kind
    ):
        self._without_hard_links(monkeypatch)
        other = tmp_path / f"vid_1.{kind}"

        def save(paths):
            written = self._write(paths, kind)
            other.write_bytes(b"other")
            return written

        with pytest.raises(FileExistsError, match="already exists"):
            self._save(kind, tmp_path, save)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {other.name: b"other"}

    def test_without_hard_links_the_staging_is_removed_with_no_descriptor_held(
        self, tmp_path, monkeypatch, kind
    ):
        # Item 1's reservation fails as it would when descriptors run out. The batch rolls
        # back, and every descriptor the save opened is closed before the staging directory
        # is removed, so its removal does not compete with them.
        open_, rmtree = os.open, shutil.rmtree
        opened, open_at_removal = [], []

        def opening(path, flags, *args, **kwargs):
            if flags & os.O_EXCL and Path(path).name.startswith("vid_1"):
                raise OSError(errno.EMFILE, "Too many open files", str(path))
            fd = open_(path, flags, *args, **kwargs)
            if not kwargs:
                opened.append(fd)
            return fd

        def removing(path, ignore_errors=False):
            for fd in opened:
                with contextlib.suppress(OSError):
                    os.fstat(fd)
                    open_at_removal.append(fd)
            return rmtree(path, ignore_errors=ignore_errors)

        self._without_hard_links(monkeypatch)
        monkeypatch.setattr(os, "open", opening)
        monkeypatch.setattr(shutil, "rmtree", removing)
        with pytest.raises(OSError, match="could not be written") as failed:
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        assert str(tmp_path) not in str(failed.value)
        assert open_at_removal == []
        assert list(tmp_path.iterdir()) == []

    def test_without_hard_links_a_batch_out_of_descriptors_leaves_nothing(self, tmp_path, kind):
        # A real descriptor limit in a child process: five files, four free descriptors, so a
        # reservation fails with EMFILE part way through the batch.
        script = textwrap.dedent(
            """
            import errno, os, resource, sys
            from pathlib import Path
            from types import SimpleNamespace

            from tensorrt_llm.serve.api.visual_gen.serving_videos import (
                _save_tensor_files,
                _save_video_files,
            )


            def no_link(src, dst):
                raise PermissionError(errno.EPERM, "Operation not permitted")


            os.link = no_link
            out, kind = Path(sys.argv[1]), sys.argv[2]


            def save(paths, **_):
                written = [Path(f"{p}.mp4") if kind == "mp4" else Path(p) for p in paths]
                for path in written:
                    path.write_bytes(b"ours")
                return written


            output = SimpleNamespace(save=save)
            # torch.compile() in NGC 26.11 PyTorch (pytorch/pytorch#198747) hashes torch_key
            # and triton_key on background threads that open files. Wait for those tasks so the
            # descriptor snapshot below is stable; remove once no supported build prefetches them.
            codecache = sys.modules.get("torch._inductor.codecache")
            if codecache is not None:
                for key_name in ("torch_key", "triton_key"):
                    key_fn = getattr(codecache, key_name, None)
                    if callable(key_fn) and hasattr(key_fn, "prefetch"):
                        key_fn()
            held = set()
            for name in os.listdir("/proc/self/fd"):
                try:
                    os.fstat(int(name))
                except OSError:
                    continue  # the descriptor listdir itself used
                held.add(int(name))
            limit = free = 0
            while free < 4:  # the limit bounds descriptor numbers, not their count
                free += limit not in held
                limit += 1
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
            probe = []
            try:
                for _ in range(4):
                    probe.append(os.open(os.devnull, os.O_RDONLY))
                try:
                    extra = os.open(os.devnull, os.O_RDONLY)
                except OSError as e:
                    assert e.errno == errno.EMFILE, e
                else:
                    os.close(extra)
                    raise AssertionError("more than four descriptors are free")
                while probe:
                    os.close(probe.pop())
                try:
                    if kind == "mp4":
                        paths = [out / f"vid_{i}" for i in range(5)]
                        _save_video_files(output, paths, {"format": "mp4"})
                    else:
                        _save_tensor_files(output, [out / f"vid_{i}.pt" for i in range(5)], "pt")
                except OSError as e:
                    print("refused:", e)
                else:
                    print("published")
            finally:
                while probe:
                    os.close(probe.pop())
                resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path), kind],
            capture_output=True,
            text=True,
            env={**os.environ, "CBTS_PERIODIC_SAVE_SECONDS": "3600"},
            timeout=600,
        )
        assert result.returncode == 0, result.stderr
        assert "refused: The video output could not be written." in result.stdout
        assert list(tmp_path.iterdir()) == []

    def test_without_hard_links_a_failed_close_after_a_failed_replace_keeps_the_error(
        self, tmp_path, monkeypatch, kind
    ):
        open_, close = os.open, os.close
        reservations = []

        def opening(path, flags, *args, **kwargs):
            fd = open_(path, flags, *args, **kwargs)
            if flags & os.O_EXCL:
                reservations.append(fd)
            return fd

        def closing(fd):
            close(fd)
            if fd in reservations:
                raise OSError(errno.EIO, "Input/output error")

        def failing_replace(src, dst):
            raise OSError(errno.EIO, "Input/output error", str(src), None, str(dst))

        self._without_hard_links(monkeypatch)
        monkeypatch.setattr(os, "open", opening)
        monkeypatch.setattr(os, "close", closing)
        monkeypatch.setattr(os, "replace", failing_replace)
        with pytest.raises(OSError, match="could not be written") as failed:
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        assert str(tmp_path) not in str(failed.value)
        assert list(tmp_path.iterdir()) == []

    def test_without_hard_links_a_failed_close_after_publication_is_logged(
        self, tmp_path, monkeypatch, kind
    ):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        logged = MagicMock()
        monkeypatch.setattr(openai_video_routes, "logger", logged)
        open_, close = os.open, os.close
        reservations = []

        def opening(path, flags, *args, **kwargs):
            fd = open_(path, flags, *args, **kwargs)
            if flags & os.O_EXCL:
                reservations.append(fd)
            return fd

        def closing(fd):
            close(fd)
            if fd in reservations:
                raise OSError(errno.EIO, "Input/output error")

        self._without_hard_links(monkeypatch)
        monkeypatch.setattr(os, "open", opening)
        monkeypatch.setattr(os, "close", closing)
        saved = self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        names = [f"vid_0.{kind}", f"vid_1.{kind}"]
        assert [p.name for p in saved] == names
        assert sorted(p.name for p in tmp_path.iterdir()) == names
        assert any("close failed" in str(c.args[0]) for c in logged.warning.call_args_list)

    def test_without_hard_links_a_failed_replace_publishes_nothing(
        self, tmp_path, monkeypatch, kind
    ):
        def failing_replace(src, dst):
            raise OSError(errno.EIO, "Input/output error", str(src), None, str(dst))

        self._without_hard_links(monkeypatch)
        monkeypatch.setattr(os, "replace", failing_replace)
        held = self._track_descriptors(monkeypatch)
        with pytest.raises(OSError, match="could not be written") as failed:
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        assert str(tmp_path) not in str(failed.value)
        assert list(tmp_path.iterdir()) == []  # the reservation is removed after both tries
        assert held == set()

    def test_without_hard_links_a_replace_refused_while_reserved_is_retried_closed(
        self, tmp_path, monkeypatch, kind
    ):
        # A file system that refuses to replace an open file: the first replace of each name
        # fails with EBUSY, and the retry, with the reservation closed, publishes it.
        replace, open_ = os.replace, os.open
        reservations, refused = {}, []

        def opening(path, flags, *args, **kwargs):
            fd = open_(path, flags, *args, **kwargs)
            if flags & os.O_EXCL:
                reservations[Path(path)] = fd
            return fd

        def replacing(src, dst):
            fd = reservations[Path(dst)]
            try:
                os.fstat(fd)
            except OSError:
                return replace(src, dst)  # the reservation is closed
            refused.append(Path(dst).name)
            raise OSError(errno.EBUSY, "Device or resource busy", str(src), None, str(dst))

        self._without_hard_links(monkeypatch)
        monkeypatch.setattr(os, "open", opening)
        monkeypatch.setattr(os, "replace", replacing)
        held = self._track_descriptors(monkeypatch)
        saved = self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        names = [f"vid_0.{kind}", f"vid_1.{kind}"]
        assert refused == names
        assert [p.name for p in saved] == names
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == dict.fromkeys(names, b"ours")
        assert held == set()

    def test_without_hard_links_rollback_keeps_a_file_that_replaced_a_published_one(
        self, tmp_path, monkeypatch, kind
    ):
        # Another writer replaces published item 0 and then takes item 1's name, so item 1
        # collides and the batch rolls back. The rollback must keep the other writer's item 0,
        # even where the file system hands it the inode the published item 0 had.
        replace, open_ = os.replace, os.open
        item0, item1 = tmp_path / f"vid_0.{kind}", tmp_path / f"vid_1.{kind}"
        pins = []

        def opening(path, flags, *args, **kwargs):
            fd = open_(path, flags, *args, **kwargs)
            if flags == os.O_RDONLY and not kwargs:
                pins.append(fd)
            return fd

        def replacing(src, dst):
            replace(src, dst)
            if Path(dst) == item0:
                # The save still holds published item 0 open, so its inode cannot be reused.
                assert any(os.path.samestat(os.fstat(fd), os.lstat(item0)) for fd in pins)
                item0.unlink()
                item0.write_bytes(b"other 0")
                item1.write_bytes(b"other 1")

        self._without_hard_links(monkeypatch)
        monkeypatch.setattr(os, "open", opening)
        monkeypatch.setattr(os, "replace", replacing)
        held = self._track_descriptors(monkeypatch)
        with pytest.raises(FileExistsError, match="already exists"):
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
            item0.name: b"other 0",
            item1.name: b"other 1",
        }
        assert held == set()

    @pytest.mark.parametrize("item", [0, 1, 2])
    @pytest.mark.parametrize("hard_links", [True, False], ids=["link", "no-link"])
    def test_a_publication_that_took_effect_before_its_error_is_withdrawn(
        self, tmp_path, monkeypatch, kind, item, hard_links
    ):
        # A lost reply on network storage: the call takes effect on disk, then raises.
        name = f"vid_{item}.{kind}"
        call = "link" if hard_links else "replace"
        effective = getattr(os, call)

        def took_effect_then_failed(src, dst):
            effective(src, dst)
            if Path(dst).name == name:
                raise OSError(errno.EIO, "Input/output error", str(src), None, str(dst))

        if not hard_links:
            self._without_hard_links(monkeypatch)
        monkeypatch.setattr(os, call, took_effect_then_failed)
        with pytest.raises(OSError, match="could not be written") as failed:
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind), n=3)
        assert str(tmp_path) not in str(failed.value)
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("item", [0, 1, 2])
    def test_a_replayed_link_that_finds_its_own_entry_is_withdrawn(
        self, tmp_path, monkeypatch, kind, item
    ):
        # A lost success reply and a retry: the link takes effect, and the retry finds the entry.
        name, link = f"vid_{item}.{kind}", os.link

        def replayed(src, dst):
            link(src, dst)
            if Path(dst).name == name:
                link(src, dst)

        monkeypatch.setattr(os, "link", replayed)
        with pytest.raises(FileExistsError, match="already exists"):
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind), n=3)
        assert list(tmp_path.iterdir()) == []

    def test_a_rollback_that_cannot_find_a_staged_file_is_a_warning(
        self, tmp_path, monkeypatch, kind
    ):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        logged = MagicMock()
        monkeypatch.setattr(openai_video_routes, "logger", logged)
        link, item1 = os.link, tmp_path / f"vid_1.{kind}"

        def linking(src, dst):
            if Path(dst) == item1:
                for staged in Path(src).parent.iterdir():
                    staged.unlink()  # the staged files are gone before the rollback
                raise FileExistsError(errno.EEXIST, "File exists", str(src), None, str(dst))
            return link(src, dst)

        monkeypatch.setattr(os, "link", linking)
        with pytest.raises(FileExistsError, match="already exists"):
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        # Item 0 cannot be told apart from another writer's file, so it is kept and reported.
        assert [p.name for p in tmp_path.iterdir()] == [f"vid_0.{kind}"]
        assert any("rollback left" in str(c.args[0]) for c in logged.warning.call_args_list)

    def test_a_published_file_already_gone_at_rollback_is_not_a_warning(
        self, tmp_path, monkeypatch, kind
    ):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        logged = MagicMock()
        monkeypatch.setattr(openai_video_routes, "logger", logged)
        link, item0, item1 = os.link, tmp_path / f"vid_0.{kind}", tmp_path / f"vid_1.{kind}"

        def linking(src, dst):
            if Path(dst) == item1:
                item0.unlink()  # another writer removes published item 0
                item1.write_bytes(b"other")
            return link(src, dst)

        monkeypatch.setattr(os, "link", linking)
        with pytest.raises(FileExistsError, match="already exists"):
            self._save(kind, tmp_path, lambda paths: self._write(paths, kind))
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {item1.name: b"other"}
        assert not any("rollback left" in str(c.args[0]) for c in logged.warning.call_args_list)

    def test_a_link_placed_at_a_name_during_the_save_is_not_followed(self, tmp_path, kind):
        target = tmp_path / "target.bin"
        target.write_bytes(b"target")
        link = tmp_path / f"vid_0.{kind}"

        def save(paths):
            link.symlink_to(target)
            return self._write(paths, kind)

        with pytest.raises(FileExistsError, match="already exists"):
            self._save(kind, tmp_path, save)
        assert link.is_symlink() and target.read_bytes() == b"target"
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted([target.name, link.name])


class TestStagingErrorsNameNoPath:
    """An OS error of a route save's staging, its write or its publication is logged with its
    paths; the client, the job's error, status and list get a message without them."""

    @staticmethod
    def _inject(monkeypatch, failure):
        if failure == "staging_directory":

            def mkdtemp(prefix, dir):
                raise PermissionError(errno.EACCES, "Permission denied", f"{dir}/{prefix}x")

            monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
        elif failure == "staged_write":

            def save(output, path, **kwargs):
                raise OSError(errno.ENOSPC, "No space left on device", str(path[0]))

            monkeypatch.setattr(VisualGenOutput, "save", save)
        else:

            def link(src, dst):
                raise OSError(errno.EIO, "Input/output error", str(src), None, str(dst))

            monkeypatch.setattr(os, "link", link)

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["staging_directory", "staged_write", "publication"])
    @pytest.mark.parametrize("fmt", ["mp4", "pt"], ids=["encoded", "tensor"])
    @pytest.mark.parametrize("route", ["sync", "async"])
    async def test_the_client_error_names_no_server_path(
        self, tmp_path, monkeypatch, route, fmt, failure
    ):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        logged = MagicMock()
        monkeypatch.setattr(openai_video_routes, "logger", logged)
        self._inject(monkeypatch, failure)
        body = {"prompt": "staging", "size": "64x64", "seconds": 1.0, "fps": 8, "format": fmt}
        headers = {"content-type": "application/json"}
        client = _create_async_client(MockVisualGen(video_output=_make_dummy_video_tensor()))
        try:
            if route == "sync":
                resp = await client.post("/v1/videos/sync", json=body, headers=headers)
                assert resp.status_code == 500, resp.text
                seen = [resp.text]
            else:
                resp = await client.post("/v1/videos", json=body, headers=headers)
                assert resp.status_code == 202, resp.text
                video_id = resp.json()["id"]
                assert await _adrive_job_to_completion(client, video_id) == "failed"
                job = await VIDEO_STORE.get(video_id)
                status = await client.get(f"/v1/videos/{video_id}")
                listed = await client.get("/v1/videos")
                assert status.status_code == 200 and listed.status_code == 200
                seen = [job.error, status.text, listed.text]
        finally:
            await client.aclose()
        assert all("could not be written" in text for text in seen)
        assert all(str(tmp_path) not in text for text in seen)
        assert any(str(tmp_path) in str(c.args[0]) for c in logged.error.call_args_list)
        assert list(tmp_path.iterdir()) == []


class TestFfmpegFailureNamesNoStagingDirectory:
    """An ffmpeg failure keeps its file name and reason but not the staging or temporary directory."""

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["sync", "async"])
    async def test_the_client_error(self, tmp_path, monkeypatch, route):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        monkeypatch.setattr(openai_video_routes, "logger", MagicMock())

        def save(output, path, **kwargs):
            raise RuntimeError(f"ffmpeg encoding failed: {path[0]}.mp4: Is a directory")

        monkeypatch.setattr(VisualGenOutput, "save", save)
        body = {"prompt": "ffmpeg", "size": "64x64", "seconds": 1.0, "fps": 8, "format": "mp4"}
        headers = {"content-type": "application/json"}
        client = _create_async_client(MockVisualGen(video_output=_make_dummy_video_tensor()))
        try:
            if route == "sync":
                resp = await client.post("/v1/videos/sync", json=body, headers=headers)
                assert resp.status_code == 500, resp.text
                seen = [resp.text]
            else:
                resp = await client.post("/v1/videos", json=body, headers=headers)
                assert resp.status_code == 202, resp.text
                video_id = resp.json()["id"]
                assert await _adrive_job_to_completion(client, video_id) == "failed"
                job = await VIDEO_STORE.get(video_id)
                status = await client.get(f"/v1/videos/{video_id}")
                assert status.status_code == 200
                seen = [job.error, status.text]
        finally:
            await client.aclose()
        assert all(
            "<output-dir>/video_" in text and "_0.mp4: Is a directory" in text for text in seen
        )
        assert all(str(tmp_path) not in text for text in seen)

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["sync", "async"])
    async def test_the_client_error_names_no_temporary_directory(
        self, tmp_path, monkeypatch, route
    ):
        from types import SimpleNamespace

        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        temp = tmp_path / "tmp"
        temp.mkdir()
        # Only the routes module's lookup moves; the process's temporary directory stays.
        monkeypatch.setattr(
            openai_video_routes,
            "tempfile",
            SimpleNamespace(gettempdir=lambda: str(temp), mkdtemp=tempfile.mkdtemp),
        )
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path / "media"))
        monkeypatch.setattr(openai_video_routes, "logger", MagicMock())

        def save(output, path, **kwargs):
            raise RuntimeError(f"ffmpeg encoding failed: {temp}/tmpa/audio.wav: No space left")

        monkeypatch.setattr(VisualGenOutput, "save", save)
        body = {"prompt": "ffmpeg", "size": "64x64", "seconds": 1.0, "fps": 8, "format": "mp4"}
        headers = {"content-type": "application/json"}
        client = _create_async_client(MockVisualGen(video_output=_make_dummy_video_tensor()))
        try:
            if route == "sync":
                resp = await client.post("/v1/videos/sync", json=body, headers=headers)
                assert resp.status_code == 500, resp.text
                seen = [resp.text]
            else:
                resp = await client.post("/v1/videos", json=body, headers=headers)
                assert resp.status_code == 202, resp.text
                video_id = resp.json()["id"]
                assert await _adrive_job_to_completion(client, video_id) == "failed"
                job = await VIDEO_STORE.get(video_id)
                status = await client.get(f"/v1/videos/{video_id}")
                assert status.status_code == 200
                seen = [job.error, status.text]
        finally:
            await client.aclose()
        assert all("<temp-dir>/tmpa/audio.wav: No space left" in text for text in seen)
        assert all(str(tmp_path) not in text for text in seen)


class TestOccupiedOutputPath:
    """A refused occupied output path is named in the server log, never to the client."""

    @pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
    @pytest.mark.asyncio
    @pytest.mark.parametrize("fmt", ["mp4", "pt"], ids=["encoded", "tensor"])
    @pytest.mark.parametrize("route", ["sync", "async"])
    async def test_the_client_error_names_no_server_path(self, tmp_path, monkeypatch, route, fmt):
        from types import SimpleNamespace

        from tensorrt_llm.serve.api.visual_gen import serving_videos as openai_video_routes

        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        monkeypatch.setattr(
            openai_video_routes,
            "uuid",
            SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="fixed")),
        )
        logged = MagicMock()
        monkeypatch.setattr(openai_video_routes, "logger", logged)
        occupied = tmp_path / f"video_fixed_0.{fmt}"
        occupied.write_bytes(b"earlier")
        body = {"prompt": "occupied", "size": "64x64", "seconds": 1.0, "fps": 8, "format": fmt}
        headers = {"content-type": "application/json"}
        client = _create_async_client(MockVisualGen(video_output=_make_dummy_video_tensor()))
        try:
            if route == "sync":
                resp = await client.post("/v1/videos/sync", json=body, headers=headers)
                assert resp.status_code == 500, resp.text
                seen = [resp.text]
            else:
                resp = await client.post("/v1/videos", json=body, headers=headers)
                assert resp.status_code == 202, resp.text
                video_id = resp.json()["id"]
                assert await _adrive_job_to_completion(client, video_id) == "failed"
                job = await VIDEO_STORE.get(video_id)
                status = await client.get(f"/v1/videos/{video_id}")
                listed = await client.get("/v1/videos")
                assert status.status_code == 200 and listed.status_code == 200
                seen = [job.error, status.text, listed.text]
        finally:
            await client.aclose()
        assert all("already exists" in text for text in seen)
        assert all(str(tmp_path) not in text and "video_fixed_0" not in text for text in seen)
        assert any(str(occupied) in str(c.args[0]) for c in logged.error.call_args_list)
        assert occupied.read_bytes() == b"earlier"


class TestVideoTimingValidation:
    """Numeric optionals on ``VideoGenerationRequest`` reject zero /
    negative values so divisions and frame-count math downstream can
    trust the value."""

    @pytest.mark.parametrize(
        "field,value",
        [
            ("fps", 0),
            ("frame_rate", -1),
            ("num_frames", 0),
            ("num_frames", -3),
            ("seconds", 0),
            ("seconds", -2.5),
        ],
    )
    def test_non_positive_timing_field_rejected(self, video_client, field, value):
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "bad timing",
                "size": "32x32",
                field: value,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422, message_contains=field)


class TestImageResponseFormatMetadata:
    """``ImageGenerationResponse.output_format`` reflects the
    requested encoding so clients that introspect the response know
    how to decode the bytes / read the URL."""

    @pytest.mark.parametrize(
        "fmt",
        ["png", "webp", "jpeg", "safetensors", "pt"],
    )
    def test_response_carries_requested_format(self, image_client, fmt):
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": f"metadata for {fmt}",
                "response_format": "b64_json",
                "format": fmt,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["output_format"] == fmt


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVideoZeroFrameDerivationRejected:
    """``seconds * frame_rate`` that floors to zero frames must be
    rejected with HTTP 400 + LLM envelope rather than reaching the
    encoder with a 0-frame video."""

    def test_subsecond_seconds_below_one_frame_returns_400(self, video_client):
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "way too short",
                "size": "32x32",
                "seconds": 0.01,
                "fps": 8,
            },
            headers={"content-type": "application/json"},
        )
        # int(0.01 * 8) == 0 — conversion raises ValueError → 400.
        assert resp.status_code == 400
        _assert_llm_envelope(
            resp.json(),
            code=400,
            message_contains="Derived frame count",
        )

    def test_seconds_without_frame_rate_returns_400(self, video_client):
        """``seconds`` set but neither the request nor the pipeline default
        declares a ``frame_rate``: the parser must reject the request with
        HTTP 400 instead of silently dropping the duration and returning the
        pipeline's default ``num_frames``."""
        video_client.mock_gen.executor.default_generation_params.pop("frame_rate", None)
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "duration without fps",
                "size": "32x32",
                "seconds": 1.0,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400
        _assert_llm_envelope(
            resp.json(),
            code=400,
            message_contains="frame_rate",
        )

    def test_explicit_num_frames_one_is_accepted(self, video_client):
        """The caller can bypass the derivation by passing ``num_frames``
        directly; the request must succeed."""
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "explicit single frame",
                "size": "32x32",
                "num_frames": 1,
                "fps": 8,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 200


class TestImageBatchCap:
    """``ImageGenerationRequest.n`` is capped at 10 to bound resource
    usage. ``n=10`` is accepted; ``n=11`` and ``n=100000`` are
    rejected at the schema layer with HTTP 422 + LLM envelope."""

    def test_n_equal_to_ten_accepted(self, image_client):
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "ten images",
                "response_format": "b64_json",
                "size": "32x32",
                "n": 10,
            },
        )
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 10

    @pytest.mark.parametrize("n", [11, 100000])
    def test_n_above_cap_rejected(self, image_client, n):
        resp = image_client.post(
            "/v1/images/generations",
            json={
                "prompt": "too many",
                "response_format": "b64_json",
                "size": "32x32",
                "n": n,
            },
        )
        assert resp.status_code == 422
        _assert_llm_envelope(resp.json(), code=422, message_contains="n")


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVideoFrameBudgetCap:
    """Upper bounds keep unbounded work / memory requests from reaching
    the engine. The defaults (a minute of video at 120 fps) are
    generous enough for common workloads; clients hitting the cap can
    raise it at deployment time."""

    @pytest.mark.parametrize(
        "field,value,boundary",
        [
            ("num_frames", 7200, "accepted"),
            ("num_frames", 7201, "rejected"),
            ("num_frames", 1_000_000, "rejected"),
            ("seconds", 60.0, "accepted"),
            ("seconds", 60.1, "rejected"),
            ("seconds", 1.0e9, "rejected"),
            ("fps", 120.0, "accepted"),
            ("fps", 120.1, "rejected"),
            ("fps", 1.0e6, "rejected"),
        ],
    )
    def test_frame_budget_bounds(self, video_client, field, value, boundary):
        payload = {
            "prompt": "boundary",
            "size": "32x32",
        }
        if field != "num_frames":
            # Pair seconds/fps with a sane partner to avoid the
            # derived-zero-frames check; pass num_frames otherwise.
            payload.update({"seconds": 1.0, "fps": 8})
        payload[field] = value
        resp = video_client.post(
            "/v1/videos/sync",
            json=payload,
            headers={"content-type": "application/json"},
        )
        if boundary == "accepted":
            # The schema accepts the value at the boundary. The
            # downstream pipeline may still 200 or 500 depending on
            # the mock's tensor shape; the relevant assertion is that
            # the request did not fall into the schema-rejection path.
            assert resp.status_code != 422, resp.text
        else:
            assert resp.status_code == 422
            _assert_llm_envelope(resp.json(), code=422, message_contains=field)


class TestVideoJobFractionalFps:
    """``VideoJob.fps`` is a float so cinematic frame rates like
    23.976 / 29.97 round-trip through the queued metadata instead of
    being truncated to int."""

    @pytest.mark.parametrize("rate", [23.976, 29.97, 59.94])
    def test_async_job_metadata_preserves_fractional_fps(self, video_client, rate):
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "fractional fps",
                "size": "32x32",
                "seconds": 1.0,
                "fps": rate,
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["fps"] == rate

    def test_async_job_metadata_uses_resolved_default_fps(self, video_client):
        """When the request omits ``fps``/``frame_rate``, the queued
        ``VideoJob`` reports the pipeline-default rate that the
        conversion layer resolved on ``params.frame_rate`` — not
        ``None`` — so polling clients see accurate metadata for a
        video encoded at the model default."""
        # Force a known default on the mock pipeline so the assertion
        # is deterministic. ``MockVisualGen.default_params`` builds a
        # fresh ``VisualGenParams``; patching the property here lets
        # the test pretend the pipeline default is 12 fps.
        from tensorrt_llm.visual_gen import VisualGenParams

        class _FixedDefaultGen(MockVisualGen):
            @property
            def default_params(self):
                return VisualGenParams(frame_rate=12.0)

        gen = _FixedDefaultGen(video_output=_make_dummy_video_tensor())
        # The fixture installs media storage env vars; mirror that.
        os.environ["TRTLLM_MEDIA_STORAGE_PATH"] = (
            os.path.dirname(video_client.app.state.__dict__.get("media_storage_path", "/tmp/_vg"))
            or "/tmp/_vg"
        )
        try:
            client = _create_server(gen)
            resp = client.post(
                "/v1/videos",
                json={
                    "prompt": "no fps sent",
                    "size": "32x32",
                    "seconds": 1.0,
                },
                headers={"content-type": "application/json"},
            )
            assert resp.status_code == 202
            body = resp.json()
            assert body["fps"] == 12.0
        finally:
            os.environ.pop("TRTLLM_MEDIA_STORAGE_PATH", None)


def _raise_value_error(_fmt):
    raise ValueError("ffmpeg not available; encoder format unsupported")


def _raise_runtime_error(_fmt):
    raise RuntimeError("MP4 (H.264) format requires ffmpeg to be installed.")


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVideoEncoderFailsFast:
    """When an encoder format can't be resolved, the sync and async
    video routes must reject the request before any GPU generation
    runs. ``resolve_video_format`` raises ``ValueError`` for genuinely
    unsupported format strings and ``RuntimeError`` for the
    missing-ffmpeg case on ``format='mp4'``; both must surface as a
    400, not a 500."""

    @pytest.mark.parametrize(
        "raiser",
        [_raise_value_error, _raise_runtime_error],
        ids=["unsupported_format", "missing_ffmpeg"],
    )
    def test_sync_route_fails_before_generate(self, video_client, monkeypatch, raiser):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as routes

        monkeypatch.setattr(
            routes,
            "resolve_video_format",
            (raiser),
        )
        # Record whether the generator was called so the assertion
        # locks in the fail-fast contract.
        video_client.mock_gen.last_inputs = None
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "mp4 without ffmpeg",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "mp4",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400
        assert video_client.mock_gen.last_inputs is None, (
            "generate() must not run when the encoder format is unsupported"
        )

    @pytest.mark.parametrize(
        "raiser",
        [_raise_value_error, _raise_runtime_error],
        ids=["unsupported_format", "missing_ffmpeg"],
    )
    def test_async_route_fails_before_queue(self, video_client, monkeypatch, raiser):
        from tensorrt_llm.serve.api.visual_gen import serving_videos as routes

        monkeypatch.setattr(
            routes,
            "resolve_video_format",
            (raiser),
        )
        video_client.mock_gen.last_inputs = None
        resp = video_client.post(
            "/v1/videos",
            json={
                "prompt": "mp4 without ffmpeg",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "mp4",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400
        assert video_client.mock_gen.last_inputs is None

    def test_sync_route_tensor_format_unaffected(self, video_client, monkeypatch):
        """Tensor formats have no encoder dependency; a broken
        ``resolve_video_format`` must not affect them."""
        from tensorrt_llm.serve.api.visual_gen import serving_videos as routes

        monkeypatch.setattr(routes, "resolve_video_format", _raise_value_error)
        resp = video_client.post(
            "/v1/videos/sync",
            json={
                "prompt": "tensor unaffected",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "safetensors",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 200


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestAsyncVideoTransport:
    """``POST /v1/videos`` persists the requested ``response_format`` on
    the queued job. ``GET /v1/videos/{id}/content`` honors it:
    ``file`` (or unset) returns a ``FileResponse`` download;
    ``path`` returns a JSON envelope with the server-side output path(s)."""

    @pytest.mark.asyncio
    async def test_async_path_returned_at_get_content(self, async_video_client):
        resp = await async_video_client.post(
            "/v1/videos",
            json={
                "prompt": "async path",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "avi",
                "response_format": "path",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        job = resp.json()
        assert job["response_format"] == "path"

        status = await _adrive_job_to_completion(async_video_client, job["id"])
        assert status == "completed"

        content = await async_video_client.get(f"/v1/videos/{job['id']}/content")
        assert content.status_code == 200
        body = content.json()
        assert set(body) >= {"id", "output_path"}
        assert body["id"] == job["id"]
        # The returned server-side path points at non-empty bytes.
        assert os.path.exists(body["output_path"])
        assert os.path.getsize(body["output_path"]) > 0

    @pytest.mark.asyncio
    async def test_async_content_server_timing_has_total(self, async_video_client):
        """`/content` carries the same Server-Timing header as the sync route,
        rebuilt from the timings the background task stored on the job."""
        resp = await async_video_client.post(
            "/v1/videos",
            json={
                "prompt": "timing",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "avi",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        video_id = resp.json()["id"]
        assert await _adrive_job_to_completion(async_video_client, video_id) == "completed"

        content = await async_video_client.get(f"/v1/videos/{video_id}/content")
        assert content.status_code == 200
        assert _server_timing_ms(content.headers, "generation") == 1250.0
        assert _server_timing_ms(content.headers, "denoise") == 750.0
        assert _server_timing_ms(content.headers, "total") > 0

    @pytest.mark.asyncio
    async def test_async_total_anchored_to_server_arrival(self, async_video_client, monkeypatch):
        """The async path round-trips the arrival stamp through
        ``VideoJob.request_started`` and closes ``total`` out in a background
        task, so the stamp and the end reading must stay on one clock.
        """
        _set_deterministic_server_clock(monkeypatch)

        resp = await async_video_client.post(
            "/v1/videos",
            json={
                "prompt": "timing",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "avi",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        video_id = resp.json()["id"]
        assert await _adrive_job_to_completion(async_video_client, video_id) == "completed"

        content = await async_video_client.get(f"/v1/videos/{video_id}/content")
        assert content.status_code == 200
        assert _server_timing_ms(content.headers, "total") == 5000.0

    @pytest.mark.asyncio
    async def test_async_file_still_returns_file_response(self, async_video_client):
        """Default and explicit ``response_format='file'`` keep the
        existing ``FileResponse`` behavior."""
        resp = await async_video_client.post(
            "/v1/videos",
            json={
                "prompt": "async file",
                "size": "32x32",
                "seconds": 1.0,
                "fps": 8,
                "format": "avi",
                "response_format": "file",
            },
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 202
        job = resp.json()
        assert job["response_format"] == "file"

        await _adrive_job_to_completion(async_video_client, job["id"])
        content = await async_video_client.get(f"/v1/videos/{job['id']}/content")
        assert content.status_code == 200
        # AVI FileResponse carries ``video/x-msvideo``; the path
        # branch would have set ``application/json``.
        assert content.headers["content-type"] == "video/x-msvideo"


class TestTensorOnlyFormatResolution:
    """A request whose result an encoder cannot carry must not be served as video."""

    @staticmethod
    def _post(client, **body):
        return client.post(
            "/v1/videos/generations",
            json={"prompt": "pick up the block", "size": "64x64", "seconds": 1.0, "fps": 8, **body},
            headers={"content-type": "application/json"},
        )

    def test_auto_resolves_to_tensor_payload(self, action_video_client):
        resp = self._post(action_video_client, extra_params={"action_mode": "policy"})
        assert resp.status_code == 200
        # 'auto' would otherwise have produced an encoded video, silently
        # dropping the modality the request was made for.
        assert resp.headers["content-type"] == "application/octet-stream"
        assert resp.headers["content-disposition"].endswith('.safetensors"')

    def test_explicit_tensor_format_passes_through(self, action_video_client):
        resp = self._post(action_video_client, format="pt", extra_params={"action_mode": "policy"})
        assert resp.status_code == 200
        assert resp.headers["content-disposition"].endswith('.pt"')

    @pytest.mark.parametrize("fmt", ["mp4", "avi"])
    def test_explicit_encoder_format_is_rejected(self, action_video_client, fmt):
        """The caller stated two incompatible things; guessing either way is wrong."""
        resp = self._post(action_video_client, format=fmt, extra_params={"action_mode": "policy"})
        assert resp.status_code == 400
        body = resp.json()
        _assert_llm_envelope(body, code=400, message_contains="action_mode")
        # The message must name the way out, not just the refusal.
        assert "safetensors" in body["message"]

    def test_untriggered_request_keeps_encoder_default(self, action_video_client):
        """No tensor-only param set -> ordinary video request, unchanged."""
        resp = self._post(action_video_client)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("video/")

    def test_checkpoint_policy_default_uses_tensor_request_contract(
        self, checkpoint_policy_video_client
    ):
        prompt = json.dumps(
            {
                "cinematography": {"framing": "DROID concatenated observation"},
                "actions": [{"description": "pick up the block"}],
            }
        )
        state = [0.0] * 8
        resp = self._post(
            checkpoint_policy_video_client,
            prompt=prompt,
            image_reference={
                "content": _b64_white_png_1x1(),
                "format": "base64",
                "role": "first_frame",
            },
            extra_params={"action": state},
        )

        assert resp.status_code == 200
        assert resp.headers["content-disposition"].endswith('.safetensors"')
        from safetensors.torch import load as load_safetensors

        tensors = load_safetensors(resp.content)
        assert tensors["video"].shape == (4, 64, 64, 3)
        assert tensors["action"].shape == (32, 8)
        assert checkpoint_policy_video_client.mock_gen.last_inputs == prompt
        image_ref = checkpoint_policy_video_client.mock_gen.last_params.image_reference[0]
        assert image_ref.format == "bytes"
        assert image_ref.content == base64.b64decode(_b64_white_png_1x1())
        assert checkpoint_policy_video_client.mock_gen.last_params.extra_params["action"] == state
        assert (
            checkpoint_policy_video_client.mock_gen.last_params.extra_params["action_mode"]
            == "policy"
        )


@pytest.mark.parametrize("output_type", [None, "pt", "latent"])
def test_h3_output_type_routes_media_or_latents(tmp_path, monkeypatch, output_type):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.workflow = "fl2va"
    video = torch.ones((1, 12, 8)) if output_type == "latent" else _make_dummy_video_tensor()
    gen = MockVisualGen(video_output=video, extra_param_specs=pipeline.extra_param_specs)
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    client = _create_server(gen)
    params = {} if output_type is None else {"output_type": output_type}
    response = TestTensorOnlyFormatResolution._post(client, extra_params=params)
    assert response.status_code == 200, response.text
    if output_type == "latent":
        from safetensors.torch import load

        assert response.headers["content-disposition"].endswith('.safetensors"')
        torch.testing.assert_close(load(response.content)["video"], video)
    else:
        assert response.headers["content-type"].startswith("video/")


@pytest.mark.parametrize("fmt", ["mp4", "avi"])
def test_h3_latent_output_rejects_encoder_before_generation(tmp_path, monkeypatch, fmt):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.workflow = "fl2va"
    gen = MockVisualGen(
        video_output=torch.ones((1, 12, 8)), extra_param_specs=pipeline.extra_param_specs
    )
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    client = _create_server(gen)
    response = TestTensorOnlyFormatResolution._post(
        client, format=fmt, extra_params={"output_type": "latent"}
    )
    assert response.status_code == 400
    assert "output_type" in response.json()["message"]
    assert gen.last_params is None


class TestTensorOnlyFormatRule:
    """Unit coverage of the resolution rule itself, without a server."""

    @staticmethod
    def _specs(**flags):
        from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema

        return {
            name: ExtraParamSchema(type="str", default=None, requires_tensor_output=flag)
            for name, flag in flags.items()
        }

    def test_no_specs_is_a_noop(self):
        from tensorrt_llm.serve.api.visual_gen.serving_videos import _resolve_tensor_only_format

        assert _resolve_tensor_only_format("auto", {"action_mode": "policy"}, None) == "auto"
        assert _resolve_tensor_only_format("auto", None, self._specs(a=True)) == "auto"

    def test_only_a_declared_param_triggers(self):
        from tensorrt_llm.serve.api.visual_gen.serving_videos import _resolve_tensor_only_format

        specs = self._specs(action_mode=True, stg_scale=False)
        # a non-declaring param must not force a tensor payload
        assert _resolve_tensor_only_format("auto", {"stg_scale": 2.0}, specs) == "auto"
        assert (
            _resolve_tensor_only_format("auto", {"action_mode": "policy"}, specs) == "safetensors"
        )

    def test_null_value_does_not_trigger(self):
        from tensorrt_llm.serve.api.visual_gen.serving_videos import _resolve_tensor_only_format

        specs = self._specs(action_mode=True)
        assert _resolve_tensor_only_format("auto", {"action_mode": None}, specs) == "auto"

    def test_encoder_format_raises_naming_the_parameter(self):
        from tensorrt_llm.serve.api.visual_gen.serving_videos import _resolve_tensor_only_format

        specs = self._specs(action_mode=True)
        with pytest.raises(ValueError, match="action_mode"):
            _resolve_tensor_only_format("mp4", {"action_mode": "policy"}, specs)


@pytest.fixture
def omni_references():
    """Real media containers to exercise resolution of every input modality."""
    import wave

    audio = BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 160)
    return {
        "image_reference": ("ref.png", base64.b64decode(_b64_white_png_1x1()), "image/png"),
        "video_reference": ("ref.mp4", _V2V_FIXTURE_MP4.read_bytes(), "video/mp4"),
        "audio_reference": ("ref.wav", audio.getvalue(), "audio/wav"),
    }


@pytest.fixture(params=["minimax-h3-ref2va", "generic-omni"])
def omni_generator(request):
    """Use H3's actual Ref2VA contract, plus an independently declared model."""
    from tensorrt_llm._torch.visual_gen.pipeline import RefSlotSpec, RoleSpec

    if request.param == "minimax-h3-ref2va":
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import MiniMaxH3Pipeline

        pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
        pipeline.workflow = "ref2va"
        slots = pipeline.ref_slot_specs
        extras = pipeline.extra_param_specs
    else:
        slots = {
            f"{kind}_reference": RefSlotSpec(
                modality=kind, roles=[RoleSpec(role="reference", min=0, max=2)]
            )
            for kind in ("image", "video", "audio")
        }
        extras = None
    return MockVisualGen(
        video_output=_make_dummy_video_tensor(),
        ref_slot_specs=slots,
        extra_param_specs=extras,
        model=request.param,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/v1/videos/sync", "/v1/videos"])
@pytest.mark.parametrize(
    "transport", ["json", "multipart", "multipart_repeated", "multipart_mixed"]
)
async def test_video_omni_inputs(endpoint, transport, omni_generator, omni_references):
    """Prompt and all three media slots survive both routes and transports."""
    prompt = "Animate the subject using the reference motion and sound."
    body = {"prompt": prompt}
    expected = {field: [media[1]] for field, media in omni_references.items()}
    objects = {
        field: {"content": base64.b64encode(media[1]).decode(), "format": "base64"}
        for field, media in omni_references.items()
    }
    if transport == "json":
        body.update(objects)
        kwargs = {"json": body}
    else:
        files = list(omni_references.items())
        if transport == "multipart_repeated":
            files += list(omni_references.items())
            for field, media in omni_references.items():
                expected[field].append(media[1])
        if transport == "multipart_mixed":
            # A repeated field can mix uploads and JSON lists without losing
            # earlier parts. Distinct image bytes also expose ordering bugs.
            image = BytesIO()
            Image.new("RGB", (2, 2), (0, 0, 0)).save(image, format="PNG")
            objects["image_reference"]["content"] = base64.b64encode(image.getvalue()).decode()
            for field, obj in objects.items():
                files.append((field, (None, json.dumps([obj]), "application/json")))
                expected[field].append(base64.b64decode(obj["content"]))
        kwargs = {"data": body, "files": files}
    order = None
    if omni_generator._model == "minimax-h3-ref2va":
        order = ["audio:0", "video:0", "image:0"]
        if transport in ("multipart_mixed", "multipart_repeated"):
            order += ["image:1", "audio:1", "video:1"]
        extra_params = {"reference_order": order}
        body["extra_params"] = extra_params if transport == "json" else json.dumps(extra_params)
    if endpoint == "/v1/videos/sync":
        # FileResponse uses AnyIO threads; this client closes its request portal
        # and joins those threads before the call-phase leak check runs.
        client = _create_server(omni_generator, model_name=omni_generator._model)
        try:
            resp = client.post(endpoint, **kwargs)
            assert resp.status_code == 200, resp.text
        finally:
            client.close()
    else:
        async with _create_async_client(omni_generator, model_name=omni_generator._model) as client:
            resp = await client.post(endpoint, **kwargs)
            assert resp.status_code == 202, resp.text
            assert await _adrive_job_to_completion(client, resp.json()["id"]) == "completed"
    assert omni_generator.last_inputs == prompt
    assert omni_generator.last_ref_bytes == expected
    if omni_generator._model == "minimax-h3-ref2va":
        assert omni_generator.last_params.extra_params["reference_order"] == order


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["image_reference", "video_reference", "audio_reference"])
@pytest.mark.parametrize("endpoint", ["/v1/videos/sync", "/v1/videos"])
async def test_video_omni_repeated_upload_limits(
    field, endpoint, omni_generator, omni_references, monkeypatch
):
    """Reject excessive counts before materializing any reference payload."""

    def reject_materialization(_ref):
        pytest.fail("An over-limit request must not read reference payloads")

    monkeypatch.setattr(
        "tensorrt_llm.serve.api.visual_gen.utils._reference_transport", reject_materialization
    )
    limit = omni_generator.executor.ref_slot_specs[field].roles[0].max
    files = list(omni_references.items()) + [(field, omni_references[field])] * limit
    async with _create_async_client(omni_generator) as client:
        resp = await client.post(endpoint, data={"prompt": "All modalities"}, files=files)
    assert resp.status_code == 400, resp.text
    assert field in resp.json()["message"]
    assert omni_generator.last_inputs is None


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/v1/videos/sync", "/v1/videos"])
async def test_video_omni_unsupported_audio(endpoint, omni_references, monkeypatch):
    def reject_materialization(_ref):
        pytest.fail("An unsupported slot must be rejected before reading any reference payload")

    monkeypatch.setattr(
        "tensorrt_llm.serve.api.visual_gen.utils._reference_transport", reject_materialization
    )
    generator = MockVisualGen(video_output=_make_dummy_video_tensor())
    async with _create_async_client(generator) as client:
        resp = await client.post(
            endpoint, data={"prompt": "All modalities"}, files=list(omni_references.items())
        )
    assert resp.status_code == 400, resp.text
    assert "audio_reference" in resp.json()["message"]
    assert generator.last_inputs is None


@pytest.mark.asyncio
@pytest.mark.parametrize("value,status", [("[null]", 422), ("not-json", 400)])
@pytest.mark.parametrize("repeat", [False, True])
async def test_video_omni_invalid_reference_part(value, status, repeat, omni_references):
    generator = MockVisualGen(video_output=_make_dummy_video_tensor())
    files = [("image_reference", (None, value, "application/json"))]
    if repeat:
        files.append(("image_reference", omni_references["image_reference"]))
    async with _create_async_client(generator) as client:
        resp = await client.post("/v1/videos", data={"prompt": "Invalid reference"}, files=files)
    assert resp.status_code == status, resp.text
    assert generator.last_inputs is None


async def _wait_for(condition, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert condition()


def _path_reference_video_body(path: Path) -> dict:
    return {
        "prompt": "cat",
        "size": "64x64",
        "seconds": 1.0,
        "fps": 8,
        "image_reference": {"content": str(path), "format": "path"},
    }


def _write_reference_png(directory: Path) -> Path:
    path = directory / "ref.png"
    Image.new("RGB", (4, 4), (64, 64, 64)).save(str(path))
    return path


class TestPathReferenceRoutes:
    """``format='path'`` references on the video routes."""

    @pytest.fixture
    def client(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        return _create_server(MockVisualGen(video_output=_make_dummy_video_tensor()))

    @pytest.mark.parametrize("route", ["/v1/videos", "/v1/videos/sync"])
    def test_a_path_reference_is_refused_without_an_input_dir(
        self, client, tmp_path, monkeypatch, route
    ):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", raising=False)

        resp = client.post(route, json=_path_reference_video_body(_write_reference_png(tmp_path)))

        assert resp.status_code == 400, resp.text
        assert client.mock_gen.last_inputs is None

    @pytest.mark.parametrize("route", ["/v1/videos", "/v1/videos/sync"])
    def test_a_path_reference_reaches_the_engine_as_bytes(
        self, client, tmp_path, monkeypatch, route
    ):
        """The route reads the file and hands the engine its bytes, then drops
        its own copy once the engine holds a snapshot."""
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
        path = _write_reference_png(tmp_path)

        resp = client.post(route, json=_path_reference_video_body(path))

        assert resp.status_code in (200, 202), resp.text
        assert client.mock_gen.last_params.image_reference[0].format == "bytes"
        assert client.mock_gen.last_ref_bytes["image_reference"] == [path.read_bytes()]
        assert client.mock_gen.last_route_params.image_reference is None

    @pytest.mark.threadleak(enabled=False)  # offloaded encode / FileResponse worker threads
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("route", "status"), [("/v1/videos", 202), ("/v1/videos/sync", 200)])
    async def test_the_route_drops_its_extra_params_once_the_engine_holds_them(
        self, tmp_path, monkeypatch, route, status
    ):
        """Decoded media can sit in ``extra_params``; the route keeps no copy of them, on
        its params or on its parsed request, while the engine generates from its snapshot."""
        from tensorrt_llm.serve.api.visual_gen import serving_videos

        parsed = []
        parse_request = serving_videos.VideoServing._parse_video_generation_request

        async def recording_parse(self, raw_request):
            request = await parse_request(self, raw_request)
            parsed.append(request)
            return request

        monkeypatch.setattr(
            serving_videos.VideoServing, "_parse_video_generation_request", recording_parse
        )
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
        path = _write_reference_png(tmp_path)
        body = dict(_path_reference_video_body(path), extra_params={"stg_scale": 2.0})
        generator = MockVisualGen(video_output=_make_dummy_video_tensor())
        generating, release = asyncio.Event(), asyncio.Event()
        generate_async = generator.generate_async

        def held_generate_async(inputs=None, params=None):
            # The result stays pending until the test releases it.
            result = generate_async(inputs=inputs, params=params)
            resolve = result.aresult

            async def held_aresult(timeout=None):
                generating.set()
                await release.wait()
                return await resolve(timeout)

            result.aresult = held_aresult
            return result

        generator.generate_async = held_generate_async
        server, client = _create_async_server(generator)
        try:
            async with server.app.router.lifespan_context(server.app), client:
                post = asyncio.create_task(client.post(route, json=body))
                await asyncio.wait_for(generating.wait(), timeout=10)
                # Generation is pending. The engine's snapshot keeps the media and the
                # extra params; the route's own params and request hold neither.
                assert generator.last_ref_bytes["image_reference"] == [path.read_bytes()]
                assert generator.last_params.extra_params["stg_scale"] == 2.0
                assert generator.last_route_params.image_reference is None
                assert generator.last_route_params.extra_params is None
                assert len(parsed) == 1 and parsed[0].extra_params is None
                release.set()
                resp = await asyncio.wait_for(post, timeout=10)
                assert resp.status_code == status, resp.text
                if status == 202:
                    # The job finishes before the lifespan teardown.
                    job_status = await _adrive_job_to_completion(client, resp.json()["id"])
                    assert job_status == "completed"
        finally:
            release.set()
        # The lifespan teardown shut the media-load pool down before the test returns.
        with pytest.raises(RuntimeError):
            server._media_load_executor.submit(int)


@pytest.mark.asyncio
async def test_a_cancelled_request_keeps_its_parse_worker_until_the_parse_ends(
    tmp_path, monkeypatch
):
    """A request that reads files is parsed on the media-load pool: its size
    bounds the parses in flight, and a parse whose request was cancelled holds
    its worker until it returns."""
    from tensorrt_llm.serve.api.visual_gen import serving_base

    serving_cls = serving_base.VisualGenBaseServing
    submit = serving_cls._parse_visual_gen_params
    parse = serving_base.parse_visual_gen_params
    release = threading.Event()
    submitted, started = [], []

    @mock_target(
        "tensorrt_llm.serve.api.visual_gen.serving_base:VisualGenBaseServing._parse_visual_gen_params"
    )
    async def counting_submit(
        self: "VisualGenBaseServing",
        request: "ImageGenerationRequest | ImageEditRequest | VideoGenerationRequest",
    ) -> "VisualGenParams":
        # Hands the parse to the pool before its first await.
        submitted.append(request)
        return await submit(self, request)

    def blocking_parse(request, generator):
        started.append(threading.current_thread())
        if len(started) == 1:
            release.wait(10)
        return parse(request, generator)

    monkeypatch.setattr(serving_cls, "_parse_visual_gen_params", counting_submit)
    monkeypatch.setattr(serving_base, "parse_visual_gen_params", blocking_parse)
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
    body = _path_reference_video_body(_write_reference_png(tmp_path))
    generator = MockVisualGen(video_output=_make_dummy_video_tensor())
    try:
        async with _create_async_client(generator, media_load_workers=1) as client:
            first = asyncio.create_task(client.post("/v1/videos", json=body))
            await _wait_for(lambda: started)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

            second = asyncio.create_task(client.post("/v1/videos", json=body))
            await _wait_for(lambda: len(submitted) == 2)
            release.set()
            resp = await second
    finally:
        release.set()
    assert resp.status_code == 202, resp.text
    assert len(started) == 2
    assert started[0] is started[1]
    assert started[0].name == "trtllm_media_load_0"


@pytest.mark.asyncio
async def test_a_request_that_reads_no_file_is_parsed_inline(tmp_path, monkeypatch):
    """Only parses that read files take a media-load worker, so a request
    without one does not wait behind slow reads."""
    from tensorrt_llm.serve.api.visual_gen import serving_base

    parse = serving_base.parse_visual_gen_params
    started = []

    def recording_parse(request, generator):
        started.append(threading.current_thread().name)
        return parse(request, generator)

    monkeypatch.setattr(serving_base, "parse_visual_gen_params", recording_parse)
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    generator = MockVisualGen(image_output=_make_dummy_image_tensor())
    body = {"prompt": "cat", "response_format": "b64_json", "size": "64x64"}
    async with _create_async_client(generator) as client:
        resp = await client.post("/v1/images/generations", json=body)
    assert resp.status_code == 200, resp.text
    assert started == [threading.current_thread().name]


@pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
@pytest.mark.asyncio
async def test_a_request_with_base64_camera_media_is_parsed_on_the_pool(tmp_path, monkeypatch):
    """Base64 media inside a structured bytes-typed extra param are decoded while the
    request is parsed, so that parse runs on the media-load pool, not on the event loop."""
    from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema
    from tensorrt_llm.serve.api.visual_gen import serving_base

    parse = serving_base.parse_visual_gen_params
    started, decoded = [], []

    def recording_parse(request, generator):
        started.append(threading.current_thread().name)
        params = parse(request, generator)
        decoded.extend(
            (view["camera_key"], view["control"], view["vision"])
            for view in params.extra_params["multiview"]["views"]
        )
        return params

    monkeypatch.setattr(serving_base, "parse_visual_gen_params", recording_parse)
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    generator = MockVisualGen(
        video_output=_make_dummy_video_tensor(),
        extra_param_specs={"multiview": ExtraParamSchema(type="dict_with_bytes")},
    )
    # Every camera's control and vision payload is distinct.
    media = {
        "front": (b"front control", b"front vision"),
        "left": (b"left control", b"left vision"),
    }
    views = [
        {
            "camera_key": camera,
            "control": base64.b64encode(control).decode(),
            "vision": base64.b64encode(vision).decode(),
        }
        for camera, (control, vision) in media.items()
    ]
    body = {"prompt": "a road", "extra_params": {"multiview": {"views": views}}}
    server, client = _create_async_server(generator, media_load_workers=1)
    async with server.app.router.lifespan_context(server.app), client:
        resp = await client.post("/v1/videos", json=body)
        assert resp.status_code == 202, resp.text
        # The job finishes before the lifespan teardown.
        assert await _adrive_job_to_completion(client, resp.json()["id"]) == "completed"
    assert started == ["trtllm_media_load_0"]
    assert decoded == [(camera, *payloads) for camera, payloads in media.items()]
    # The lifespan teardown shut the media-load pool down before the test returns.
    with pytest.raises(RuntimeError):
        server._media_load_executor.submit(int)


@pytest.mark.asyncio
async def test_invalid_base64_camera_media_is_a_client_error(tmp_path, monkeypatch):
    """An invalid base64 payload of a later camera fails the request with 400 before
    anything is generated."""
    from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema

    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    generator = MockVisualGen(
        video_output=_make_dummy_video_tensor(),
        extra_param_specs={"multiview": ExtraParamSchema(type="dict_with_bytes")},
    )
    views = [
        {"camera_key": "front", "control": base64.b64encode(b"front control").decode()},
        {"camera_key": "left", "control": "not!base64"},
    ]
    body = {"prompt": "a road", "extra_params": {"multiview": {"views": views}}}
    server, client = _create_async_server(generator, media_load_workers=1)
    async with server.app.router.lifespan_context(server.app), client:
        resp = await client.post("/v1/videos", json=body)
    assert resp.status_code == 400, resp.text
    assert "extra_params['multiview'].views[1].control" in resp.text
    assert generator.last_inputs is None and generator.last_params is None
    # The lifespan teardown shut the media-load pool down before the test returns.
    with pytest.raises(RuntimeError):
        server._media_load_executor.submit(int)


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "status"), [("/v1/videos", 202), ("/v1/videos/sync", 200)])
async def test_multiview_camera_media_is_logged_by_size(
    route: str, status: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the Cosmos3 multiview pipeline's own extra-param specs, the request log line of
    both video routes shows every camera's decoded media by its size, not its payload.

    The trtllm logger does not propagate to the root logger, so caplog would not see the
    line; the test records ``logger.info`` calls instead.
    """
    infos = []
    monkeypatch.setattr(
        "tensorrt_llm.serve.api.visual_gen.serving_videos.logger.info", infos.append
    )
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    _stub_multiview_camera_video_probe(monkeypatch, VideoStreamInfo(2, 2, None))
    specs = _cosmos3_multiview_specs()
    generator = MockVisualGen(video_output=_make_dummy_video_tensor(), extra_param_specs=specs)
    # MP4 container headers, so the pipeline's validator accepts them (its demux probe is
    # stubbed to a valid header); each camera's control has its own size.
    mp4_header = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"
    sizes = {"camera_front_wide_120fov": 300, "camera_cross_left_120fov": 400}
    controls = {camera: mp4_header + b"\x07" * size for camera, size in sizes.items()}
    views = [
        {
            "camera_key": camera,
            "caption": "a road",
            "control": base64.b64encode(control).decode(),
        }
        for camera, control in controls.items()
    ]
    multiview = {"model_mode": "text2video", "views": views}
    # Every camera brings its own caption, so the request prompt is empty.
    body = {"prompt": "", "extra_params": {"multiview": multiview}}
    server, client = _create_async_server(generator, media_load_workers=1)
    async with server.app.router.lifespan_context(server.app), client:
        resp = await client.post(route, json=body)
        assert resp.status_code == status, resp.text
        if route == "/v1/videos":
            # The job finishes before the lifespan teardown.
            assert await _adrive_job_to_completion(client, resp.json()["id"]) == "completed"
    lines = [line for line in infos if str(line).startswith("Generating video:")]
    assert len(lines) == 1, infos
    for view, control in zip(views, controls.values()):
        assert f"<{len(control)} bytes>" in lines[0]
        assert view["control"] not in lines[0]
        assert view["control"][:32] not in lines[0]
    sent = generator.last_params.extra_params["multiview"]["views"]
    assert [view["control"] for view in sent] == list(controls.values())


# A stand-in camera rig for the Cosmos3 multiview pipeline's specs.
_COSMOS3_RIG_CAMERAS = (
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
    "camera_rear_left_70fov",
    "camera_cross_left_120fov",
    "camera_front_tele_30fov",
)


def _cosmos3_multiview_specs(tokenizer_checkpoint=None) -> dict:
    """The Cosmos3 multiview pipeline's own extra-param specs for :data:`_COSMOS3_RIG_CAMERAS`,
    without loading a checkpoint: the property reads only the transformer's rig camera keys and,
    for the caption token check, the tokenizer checkpoint and ``vlm_use_system_prompt``."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
        Cosmos3MultiviewPipeline,
    )

    rig = SimpleNamespace(camera_ids={camera: i for i, camera in enumerate(_COSMOS3_RIG_CAMERAS)})
    owner = SimpleNamespace(
        transformer=SimpleNamespace(multiview_rig=rig),
        tokenizer_checkpoint=tokenizer_checkpoint,
        vlm_use_system_prompt=False,
    )
    return Cosmos3MultiviewPipeline.extra_param_specs.fget(owner)


def _stub_multiview_camera_video_probe(monkeypatch, info) -> None:
    """Make the Cosmos3 multiview validator's CPU demux probe report ``info`` (``None``: the
    container cannot be demuxed) without depending on PyNvVideoCodec loading here."""
    module = "tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_request"
    monkeypatch.setattr(f"{module}._camera_video_probe_available", lambda: True)
    monkeypatch.setattr(f"{module}.video_stream_info", lambda data: info)


@pytest.mark.threadleak(enabled=False)  # the sync route submits on a worker thread
@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize(
    ("info", "message"),
    [
        (None, "views[0].control could not be demuxed"),
        (VideoStreamInfo(height=2304, width=4096, frame_rate=30.0), "is 4096x2304"),
    ],
    ids=["undemuxable", "over-the-frame-budget"],
)
async def test_multiview_camera_video_failing_the_demux_probe_is_rejected_at_submit(
    route: str, info, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera video the multiview validator cannot demux, or whose coded frame is over the
    budget, is a 400 when the request is submitted on both routes; the async route does not
    accept a job for it."""
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    _stub_multiview_camera_video_probe(monkeypatch, info)
    specs = _cosmos3_multiview_specs()
    generator = MockVisualGen(video_output=_make_dummy_video_tensor(), extra_param_specs=specs)
    control = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x07" * 300
    view = {
        "camera_key": "camera_front_wide_120fov",
        "caption": "a road",
        "control": base64.b64encode(control).decode(),
    }
    multiview = {"model_mode": "text2video", "views": [view]}
    body = {"prompt": "", "extra_params": {"multiview": multiview}}
    server, client = _create_async_server(generator, media_load_workers=1)
    async with server.app.router.lifespan_context(server.app), client:
        resp = await client.post(route, json=body)
    assert resp.status_code == 400, resp.text
    assert message in resp.text
    if route == "/v1/videos":
        # Rejected by the route's preflight, before a job is submitted.
        assert generator.last_params is None


@pytest.mark.threadleak(enabled=False)  # the sync route submits on a worker thread
@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize(
    ("cameras", "message"),
    [
        ([f"camera_{index}" for index in range(12)], "up to 7 camera view(s); got 12"),
        (["camera_front_fisheye_200fov"], "are not in the checkpoint rig"),
    ],
    ids=["12-views", "unknown-camera"],
)
async def test_multiview_cameras_outside_the_rig_are_rejected_at_submit(
    route: str, cameras: list, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More cameras than the rig holds, or a camera_key outside the rig, is a 400 when the
    request is submitted on both routes, before any camera video is probed; the async route
    does not accept a job for it."""
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    probed = []
    _stub_multiview_camera_video_probe(monkeypatch, VideoStreamInfo(2, 2, None))
    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_request.video_stream_info",
        lambda data: probed.append(data) or VideoStreamInfo(2, 2, None),
    )
    generator = MockVisualGen(
        video_output=_make_dummy_video_tensor(), extra_param_specs=_cosmos3_multiview_specs()
    )
    control = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x07" * 300
    views = [
        {"camera_key": camera, "caption": "a road", "control": base64.b64encode(control).decode()}
        for camera in cameras
    ]
    multiview = {"model_mode": "text2video", "views": views}
    body = {"prompt": "", "extra_params": {"multiview": multiview}}
    jobs_before = len(await VIDEO_STORE.list_values())
    server, client = _create_async_server(generator, media_load_workers=1)
    async with server.app.router.lifespan_context(server.app), client:
        resp = await client.post(route, json=body)
    assert resp.status_code == 400, resp.text
    assert message in resp.text
    assert probed == []
    assert len(await VIDEO_STORE.list_values()) == jobs_before
    if route == "/v1/videos":
        # Rejected by the route's preflight, before a job is submitted.
        assert generator.last_params is None


def _stub_multiview_caption_tokenizer(monkeypatch) -> tuple:
    """Make the Cosmos3 multiview validator count one token per character of every turn's
    content, with no byte bound; returns the token limit and a caption one token over it after
    the transfer system prompt."""
    from tensorrt_llm._torch.visual_gen.models.cosmos3 import multiview_request
    from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
        SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    )

    class CharTokenizer:
        def apply_chat_template(self, conversation, **kwargs):
            return [0] * sum(len(turn["content"]) for turn in conversation)

    monkeypatch.setattr(
        multiview_request, "_caption_tokenizer", lambda path: (CharTokenizer(), None)
    )
    limit = multiview_request.MAX_CAPTION_TOKENS
    return limit, "x" * (limit + 1 - len(SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER))


@pytest.mark.threadleak(enabled=False)  # the sync route submits on a worker thread
@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/videos", "/v1/videos/sync"])
async def test_multiview_caption_over_the_token_limit_is_rejected_at_submit(
    route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera caption over the Cosmos3 multiview caption token limit is a 400 when the
    request is submitted on both routes; the async route does not accept a job for it."""
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    _stub_multiview_camera_video_probe(monkeypatch, VideoStreamInfo(2, 2, None))
    limit, over = _stub_multiview_caption_tokenizer(monkeypatch)
    generator = MockVisualGen(
        video_output=_make_dummy_video_tensor(),
        extra_param_specs=_cosmos3_multiview_specs(tokenizer_checkpoint="/checkpoints/mv"),
    )
    control = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x07" * 300
    views = [
        {"camera_key": camera, "caption": caption, "control": base64.b64encode(control).decode()}
        for camera, caption in (
            ("camera_front_wide_120fov", "a road"),
            ("camera_cross_left_120fov", over),
        )
    ]
    multiview = {"model_mode": "text2video", "views": views}
    body = {"prompt": "", "extra_params": {"multiview": multiview}}
    jobs_before = len(await VIDEO_STORE.list_values())
    server, client = _create_async_server(generator, media_load_workers=1)
    async with server.app.router.lifespan_context(server.app), client:
        resp = await client.post(route, json=body)
    assert resp.status_code == 400, resp.text
    message = (
        f"views[1] (camera_cross_left_120fov) caption is {limit + 1} tokens; the limit is {limit}."
    )
    assert message in resp.text
    assert len(await VIDEO_STORE.list_values()) == jobs_before
    if route == "/v1/videos":
        # Rejected by the route's preflight, before a job is submitted.
        assert generator.last_params is None


@pytest.mark.threadleak(enabled=False)  # the sync route submits on a worker thread
@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/videos", "/v1/videos/sync"])
async def test_multiview_negative_prompt_over_the_token_limit_is_rejected_at_submit(
    route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A per_view_negative_prompt over the Cosmos3 multiview caption token limit is a 400 when
    the request is submitted on both routes; the async route does not accept a job for it."""
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    _stub_multiview_camera_video_probe(monkeypatch, VideoStreamInfo(2, 2, None))
    limit, over = _stub_multiview_caption_tokenizer(monkeypatch)
    generator = MockVisualGen(
        video_output=_make_dummy_video_tensor(),
        extra_param_specs=_cosmos3_multiview_specs(tokenizer_checkpoint="/checkpoints/mv"),
    )
    control = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x07" * 300
    view = {
        "camera_key": "camera_front_wide_120fov",
        "caption": "a road",
        "control": base64.b64encode(control).decode(),
    }
    multiview = {"model_mode": "text2video", "views": [view], "per_view_negative_prompt": over}
    body = {"prompt": "", "extra_params": {"multiview": multiview}}
    jobs_before = len(await VIDEO_STORE.list_values())
    server, client = _create_async_server(generator, media_load_workers=1)
    async with server.app.router.lifespan_context(server.app), client:
        resp = await client.post(route, json=body)
    assert resp.status_code == 400, resp.text
    assert f"per_view_negative_prompt is {limit + 1} tokens; the limit is {limit}." in resp.text
    assert len(await VIDEO_STORE.list_values()) == jobs_before
    if route == "/v1/videos":
        # Rejected by the route's preflight, before a job is submitted.
        assert generator.last_params is None


@pytest.mark.threadleak(enabled=False)  # offloaded encode uses a worker thread
@pytest.mark.asyncio
async def test_async_video_preflight_validation_runs_off_the_event_loop(tmp_path, monkeypatch):
    """The async route's extra-param preflight (spec validators may demux camera videos) runs
    in a worker thread, not on the event loop thread."""
    from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema

    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    loop_thread = threading.get_ident()
    calls = []

    def record_thread(value):
        # The route's preflight is the call made before the job reaches the generator.
        calls.append((threading.get_ident(), generator.last_params is None))

    generator = MockVisualGen(
        video_output=_make_dummy_video_tensor(),
        extra_param_specs={"probe": ExtraParamSchema(type="dict", validator=record_thread)},
    )
    body = {"prompt": "a road", "extra_params": {"probe": {"x": 1}}}
    server, client = _create_async_server(generator)
    async with server.app.router.lifespan_context(server.app), client:
        resp = await client.post("/v1/videos", json=body)
        assert resp.status_code == 202, resp.text
        # The job finishes before the lifespan teardown.
        assert await _adrive_job_to_completion(client, resp.json()["id"]) == "completed"
    preflight = [thread for thread, before_submit in calls if before_submit]
    assert len(preflight) == 1
    assert preflight[0] != loop_thread


def test_server_shutdown_stops_the_media_load_pool(tmp_path, monkeypatch):
    from tensorrt_llm.inputs.media_io import BaseMediaIO

    monkeypatch.setattr(BaseMediaIO, "_executor", None)
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
    server = VisualGenServer(
        generator=MockVisualGen(image_output=_make_dummy_image_tensor()),
        model="test-model",
        metadata_server_cfg=None,
    )
    with TestClient(server.app):
        assert BaseMediaIO._executor is server._media_load_executor
    with pytest.raises(RuntimeError):
        server._media_load_executor.submit(int)
    assert BaseMediaIO._executor is None


class TestPathResponseStartupCheck:
    """The path-response startup check runs on VisualGen servers only."""

    _FORMER_ENV = "TRTLLM_DISALLOW_LOCAL_MEDIA_PATH"

    def test_a_visual_gen_server_refuses_the_former_name_before_its_pools(self, monkeypatch):
        from tensorrt_llm.inputs.media_io import BaseMediaIO

        monkeypatch.setattr(BaseMediaIO, "_executor", None)
        monkeypatch.setenv(self._FORMER_ENV, "1")
        with pytest.raises(ValueError, match="renamed"):
            VisualGenServer(
                generator=MockVisualGen(image_output=_make_dummy_image_tensor()),
                model="test-model",
                metadata_server_cfg=None,
            )
        assert BaseMediaIO._executor is None

    def test_other_servers_ignore_the_former_name(self, monkeypatch):
        """The variable only ever applied to VisualGen, so an LLM server
        reaches its own initialization with it set."""
        from types import SimpleNamespace

        from tensorrt_llm.inputs.media_io import BaseMediaIO
        from tensorrt_llm.serve.openai_server import OpenAIServer

        class _ReachedLlmInit(Exception):
            pass

        @mock_target("tensorrt_llm.serve.openai_server:OpenAIServer._init_llm")
        def _init_llm(self: "OpenAIServer", chat_template: str | None = None) -> None:
            raise _ReachedLlmInit

        monkeypatch.setattr(BaseMediaIO, "_executor", None)
        monkeypatch.setenv(self._FORMER_ENV, "1")
        monkeypatch.setattr(OpenAIServer, "_init_llm", _init_llm)
        with pytest.raises(_ReachedLlmInit):
            OpenAIServer(
                generator=SimpleNamespace(),
                model="test-model",
                tool_parser=None,
                server_role=None,
                metadata_server_cfg=None,
            )


# =========================================================================
# Serving classes, router and composition root
# =========================================================================


@contextmanager
def _build_visual_gen_server(generator: MockVisualGen, model_name: str = "test-model"):
    """Context manager yielding a standalone ``VisualGenServer`` and restoring ``BaseMediaIO._executor``."""
    from tensorrt_llm.inputs.media_io import BaseMediaIO

    previous_executor = BaseMediaIO._executor
    server = None
    try:
        server = VisualGenServer(
            generator=generator,
            model=model_name,
            metadata_server_cfg=None,
        )
        yield server
    finally:
        media_executor = getattr(server, "_media_load_executor", None)
        try:
            if media_executor is not None:
                media_executor.shutdown(wait=True)
        finally:
            BaseMediaIO._executor = previous_executor


def _sync_video_json(prompt: str) -> dict:
    return {
        "prompt": prompt,
        "size": "32x32",
        "seconds": 1.0,
        "fps": 8,
        "format": "safetensors",
    }


# Handlers that used to be methods of OpenAIServer (or inherited from its
# video-routes mixin) and now live on ImageServing / VideoServing.
_REMOVED_FROM_OPENAI_SERVER = (
    "_supports_image_edit",
    "openai_image_generation",
    "get_image_content",
    "_build_image_content_url",
    "_reject_disabled_path",
    "_image_object",
    "_parse_image_edit_request",
    "openai_image_edit",
    "openai_video_generation_sync",
    "_parse_video_generation_request",
    "openai_video_generation_async",
    "_generate_video_background",
    "list_videos",
    "get_video_metadata",
    "get_video_content",
    "delete_video",
    "_on_video_task_done",
)


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVisualGenMediaDirectory:
    def test_images_and_videos_share_one_media_directory(self, tmp_path, monkeypatch):
        """The composition root resolves the media directory once per server and
        hands the same ``Path`` to the image and the video serving object, so
        images and videos keep landing in one directory."""
        monkeypatch.delenv("TRTLLM_MEDIA_STORAGE_PATH", raising=False)
        monkeypatch.chdir(tmp_path)
        with _build_visual_gen_server(
            MockVisualGen(
                image_output=_make_dummy_image_tensor(),
                video_output=_make_dummy_video_tensor(),
            )
        ) as server:
            root = tmp_path / "trtllm_generated"
            assert [p.name for p in root.iterdir()] == [server.media_storage_path.name]
            images = server.app.state.visual_gen_serving_images
            videos = server.app.state.visual_gen_serving_videos
            assert images.media_storage_path is videos.media_storage_path
            assert videos.media_storage_path is server.media_storage_path

            client = _ThreadSettlingTestClient(server.app)
            image = client.post(
                "/v1/images/generations",
                json={"prompt": "cat", "response_format": "url", "size": "64x64"},
            )
            assert image.status_code == 200, image.text
            video = client.post(
                "/v1/videos/sync",
                json=_sync_video_json("cat"),
                headers={"content-type": "application/json"},
            )
            assert video.status_code == 200, video.text

            written = sorted(p.name for p in server.media_storage_path.iterdir())
            assert len(written) == 2, written
            assert written[0].startswith("image_") and written[0].endswith(".png")
            assert written[1].startswith("video_") and written[1].endswith(".safetensors")
            # Still the one directory under the working directory.
            assert [p.name for p in root.iterdir()] == [server.media_storage_path.name]


@pytest.fixture
def media_load_executor():
    with ThreadPoolExecutor(max_workers=1) as executor:
        yield executor


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVisualGenServingClasses:
    def test_construction_needs_no_server_and_no_filesystem(self, tmp_path, media_load_executor):
        """The serving classes take their dependencies as constructor arguments
        and never touch the filesystem: the media directory is injected."""
        from tensorrt_llm.serve.api.visual_gen.serving_images import ImageServing
        from tensorrt_llm.serve.api.visual_gen.serving_videos import VideoServing

        generator = MockVisualGen(image_output=_make_dummy_image_tensor())
        clock = AdjustedSteadyClock()
        missing = tmp_path / "never-created"
        images = ImageServing(
            generator=generator,
            model="test-model",
            media_storage_path=missing,
            adjusted_clock=clock,
            media_load_executor=media_load_executor,
        )
        videos = VideoServing(
            generator=generator,
            model="test-model",
            media_storage_path=missing,
            adjusted_clock=clock,
            media_load_executor=media_load_executor,
        )
        for serving in (images, videos):
            assert serving.generator is generator
            assert serving.model == "test-model"
            assert serving.media_storage_path is missing
            assert serving._adjusted_steady_clock is clock
        assert not missing.exists()

        other = VideoServing(
            generator=generator,
            model="test-model",
            media_storage_path=missing,
            adjusted_clock=clock,
            media_load_executor=media_load_executor,
        )
        assert videos.video_gen_tasks == {} and other.video_gen_tasks == {}
        assert videos.video_gen_tasks is not other.video_gen_tasks

    def test_router_serves_requests_without_openai_server(
        self, tmp_path, monkeypatch, media_load_executor
    ):
        """A bare app with the VisualGen arrival-time middleware,
        ``init_serving_state`` and ``attach_router`` serves image and video
        requests using FastAPI's plain APIRoute."""
        from fastapi import FastAPI
        from fastapi.routing import APIRoute
        from test_common.serve.routes import effective_routes

        from tensorrt_llm.serve.api.visual_gen import api_router
        from tensorrt_llm.serve.api.visual_gen.server import _VisualGenArrivalTimeMiddleware

        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path / "media"))
        app = FastAPI()
        clock = AdjustedSteadyClock()
        app.add_middleware(_VisualGenArrivalTimeMiddleware, adjusted_clock=clock)
        media = api_router.init_serving_state(
            app.state,
            generator=MockVisualGen(
                image_output=_make_dummy_image_tensor(),
                video_output=_make_dummy_video_tensor(),
            ),
            model="test-model",
            adjusted_clock=clock,
            media_load_executor=media_load_executor,
        )
        assert media == tmp_path / "media"
        api_router.attach_router(app)

        client = _ThreadSettlingTestClient(app)
        image = client.post(
            "/v1/images/generations",
            json={"prompt": "cat", "response_format": "b64_json", "size": "64x64"},
        )
        assert image.status_code == 200, image.text
        assert image.json()["data"][0]["b64_json"]
        video = client.post(
            "/v1/videos/sync",
            json=_sync_video_json("cat"),
            headers={"content-type": "application/json"},
        )
        assert video.status_code == 200, video.text

        api_routes = [
            (path, route) for path, route in effective_routes(app) if path.startswith("/v1/")
        ]
        assert len(api_routes) == 10, [path for path, _ in api_routes]
        assert all(type(route) is APIRoute for _, route in api_routes), [
            (path, type(route).__name__) for path, route in api_routes
        ]

    def test_attach_router_requires_serving_state(self, tmp_path, monkeypatch, media_load_executor):
        """``attach_router`` refuses an app whose serving objects are missing and
        names what to call; this is why the composition root attaches routers
        after its role switch."""
        from fastapi import FastAPI

        from tensorrt_llm.serve.api.visual_gen import api_router

        with pytest.raises(RuntimeError) as excinfo:
            api_router.attach_router(FastAPI())
        assert "visual_gen_serving_images" in str(excinfo.value)
        assert "init_serving_state" in str(excinfo.value)

        app = FastAPI()
        app.state.visual_gen_serving_images = object()
        with pytest.raises(RuntimeError) as excinfo:
            api_router.attach_router(app)
        assert "visual_gen_serving_videos" in str(excinfo.value)

        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path / "media"))
        app = FastAPI()
        api_router.init_serving_state(
            app.state,
            generator=MockVisualGen(image_output=_make_dummy_image_tensor()),
            model="test-model",
            adjusted_clock=AdjustedSteadyClock(),
            media_load_executor=media_load_executor,
        )
        api_router.attach_router(app)
        # The route is attached now: an invalid body is a 422, not a 404.
        assert TestClient(app).post("/v1/images/generations", json={}).status_code == 422

    def test_openai_server_no_longer_hosts_visual_gen_handlers(self, tmp_path, monkeypatch):
        from tensorrt_llm.llmapi.disagg_utils import ServerRole
        from tensorrt_llm.serve.openai_server import OpenAIServer

        hosted = [name for name in _REMOVED_FROM_OPENAI_SERVER if hasattr(OpenAIServer, name)]
        assert hosted == [], (
            "VisualGen handlers belong in tensorrt_llm/serve/api/visual_gen/ (ImageServing, "
            f"VideoServing); do not add them back to OpenAIServer: {hosted}"
        )
        assert "_VideoRoutesMixin" not in [cls.__name__ for cls in OpenAIServer.__mro__]

        with pytest.raises(ValueError, match="VisualGenServer"):
            OpenAIServer(
                generator=MockVisualGen(image_output=_make_dummy_image_tensor()),
                model="test-model",
                tool_parser=None,
                server_role=ServerRole.VISUAL_GEN,
                metadata_server_cfg=None,
            )

        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))
        with _build_visual_gen_server(
            MockVisualGen(image_output=_make_dummy_image_tensor())
        ) as server:
            assert not hasattr(server, "video_gen_tasks")
            assert server.app.state.visual_gen_serving_videos.video_gen_tasks == {}


@pytest.mark.threadleak(enabled=False)  # FileResponse spawns AnyIO worker threads
class TestVisualGenGenerateEntryPoint:
    def test_generation_points_go_through_generate(self, tmp_path, monkeypatch):
        """All four generation endpoints submit through the shared helper."""
        from tensorrt_llm._torch.visual_gen.pipeline import RefSlotSpec, RoleSpec
        from tensorrt_llm.serve.api.visual_gen.serving_base import VisualGenBaseServing

        submitted = []
        original = VisualGenBaseServing._generate

        async def spy(self, prompt, params):
            submitted.append(prompt)
            return await original(self, prompt, params)

        monkeypatch.setattr(VisualGenBaseServing, "_generate", spy)
        monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path))

        with _build_visual_gen_server(
            MockVisualGen(
                image_output=_make_dummy_image_tensor(),
                video_output=_make_dummy_video_tensor(),
            )
        ) as server:
            client = _ThreadSettlingTestClient(server.app)
            resp = client.post(
                "/v1/images/generations",
                json={"prompt": "image", "response_format": "b64_json", "size": "64x64"},
            )
            assert resp.status_code == 200, resp.text
            assert submitted == ["image"]
            resp = client.post(
                "/v1/videos/sync",
                json=_sync_video_json("sync video"),
                headers={"content-type": "application/json"},
            )
            assert resp.status_code == 200, resp.text
            assert submitted == ["image", "sync video"]
            resp = client.post(
                "/v1/videos",
                json=_sync_video_json("async video"),
                headers={"content-type": "application/json"},
            )
            assert resp.status_code == 202, resp.text
            assert submitted == ["image", "sync video", "async video"]

        edit_gen = MockVisualGen(
            image_output=_make_dummy_image_tensor(4, 4),
            model="Qwen/Qwen-Image-Layered",
            supports_image_edit=True,
            ref_slot_specs={
                "image_reference": RefSlotSpec(
                    modality="image", roles=[RoleSpec(role="reference", min=1, max=None)]
                ),
            },
        )
        with _build_visual_gen_server(
            edit_gen, model_name="Qwen/Qwen-Image-Layered"
        ) as edit_server:
            edit_client = _ThreadSettlingTestClient(edit_server.app)
            resp = edit_client.post(
                "/v1/images/edits",
                json={
                    "prompt": "edit",
                    "image": _b64_white_png_1x1(),
                    "response_format": "b64_json",
                },
            )
            assert resp.status_code == 200, resp.text
            assert submitted == ["image", "sync video", "async video", "edit"]

    def test_generate_submits_off_the_event_loop(self, tmp_path, media_load_executor):
        """``_generate`` runs ``generate_async`` in a worker thread, because it
        resolves and enqueues synchronously."""
        from tensorrt_llm.serve.api.visual_gen.serving_images import ImageServing

        gen = MockVisualGen(image_output=_make_dummy_image_tensor())
        seen = {}
        original = gen.generate_async

        def recording_generate_async(*args, **kwargs):
            seen["thread"] = threading.current_thread()
            return original(*args, **kwargs)

        gen.generate_async = recording_generate_async
        serving = ImageServing(
            generator=gen,
            model="test-model",
            media_storage_path=tmp_path,
            adjusted_clock=AdjustedSteadyClock(),
            media_load_executor=media_load_executor,
        )

        async def submit():
            handle = await serving._generate("prompt", gen.default_params)
            return threading.current_thread(), await handle.aresult()

        loop_thread, output = asyncio.run(submit())
        assert output.image is not None
        assert seen["thread"] is not loop_thread
