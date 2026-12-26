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
"""Unit tests for VisualGen streaming sessions over WebSocket (/v1/sessions)."""

from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import pytest
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocket

from tensorrt_llm.serve.api.visual_gen.serving_sessions import (
    WS_CLOSE_GOING_AWAY,
    WS_CLOSE_INTERNAL_ERROR,
    WS_CLOSE_POLICY_VIOLATION,
    WS_CLOSE_TRY_AGAIN_LATER,
    VisualGenSessionHandler,
    serialize_capabilities,
)
from tensorrt_llm.visual_gen.session_errors import (
    EngineBusy,
    SessionEnded,
    SessionLeaseExpired,
    SessionQueueFull,
)

if TYPE_CHECKING:
    import torch

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# Lightweight fake engine objects for pure-CPU WebSocket protocol tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FakeDtype:
    name: str
    itemsize: int

    def __str__(self) -> str:
        return f"torch.{self.name}"


_UINT8 = _FakeDtype("uint8", 1)
_FLOAT32 = _FakeDtype("float32", 4)


class _FakeTensor:
    """Minimal host tensor stand-in supporting ``dtype``, ``shape``, and raw bytes."""

    class _Device:
        type = "cpu"

    device = _Device()

    def __init__(self, raw: bytes, shape: Tuple[int, ...], dtype: _FakeDtype = _UINT8):
        self._raw = bytes(raw)
        self.shape = tuple(shape)
        self.dtype = dtype

    def __buffer__(self, flags):
        return memoryview(self._raw)


@dataclass(frozen=True)
class _FakeInputSpec:
    name: str
    type: str
    dtype: _FakeDtype | torch.dtype | None = None
    shape: Optional[Tuple[int, ...]] = None
    policy: str = "queued"
    default: Any = None
    description: Optional[str] = None

    def mismatch(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if self.type == "int" and (isinstance(value, bool) or not isinstance(value, int)):
            return f"expected type 'int', got {type(value).__name__}"
        if self.type == "list" and not isinstance(value, list):
            return f"expected type 'list', got {type(value).__name__}"
        if self.type == "bytes" and not isinstance(value, bytes):
            return f"expected type 'bytes', got {type(value).__name__}"
        if self.type == "str" and not isinstance(value, str):
            return f"expected type 'str', got {type(value).__name__}"
        return None


@dataclass(frozen=True)
class _FakeStreamSpec:
    name: str
    kind: str
    dtype: _FakeDtype
    max_shape: Tuple[int, ...]
    axis: int = 1
    rate: Optional[float] = 16.0
    placement: str = "host"


@dataclass(frozen=True)
class _FakeCapabilities:
    inputs: Tuple[_FakeInputSpec, ...] = ()
    streams: Tuple[_FakeStreamSpec, ...] = ()
    initial_result: bool = False
    length: Optional[int] = None
    lockstep: bool = False
    queue_depth: int = 8

    @property
    def queue_inputs(self) -> Tuple[_FakeInputSpec, ...]:
        return tuple(spec for spec in self.inputs if spec.policy == "queued")

    def input(self, name: str) -> _FakeInputSpec:
        for spec in self.inputs:
            if spec.name == name:
                return spec
        raise ValueError(f"unknown input {name!r}")


@dataclass
class _FakeResult:
    sequence: int
    advance_index: Optional[int]
    _outputs: Dict[str, Any] = field(default_factory=dict)
    position: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    done: bool = False
    error: Optional[str] = None
    expire_on_read: bool = False

    @property
    def outputs(self) -> Dict[str, Any]:
        if self.expire_on_read:
            raise SessionLeaseExpired("slot expired mid-send")
        return self._outputs


class _FakeResultsIterator:
    def __init__(self, queue: "asyncio.Queue[Optional[_FakeResult]]"):
        self._queue = queue
        self.exited = asyncio.Event()
        self.done_read = asyncio.Event()

    async def __aenter__(self) -> "_FakeResultsIterator":
        return self

    async def __aexit__(self, *exc) -> bool:
        self.exited.set()
        return False

    def __aiter__(self) -> "_FakeResultsIterator":
        return self

    async def __anext__(self) -> _FakeResult:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        if item.done:
            self.done_read.set()
        return item


class _FakeSession:
    def __init__(
        self,
        request_id: int,
        capabilities: _FakeCapabilities,
        on_submit: Optional[Callable[["_FakeSession", Tuple[Any, ...]], int]] = None,
        initial_results: Optional[List[_FakeResult]] = None,
    ):
        self.request_id = request_id
        self.capabilities = capabilities
        self._on_submit = on_submit
        self._queue: asyncio.Queue[Optional[_FakeResult]] = asyncio.Queue()
        self._results = _FakeResultsIterator(self._queue)
        self.submitted: List[Dict[str, Any]] = []
        self.closed_count = 0
        self._advance_counter = 0
        for res in initial_results or []:
            self._queue.put_nowait(res)

    def push_result(self, result: _FakeResult) -> None:
        self._queue.put_nowait(result)

    async def submit_async(self, *inputs) -> int:
        payload = {item.spec.name: item.value for item in inputs}
        self.submitted.append(payload)
        if self._on_submit is not None:
            return self._on_submit(self, inputs)
        idx = self._advance_counter
        self._advance_counter += 1
        return idx

    def results(self) -> _FakeResultsIterator:
        return self._results

    async def close_async(self) -> None:
        self.closed_count += 1
        self._queue.put_nowait(None)


class _FakeGenerator:
    def __init__(self, open_fn: Callable[[str, Any], Any]):
        self._open_fn = open_fn
        self.opened_calls: List[Tuple[str, Any]] = []

    async def open_session_async(self, prompt: str, params: Any) -> _FakeSession:
        self.opened_calls.append((prompt, params))
        res = self._open_fn(prompt, params)
        if asyncio.iscoroutine(res):
            return await res
        return res


def _make_app(
    generator: _FakeGenerator,
    monkeypatch: pytest.MonkeyPatch,
) -> Starlette:
    """Create a FastAPI app mounting /v1/sessions without importing torch."""
    import sys
    import types

    # Stub SessionInput only when real tensorrt_llm.visual_gen.session is not importable
    # (e.g., pure-CPU environment without torch installed).
    try:
        import tensorrt_llm.visual_gen.session  # noqa: F401
    except ModuleNotFoundError:
        fake_session_mod = types.ModuleType("tensorrt_llm.visual_gen.session")

        class _StubSessionInput:
            def __init__(self, spec, value):
                mismatch = spec.mismatch(value)
                if mismatch is not None:
                    raise ValueError(f"input {spec.name!r} {mismatch}")
                self.spec = spec
                self.value = value

        fake_session_mod.SessionInput = _StubSessionInput
        monkeypatch.setitem(sys.modules, "tensorrt_llm.visual_gen.session", fake_session_mod)

    def _parse(req, gen):
        return {"prompt": req.prompt, "num_frames": req.num_frames, "seed": req.seed}

    handler = VisualGenSessionHandler(generator=generator, parse_params=_parse)

    async def _ws(websocket: WebSocket):
        await handler.handle(websocket)

    return Starlette(routes=[WebSocketRoute("/v1/sessions", _ws)])


def _video_caps(
    *,
    inputs: Tuple[_FakeInputSpec, ...] = (),
    initial_result: bool = False,
    length: Optional[int] = None,
    lockstep: bool = False,
    placement: str = "host",
) -> _FakeCapabilities:
    return _FakeCapabilities(
        inputs=inputs,
        streams=(
            _FakeStreamSpec(
                name="video",
                kind="video",
                dtype=_UINT8,
                max_shape=(1, 4, 2, 2, 3),
                axis=1,
                rate=16.0,
                placement=placement,
            ),
        ),
        initial_result=initial_result,
        length=length,
        lockstep=lockstep,
        queue_depth=4,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_serialize_capabilities_omits_non_json_default_and_includes_description():
    caps = _FakeCapabilities(
        inputs=(
            _FakeInputSpec(
                name="action",
                type="list",
                policy="queued",
                default=None,
                description="7-DoF robot action vector",
            ),
            _FakeInputSpec(
                name="image",
                type="bytes",
                policy="live",
                default=b"\xff\xd8\xff",
            ),
            _FakeInputSpec(
                name="camera",
                type="tensor",
                dtype=_FLOAT32,
                shape=(4, 4),
                policy="queued",
                default=None,
            ),
        ),
        streams=(
            _FakeStreamSpec(
                name="video", kind="video", dtype=_UINT8, max_shape=(1, 4, 480, 640, 3), rate=16.0
            ),
        ),
        initial_result=True,
        length=2,
        lockstep=True,
        queue_depth=8,
    )
    wire = serialize_capabilities(caps)
    assert wire["initial_result"] is True
    assert wire["length"] == 2
    assert wire["lockstep"] is True
    assert wire["queue_depth"] == 8
    action_wire, image_wire, camera_wire = wire["inputs"]
    assert action_wire == {
        "name": "action",
        "type": "list",
        "policy": "queued",
        "default": None,
        "description": "7-DoF robot action vector",
    }
    # Non-JSON bytes default must be omitted rather than serialized as null.
    assert "default" not in image_wire
    assert camera_wire["dtype"] == "float32"
    assert camera_wire["shape"] == [4, 4]
    assert wire["streams"] == [
        {
            "name": "video",
            "kind": "video",
            "dtype": "uint8",
            "max_shape": [1, 4, 480, 640, 3],
            "axis": 1,
            "rate": 16.0,
        }
    ]


def test_lockstep_session_end_to_end_ordering(monkeypatch):
    caps = _video_caps(
        inputs=(
            _FakeInputSpec(name="action", type="list", policy="queued", description="robot action"),
        ),
        initial_result=True,
        length=2,
        lockstep=True,
    )
    frame0 = b"\x01" * 12
    frame1 = b"\x02" * 48
    frame2 = b"\x03" * 48

    def _on_submit(sess: _FakeSession, _inputs):
        idx = sess._advance_counter
        sess._advance_counter += 1
        # Push the advance result BEFORE submit_async even returns to prove the
        # server still sends ``admitted`` strictly before ``result(advance_index=idx)``.
        raw = frame1 if idx == 0 else frame2
        sess.push_result(
            _FakeResult(
                sequence=idx + 1,
                advance_index=idx,
                _outputs={"video": _FakeTensor(raw, (1, 4, 2, 2, 3), _UINT8)},
                position={"video": (1 + idx * 4, 4)},
            )
        )
        if idx == 1:
            sess.push_result(_FakeResult(sequence=3, advance_index=None, done=True, error=None))
        return idx

    fake_session = _FakeSession(
        request_id=7,
        capabilities=caps,
        on_submit=_on_submit,
        initial_results=[
            _FakeResult(
                sequence=0,
                advance_index=None,
                _outputs={"video": _FakeTensor(frame0, (1, 1, 2, 2, 3), _UINT8)},
                position={"video": (0, 1)},
            )
        ],
    )
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "robot picks cube", "num_frames": 9}))
        opened = json.loads(ws.receive_text())
        assert opened["type"] == "opened"
        assert opened["session_id"] == 7
        assert opened["capabilities"]["lockstep"] is True

        # Initial result: header JSON followed by raw binary bytes.
        res0 = json.loads(ws.receive_text())
        assert res0 == {
            "type": "result",
            "sequence": 0,
            "advance_index": None,
            "streams": [
                {
                    "name": "video",
                    "dtype": "uint8",
                    "shape": [1, 1, 2, 2, 3],
                    "start": 0,
                    "count": 1,
                }
            ],
        }
        assert ws.receive_bytes() == frame0

        # Advance 0: admitted must arrive before result(advance_index=0).
        ws.send_text(
            json.dumps({"type": "submit", "inputs": [{"name": "action", "value": [0.1, 0.2]}]})
        )
        assert json.loads(ws.receive_text()) == {"type": "admitted", "advance_index": 0}
        res1 = json.loads(ws.receive_text())
        assert res1["type"] == "result"
        assert res1["sequence"] == 1
        assert res1["advance_index"] == 0
        assert ws.receive_bytes() == frame1

        # Advance 1 -> result + done.
        ws.send_text(
            json.dumps({"type": "submit", "inputs": [{"name": "action", "value": [0.3, 0.4]}]})
        )
        assert json.loads(ws.receive_text()) == {"type": "admitted", "advance_index": 1}
        res2 = json.loads(ws.receive_text())
        assert res2["sequence"] == 2
        assert res2["advance_index"] == 1
        assert ws.receive_bytes() == frame2

        done = json.loads(ws.receive_text())
        assert done == {"type": "done", "sequence": 3, "error": None}

    assert fake_session.closed_count == 1
    assert fake_session.submitted == [{"action": [0.1, 0.2]}, {"action": [0.3, 0.4]}]


def test_binary_submit_and_non_contiguous_result(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    action = _FakeInputSpec(name="action", type="tensor", dtype=torch.float32, shape=(2, 2))
    video = torch.arange(12, dtype=torch.uint8).reshape(1, 1, 2, 2, 3).transpose(2, 3)
    assert not video.is_contiguous()
    result = _FakeResult(
        sequence=0, advance_index=0, _outputs={"video": video}, position={"video": (0, 1)}
    )
    session = _FakeSession(
        request_id=35,
        capabilities=_video_caps(inputs=(action,), lockstep=True),
        initial_results=[result],
    )
    app = _make_app(_FakeGenerator(lambda *_: session), monkeypatch)
    payload = struct.pack("<4f", 0.25, -1.0, 2.5, 0.0)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_json({"type": "open", "prompt": "hi"})
        assert ws.receive_json()["type"] == "opened"
        ws.send_json({"type": "submit", "inputs": [{"name": "action", "bytes": len(payload)}]})
        ws.send_bytes(payload)
        assert ws.receive_json() == {"type": "admitted", "advance_index": 0}
        header = ws.receive_json()
        assert header["type"] == "result"
        assert header["streams"][0]["shape"] == list(video.shape)
        assert ws.receive_bytes() == bytes([0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11])
        ws.send_json({"type": "close"})
        assert ws.receive_json() == {"type": "closed"}

    admitted = session.submitted[0]["action"]
    assert admitted.dtype == torch.float32
    assert admitted.shape == (2, 2)
    assert admitted.tolist() == [[0.25, -1.0], [2.5, 0.0]]


def test_refused_submits_keep_connection_open_and_drain_binary_bytes(monkeypatch):
    caps = _video_caps(
        inputs=(
            _FakeInputSpec(name="action", type="int", policy="queued"),
            _FakeInputSpec(name="style", type="bytes", policy="live", default=b""),
        )
    )
    state = {"mode": "ok"}

    def _on_submit(sess: _FakeSession, _inputs):
        if state["mode"] == "queue_full":
            raise SessionQueueFull("queue is full")
        if state["mode"] == "ended":
            raise SessionEnded("session ended")
        idx = sess._advance_counter
        sess._advance_counter += 1
        return idx

    fake_session = _FakeSession(request_id=2, capabilities=caps, on_submit=_on_submit)
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "test"}))
        assert json.loads(ws.receive_text())["type"] == "opened"

        # 1. Invalid submit with announced binary frame: bytes are drained, conn stays open.
        ws.send_text(
            json.dumps(
                {
                    "type": "submit",
                    "inputs": [{"name": "unknown_input", "bytes": 4}],
                }
            )
        )
        ws.send_bytes(b"ABCD")
        rej1 = json.loads(ws.receive_text())
        assert rej1["type"] == "rejected"
        assert rej1["reason"] == "invalid"

        # 2. Byte count mismatch -> rejected(invalid), next message still works.
        ws.send_text(json.dumps({"type": "submit", "inputs": [{"name": "style", "bytes": 5}]}))
        ws.send_bytes(b"123")
        rej2 = json.loads(ws.receive_text())
        assert rej2["type"] == "rejected"
        assert rej2["reason"] == "invalid"

        # 3. Queue full -> rejected(queue_full).
        state["mode"] = "queue_full"
        ws.send_text(json.dumps({"type": "submit", "inputs": [{"name": "action", "value": 1}]}))
        rej3 = json.loads(ws.receive_text())
        assert rej3["type"] == "rejected"
        assert rej3["reason"] == "queue_full"

        # 4. Ended -> rejected(ended).
        state["mode"] = "ended"
        ws.send_text(json.dumps({"type": "submit", "inputs": [{"name": "action", "value": 2}]}))
        rej4 = json.loads(ws.receive_text())
        assert rej4["type"] == "rejected"
        assert rej4["reason"] == "ended"

        # 5. Valid live binary submit -> admitted, then client close -> closed.
        state["mode"] = "ok"
        ws.send_text(json.dumps({"type": "submit", "inputs": [{"name": "style", "bytes": 3}]}))
        ws.send_bytes(b"xyz")
        assert json.loads(ws.receive_text()) == {"type": "admitted", "advance_index": 0}

        ws.send_text(json.dumps({"type": "close"}))
        assert json.loads(ws.receive_text()) == {"type": "closed"}

    assert fake_session.closed_count == 1


@pytest.mark.parametrize(
    "bad_open",
    [
        {"type": "submit", "inputs": []},
        {"type": "open", "prompt": "hi", "format": "mp4"},
        {"type": "open", "prompt": "hi", "response_format": "file"},
        {
            "type": "open",
            "prompt": "hi",
            "image_reference": {"content": "/etc/passwd", "format": "path"},
        },
    ],
)
def test_invalid_open_messages_return_error_and_close_1008(monkeypatch, bad_open):
    gen = _FakeGenerator(lambda _p, _params: _FakeSession(1, _video_caps()))
    app = _make_app(gen, monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps(bad_open))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert err["code"] == "invalid_request"
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_POLICY_VIOLATION

    assert gen.opened_calls == []


def test_missing_open_times_out_before_engine_admission() -> None:
    generator = _FakeGenerator(lambda *_: pytest.fail("The engine must not open a session"))
    handler = VisualGenSessionHandler(generator=generator, open_timeout_s=0.05)
    messages = asyncio.Queue()
    messages.put_nowait({"type": "websocket.connect"})
    sent = []

    async def send(message: dict) -> None:
        sent.append(message)

    async def run() -> None:
        ws = WebSocket({"type": "websocket"}, messages.get, send)
        await asyncio.wait_for(handler.handle(ws), timeout=3)

    asyncio.run(run())
    accepted, error, closed = sent
    assert accepted["type"] == "websocket.accept"
    detail = json.loads(error["text"])
    assert detail["type"] == "error"
    assert detail["code"] == "invalid_request"
    assert "open" in detail["message"]
    assert closed["type"] == "websocket.close"
    assert closed["code"] == WS_CLOSE_POLICY_VIOLATION
    assert generator.opened_calls == []


def test_open_engine_busy_and_shutting_down(monkeypatch):
    busy_app = _make_app(
        _FakeGenerator(lambda _p, _params: (_ for _ in ()).throw(EngineBusy("busy"))),
        monkeypatch,
    )
    with TestClient(busy_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err == {"type": "error", "code": "unavailable", "message": "busy"}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_TRY_AGAIN_LATER

    ended_app = _make_app(
        _FakeGenerator(lambda _p, _params: (_ for _ in ()).throw(SessionEnded("shutting down"))),
        monkeypatch,
    )
    with TestClient(ended_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err == {"type": "error", "code": "unavailable", "message": "shutting down"}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_GOING_AWAY


def test_device_placed_stream_rejected_and_engine_session_closed(monkeypatch):
    fake_session = _FakeSession(request_id=9, capabilities=_video_caps(placement="device"))
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert err["code"] == "invalid_request"
        assert "non-host placement" in err["message"]
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_POLICY_VIOLATION

    assert fake_session.closed_count == 1


def test_lease_expired_mid_send_closes_1011_without_terminal_message(monkeypatch):
    fake_session = _FakeSession(
        request_id=10,
        capabilities=_video_caps(),
        initial_results=[
            _FakeResult(
                sequence=0,
                advance_index=None,
                expire_on_read=True,
            )
        ],
    )
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_INTERNAL_ERROR

    assert fake_session.closed_count == 1


def test_client_disconnect_closes_session(monkeypatch):
    fake_session = _FakeSession(request_id=11, capabilities=_video_caps())
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        # Abruptly exit context manager (disconnect without sending close).

    assert fake_session.closed_count == 1


# ---------------------------------------------------------------------------
# Event-controlled concurrency, termination, and strict-wire regression tests
# ---------------------------------------------------------------------------


class _CloseAfterResultsExit(_FakeSession):
    async def close_async(self) -> None:
        self._queue.put_nowait(SessionEnded("session closed"))
        await asyncio.wait_for(self.results().exited.wait(), timeout=2)
        self.closed_count += 1


def test_client_close_delivers_closed_when_send_loop_exits_before_close_completes(monkeypatch):
    """P0 regression: client close sends ``closed`` + 1000 even if _send_loop exits first.

    close_async wakes results() with SessionEnded before the worker confirms close.
    The handler must not cancel _recv_loop before it sends ``closed`` + 1000.
    """
    fake_session = _CloseAfterResultsExit(request_id=20, capabilities=_video_caps())
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        ws.send_text(json.dumps({"type": "close"}))
        msg = json.loads(ws.receive_text())
        assert msg == {"type": "closed"}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == 1000

    assert fake_session.closed_count == 1


def test_malformed_message_delivers_1008_when_send_loop_exits_before_close_completes(monkeypatch):
    """P0 regression: protocol error sends ``error(invalid_request)`` + 1008.

    Ensures the terminal frame is still sent even if _send_loop exits before close completes.
    """
    fake_session = _CloseAfterResultsExit(request_id=21, capabilities=_video_caps())
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        ws.send_text(json.dumps({"type": "unknown_type"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert err["code"] == "invalid_request"
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_POLICY_VIOLATION

    assert fake_session.closed_count == 1


def test_done_waits_for_fully_received_in_flight_submit_before_sending_done(monkeypatch):
    """P0 regression: ``done`` waits for an already-received submit's reply.

    Once a submit's JSON and binary frames have all arrived, ``done`` must wait
    for its ``admitted``/``rejected`` reply before being emitted.
    """

    class _SubmitRacingDoneSession(_FakeSession):
        async def submit_async(self, *inputs: Any) -> int:
            self.submitted.append(tuple(inputs))
            # Push terminal result right away so _send_loop sees done=True while
            # submit_async is still awaiting engine admission.
            self._queue.put_nowait(_FakeResult(sequence=0, advance_index=None, done=True))
            await asyncio.wait_for(self.results().done_read.wait(), timeout=2)
            raise SessionEnded("session ended before admission")

    fake_session = _SubmitRacingDoneSession(
        request_id=22,
        capabilities=_video_caps(
            inputs=(_FakeInputSpec(name="action", type="list", policy="queued", default=None),)
        ),
    )
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        ws.send_text(json.dumps({"type": "submit", "inputs": [{"name": "action", "value": [1.0]}]}))
        first = json.loads(ws.receive_text())
        second = json.loads(ws.receive_text())
        assert first["type"] == "rejected"
        assert first["reason"] == "ended"
        assert second == {"type": "done", "sequence": 0, "error": None}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == 1000


def test_lease_expired_during_blocking_last_send_bytes_closes_1011_without_done():
    """P0 regression: lease loss during blocking final ``send_bytes()`` closes 1011.

    Losing the lease while blocked inside the final stream's ``send_bytes()``
    must close with 1011 and emit no ``done`` message.
    """

    class _ExpiringResult(_FakeResult):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.expired = False

        @property
        def outputs(self) -> Dict[str, Any]:
            if self.expired:
                raise SessionLeaseExpired("idle timeout expired during send_bytes")
            return self._outputs

    result = _ExpiringResult(
        sequence=0,
        advance_index=None,
        _outputs={"video": _FakeTensor(b"abcd", (1, 1, 2, 2, 1), _FakeDtype("uint8", 1))},
        position={"video": (0, 1)},
    )
    fake_session = _FakeSession(
        request_id=23,
        capabilities=_video_caps(),
        initial_results=[
            result,
            _FakeResult(sequence=1, advance_index=None, done=True),
        ],
    )
    gen = _FakeGenerator(lambda _p, _params: fake_session)
    handler = VisualGenSessionHandler(
        generator=gen,
        parse_params=lambda req, _g: {"prompt": req.prompt},
        lease_watch_interval_s=0.005,
    )

    sent_texts: List[str] = []
    close_codes: List[int] = []
    block_send = asyncio.Event()

    class _BlockingWebSocket:
        def __init__(self) -> None:
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            return await self._incoming.get()

        async def send_text(self, text: str) -> None:
            sent_texts.append(text)

        async def send_bytes(self, _data: bytes) -> None:
            # Expire the lease while send_bytes is blocked on a stalled socket.
            result.expired = True
            await block_send.wait()

        async def close(self, code: int = 1000) -> None:
            close_codes.append(code)

    asyncio.run(handler.handle(_BlockingWebSocket()))  # type: ignore[arg-type]

    parsed = [json.loads(t) for t in sent_texts]
    assert [m["type"] for m in parsed] == ["opened", "result"]
    assert close_codes == [WS_CLOSE_INTERNAL_ERROR]
    assert fake_session.closed_count == 1


def test_open_memory_error_returns_capacity_1008_and_unexpected_error_returns_internal_1011(
    monkeypatch,
):
    cap_app = _make_app(
        _FakeGenerator(lambda _p, _params: (_ for _ in ()).throw(MemoryError("slot pool OOM"))),
        monkeypatch,
    )
    with TestClient(cap_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err == {"type": "error", "code": "capacity", "message": "slot pool OOM"}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_POLICY_VIOLATION

    boom_app = _make_app(
        _FakeGenerator(lambda _p, _params: (_ for _ in ()).throw(RuntimeError("unexpected boom"))),
        monkeypatch,
    )
    with TestClient(boom_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err == {"type": "error", "code": "internal", "message": "unexpected boom"}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_INTERNAL_ERROR


def test_disconnect_before_opened_cancels_pending_open_session_async():
    open_started = asyncio.Event()
    open_cancelled = False

    class _SlowOpenGenerator:
        async def open_session_async(self, _prompt: str, _params: Any) -> Any:
            nonlocal open_cancelled
            open_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                open_cancelled = True
                raise

    handler = VisualGenSessionHandler(
        generator=_SlowOpenGenerator(),  # type: ignore[arg-type]
        parse_params=lambda req, _g: {"prompt": req.prompt},
    )

    class _DisconnectingWebSocket:
        def __init__(self) -> None:
            self._step = 0

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            self._step += 1
            if self._step == 1:
                return {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "open", "prompt": "hi"}),
                }
            await open_started.wait()
            return {"type": "websocket.disconnect", "code": 1001}

        async def send_text(self, _text: str) -> None:
            raise AssertionError("should not send opened after disconnect")

        async def close(self, code: int = 1000) -> None:
            return None

    asyncio.run(handler.handle(_DisconnectingWebSocket()))  # type: ignore[arg-type]
    assert open_cancelled is True


def test_strict_wire_validation_and_submit_binary_budget(monkeypatch):
    # 1. NaN in open JSON rejected with 1008.
    fake_session = _FakeSession(request_id=24, capabilities=_video_caps())
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)
    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text('{"type": "open", "prompt": "hi", "guidance_scale": NaN}')
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert err["code"] == "invalid_request"
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_POLICY_VIOLATION

    # 2. Strict submit payload validation (bool bytes / dual keys -> 1008).
    for bad_submit in [
        {"type": "submit", "inputs": [{"name": "image", "bytes": True}]},
        {"type": "submit", "inputs": [{"name": "image", "bytes": "4"}]},
        {"type": "submit", "inputs": [{"name": "image", "value": False, "bytes": None}]},
    ]:
        sess = _FakeSession(request_id=25, capabilities=_video_caps())
        bad_app = _make_app(_FakeGenerator(lambda _p, _params, s=sess: s), monkeypatch)
        with TestClient(bad_app).websocket_connect("/v1/sessions") as ws:
            ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
            assert json.loads(ws.receive_text())["type"] == "opened"
            ws.send_text(json.dumps(bad_submit))
            err = json.loads(ws.receive_text())
            assert err["type"] == "error"
            assert err["code"] == "invalid_request"
            frame = ws.receive()
            assert frame["type"] == "websocket.close"
            assert frame["code"] == WS_CLOSE_POLICY_VIOLATION

    # 3. Binary budget exceeded drains frames and rejects cleanly without closing.
    budget_session = _FakeSession(
        request_id=26,
        capabilities=_video_caps(
            inputs=(
                _FakeInputSpec(name="image", type="bytes", policy="live", default=None),
                _FakeInputSpec(name="mask", type="bytes", policy="live", default=None),
            )
        ),
    )
    gen = _FakeGenerator(lambda _p, _params: budget_session)
    handler = VisualGenSessionHandler(
        generator=gen,
        parse_params=lambda req, _g: {"prompt": req.prompt},
        max_submit_binary_bytes=4,
    )
    budget_app = Starlette(routes=[WebSocketRoute("/v1/sessions", handler.handle)])
    with TestClient(budget_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        ws.send_text(json.dumps({"type": "submit", "inputs": [{"name": "image", "bytes": 8}]}))
        ws.send_bytes(b"12345678")
        rej = json.loads(ws.receive_text())
        assert rej["type"] == "rejected"
        assert rej["reason"] == "invalid"
        assert "exceeds maximum allowed" in rej["message"]
        # Each field fits, but their sum exceeds the variable-length budget.
        ws.send_json(
            {
                "type": "submit",
                "inputs": [{"name": "image", "bytes": 3}, {"name": "mask", "bytes": 2}],
            }
        )
        ws.send_bytes(b"abc")
        ws.send_bytes(b"de")
        assert ws.receive_json()["reason"] == "invalid"
        assert not budget_session.submitted
        ws.send_json({"type": "submit", "inputs": [{"name": "image", "bytes": 4}]})
        ws.send_bytes(b"abcd")
        assert ws.receive_json()["type"] == "admitted"
        assert budget_session.submitted == [{"image": b"abcd"}]
        ws.send_text(json.dumps({"type": "close"}))
        assert json.loads(ws.receive_text()) == {"type": "closed"}


def test_terminal_result_with_error_and_initial_result_with_none_advance_index(monkeypatch):
    fake_session = _FakeSession(
        request_id=27,
        capabilities=_video_caps(),
        initial_results=[
            _FakeResult(
                sequence=0,
                advance_index=None,
                _outputs={"video": _FakeTensor(b"init", (1, 1, 2, 2, 1), _FakeDtype("uint8", 1))},
                position={"video": (0, 1)},
            ),
            _FakeResult(
                sequence=1,
                advance_index=None,
                done=True,
                error="idle timeout: 2 results discarded",
            ),
        ],
    )
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        header = json.loads(ws.receive_text())
        assert header["type"] == "result"
        assert header["sequence"] == 0
        assert header["advance_index"] is None
        assert ws.receive_bytes() == b"init"
        done_msg = json.loads(ws.receive_text())
        assert done_msg == {
            "type": "done",
            "sequence": 1,
            "error": "idle timeout: 2 results discarded",
        }
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == 1000


def test_session_open_request_field_parity_with_video_generation_request():
    from tensorrt_llm.serve.api.visual_gen.protocol import (
        SessionOpenRequest,
        VideoGenerationRequest,
    )

    open_only = sorted(
        SessionOpenRequest.model_fields.keys() - VideoGenerationRequest.model_fields.keys()
    )
    video_only = sorted(
        VideoGenerationRequest.model_fields.keys() - SessionOpenRequest.model_fields.keys()
    )
    assert open_only == ["type"]
    assert video_only == ["format", "input_reference", "response_format", "x264_crf", "x264_preset"]


def test_lease_expired_blocks_queued_rejection_from_slipping_before_1011():
    """Keep pending replies off the wire after the lease expires."""
    rejection_pending = asyncio.Event()

    class _RejectingCapabilities(_FakeCapabilities):
        def input(self, name: str) -> _FakeInputSpec:
            assert name == "unknown"
            rejection_pending.set()
            raise ValueError(f"unknown input {name!r}")

    class _ExpiringResult(_FakeResult):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.expired = False

        @property
        def outputs(self) -> Dict[str, Any]:
            if self.expired:
                raise SessionLeaseExpired("idle timeout expired during send_bytes")
            return self._outputs

    result = _ExpiringResult(
        sequence=0,
        advance_index=None,
        _outputs={"video": _FakeTensor(b"abcd", (1, 1, 2, 2, 1), _FakeDtype("uint8", 1))},
        position={"video": (0, 1)},
    )
    fake_session = _FakeSession(
        request_id=26,
        capabilities=_RejectingCapabilities(streams=_video_caps().streams),
        initial_results=[result],
    )
    handler = VisualGenSessionHandler(
        generator=_FakeGenerator(lambda _p, _params: fake_session),
        parse_params=lambda req, _g: {"prompt": req.prompt},
        lease_watch_interval_s=0.005,
    )

    events: List[Any] = []
    block_send = asyncio.Event()

    class _ProbeWebSocket:
        def __init__(self) -> None:
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            return await self._incoming.get()

        async def send_text(self, text: str) -> None:
            msg = json.loads(text)
            events.append(msg["type"])

        async def send_bytes(self, _data: bytes) -> None:
            # Queue an invalid submit so _recv_loop blocks waiting on send_lock
            # before the lease expires.
            self._incoming.put_nowait(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {"type": "submit", "inputs": [{"name": "unknown", "value": 1}]}
                    ),
                }
            )
            await rejection_pending.wait()
            result.expired = True
            await block_send.wait()

        async def close(self, code: int = 1000) -> None:
            events.append(("close", code))

    async def run() -> None:
        await asyncio.wait_for(handler.handle(_ProbeWebSocket()), timeout=3)  # type: ignore[arg-type]

    asyncio.run(run())
    assert result.expired

    assert events == ["opened", "result", ("close", WS_CLOSE_INTERNAL_ERROR)]
    assert fake_session.closed_count == 1


def test_lease_expired_after_final_binary_send_completes_still_emits_done():
    """Complete the result normally if the lease expires after the final write."""

    class _ExpireOnSendResult(_FakeResult):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.expired = False

        @property
        def outputs(self) -> Dict[str, Any]:
            if self.expired:
                raise SessionLeaseExpired("expired after send_bytes returned")
            return self._outputs

    result = _ExpireOnSendResult(
        sequence=0,
        advance_index=None,
        _outputs={"video": _FakeTensor(b"abcd", (1, 1, 2, 2, 1), _FakeDtype("uint8", 1))},
        position={"video": (0, 1)},
    )
    fake_session = _FakeSession(
        request_id=27,
        capabilities=_video_caps(),
        initial_results=[
            result,
            _FakeResult(sequence=1, advance_index=None, done=True),
        ],
    )
    handler = VisualGenSessionHandler(
        generator=_FakeGenerator(lambda _p, _params: fake_session),
        parse_params=lambda req, _g: {"prompt": req.prompt},
        lease_watch_interval_s=0.005,
    )

    events: List[Any] = []

    class _AfterBinaryWebSocket:
        def __init__(self) -> None:
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            return await self._incoming.get()

        async def send_text(self, text: str) -> None:
            events.append(json.loads(text)["type"])

        async def send_bytes(self, _data: bytes) -> None:
            events.append("binary")
            result.expired = True

        async def close(self, code: int = 1000) -> None:
            events.append(("close", code))

    asyncio.run(handler.handle(_AfterBinaryWebSocket()))  # type: ignore[arg-type]

    assert events == ["opened", "result", "binary", "done", ("close", 1000)]


def test_lease_expired_during_stalled_header_send_closes_1011():
    """Close with code 1011 if the lease expires during a pending header write."""

    class _ExpiringResult(_FakeResult):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.expired = False

        @property
        def outputs(self) -> Dict[str, Any]:
            if self.expired:
                raise SessionLeaseExpired("expired during header send")
            return self._outputs

    result = _ExpiringResult(
        sequence=0,
        advance_index=None,
        _outputs={"video": _FakeTensor(b"abcd", (1, 1, 2, 2, 1), _FakeDtype("uint8", 1))},
        position={"video": (0, 1)},
    )
    fake_session = _FakeSession(
        request_id=28,
        capabilities=_video_caps(),
        initial_results=[result],
    )
    handler = VisualGenSessionHandler(
        generator=_FakeGenerator(lambda _p, _params: fake_session),
        parse_params=lambda req, _g: {"prompt": req.prompt},
        lease_watch_interval_s=0.005,
    )

    events: List[Any] = []
    block_header = asyncio.Event()

    class _StalledHeaderWebSocket:
        def __init__(self) -> None:
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            return await self._incoming.get()

        async def send_text(self, text: str) -> None:
            msg = json.loads(text)
            events.append(msg["type"])
            if msg["type"] == "result":
                result.expired = True
                await block_header.wait()

        async def send_bytes(self, _data: bytes) -> None:
            events.append("binary")

        async def close(self, code: int = 1000) -> None:
            events.append(("close", code))

    async def _run() -> None:
        await asyncio.wait_for(handler.handle(_StalledHeaderWebSocket()), timeout=1.0)  # type: ignore[arg-type]

    asyncio.run(_run())
    assert events == ["opened", "result", ("close", WS_CLOSE_INTERNAL_ERROR)]
    assert fake_session.closed_count == 1


def test_external_cancellation_during_open_cancels_open_task():
    """Cancel the pending open task when the handler stops."""
    open_started = asyncio.Event()
    open_cancelled = False

    class _CancellableGenerator:
        async def open_session_async(self, _prompt: str, _params: Any) -> Any:
            nonlocal open_cancelled
            open_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                open_cancelled = True
                raise

    handler = VisualGenSessionHandler(
        generator=_CancellableGenerator(),  # type: ignore[arg-type]
        parse_params=lambda req, _g: {"prompt": req.prompt},
    )

    class _IdleWebSocket:
        def __init__(self) -> None:
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            return await self._incoming.get()

        async def send_text(self, _text: str) -> None:
            return None

        async def close(self, code: int = 1000) -> None:
            return None

    async def _run() -> None:
        task = asyncio.create_task(handler.handle(_IdleWebSocket()))  # type: ignore[arg-type]
        await asyncio.wait_for(open_started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    assert open_cancelled is True


def test_done_racing_mid_binary_drain_exits_cleanly():
    """Allow completion while the server drains an incomplete submit."""
    caps = _video_caps(
        inputs=(_FakeInputSpec(name="img", type="bytes", policy="live", default=None),)
    )
    fake_session = _FakeSession(request_id=29, capabilities=caps)
    handler = VisualGenSessionHandler(
        generator=_FakeGenerator(lambda _p, _params: fake_session),
        parse_params=lambda req, _g: {"prompt": req.prompt},
    )

    events: List[Any] = []

    class _RacingDrainWebSocket:
        def __init__(self) -> None:
            self._first_drained = False
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            if self._first_drained:
                # Finish the session while the receiver waits for the second binary frame.
                events.append("waiting_for_second_frame")
                fake_session.push_result(_FakeResult(sequence=0, advance_index=None, done=True))
            frame = await self._incoming.get()
            if frame.get("bytes") == b"a":
                self._first_drained = True
            return frame

        async def send_text(self, text: str) -> None:
            msg_type = json.loads(text)["type"]
            events.append(msg_type)
            if msg_type == "opened":
                # Submit announcing 2 binary inputs where the second is invalid metadata,
                # followed by only 1 binary frame before the engine finishes with done.
                self._incoming.put_nowait(
                    {
                        "type": "websocket.receive",
                        "text": json.dumps(
                            {
                                "type": "submit",
                                "inputs": [
                                    {"name": "img", "bytes": 1},
                                    {"name": "unknown", "bytes": 1},
                                ],
                            }
                        ),
                    }
                )
                self._incoming.put_nowait({"type": "websocket.receive", "bytes": b"a"})

        async def close(self, code: int = 1000) -> None:
            events.append(("close", code))

    async def _run() -> None:
        await asyncio.wait_for(handler.handle(_RacingDrainWebSocket()), timeout=1.0)  # type: ignore[arg-type]

    asyncio.run(_run())
    assert events == ["opened", "waiting_for_second_frame", "done", ("close", 1000)]


def test_overflow_json_float_is_rejected(monkeypatch):
    """Reject a JSON number that overflows with close code 1008."""
    fake_session = _FakeSession(
        request_id=30,
        capabilities=_video_caps(
            inputs=(_FakeInputSpec(name="scale", type="float", policy="live", default=1.0),)
        ),
    )
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        ws.send_text('{"type": "submit", "inputs": [{"name": "scale", "value": 1e400}]}')
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert err["code"] == "invalid_request"
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_POLICY_VIOLATION


def test_done_does_not_overtake_just_completed_submit_read():
    """Send the reply to a completed submit before a concurrent terminal message."""
    caps = _video_caps(
        inputs=(_FakeInputSpec(name="action", type="list", policy="queued", default=None),)
    )
    fake_session = _FakeSession(request_id=31, capabilities=caps)
    handler = VisualGenSessionHandler(
        generator=_FakeGenerator(lambda _p, _params: fake_session),
        parse_params=lambda req, _g: {"prompt": req.prompt},
    )

    events: List[Any] = []

    class _SameTickSubmitDoneWebSocket:
        def __init__(self) -> None:
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            frame = await self._incoming.get()
            if "submit" in frame.get("text", ""):
                # Push done on the exact tick the submit frame returns, before
                # _recv_loop resumes to call submit_async.
                fake_session._queue.put_nowait(
                    _FakeResult(sequence=0, advance_index=None, done=True)
                )
            return frame

        async def send_text(self, text: str) -> None:
            msg = json.loads(text)
            events.append(msg["type"])
            if msg["type"] == "opened":
                self._incoming.put_nowait(
                    {
                        "type": "websocket.receive",
                        "text": json.dumps(
                            {"type": "submit", "inputs": [{"name": "action", "value": [1.0]}]}
                        ),
                    }
                )

        async def close(self, code: int = 1000) -> None:
            events.append(("close", code))

    async def _run() -> None:
        await asyncio.wait_for(handler.handle(_SameTickSubmitDoneWebSocket()), timeout=1.0)  # type: ignore[arg-type]

    asyncio.run(_run())
    assert events == ["opened", "admitted", "done", ("close", 1000)]


def test_lease_expired_observed_before_send_done_wins_same_tick_race():
    """Close with code 1011 if the lease expires while the send is pending."""

    class _SameTickRaceResult(_FakeResult):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.expired = False
            self.finish_send: Optional[asyncio.Event] = None

        @property
        def outputs(self) -> Dict[str, Any]:
            if self.expired:
                # Complete send_bytes in the same event-loop turn right as the
                # watchdog observes SessionLeaseExpired while send is still pending.
                if self.finish_send is not None:
                    self.finish_send.set()
                raise SessionLeaseExpired("expired while send was pending")
            return self._outputs

    result = _SameTickRaceResult(
        sequence=0,
        advance_index=None,
        _outputs={"video": _FakeTensor(b"abcd", (1, 1, 2, 2, 1), _FakeDtype("uint8", 1))},
        position={"video": (0, 1)},
    )
    fake_session = _FakeSession(
        request_id=32,
        capabilities=_video_caps(),
        initial_results=[
            result,
            _FakeResult(sequence=1, advance_index=None, done=True),
        ],
    )
    handler = VisualGenSessionHandler(
        generator=_FakeGenerator(lambda _p, _params: fake_session),
        parse_params=lambda req, _g: {"prompt": req.prompt},
        lease_watch_interval_s=0.005,
    )

    events: List[Any] = []

    class _SameTickLeaseWebSocket:
        def __init__(self) -> None:
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )
            self._send_gate = asyncio.Event()
            result.finish_send = self._send_gate

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            return await self._incoming.get()

        async def send_text(self, text: str) -> None:
            events.append(json.loads(text)["type"])

        async def send_bytes(self, _data: bytes) -> None:
            result.expired = True
            await self._send_gate.wait()

        async def close(self, code: int = 1000) -> None:
            events.append(("close", code))

    asyncio.run(handler.handle(_SameTickLeaseWebSocket()))  # type: ignore[arg-type]
    assert events == ["opened", "result", ("close", WS_CLOSE_INTERNAL_ERROR)]


def test_external_cancellation_during_non_host_close_still_closes_session():
    """Finish closing the device session even when the caller cancels the handler."""
    close_started = asyncio.Event()
    allow_close = asyncio.Event()
    close_finished = asyncio.Event()

    class _SlowDeviceCloseSession(_FakeSession):
        async def close_async(self) -> None:
            close_started.set()
            self.closed_count += 1
            await allow_close.wait()
            close_finished.set()

    caps = _FakeCapabilities(
        inputs=(),
        streams=(
            _FakeStreamSpec(
                name="video",
                kind="video",
                dtype=_FakeDtype("uint8", 1),
                max_shape=(1, 1, 2, 2, 3),
                placement="device",
            ),
        ),
    )
    fake_session = _SlowDeviceCloseSession(request_id=33, capabilities=caps)
    handler = VisualGenSessionHandler(
        generator=_FakeGenerator(lambda _p, _params: fake_session),
        parse_params=lambda req, _g: {"prompt": req.prompt},
    )

    class _SimpleWebSocket:
        def __init__(self) -> None:
            self._incoming: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
            self._incoming.put_nowait(
                {"type": "websocket.receive", "text": json.dumps({"type": "open", "prompt": "hi"})}
            )

        async def accept(self) -> None:
            return None

        async def receive(self) -> Dict[str, Any]:
            return await self._incoming.get()

        async def send_text(self, _text: str) -> None:
            return None

        async def close(self, code: int = 1000) -> None:
            return None

    async def _run() -> None:
        task = asyncio.create_task(handler.handle(_SimpleWebSocket()))  # type: ignore[arg-type]
        await asyncio.wait_for(close_started.wait(), timeout=2)
        task.cancel()
        allow_close.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
        await asyncio.wait_for(close_finished.wait(), timeout=1.0)

    asyncio.run(_run())
    assert fake_session.closed_count == 1


def test_opened_serialization_value_error_returns_internal_1011(monkeypatch):
    """Report non-finite engine metadata as an internal error and close with code 1011."""
    caps = _FakeCapabilities(
        inputs=(),
        streams=(
            _FakeStreamSpec(
                name="video",
                kind="video",
                dtype=_FakeDtype("uint8", 1),
                max_shape=(1, 1, 2, 2, 3),
                rate=float("nan"),
            ),
        ),
    )
    fake_session = _FakeSession(request_id=34, capabilities=caps)
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session), monkeypatch)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert err["code"] == "internal"
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_INTERNAL_ERROR

    assert fake_session.closed_count == 1


@pytest.mark.parametrize("stall", ["opened", "result", "binary", "admitted", "close"])
def test_stalled_write_releases_session_without_interleaving_messages(stall):
    """Bound each socket write even when the engine keeps the slot valid."""
    result = _FakeResult(
        sequence=0,
        advance_index=None,
        _outputs={"video": _FakeTensor(b"abcd", (1, 1, 2, 2, 1))},
        position={"video": (0, 1)},
    )
    initial = [result] if stall in ("result", "binary") else []
    session = _FakeSession(
        request_id=34,
        capabilities=_video_caps(
            inputs=(_FakeInputSpec(name="action", type="int", policy="queued"),),
            initial_result=bool(initial),
        ),
        initial_results=initial,
    )
    handler = VisualGenSessionHandler(
        generator=_FakeGenerator(lambda *_: session),
        parse_params=lambda *_: {},
        send_timeout_s=0.05,
    )
    events = []
    messages = asyncio.Queue()
    messages.put_nowait({"type": "websocket.connect"})
    messages.put_nowait({"type": "websocket.receive", "text": '{"type":"open","prompt":"hi"}'})

    async def receive():
        return await messages.get()

    async def send(message):
        kind = message["type"]
        if kind == "websocket.accept":
            return
        if kind == "websocket.close":
            events.append(("close", message["code"]))
            if stall == "close":
                await asyncio.Event().wait()
            return
        name = json.loads(message["text"])["type"] if "text" in message else "binary"
        events.append(name)
        if name == stall:
            await asyncio.Event().wait()
        if name == "opened" and stall in ("admitted", "close"):
            request = (
                {"type": "submit", "inputs": [{"name": "action", "value": 1}]}
                if stall == "admitted"
                else {"type": "close"}
            )
            messages.put_nowait({"type": "websocket.receive", "text": json.dumps(request)})

    async def run():
        ws = WebSocket({"type": "websocket"}, receive, send)
        await asyncio.wait_for(handler.handle(ws), timeout=3)

    asyncio.run(run())
    assert session.closed_count == 1
    expected = {
        "opened": ["opened"],
        "admitted": ["opened", "admitted"],
        "result": ["opened", "result"],
        "binary": ["opened", "result", "binary"],
        "close": ["opened", "closed"],
    }
    code = 1000 if stall == "close" else WS_CLOSE_INTERNAL_ERROR
    assert events == [*expected[stall], ("close", code)]
