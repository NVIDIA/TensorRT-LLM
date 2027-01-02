# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
import torch
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient
from starlette.types import Receive, Send
from starlette.websockets import WebSocket

from tensorrt_llm._torch.visual_gen.session_channel import SessionChannel
from tensorrt_llm._torch.visual_gen.session_protocol import ResultType, SessionResultMessage
from tensorrt_llm.serve.api.visual_gen.serving_sessions import (
    _DEFAULT_CLOSE_TIMEOUT_S,
    WS_CLOSE_GOING_AWAY,
    WS_CLOSE_INTERNAL_ERROR,
    WS_CLOSE_POLICY_VIOLATION,
    WS_CLOSE_TRY_AGAIN_LATER,
    VisualGenSessionHandler,
    _capability_payload,
)
from tensorrt_llm.visual_gen.session import SessionInput, VisualGenSession
from tensorrt_llm.visual_gen.session_errors import (
    EngineBusy,
    SessionEnded,
    SessionLeaseExpired,
    SessionQueueFull,
)

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# Lightweight fake engine objects for pure-CPU WebSocket protocol tests
# ---------------------------------------------------------------------------


def _video(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape)


@dataclass(frozen=True)
class _FakeInputSpec:
    name: str
    type: str
    dtype: torch.dtype | None = None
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
    dtype: torch.dtype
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
    def __init__(self, queue: "asyncio.Queue[_FakeResult | Exception]"):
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
        self._queue: asyncio.Queue[_FakeResult | Exception] = asyncio.Queue()
        self._results = _FakeResultsIterator(self._queue)
        self.submitted: List[Dict[str, Any]] = []
        self._channel = SimpleNamespace(failure=None)
        self.closed_count = 0
        self._advance_counter = 0
        for res in initial_results or []:
            self._queue.put_nowait(res)

    def push_result(self, result: _FakeResult) -> None:
        self._queue.put_nowait(result)

    async def submit_async(self, *inputs: SessionInput) -> int:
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
        self._queue.put_nowait(SessionEnded("session closed"))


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


def _make_app(generator: _FakeGenerator) -> Starlette:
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
                dtype=torch.uint8,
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
                policy="queued",
                default=b"\xff\xd8\xff",
            ),
            _FakeInputSpec(
                name="camera",
                type="tensor",
                dtype=torch.float32,
                shape=(4, 4),
                policy="queued",
                default=None,
            ),
        ),
        streams=(
            _FakeStreamSpec(
                name="video",
                kind="video",
                dtype=torch.uint8,
                max_shape=(1, 4, 480, 640, 3),
                rate=16.0,
            ),
        ),
        initial_result=True,
        length=2,
        lockstep=True,
        queue_depth=8,
    )
    wire = _capability_payload(caps).model_dump(exclude_unset=True)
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


def test_lockstep_session_end_to_end_ordering():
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
        raw = frame1 if idx == 0 else frame2
        sess.push_result(
            _FakeResult(
                sequence=idx + 1,
                advance_index=idx,
                _outputs={"video": _video(raw, (1, 4, 2, 2, 3))},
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
                _outputs={"video": _video(frame0, (1, 1, 2, 2, 3))},
                position={"video": (0, 1)},
            )
        ],
    )
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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


def test_binary_submit_and_non_contiguous_result() -> None:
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
    app = _make_app(_FakeGenerator(lambda *_: session))
    payload = struct.pack("<4f", 0.25, -1.0, 2.5, 0.0)

    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        ws.send_json({"type": "open", "prompt": "hi"})
        assert ws.receive_json()["type"] == "opened"
        # The frame matches the header but is too short for the declared tensor.
        ws.send_json({"type": "submit", "inputs": [{"name": "action", "bytes": 12}]})
        ws.send_bytes(payload[:12])
        rejected = ws.receive_json()
        assert rejected["type"] == "rejected" and rejected["reason"] == "invalid"
        assert not session.submitted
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


def test_refused_submits_keep_connection_open_and_drain_binary_bytes():
    caps = _video_caps(
        inputs=(
            _FakeInputSpec(name="action", type="int", policy="queued"),
            _FakeInputSpec(name="style", type="bytes", policy="live", default=None),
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
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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
        {
            "type": "open",
            "prompt": "hi",
            "image_reference": {"content": "/etc/passwd", "format": "path"},
        },
    ],
)
def test_invalid_open_messages_return_error_and_close_1008(bad_open):
    gen = _FakeGenerator(lambda _p, _params: _FakeSession(1, _video_caps()))
    app = _make_app(gen)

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


def test_open_engine_busy_and_shutting_down():
    busy_app = _make_app(
        _FakeGenerator(lambda _p, _params: (_ for _ in ()).throw(EngineBusy("busy"))),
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
    )
    with TestClient(ended_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err == {"type": "error", "code": "unavailable", "message": "shutting down"}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_GOING_AWAY


def test_device_placed_stream_rejected_and_engine_session_closed():
    fake_session = _FakeSession(request_id=9, capabilities=_video_caps(placement="device"))
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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


@pytest.mark.parametrize("reason", [None, "idle timeout"])
def test_expired_result_does_not_look_like_success(reason: str | None) -> None:
    session = _FakeSession(
        request_id=10,
        capabilities=_video_caps(),
        initial_results=[
            _FakeResult(sequence=0, advance_index=None, expire_on_read=True),
            _FakeResult(sequence=1, advance_index=None, done=True, error=reason),
        ],
    )
    with TestClient(_make_app(_FakeGenerator(lambda *_: session))).websocket_connect(
        "/v1/sessions"
    ) as ws:
        ws.send_json({"type": "open", "prompt": "hi"})
        assert ws.receive_json()["type"] == "opened"
        done = ws.receive_json()
        assert done["type"] == "done" and done["sequence"] == 1
        assert "sequence 0" in done["error"]
        if reason:
            assert reason in done["error"]
        assert ws.receive()["code"] == 1000
    assert session.closed_count == 1


@pytest.mark.parametrize("expire_at", ["header", "binary"])
def test_expiry_during_write_finishes_owned_result(expire_at: str) -> None:
    """Invalidate the slot after copying. The header and both binary frames must stay together."""
    a = _video(b"ab", (1, 2))
    result = _FakeResult(0, None, {"left": a, "right": a}, {"left": (0, 2), "right": (0, 2)})
    caps = _FakeCapabilities(
        streams=tuple(
            _FakeStreamSpec(key, "video", torch.uint8, (1, 2)) for key in ("left", "right")
        )
    )
    session = _FakeSession(12, caps, initial_results=[result])
    handler = VisualGenSessionHandler(
        _FakeGenerator(lambda *_: session), parse_params=lambda *_: {}
    )
    events = []
    messages = asyncio.Queue()
    messages.put_nowait({"type": "websocket.connect"})
    messages.put_nowait({"type": "websocket.receive", "text": '{"type":"open","prompt":"hi"}'})

    async def receive():
        return await messages.get()

    async def send(frame):
        if frame["type"] == "websocket.accept":
            return
        if frame["type"] == "websocket.close":
            events.append(frame["code"])
            return
        if "text" in frame:
            msg = json.loads(frame["text"])
            events.append(msg if msg["type"] == "done" else msg["type"])
            if msg["type"] != "result" or expire_at != "header":
                return
        else:
            events.append(frame["bytes"])
        if not result.expire_on_read:
            result.expire_on_read = True
            a.zero_()
            session.push_result(_FakeResult(1, None, done=True, error="idle timeout"))

    async def run():
        ws = WebSocket({"type": "websocket"}, receive, send)
        await asyncio.wait_for(handler.handle(ws), timeout=3)

    asyncio.run(run())
    assert events == [
        "opened",
        "result",
        b"ab",
        b"ab",
        {"type": "done", "sequence": 1, "error": "idle timeout"},
        1000,
    ]
    assert session.closed_count == 1


def test_client_disconnect_closes_session():
    fake_session = _FakeSession(request_id=11, capabilities=_video_caps())
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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


def test_client_close_delivers_closed_when_send_loop_exits_before_close_completes():
    """Client close sends ``closed`` + 1000 even if _send_loop exits first.

    close_async wakes results() with SessionEnded before the worker confirms close.
    The handler must not cancel _recv_loop before it sends ``closed`` + 1000.
    """
    fake_session = _CloseAfterResultsExit(request_id=20, capabilities=_video_caps())
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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


def test_malformed_message_delivers_1008_when_send_loop_exits_before_close_completes():
    """Protocol error sends ``error(invalid_request)`` + 1008.

    Ensures the terminal frame is still sent even if _send_loop exits before close completes.
    """
    fake_session = _CloseAfterResultsExit(request_id=21, capabilities=_video_caps())
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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


def test_open_memory_error_returns_capacity_1013_and_unexpected_error_returns_internal_1011():
    cap_app = _make_app(
        _FakeGenerator(lambda _p, _params: (_ for _ in ()).throw(MemoryError("slot pool OOM"))),
    )
    with TestClient(cap_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err == {"type": "error", "code": "capacity", "message": "slot pool OOM"}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_TRY_AGAIN_LATER

    boom_app = _make_app(
        _FakeGenerator(lambda _p, _params: (_ for _ in ()).throw(RuntimeError("unexpected boom"))),
    )
    with TestClient(boom_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        err = json.loads(ws.receive_text())
        assert err == {"type": "error", "code": "internal", "message": "unexpected boom"}
        frame = ws.receive()
        assert frame["type"] == "websocket.close"
        assert frame["code"] == WS_CLOSE_INTERNAL_ERROR


def _opening_socket(after_open: Receive, send: Send) -> WebSocket:
    frames = iter(
        [
            {"type": "websocket.connect"},
            {"type": "websocket.receive", "text": '{"type":"open","prompt":"hi"}'},
        ]
    )

    async def receive() -> dict:
        if frame := next(frames, None):
            return frame
        return await after_open()

    return WebSocket({"type": "websocket"}, receive, send)


@pytest.mark.parametrize("failure", ["worker_exit", "timeout"])
def test_unconfirmed_close_reports_error(failure: str) -> None:
    channel = SessionChannel(1)
    channel.open_succeeded(_video_caps(), [])
    incoming = asyncio.Queue()
    sent = []

    def session_close(target: SessionChannel):
        closing, first = target.request_close()
        assert first
        if failure == "worker_exit":
            target.fail(RuntimeError("worker exited"))
        return closing

    client = SimpleNamespace(session_close=session_close, session_keep_alive=lambda _: None)
    session = VisualGenSession(client, channel)
    handler = VisualGenSessionHandler(
        _FakeGenerator(lambda *_: session),
        parse_params=lambda *_: {},
        close_timeout_s=0.05 if failure == "timeout" else _DEFAULT_CLOSE_TIMEOUT_S,
    )

    async def send(frame: dict) -> None:
        if frame["type"] == "websocket.close":
            sent.append(frame["code"])
        elif frame["type"] == "websocket.send":
            msg = json.loads(frame["text"])
            if msg["type"] != "opened":
                sent.append(msg)
            elif failure == "worker_exit":
                incoming.put_nowait({"type": "websocket.receive", "text": '{"type":"close"}'})
            else:
                channel.deliver(SessionResultMessage(1, 0, None, None, {}, {}, ResultType.TERMINAL))

    async def run() -> None:
        await handler.handle(_opening_socket(incoming.get, send))
        error, code = sent
        assert code == WS_CLOSE_INTERNAL_ERROR
        assert error["type"] == "error" and error["code"] == "internal"
        if failure == "worker_exit":
            assert "worker stopped" in error["message"]
        else:
            assert "Timed out" in error["message"]
            closing = channel.closing()
            assert closing is not None and not closing.done()
            channel.worker_closed()
            assert closing.result(timeout=0) is None
            assert len(sent) == 2

    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.mark.parametrize("event", ["disconnect", "close", "close_at_open"])
def test_socket_event_before_opened_releases_engine(event: str) -> None:
    started = asyncio.Event()
    finish = asyncio.Event()
    session = _FakeSession(7, _video_caps())
    cancelled = False
    sent = []

    async def opening(*_: object) -> _FakeSession:
        nonlocal cancelled
        started.set()
        try:
            await finish.wait()
        except asyncio.CancelledError:
            cancelled = True
            raise
        return session

    async def receive() -> dict:
        await started.wait()
        if event == "disconnect":
            return {"type": "websocket.disconnect", "code": 1001}
        if event == "close_at_open":
            finish.set()
        return {"type": "websocket.receive", "text": '{"type":"close"}'}

    async def send(frame: dict) -> None:
        if frame["type"] == "websocket.accept":
            return
        # Check before teardown can cancel a leaked opener.
        if event == "close_at_open":
            assert session.closed_count == 1
        else:
            assert cancelled
        if frame["type"] == "websocket.send":
            message = json.loads(frame["text"])
            sent.append((message["type"], message.get("code")))
        else:
            sent.append(frame["code"])

    handler = VisualGenSessionHandler(_FakeGenerator(opening), parse_params=lambda *_: {})

    async def run() -> None:
        await handler.handle(_opening_socket(receive, send))
        assert cancelled == (event != "close_at_open")
        assert session.closed_count == (1 if event == "close_at_open" else 0)
        assert sent == ([] if event == "disconnect" else [("error", "invalid_request"), 1008])

    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_strict_wire_validation_and_submit_binary_budget():
    # 1. NaN in open JSON rejected with 1008.
    fake_session = _FakeSession(request_id=24, capabilities=_video_caps())
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))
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
        bad_app = _make_app(_FakeGenerator(lambda _p, _params, s=sess: s))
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
        max_variable_input_bytes=4,
    )
    budget_app = Starlette(routes=[WebSocketRoute("/v1/sessions", handler.handle)])
    with TestClient(budget_app).websocket_connect("/v1/sessions") as ws:
        ws.send_text(json.dumps({"type": "open", "prompt": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "opened"
        # Each field fits, but their sum exceeds the variable-length budget.
        ws.send_json(
            {
                "type": "submit",
                "inputs": [{"name": "image", "bytes": 3}, {"name": "mask", "bytes": 2}],
            }
        )
        ws.send_bytes(b"abc")
        ws.send_bytes(b"de")
        rejected = ws.receive_json()
        assert rejected["type"] == "rejected" and rejected["reason"] == "invalid"
        assert "exceeds maximum allowed" in rejected["message"]
        assert not budget_session.submitted
        ws.send_json({"type": "submit", "inputs": [{"name": "image", "bytes": 4}]})
        ws.send_bytes(b"abcd")
        assert ws.receive_json()["type"] == "admitted"
        assert budget_session.submitted == [{"image": b"abcd"}]
        ws.send_text(json.dumps({"type": "close"}))
        assert json.loads(ws.receive_text()) == {"type": "closed"}


def test_terminal_result_with_error_and_initial_result_with_none_advance_index():
    fake_session = _FakeSession(
        request_id=27,
        capabilities=_video_caps(),
        initial_results=[
            _FakeResult(
                sequence=0,
                advance_index=None,
                _outputs={"video": _video(b"init", (1, 1, 2, 2, 1))},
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
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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


def test_session_open_parses_duration_and_reference() -> None:
    from tensorrt_llm.serve.api.visual_gen.protocol import SessionOpenRequest
    from tensorrt_llm.serve.api.visual_gen.utils import parse_visual_gen_params
    from tensorrt_llm.visual_gen.params import VisualGenParams

    request = SessionOpenRequest.model_validate(
        {
            "type": "open",
            "prompt": "motion",
            "seconds": 2,
            "fps": 8,
            "image_reference": {"format": "base64", "content": "YQ=="},
        }
    )
    generator = SimpleNamespace(default_params=VisualGenParams(), extra_param_specs={})
    params = parse_visual_gen_params(request, generator)
    assert params.frame_rate == 8 and params.num_frames == 16
    assert params.image_reference[0].content == "YQ=="
    assert params.image_reference[0].format == "base64"


@pytest.mark.parametrize("phase", ["open", "submit"])
def test_invalid_json_resource_limits(phase: str) -> None:
    session = _FakeSession(55, _video_caps())
    app = _make_app(_FakeGenerator(lambda *_: session))
    with TestClient(app).websocket_connect("/v1/sessions") as ws:
        if phase == "submit":
            ws.send_json({"type": "open", "prompt": "hi"})
            assert ws.receive_json()["type"] == "opened"
        ws.send_text('{"type":"' + phase + '","value":' + "[" * 10000 + "0" + "]" * 10000 + "}")
        message = ws.receive_json()
        assert message["code"] == "invalid_request"
        assert "malformed JSON" in message["message"]
        assert ws.receive()["code"] == 1008


@pytest.mark.parametrize(
    "spec",
    [
        _FakeInputSpec("image", "bytes", policy="live", default=b"opaque"),
        _FakeInputSpec("image", "tensor", dtype=torch.uint8, shape=(16 * 1024 * 1024 + 1,)),
    ],
)
def test_unrepresentable_inputs_fail_before_opened(spec: _FakeInputSpec) -> None:
    session = _FakeSession(56, _video_caps(inputs=(spec,)))
    with TestClient(_make_app(_FakeGenerator(lambda *_: session))).websocket_connect(
        "/v1/sessions"
    ) as ws:
        ws.send_json({"type": "open", "prompt": "hi"})
        assert ws.receive_json()["code"] == "invalid_request"
        assert ws.receive()["code"] == 1008
    assert session.closed_count == 1


def test_boolean_storage_validation_keeps_connection_open() -> None:
    flags = _FakeInputSpec("flags", "tensor", dtype=torch.bool, shape=(2,))
    session = _FakeSession(57, _video_caps(inputs=(flags,)))
    with TestClient(_make_app(_FakeGenerator(lambda *_: session))).websocket_connect(
        "/v1/sessions"
    ) as ws:
        ws.send_json({"type": "open", "prompt": "hi"})
        assert ws.receive_json()["type"] == "opened"
        for payload, expected in [(bytes([1, 255]), "rejected"), (bytes([0, 1]), "admitted")]:
            ws.send_json({"type": "submit", "inputs": [{"name": "flags", "bytes": 2}]})
            ws.send_bytes(payload)
            assert ws.receive_json()["type"] == expected
        ws.send_json({"type": "close"})
        assert ws.receive_json()["type"] == "closed"
    assert len(session.submitted) == 1
    assert session.submitted[0]["flags"].tolist() == [False, True]


def test_unsupported_pipeline_refuses_open() -> None:
    def unsupported(*_):
        raise ValueError("unsupported session")

    with TestClient(_make_app(_FakeGenerator(unsupported))).websocket_connect("/v1/sessions") as ws:
        ws.send_json({"type": "open", "prompt": "hi"})
        assert ws.receive_json()["code"] == "invalid_request"
        assert ws.receive()["code"] == 1008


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

    # HTTP accepts multipart uploads. Compare the shared non-media fields,
    # including their aliases, defaults and validation bounds.
    def generation_fields(model):
        return {
            name: {k: v for k, v in spec.items() if k != "description"}
            for name, spec in model.model_json_schema()["properties"].items()
            if name not in open_only + video_only and not name.endswith("_reference")
        }

    assert generation_fields(SessionOpenRequest) == generation_fields(VideoGenerationRequest)


@pytest.mark.parametrize("during_cleanup", [False, True])
def test_handler_cancellation_during_open(during_cleanup: bool) -> None:
    session = _FakeSession(8, _video_caps())
    watching = asyncio.Event()
    cancel_now = asyncio.Event()
    cancelled = False

    async def opening(*_: object) -> _FakeSession:
        nonlocal cancelled
        await watching.wait()
        if during_cleanup:
            return session
        cancel_now.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def receive() -> dict:
        watching.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            if during_cleanup:
                # The engine has returned a handle. Keep the watcher in cleanup.
                cancel_now.set()
                await asyncio.Future()
            raise

    async def send(frame: dict) -> None:
        assert frame["type"] == "websocket.accept"

    async def run() -> None:
        handler = VisualGenSessionHandler(_FakeGenerator(opening), parse_params=lambda *_: {})
        task = asyncio.create_task(handler.handle(_opening_socket(receive, send)))
        await cancel_now.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled == (not during_cleanup)
        assert session.closed_count == int(during_cleanup)

    asyncio.run(asyncio.wait_for(run(), timeout=3))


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


def test_overflow_json_float_is_rejected():
    """Reject a JSON number that overflows with close code 1008."""
    fake_session = _FakeSession(
        request_id=30,
        capabilities=_video_caps(
            inputs=(_FakeInputSpec(name="scale", type="float", policy="live", default=1.0),)
        ),
    )
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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


@pytest.mark.parametrize(
    ("binary", "ending", "reject", "close_code"),
    [
        (False, "done", False, 1000),
        (True, "done", True, 1000),
        (False, "ended", False, 1001),
        (False, "failure", True, 1011),
        (False, "timeout", False, 1011),
    ],
)
def test_terminal_waits_for_submit_reply(
    binary: bool, ending: str, reject: bool, close_code: int
) -> None:
    """Finish the engine on the same event loop turn as the last submit frame."""
    received = asyncio.Event()
    answer = asyncio.Event()
    close_started = asyncio.Event()
    events = []
    incoming = asyncio.Queue()
    incoming.put_nowait({"type": "websocket.connect"})

    class DelayedSession(_FakeSession):
        async def close_async(self) -> None:
            close_started.set()
            await super().close_async()

        async def submit_async(self, *inputs: Any) -> int:
            received.set()
            await answer.wait()
            if reject:
                raise SessionEnded("ended before admission")
            return 0

    policy = "live" if ending == "timeout" else "queued"
    caps = _video_caps(
        inputs=(_FakeInputSpec("action", "bytes" if binary else "int", policy=policy),)
    )
    session = DelayedSession(31, caps)
    handler = VisualGenSessionHandler(
        _FakeGenerator(lambda *_: session),
        parse_params=lambda *_: {},
        close_timeout_s=0.05 if ending == "timeout" else _DEFAULT_CLOSE_TIMEOUT_S,
    )
    incoming.put_nowait({"type": "websocket.receive", "text": '{"type":"open","prompt":"hi"}'})

    async def receive():
        frame = await incoming.get()
        if "bytes" in frame or (not binary and "submit" in frame.get("text", "")):
            if ending in ("done", "timeout"):
                session.push_result(_FakeResult(0, None, done=True))
            elif ending == "ended":
                session._queue.put_nowait(SessionEnded("worker shutdown"))
            else:
                session._queue.put_nowait(RuntimeError("worker failed"))
        return frame

    async def send(frame):
        if frame["type"] == "websocket.accept":
            return
        if frame["type"] == "websocket.close":
            events.append(frame["code"])
            return
        msg = json.loads(frame["text"])
        events.append(msg["type"])
        if msg["type"] == "opened":
            item = {"name": "action", ("bytes" if binary else "value"): 1}
            incoming.put_nowait(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "submit", "inputs": [item]}),
                }
            )
            if binary:
                incoming.put_nowait({"type": "websocket.receive", "bytes": b"a"})
        if msg["type"] in ("admitted", "rejected"):
            # The reply owns the writer. Cleanup can start before this write completes.
            await close_started.wait()
        if msg["type"] == "error":
            if ending == "timeout":
                assert msg["code"] == "internal" and "submit reply" in msg["message"]
                answer.set()  # The late admission must not follow the terminal.
            else:
                assert msg["message"] == (
                    "worker shutdown" if ending == "ended" else "worker failed"
                )

    async def run():
        ws = WebSocket({"type": "websocket"}, receive, send)
        task = asyncio.create_task(handler.handle(ws))
        try:
            await received.wait()
            if ending == "timeout":
                await task
                return
            # The engine has delivered its terminal. Admission still has no answer.
            await (
                session.results().done_read if ending == "done" else session.results().exited
            ).wait()
            assert session.closed_count == 0
            answer.set()
            await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), timeout=3))
    reply = [] if ending == "timeout" else ["rejected" if reject else "admitted"]
    assert events == ["opened", *reply, "done" if ending == "done" else "error", close_code]
    assert session.closed_count == 1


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
                dtype=torch.uint8,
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


def test_opened_serialization_value_error_returns_internal_1011():
    """Report non-finite engine metadata as an internal error and close with code 1011."""
    caps = _FakeCapabilities(
        inputs=(),
        streams=(
            _FakeStreamSpec(
                name="video",
                kind="video",
                dtype=torch.uint8,
                max_shape=(1, 1, 2, 2, 3),
                rate=float("nan"),
            ),
        ),
    )
    fake_session = _FakeSession(request_id=34, capabilities=caps)
    app = _make_app(_FakeGenerator(lambda _p, _params: fake_session))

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
        _outputs={"video": _video(b"abcd", (1, 1, 2, 2, 1))},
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
