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
"""CPU checks for the lockstep client over actual WebSocket messages."""

import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import numpy as np
import pytest
from websockets import serve
from websockets.exceptions import ConnectionClosedError

__extra_import_path__ = ["~/examples/visual_gen/serve"]

import streaming_session
from streaming_session import _encode_step, run_session

pytestmark = pytest.mark.cpu_only


@asynccontextmanager
async def _session(steps, **options):
    """Drive the server side in the test so protocol assertions reach pytest."""
    loop = asyncio.get_running_loop()
    connected = loop.create_future()
    received = []

    async def accept(ws):
        connected.set_result(ws)
        await ws.wait_closed()

    async with serve(accept, "127.0.0.1", 0, compression=None) as server:
        port = server.sockets[0].getsockname()[1]
        client = asyncio.create_task(
            run_session(
                f"ws://127.0.0.1:{port}/v1/sessions",
                {"prompt": "test"},
                steps,
                lambda header, outputs: received.append((header, outputs)),
                timeout=5,
                **options,
            )
        )
        try:
            ws = await asyncio.wait_for(connected, 5)
            assert json.loads(await asyncio.wait_for(ws.recv(), 5)) == {
                "type": "open",
                "prompt": "test",
            }
            yield ws, client, received
        finally:
            if not client.done():
                client.cancel()
            await asyncio.gather(client, return_exceptions=True)


def _opened(*, initial=False, length=1):
    return json.dumps(
        {
            "type": "opened",
            "session_id": 1,
            "capabilities": {
                "initial_result": initial,
                "length": length,
                "lockstep": True,
                "inputs": [
                    {"name": "state", "type": "int", "policy": "queued"},
                    {
                        "name": "action",
                        "type": "tensor",
                        "policy": "queued",
                        "shape": [2],
                        "dtype": "float32",
                    },
                ],
                "streams": [
                    {"name": "video", "max_shape": [1, 1025, 1024], "axis": 1, "dtype": "uint8"},
                    {"name": "score", "max_shape": [1], "axis": 0, "dtype": "float32"},
                ],
            },
        }
    )


def _result(sequence, index, streams):
    return json.dumps(
        {"type": "result", "sequence": sequence, "advance_index": index, "streams": streams}
    )


_STEP = {"state": 3, "action": [1.5, -2]}
_SCORE = {"name": "score", "dtype": "float32", "shape": [1], "start": 0, "count": 1}


def test_lockstep_client_receives_large_initial_then_multiple_streams():
    async def run():
        async with _session([_STEP]) as (ws, client, received):
            await ws.send(_opened(initial=True))
            video = {
                "name": "video",
                "dtype": "uint8",
                "shape": [1, 1025, 1024],
                "start": 0,
                "count": 1025,
            }
            await ws.send(_result(0, None, [video]))
            # Just over the default 1 MiB receive limit.
            await ws.send(bytes([17]) * (1025 * 1024))
            assert json.loads(await ws.recv()) == {
                "type": "submit",
                "inputs": [{"name": "state", "value": 3}, {"name": "action", "bytes": 8}],
            }
            assert await ws.recv() == np.array(_STEP["action"], dtype="<f4").tobytes()
            await ws.send('{"type":"admitted","advance_index":0}')
            tail = dict(video, start=1025, shape=[1, 1, 3], count=1)
            await ws.send(_result(1, 0, [_SCORE, tail]))
            await ws.send(np.array([3.5], dtype="<f4").tobytes())
            await ws.send(b"abc")
            await ws.send('{"type":"done","sequence":2,"error":null}')
            await ws.close()
            timing = await client
            assert timing["initial_ms"] >= timing["opened_ms"] >= 0
            assert len(timing["step_ms"]) == 1 and timing["step_ms"][0] >= 0
            first, second = received
            assert first[0]["advance_index"] is None
            assert first[1]["video"].shape == (1, 1025, 1024)
            assert np.all(first[1]["video"] == 17)
            assert second[0]["advance_index"] == 0
            assert second[1]["video"].tobytes() == b"abc"
            assert second[1]["score"].item() == 3.5

    asyncio.run(asyncio.wait_for(run(), 10))


@pytest.mark.parametrize("length", [1, None])
def test_final_advance_without_media(length: int | None) -> None:
    async def run() -> None:
        async with _session([_STEP]) as (ws, client, received):
            await ws.send(_opened(length=length))
            assert json.loads(await ws.recv())["type"] == "submit"
            assert isinstance(await ws.recv(), bytes)
            await ws.send('{"type":"admitted","advance_index":0}')
            await ws.send('{"type":"done","sequence":0,"error":null}')
            await ws.close()
            timing = await client
            assert len(timing["step_ms"]) == 1 and timing["step_ms"][0] >= 0
            assert not received
            assert [message async for message in ws] == []

    asyncio.run(asyncio.wait_for(run(), 10))


def test_server_error_survives_concurrent_send_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = AsyncMock()
    ws.send.side_effect = [None, ConnectionClosedError(None, None)]
    ws.recv.side_effect = [_opened(), '{"type":"error","code":"unavailable","message":"busy"}']
    monkeypatch.setattr(streaming_session, "connect", AsyncMock(return_value=ws))
    with pytest.raises(RuntimeError, match="unavailable.*busy"):
        asyncio.run(run_session("ws://localhost/v1/sessions", {"prompt": "test"}, [_STEP]))


@pytest.mark.parametrize("dtype, value", [("int32", 0.5), ("bool", 255), ("uint8", 256)])
def test_refuse_lossy_tensor_input(dtype: str, value: float) -> None:
    spec = {"policy": "queued", "type": "tensor", "dtype": dtype, "shape": [1]}
    with pytest.raises(ValueError, match="action"):
        _encode_step({"action": spec}, {"action": [value]})


@pytest.mark.parametrize("integer", [2**53 + 1, -(2**53 + 1)])
def test_mixed_integer_payload_preserves_float64_boundary(integer: int) -> None:
    spec = {"policy": "queued", "type": "tensor", "dtype": "int64", "shape": [2]}
    _, (payload,) = _encode_step({"x": spec}, {"x": [integer, 0.0]})
    assert np.frombuffer(payload, dtype="<i8").tolist() == [integer, 0]


def test_integer_and_boolean_tensor_payloads() -> None:
    mask = np.array([0, 255], dtype=np.uint8).view(np.bool_)
    values = {
        "u": [1, 2**63 + 1],
        "b": mask,
        "f": [0.0, 1.0],
    }
    inputs = {
        key: {"policy": "queued", "type": "tensor", "dtype": dtype, "shape": [2]}
        for key, dtype in (("u", "uint64"), ("b", "bool"), ("f", "bool"))
    }
    _, (unsigned, flags, numeric) = _encode_step(inputs, values)
    assert np.frombuffer(unsigned, dtype="<u8").tolist() == [1, 2**63 + 1]
    assert flags == numeric == b"\x00\x01"
    assert mask.tobytes() == b"\x00\xff"


def test_lockstep_client_checks_maximum_before_submitting():
    async def run():
        async with _session([_STEP], max_message_bytes=1024**2) as (ws, client, received):
            await ws.send(_opened())
            with pytest.raises(ValueError, match="video.*--max-message-mib"):
                await client
            assert not received
            assert [message async for message in ws] == []

    asyncio.run(asyncio.wait_for(run(), 10))


@pytest.mark.parametrize(
    "case, error",
    [
        ("worker_failure", "worker failed"),
        ("bad_terminal", "Expected terminal sequence"),
        ("extra_message", "after terminal"),
        ("going_away", "close code 1001"),
        ("early_terminal", "Expected result"),
        ("wrong_advance", "Expected result sequence"),
        ("bad_position", "Inconsistent metadata"),
        ("partial_result", "Invalid binary payload"),
        ("rejected", "queue_full"),
    ],
)
def test_lockstep_client_never_delivers_failed_or_partial_results(case, error):
    async def run():
        steps = [_STEP, _STEP] if case == "early_terminal" else [_STEP]
        async with _session(steps) as (ws, client, received):
            await ws.send(_opened(length=len(steps)))
            assert json.loads(await ws.recv())["type"] == "submit"
            assert isinstance(await ws.recv(), bytes)
            if case == "rejected":
                await ws.send('{"type":"rejected","reason":"queue_full","message":"busy"}')
            else:
                await ws.send('{"type":"admitted","advance_index":0}')
                if case == "worker_failure":
                    await ws.send('{"type":"done","sequence":0,"error":"worker failed"}')
                    await ws.close(code=1000)
                elif case in ("bad_terminal", "early_terminal", "extra_message", "going_away"):
                    sequence = 1 if case == "bad_terminal" else 0
                    await ws.send(json.dumps({"type": "done", "sequence": sequence, "error": None}))
                    if case == "extra_message":
                        await ws.send("unexpected")
                    await ws.close(code=1001 if case == "going_away" else 1000)
                elif case == "wrong_advance":
                    await ws.send(_result(0, 1, [_SCORE]))
                elif case == "bad_position":
                    await ws.send(_result(0, 0, [dict(_SCORE, start=1)]))
                else:
                    video = {
                        "name": "video",
                        "dtype": "uint8",
                        "shape": [1, 1, 2],
                        "start": 0,
                        "count": 1,
                    }
                    await ws.send(_result(0, 0, [_SCORE, video]))
                    await ws.send(bytes(4))
                    await ws.send(b"x")
            with pytest.raises((ValueError, RuntimeError), match=error):
                await client
            assert not received

    asyncio.run(asyncio.wait_for(run(), 10))


@pytest.mark.parametrize("ending", ["closed", "done", "late_error"])
def test_lockstep_client_closes_open_ended_session_without_initial_result(ending):
    async def run():
        async with _session([{"action": [1, 2]}]) as (ws, client, received):
            opened = json.loads(_opened(length=None))
            opened["capabilities"]["inputs"] = [
                {"name": "action", "type": "list", "policy": "queued"}
            ]
            await ws.send(json.dumps(opened))
            assert json.loads(await ws.recv()) == {
                "type": "submit",
                "inputs": [{"name": "action", "value": [1, 2]}],
            }
            await ws.send('{"type":"admitted","advance_index":0}')
            await ws.send(_result(0, 0, [_SCORE]))
            await ws.send(bytes(4))
            if ending == "closed":
                assert json.loads(await ws.recv()) == {"type": "close"}
                await ws.send('{"type":"closed"}')
            else:
                error = "late failure" if ending == "late_error" else None
                await ws.send(json.dumps({"type": "done", "sequence": 1, "error": error}))
            await ws.close()
            if ending == "late_error":
                with pytest.raises(RuntimeError, match="late failure"):
                    await client
            else:
                assert (await client)["initial_ms"] is None
            assert len(received) == 1

    asyncio.run(asyncio.wait_for(run(), 10))
