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
"""Run a lockstep VisualGen session over WebSocket with NumPy and websockets."""

import argparse
import asyncio
import base64
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from websockets import connect
from websockets.exceptions import ConnectionClosedOK, WebSocketException

_MIB = 1024**2
_DEFAULT_LIMIT = 64 * _MIB


def _dtype(name: str) -> np.dtype:
    try:
        dtype = np.dtype(name)
    except TypeError as exc:
        raise ValueError(f"Unsupported stream or input dtype {name!r}") from exc
    if dtype.kind not in "biufc" or dtype.name != name:
        raise ValueError(f"Unsupported stream or input dtype {name!r}")
    return dtype.newbyteorder("<")


def _integer_array(value: object, source: np.ndarray, dtype: np.dtype) -> np.ndarray:
    # Float64 preserves all smaller integers. At either boundary, NumPy
    # may have rounded a larger integer in a mixed sequence.
    if not isinstance(value, np.ndarray) and source.dtype.kind in "fc":
        if source.dtype != np.float64 or not (
            source.min(initial=0) > -(2**53) and source.max(initial=0) < 2**53
        ):
            source = np.asarray(value, dtype=object)
    if source.dtype.kind == "O":

        def exact_integer(item: object) -> int:
            real = item.real if isinstance(item, (complex, np.complexfloating)) else item
            result = int(real)
            if result != item:
                raise ValueError("Expected an integer")
            return result

        array = np.fromiter(map(exact_integer, source.flat), dtype=dtype, count=source.size)
        array = array.reshape(source.shape)
    else:
        array = source.real.astype(dtype, copy=False)
    if not np.array_equal(array, source):
        raise ValueError("Inexact integer conversion")
    # Only a Boolean source can pass through with noncanonical true bytes.
    if dtype.kind == "b" and source.dtype.kind == "b":
        return array.astype(np.uint8)
    return array


def _encode_step(inputs: dict, values: dict) -> tuple[str, list[bytes]]:
    required = {name for name, spec in inputs.items() if spec["policy"] == "queued"}
    if missing := required - values.keys():
        raise ValueError(f"Submit all queued inputs together. Missing {sorted(missing)}")
    if unknown := values.keys() - inputs.keys():
        raise ValueError(f"Unknown inputs {sorted(unknown)}. Available inputs: {list(inputs)}")

    entries = []
    payloads = []
    for name, value in values.items():
        spec = inputs[name]
        if spec["type"] == "tensor" and value is not None:
            source = np.asarray(value)
            if source.shape != tuple(spec["shape"]):
                raise ValueError(f"{name} must have shape {spec['shape']}, got {source.shape}")
            dtype = _dtype(spec["dtype"])
            try:
                with np.errstate(invalid="raise", over="raise"):
                    if dtype.kind in "biu":
                        array = _integer_array(value, source, dtype)
                    else:
                        array = source.astype(dtype, copy=False)
            except (FloatingPointError, OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"Cannot represent {name} as {dtype}") from exc
            value = array.tobytes(order="C")
        if isinstance(value, bytes):
            entries.append({"name": name, "bytes": len(value)})
            payloads.append(value)
        else:
            entries.append({"name": name, "value": value})
    return json.dumps({"type": "submit", "inputs": entries}, allow_nan=False), payloads


def _show_result(header: dict, outputs: dict[str, np.ndarray]) -> None:
    print("Result", header["sequence"], "advance", header["advance_index"])
    for name, array in outputs.items():
        print(f"  {name} {array.shape} {array.dtype} ({array.nbytes} bytes)")


async def run_session(
    url: str,
    request: dict,
    steps: list[dict],
    on_result: Callable[[dict, dict[str, np.ndarray]], None] = _show_result,
    *,
    max_message_bytes: int = _DEFAULT_LIMIT,
    timeout: float = 120.0,
) -> dict:
    """Replay queued inputs and report client timings after successful termination.

    Pass open fields in request and one mapping of input names to values per step.
    on_result receives each complete header and read-only arrays in the declared
    stream shapes and dtypes. Retained arrays keep their received bytes alive.
    """
    if max_message_bytes <= 0 or timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("Use a positive message limit and a finite positive timeout")
    if not isinstance(request, dict) or not isinstance(request.get("prompt"), str):
        raise ValueError("The open object must include a prompt string")
    if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
        raise ValueError("Expected a list of input mappings in steps")

    ws = await connect(url, max_size=max_message_bytes, max_queue=2, compression=None)
    try:

        async def receive() -> str | bytes:
            return await asyncio.wait_for(ws.recv(), timeout)

        async def expect(*kinds: str) -> dict:
            text = await receive()
            if not isinstance(text, str):
                raise ValueError(f"Expected {' or '.join(kinds)}, got binary data")
            message = json.loads(text)
            actual = message["type"]
            if actual in ("error", "rejected"):
                reason = message.get("code", message.get("reason"))
                raise RuntimeError(f"{actual} ({reason}): {message['message']}")
            if actual == "done" and message["error"] is not None:
                raise RuntimeError(f"Engine error: {message['error']}")
            if actual not in kinds:
                raise RuntimeError(f"Expected {' or '.join(kinds)}, got {actual}")
            return message

        async def exchange(text: str, payloads: list[bytes], *replies: str) -> dict:
            # A terminal message can already be queued as the peer closes.
            # Keep draining the bounded receive queue while send waits for close.
            async def send() -> None:
                try:
                    await ws.send(text)
                    for payload in payloads:
                        await ws.send(payload)
                except ConnectionClosedOK:
                    # The reader must still validate the final application message.
                    pass

            # Preserve the server's error if the socket closes during the send.
            reply, sent = await asyncio.gather(
                expect(*replies), asyncio.wait_for(send(), timeout), return_exceptions=True
            )
            if isinstance(reply, BaseException):
                raise reply
            if isinstance(sent, BaseException):
                raise sent
            return reply

        started = time.perf_counter()
        await asyncio.wait_for(
            ws.send(json.dumps({**request, "type": "open"}, allow_nan=False)), timeout
        )
        caps = (await expect("opened"))["capabilities"]
        opened_ms = (time.perf_counter() - started) * 1000
        if not caps["lockstep"]:
            raise ValueError("This example requires a lockstep pipeline")
        length = caps["length"]
        if length is not None and len(steps) > length:
            raise ValueError(f"Requested {len(steps)} advances, session supports {length}")

        inputs = {s["name"]: s for s in caps["inputs"]}
        streams = {s["name"]: s for s in caps["streams"]}
        for name, spec in streams.items():
            size = math.prod(spec["max_shape"]) * _dtype(spec["dtype"]).itemsize
            if size > max_message_bytes:
                raise ValueError(
                    f"{name} may need {size} bytes per message, limit is {max_message_bytes}. "
                    "Check the memory budget before increasing --max-message-mib."
                )

        positions = dict.fromkeys(streams, 0)
        sequence = 0

        async def read_result(header: dict, index: int | None, sent: float) -> float:
            nonlocal sequence
            if header["sequence"] != sequence or header["advance_index"] != index:
                raise ValueError(f"Expected result sequence {sequence} for advance {index}")
            outputs = {}
            for meta in header["streams"]:
                name, shape = meta["name"], meta["shape"]
                if name not in streams or name in outputs:
                    raise ValueError(f"Unexpected or duplicate result stream {name!r}")
                spec = streams[name]
                maximum = spec["max_shape"]
                if (
                    meta["dtype"] != spec["dtype"]
                    or len(shape) != len(maximum)
                    or any(type(n) is not int or not 0 <= n <= m for n, m in zip(shape, maximum))
                    or meta["start"] != positions[name]
                    or meta["count"] != shape[spec["axis"]]
                ):
                    raise ValueError(f"Inconsistent metadata for {name}: {meta}")
                dtype = _dtype(meta["dtype"])
                payload = await receive()
                if (
                    not isinstance(payload, bytes)
                    or len(payload) != math.prod(shape) * dtype.itemsize
                ):
                    raise ValueError(f"Invalid binary payload for {name}")
                outputs[name] = np.frombuffer(payload, dtype=dtype).reshape(shape)
                positions[name] += meta["count"]
            if not outputs:
                raise ValueError("Expected a media result with at least one stream")
            elapsed_ms = (time.perf_counter() - sent) * 1000
            on_result(header, outputs)
            sequence += 1
            return elapsed_ms

        initial_ms = None
        if caps["initial_result"]:
            initial_ms = await read_result(await expect("result"), None, started)
        step_ms = []
        for index, values in enumerate(steps):
            submit, payloads = _encode_step(inputs, values)
            sent = time.perf_counter()
            admitted = await exchange(submit, payloads, "admitted")
            if admitted["advance_index"] != index:
                raise ValueError(f"Expected admission for advance {index}")
            if index == len(steps) - 1:
                header = await expect("result", "done")
                if header["type"] == "done":
                    # A final advance can finish without producing media.
                    step_ms.append((time.perf_counter() - sent) * 1000)
                    terminal = header
                    break
            else:
                header = await expect("result")
            step_ms.append(await read_result(header, index, sent))
        else:
            if length == len(steps):
                terminal = await expect("done")
            else:
                terminal = await exchange(json.dumps({"type": "close"}), [], "closed", "done")
        if terminal["type"] == "done" and terminal["sequence"] != sequence:
            raise ValueError(f"Expected terminal sequence {sequence}")
        try:
            await receive()
        except ConnectionClosedOK as exc:
            code = exc.rcvd.code if exc.rcvd is not None else None
            if code != 1000:
                raise RuntimeError(f"Unexpected WebSocket close code {code}") from exc
        else:
            raise RuntimeError("Unexpected message after terminal response")
        return {"opened_ms": opened_ms, "initial_ms": initial_ms, "step_ms": step_ms}
    finally:
        await ws.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="JSON file with open fields and a list of steps")
    parser.add_argument("--url", default="ws://localhost:8000/v1/sessions")
    parser.add_argument("--image", type=Path, help="Send a local first image as base64")
    parser.add_argument("--max-message-mib", type=int, default=_DEFAULT_LIMIT // _MIB)
    parser.add_argument("--timeout", type=float, default=120.0, help="Seconds per send or receive")
    args = parser.parse_args()
    try:
        config = json.loads(args.request.read_text())
        if not isinstance(config, dict) or set(config) != {"open", "steps"}:
            raise ValueError("Expected a JSON object with open and steps fields")
        if args.image is not None:
            if not isinstance(config["open"], dict) or "image_reference" in config["open"]:
                raise ValueError("--image requires an open object without image_reference")
            config["open"]["image_reference"] = {
                "format": "base64",
                "content": base64.b64encode(args.image.read_bytes()).decode("ascii"),
            }
        timings = asyncio.run(
            run_session(
                args.url,
                config["open"],
                config["steps"],
                max_message_bytes=args.max_message_mib * _MIB,
                timeout=args.timeout,
            )
        )
    except asyncio.TimeoutError:
        parser.exit(1, "Session timed out while waiting for the server.\n")
    except (KeyError, OSError, ValueError, RuntimeError, WebSocketException) as exc:
        parser.exit(1, f"Session failed: {exc}\n")
    print(json.dumps(timings))


if __name__ == "__main__":
    main()
