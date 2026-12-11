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
"""WebSocket streaming session route (``/v1/sessions``) for VisualGen serving.

One WebSocket connection owns at most one streaming session on the loaded
:class:`StreamingVisualGen` engine. Control messages are JSON text frames;
binary payloads (input tensors/bytes and output stream tensors) follow the
describing JSON frame as raw little-endian C-order bytes with no framing
header. The handler keeps no queue of its own: it requests the next engine
result only after the current result's bytes have been handed to the socket.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from pydantic import ValidationError
from starlette.websockets import WebSocket, WebSocketDisconnect

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import (
    SessionAdmittedResponse,
    SessionCapabilitiesPayload,
    SessionCapabilityInput,
    SessionCapabilityStream,
    SessionClosedResponse,
    SessionCloseRequest,
    SessionDoneResponse,
    SessionErrorCode,
    SessionErrorResponse,
    SessionOpenedResponse,
    SessionOpenRequest,
    SessionRejectedReason,
    SessionRejectedResponse,
    SessionResultHeader,
    SessionResultStreamMeta,
    SessionSubmitRequest,
)
from tensorrt_llm.serve.visual_gen_utils import parse_visual_gen_params

if TYPE_CHECKING:
    import torch

    from tensorrt_llm.visual_gen import (
        SessionCapabilities,
        SessionInputSpec,
        StreamingVisualGen,
        VisualGenParams,
        VisualGenSession,
    )

# WebSocket close codes used by /v1/sessions.
WS_CLOSE_NORMAL = 1000
WS_CLOSE_GOING_AWAY = 1001
WS_CLOSE_POLICY_VIOLATION = 1008
WS_CLOSE_INTERNAL_ERROR = 1011
WS_CLOSE_TRY_AGAIN_LATER = 1013


class _ProtocolError(Exception):
    """Malformed, out-of-order, or unsupported wire message."""


class _InvalidSubmit(Exception):
    """Semantically invalid submit (answered with ``rejected``, connection stays open)."""


def _dtype_to_wire(dtype: Any) -> str:
    """Format a ``torch.dtype`` without its ``torch.`` prefix."""
    text = str(dtype)
    return text[len("torch.") :] if text.startswith("torch.") else text


def _is_json_expressible(value: Any) -> bool:
    """Whether ``value`` can travel as JSON inside ``opened.capabilities``."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, list):
        return all(_is_json_expressible(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_expressible(item) for key, item in value.items()
        )
    return False


def serialize_capabilities(capabilities: "SessionCapabilities") -> Dict[str, Any]:
    """Serialize engine :class:`SessionCapabilities` to the wire ``opened`` dict."""
    wire_inputs: List[Dict[str, Any]] = []
    for spec in capabilities.inputs:
        entry: Dict[str, Any] = {
            "name": spec.name,
            "type": spec.type,
            "policy": spec.policy,
        }
        if spec.type == "tensor":
            entry["dtype"] = _dtype_to_wire(spec.dtype)
            entry["shape"] = list(spec.shape or ())
        if _is_json_expressible(spec.default):
            entry["default"] = spec.default
        description = getattr(spec, "description", None)
        if description is not None:
            entry["description"] = description
        # Validate shape via protocol model while preserving omission rules.
        SessionCapabilityInput.model_validate(entry)
        wire_inputs.append(entry)

    wire_streams: List[Dict[str, Any]] = []
    for stream in capabilities.streams:
        stream_entry = SessionCapabilityStream(
            name=stream.name,
            kind=stream.kind,
            dtype=_dtype_to_wire(stream.dtype),
            max_shape=list(stream.max_shape),
            axis=stream.axis,
            rate=stream.rate,
        ).model_dump()
        wire_streams.append(stream_entry)

    payload = SessionCapabilitiesPayload(
        inputs=[SessionCapabilityInput.model_validate(item) for item in wire_inputs],
        streams=[SessionCapabilityStream.model_validate(item) for item in wire_streams],
        initial_result=capabilities.initial_result,
        length=capabilities.length,
        lockstep=capabilities.lockstep,
        queue_depth=capabilities.queue_depth,
    )
    # Use the explicit wire_inputs list so non-JSON defaults and absent optional
    # fields stay omitted rather than turning into ``null``.
    result = payload.model_dump()
    result["inputs"] = wire_inputs
    return result


def _bytes_to_host_tensor(raw: bytes, spec: "SessionInputSpec") -> "torch.Tensor":
    """Reinterpret little-endian C-order bytes as a CPU tensor of ``spec``."""
    import torch

    if spec.dtype is None or spec.shape is None:
        raise _InvalidSubmit(f"input {spec.name!r} is missing tensor dtype or shape")
    expected_bytes = math.prod(spec.shape) * spec.dtype.itemsize
    if len(raw) != expected_bytes:
        raise _InvalidSubmit(
            f"input {spec.name!r}: expected {expected_bytes} bytes for "
            f"{_dtype_to_wire(spec.dtype)} shape {list(spec.shape)}, got {len(raw)}"
        )
    if expected_bytes == 0:
        return torch.empty(spec.shape, dtype=spec.dtype)
    return torch.frombuffer(bytearray(raw), dtype=spec.dtype).reshape(spec.shape)


def _tensor_to_wire_bytes(tensor: Any) -> bytes:
    """Return raw C-order bytes of a host tensor without re-encoding."""
    if getattr(getattr(tensor, "device", None), "type", "cpu") != "cpu":
        raise ValueError(f"session output stream must be host-placed, got device {tensor.device}")
    if hasattr(tensor, "contiguous") and hasattr(tensor, "view"):
        import torch

        contiguous = tensor.contiguous()
        if contiguous.numel() == 0:
            return b""
        return contiguous.reshape(-1).view(torch.uint8).numpy().tobytes()
    return memoryview(tensor).tobytes()


def _input_accepts_bytes(spec: "SessionInputSpec") -> bool:
    return spec.type in ("bytes", "bool_or_bytes_or_dict")


def _format_validation_error(exc: ValidationError) -> str:
    parts: List[str] = []
    for err in exc.errors():
        loc = ".".join(str(seg) for seg in err.get("loc", ()))
        msg = err.get("msg", "")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) if parts else str(exc)


async def _receive_text_frame(websocket: WebSocket) -> str:
    """Receive the next WebSocket message and require it to be text."""
    frame = await websocket.receive()
    msg_type = frame.get("type")
    if msg_type == "websocket.disconnect":
        raise WebSocketDisconnect(code=frame.get("code", WS_CLOSE_NORMAL))
    if msg_type != "websocket.receive":
        raise _ProtocolError(f"unexpected ASGI WebSocket event {msg_type!r}")
    text = frame.get("text")
    if text is None:
        raise _ProtocolError("expected JSON text message, got binary message")
    return text


async def _receive_binary_frame(websocket: WebSocket) -> bytes:
    """Receive the next WebSocket message and require it to be binary."""
    frame = await websocket.receive()
    msg_type = frame.get("type")
    if msg_type == "websocket.disconnect":
        raise WebSocketDisconnect(code=frame.get("code", WS_CLOSE_NORMAL))
    if msg_type != "websocket.receive":
        raise _ProtocolError(f"unexpected ASGI WebSocket event {msg_type!r}")
    data = frame.get("bytes")
    if data is None:
        raise _ProtocolError("expected binary message announced by submit, got text message")
    return data


def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise _ProtocolError(f"malformed JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise _ProtocolError("message must be a JSON object")
    if not isinstance(payload.get("type"), str):
        raise _ProtocolError("message must include a string 'type' field")
    return payload


class VisualGenSessionHandler:
    """Runs the lifecycle of one ``/v1/sessions`` WebSocket connection."""

    def __init__(
        self,
        generator: "StreamingVisualGen",
        parse_params: Optional[
            Callable[[SessionOpenRequest, "StreamingVisualGen"], "VisualGenParams"]
        ] = None,
    ) -> None:
        self._generator = generator
        self._parse_params = parse_params or parse_visual_gen_params

    async def handle(self, websocket: WebSocket) -> None:
        from tensorrt_llm.visual_gen.session import SessionInput
        from tensorrt_llm.visual_gen.session_errors import (
            EngineBusy,
            SessionEnded,
            SessionLeaseExpired,
            SessionQueueFull,
        )

        await websocket.accept()

        send_lock = asyncio.Lock()
        terminal_claimed = False
        session: Optional["VisualGenSession"] = None
        session_closed = False

        async def _close_engine_session() -> None:
            nonlocal session_closed
            if session is not None and not session_closed:
                session_closed = True
                try:
                    await session.close_async()
                except Exception:
                    logger.exception("Failed while closing VisualGen streaming session")

        async def _send_json(payload: Dict[str, Any]) -> None:
            await websocket.send_text(json.dumps(payload))

        async def _send_error_and_close(
            code: SessionErrorCode, message: str, close_code: int
        ) -> None:
            nonlocal terminal_claimed
            if terminal_claimed:
                return
            terminal_claimed = True
            err = SessionErrorResponse(code=code, message=message).model_dump()
            try:
                async with send_lock:
                    await _send_json(err)
                    await websocket.close(code=close_code)
            except Exception:
                pass

        # ---- Stage 1: wait for the initial ``open`` message
        try:
            raw_open = await _receive_text_frame(websocket)
            open_obj = _parse_json_object(raw_open)
            if open_obj["type"] != "open":
                raise _ProtocolError(
                    f"expected 'open' as the first message, got {open_obj['type']!r}"
                )
            open_req = SessionOpenRequest.model_validate(open_obj)
            params = self._parse_params(open_req, self._generator)
        except WebSocketDisconnect:
            return
        except ValidationError as exc:
            await _send_error_and_close(
                "invalid_request", _format_validation_error(exc), WS_CLOSE_POLICY_VIOLATION
            )
            return
        except (_ProtocolError, ValueError) as exc:
            await _send_error_and_close("invalid_request", str(exc), WS_CLOSE_POLICY_VIOLATION)
            return

        # ---- Stage 2: open the engine session
        try:
            session = await self._generator.open_session_async(open_req.prompt, params)
        except EngineBusy as exc:
            await _send_error_and_close(
                "unavailable", str(exc) or "a session is already open", WS_CLOSE_TRY_AGAIN_LATER
            )
            return
        except SessionEnded as exc:
            await _send_error_and_close(
                "unavailable", str(exc) or "engine is shutting down", WS_CLOSE_GOING_AWAY
            )
            return
        except ValueError as exc:
            await _send_error_and_close("invalid_request", str(exc), WS_CLOSE_POLICY_VIOLATION)
            return
        except MemoryError as exc:
            await _send_error_and_close("unavailable", str(exc), WS_CLOSE_TRY_AGAIN_LATER)
            return
        except Exception as exc:
            logger.exception("Unexpected error opening VisualGen streaming session")
            await _send_error_and_close("internal", str(exc), WS_CLOSE_INTERNAL_ERROR)
            return

        try:
            capabilities = session.capabilities
            device_streams = [
                stream.name for stream in capabilities.streams if stream.placement != "host"
            ]
            if device_streams:
                await _close_engine_session()
                await _send_error_and_close(
                    "invalid_request",
                    f"streams {device_streams} use non-host placement; "
                    "/v1/sessions only serves host-placed streams",
                    WS_CLOSE_POLICY_VIOLATION,
                )
                return

            opened_payload = SessionOpenedResponse(
                session_id=session.request_id,
                capabilities=SessionCapabilitiesPayload.model_validate(
                    serialize_capabilities(capabilities)
                ),
            ).model_dump()
            # Keep omission rules for non-JSON input defaults.
            opened_payload["capabilities"] = serialize_capabilities(capabilities)
            try:
                async with send_lock:
                    await _send_json(opened_payload)
            except WebSocketDisconnect:
                return
            except Exception:
                return

            # ---- Stage 3: dual-task pump (recv/submit + send/results)
            has_queued_inputs = bool(capabilities.queue_inputs)
            queued_admitted = 0
            admitted_cond = asyncio.Condition()
            result_send_idle = asyncio.Event()
            result_send_idle.set()
            stop_requested = False

            async def _signal_stop() -> None:
                nonlocal stop_requested
                stop_requested = True
                async with admitted_cond:
                    admitted_cond.notify_all()

            async def _send_rejected(reason: SessionRejectedReason, message: str) -> None:
                payload = SessionRejectedResponse(reason=reason, message=message).model_dump()
                async with send_lock:
                    await _send_json(payload)

            async def _recv_loop() -> None:
                nonlocal queued_admitted, terminal_claimed
                try:
                    while True:
                        raw_text = await _receive_text_frame(websocket)
                        msg_obj = _parse_json_object(raw_text)
                        msg_type = msg_obj["type"]

                        if msg_type == "open":
                            raise _ProtocolError("session is already open")

                        if msg_type == "close":
                            SessionCloseRequest.model_validate(msg_obj)
                            await _signal_stop()
                            await result_send_idle.wait()
                            await _close_engine_session()
                            if not terminal_claimed:
                                terminal_claimed = True
                                async with send_lock:
                                    await _send_json(SessionClosedResponse().model_dump())
                                    await websocket.close(code=WS_CLOSE_NORMAL)
                            return

                        if msg_type != "submit":
                            raise _ProtocolError(f"unknown message type {msg_type!r}")

                        try:
                            submit_req = SessionSubmitRequest.model_validate(msg_obj)
                        except ValidationError as exc:
                            raise _ProtocolError(_format_validation_error(exc)) from exc

                        # Always drain every announced binary frame before judging
                        # semantic validity so refused submits leave no bytes behind.
                        binary_payloads: Dict[int, bytes] = {}
                        for idx, entry in enumerate(submit_req.inputs):
                            if entry.bytes is not None:
                                binary_payloads[idx] = await _receive_binary_frame(websocket)

                        try:
                            if not submit_req.inputs:
                                raise _InvalidSubmit("submit must carry at least one input")
                            seen_names: set[str] = set()
                            session_inputs: List[SessionInput] = []
                            has_queued_in_submit = False

                            for idx, entry in enumerate(submit_req.inputs):
                                if entry.name in seen_names:
                                    raise _InvalidSubmit(f"input {entry.name!r} is given twice")
                                seen_names.add(entry.name)
                                try:
                                    spec = capabilities.input(entry.name)
                                except ValueError as exc:
                                    raise _InvalidSubmit(str(exc)) from exc
                                if spec.policy == "queued":
                                    has_queued_in_submit = True

                                if entry.bytes is not None:
                                    raw = binary_payloads[idx]
                                    if len(raw) != entry.bytes:
                                        raise _InvalidSubmit(
                                            f"input {entry.name!r}: announced {entry.bytes} bytes, "
                                            f"received {len(raw)}"
                                        )
                                    if spec.type == "tensor":
                                        value: Any = _bytes_to_host_tensor(raw, spec)
                                    elif _input_accepts_bytes(spec):
                                        value = raw
                                    else:
                                        raise _InvalidSubmit(
                                            f"input {entry.name!r} of type {spec.type!r} "
                                            "does not accept binary bytes"
                                        )
                                else:
                                    if spec.type == "tensor" and entry.value is not None:
                                        raise _InvalidSubmit(
                                            f"tensor input {entry.name!r} must use 'bytes'"
                                        )
                                    if spec.type == "bytes" and entry.value is not None:
                                        raise _InvalidSubmit(
                                            f"bytes input {entry.name!r} must use 'bytes'"
                                        )
                                    value = entry.value

                                try:
                                    session_inputs.append(SessionInput(spec, value))
                                except ValueError as exc:
                                    raise _InvalidSubmit(str(exc)) from exc

                            if has_queued_in_submit:
                                missing = [
                                    spec.name
                                    for spec in capabilities.queue_inputs
                                    if spec.name not in seen_names
                                ]
                                if missing:
                                    raise _InvalidSubmit(
                                        f"submit with queued inputs is missing {missing}"
                                    )

                            advance_index = await session.submit_async(*session_inputs)
                        except _InvalidSubmit as exc:
                            await _send_rejected("invalid", str(exc))
                            continue
                        except ValueError as exc:
                            await _send_rejected("invalid", str(exc))
                            continue
                        except SessionQueueFull as exc:
                            await _send_rejected("queue_full", str(exc))
                            continue
                        except SessionEnded as exc:
                            await _send_rejected("ended", str(exc))
                            continue

                        admitted = SessionAdmittedResponse(advance_index=advance_index).model_dump()
                        async with send_lock:
                            await _send_json(admitted)
                        if has_queued_in_submit:
                            async with admitted_cond:
                                if advance_index + 1 > queued_admitted:
                                    queued_admitted = advance_index + 1
                                admitted_cond.notify_all()
                except WebSocketDisconnect:
                    await _signal_stop()
                    await result_send_idle.wait()
                    await _close_engine_session()
                except ValidationError as exc:
                    await _signal_stop()
                    await result_send_idle.wait()
                    await _close_engine_session()
                    await _send_error_and_close(
                        "invalid_request",
                        _format_validation_error(exc),
                        WS_CLOSE_POLICY_VIOLATION,
                    )
                except _ProtocolError as exc:
                    await _signal_stop()
                    await result_send_idle.wait()
                    await _close_engine_session()
                    await _send_error_and_close(
                        "invalid_request", str(exc), WS_CLOSE_POLICY_VIOLATION
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("Unexpected error in /v1/sessions recv task")
                    await _signal_stop()
                    await result_send_idle.wait()
                    await _close_engine_session()
                    await _send_error_and_close("internal", str(exc), WS_CLOSE_INTERNAL_ERROR)

            async def _send_loop() -> None:
                nonlocal terminal_claimed
                try:
                    async with session.results() as results:
                        async for result in results:
                            if stop_requested:
                                return

                            if result.done:
                                await _close_engine_session()
                                if not terminal_claimed:
                                    terminal_claimed = True
                                    done_msg = SessionDoneResponse(
                                        sequence=result.sequence, error=result.error
                                    ).model_dump()
                                    async with send_lock:
                                        await _send_json(done_msg)
                                        await websocket.close(code=WS_CLOSE_NORMAL)
                                await _signal_stop()
                                return

                            if has_queued_inputs and result.advance_index is not None:
                                async with admitted_cond:
                                    await admitted_cond.wait_for(
                                        lambda: (
                                            queued_admitted > result.advance_index or stop_requested
                                        )
                                    )
                                if stop_requested:
                                    return

                            result_send_idle.clear()
                            try:
                                outputs = result.outputs
                                stream_metas: List[SessionResultStreamMeta] = []
                                binary_frames: List[bytes] = []
                                for stream_spec in capabilities.streams:
                                    if stream_spec.name not in outputs:
                                        continue
                                    tensor = outputs[stream_spec.name]
                                    start, count = result.position.get(stream_spec.name, (0, 0))
                                    stream_metas.append(
                                        SessionResultStreamMeta(
                                            name=stream_spec.name,
                                            dtype=_dtype_to_wire(tensor.dtype),
                                            shape=list(tensor.shape),
                                            start=start,
                                            count=count,
                                        )
                                    )
                                    binary_frames.append(_tensor_to_wire_bytes(tensor))

                                header = SessionResultHeader(
                                    sequence=result.sequence,
                                    advance_index=result.advance_index,
                                    streams=stream_metas,
                                ).model_dump()
                                async with send_lock:
                                    # Re-verify lease right before putting the header on the wire.
                                    _ = result.outputs
                                    await _send_json(header)
                                    for idx, frame_bytes in enumerate(binary_frames):
                                        if idx > 0:
                                            _ = result.outputs
                                        await websocket.send_bytes(frame_bytes)
                            except SessionLeaseExpired:
                                # Lease lost before the result was sent whole: abandon
                                # without sending a terminal JSON message and close 1011.
                                terminal_claimed = True
                                await _signal_stop()
                                try:
                                    await websocket.close(code=WS_CLOSE_INTERNAL_ERROR)
                                except Exception:
                                    pass
                                return
                            finally:
                                result_send_idle.set()
                except WebSocketDisconnect:
                    await _signal_stop()
                except SessionEnded:
                    await _signal_stop()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("Unexpected error in /v1/sessions send task")
                    await _signal_stop()
                    await _close_engine_session()
                    await _send_error_and_close("internal", str(exc), WS_CLOSE_INTERNAL_ERROR)

            recv_task = asyncio.create_task(_recv_loop())
            send_task = asyncio.create_task(_send_loop())
            try:
                done, pending = await asyncio.wait(
                    {recv_task, send_task}, return_when=asyncio.FIRST_COMPLETED
                )
                await _signal_stop()
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    if not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            raise exc
            finally:
                for task in (recv_task, send_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(recv_task, send_task, return_exceptions=True)
        finally:
            await _close_engine_session()


class _SessionRoutesMixin:
    """Mixin adding the ``/v1/sessions`` WebSocket endpoint to ``OpenAIServer``."""

    async def openai_visual_gen_session(self, websocket: WebSocket) -> None:
        handler = VisualGenSessionHandler(
            generator=self.generator,
            parse_params=parse_visual_gen_params,
        )
        await handler.handle(websocket)
