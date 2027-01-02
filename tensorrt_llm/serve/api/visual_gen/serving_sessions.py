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
"""WebSocket streaming session route (``/v1/sessions``) for VisualGen serving.

Each connection owns at most one session. JSON messages describe the binary
frames that follow them. Send tensor data in little-endian C order.
The handler finishes each result before it requests the next one.
"""

from __future__ import annotations

import asyncio
import json
import math
import traceback
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional

from pydantic import ValidationError
from starlette.websockets import WebSocket, WebSocketDisconnect

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.api.visual_gen.protocol import (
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
from tensorrt_llm.serve.api.visual_gen.utils import parse_visual_gen_params

if TYPE_CHECKING:
    import torch

    from tensorrt_llm.visual_gen import (
        SessionCapabilities,
        SessionInputSpec,
        SessionInputValue,
        SessionResult,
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

SESSION_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_DEFAULT_OPEN_TIMEOUT_S = 30.0
_DEFAULT_SEND_TIMEOUT_S = 30.0
_DEFAULT_CLOSE_TIMEOUT_S = 30.0


class _ProtocolError(Exception):
    """Malformed, out-of-order, or unsupported wire message."""


class _InvalidSubmit(Exception):
    """Semantically invalid submit (answered with ``rejected``, connection stays open)."""


def _dtype_to_wire(dtype: torch.dtype) -> str:
    """Format a ``torch.dtype`` without its ``torch.`` prefix."""
    text = str(dtype)
    return text[len("torch.") :] if text.startswith("torch.") else text


def _is_json_expressible(value: Any) -> bool:
    """Whether ``value`` can travel as standard JSON inside ``opened.capabilities``."""
    if value is None or isinstance(value, (bool, int, str)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_is_json_expressible(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_expressible(item) for key, item in value.items()
        )
    return False


def _capability_payload(capabilities: SessionCapabilities) -> SessionCapabilitiesPayload:
    """Build the capability payload for the opening reply."""
    wire_inputs: list[SessionCapabilityInput] = []
    for spec in capabilities.inputs:
        entry: Dict[str, Any] = {
            "name": spec.name,
            "type": spec.type,
            "policy": spec.policy,
        }
        if spec.type == "tensor":
            assert spec.dtype is not None
            entry["dtype"] = _dtype_to_wire(spec.dtype)
            entry["shape"] = list(spec.shape or ())
        if _is_json_expressible(spec.default):
            entry["default"] = spec.default
        description = getattr(spec, "description", None)
        if description is not None:
            entry["description"] = description
        wire_inputs.append(SessionCapabilityInput.model_validate(entry))

    wire_streams = [
        SessionCapabilityStream(
            name=stream.name,
            kind=stream.kind,
            dtype=_dtype_to_wire(stream.dtype),
            max_shape=list(stream.max_shape),
            axis=stream.axis,
            rate=stream.rate,
        )
        for stream in capabilities.streams
    ]
    return SessionCapabilitiesPayload(
        inputs=wire_inputs,
        streams=wire_streams,
        initial_result=capabilities.initial_result,
        length=capabilities.length,
        lockstep=capabilities.lockstep,
        queue_depth=capabilities.queue_depth,
    )


def _tensor_size(spec: SessionInputSpec) -> int:
    if spec.dtype is None or spec.shape is None:
        raise _InvalidSubmit(f"input {spec.name!r} is missing tensor dtype or shape")
    return math.prod(spec.shape) * spec.dtype.itemsize


def _bytes_to_host_tensor(raw: bytes, spec: "SessionInputSpec") -> "torch.Tensor":
    """Reinterpret little-endian C-order bytes as a CPU tensor of ``spec``."""
    import torch

    # Metadata and the received frame length have both been checked.
    assert spec.dtype is not None and spec.shape is not None
    if spec.dtype == torch.bool and raw.count(0) + raw.count(1) != len(raw):
        raise _InvalidSubmit(f"input {spec.name!r}: bool bytes must be 0 or 1")
    if not raw:
        return torch.empty(spec.shape, dtype=spec.dtype)
    return torch.frombuffer(bytearray(raw), dtype=spec.dtype).reshape(spec.shape)


def _tensor_to_wire_bytes(tensor: torch.Tensor) -> bytes:
    """Copy a host tensor into independent C-order bytes."""
    import torch

    if tensor.device.type != "cpu":
        raise ValueError(f"session output stream must be host-placed, got device {tensor.device}")
    if tensor.numel() == 0:
        return b""
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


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


def _reject_non_standard_json_constant(token: str) -> Any:
    raise _ProtocolError(f"non-standard JSON constant {token!r} is not allowed")


def _parse_finite_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise _ProtocolError(f"non-finite JSON float {token!r} is not allowed")
    return value


def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    try:
        payload = json.loads(
            raw_text,
            parse_constant=_reject_non_standard_json_constant,
            parse_float=_parse_finite_json_float,
        )
    except (ValueError, RecursionError) as exc:
        raise _ProtocolError(f"malformed JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise _ProtocolError("message must be a JSON object")
    if not isinstance(payload.get("type"), str):
        raise _ProtocolError("message must include a string 'type' field")
    return payload


def _prevalidate_submit_metadata(
    submit_req: SessionSubmitRequest,
    capabilities: "SessionCapabilities",
    max_variable_input_bytes: int,
) -> tuple[Optional[str], List[Optional["SessionInputSpec"]], bool]:
    """Validate submit metadata before buffering binary payloads.

    Returns ``(error_message, resolved_specs, has_queued_in_submit)``.
    When ``error_message`` is not ``None``, binary frames are still drained
    from the socket to preserve framing, but discarded immediately without
    buffering.
    """
    if not submit_req.inputs:
        return "submit must carry at least one input", [], False

    seen_names: set[str] = set()
    specs: List[Optional["SessionInputSpec"]] = []
    has_queued_in_submit = False
    variable_bytes = 0

    for entry in submit_req.inputs:
        if entry.name in seen_names:
            return f"input {entry.name!r} is given twice", [], False
        seen_names.add(entry.name)
        try:
            spec = capabilities.input(entry.name)
        except ValueError as exc:
            return str(exc), [], False

        if spec.policy == "queued":
            has_queued_in_submit = True

        if entry.bytes is not None:
            if spec.type == "tensor":
                expected_bytes = _tensor_size(spec)
                if entry.bytes != expected_bytes:
                    return (
                        f"input {spec.name!r}: expected {expected_bytes} bytes for "
                        f"{_dtype_to_wire(spec.dtype)} shape {list(spec.shape)}, "
                        f"got {entry.bytes}",
                        [],
                        False,
                    )
            elif not _input_accepts_bytes(spec):
                return (
                    f"input {entry.name!r} of type {spec.type!r} does not accept binary bytes",
                    [],
                    False,
                )
            else:
                # A fixed tensor has an exact size and can occur only once.
                # All variable-length byte inputs share one message budget.
                variable_bytes += entry.bytes
                if variable_bytes > max_variable_input_bytes:
                    return (
                        f"submit variable-length payload ({variable_bytes} bytes) "
                        f"exceeds maximum allowed ({max_variable_input_bytes} bytes)",
                        [],
                        False,
                    )
        else:
            if spec.type == "tensor" and entry.value is not None:
                return f"tensor input {entry.name!r} must use 'bytes'", [], False
            if spec.type == "bytes" and entry.value is not None:
                return f"bytes input {entry.name!r} must use 'bytes'", [], False

        specs.append(spec)

    if has_queued_in_submit:
        missing = [spec.name for spec in capabilities.queue_inputs if spec.name not in seen_names]
        if missing:
            return f"submit with queued inputs is missing {missing}", [], False

    return None, specs, has_queued_in_submit


class VisualGenSessionHandler:
    """Runs the lifecycle of one ``/v1/sessions`` WebSocket connection."""

    def __init__(
        self,
        generator: "StreamingVisualGen",
        parse_params: Optional[
            Callable[[SessionOpenRequest, "StreamingVisualGen"], "VisualGenParams"]
        ] = None,
        max_variable_input_bytes: int = SESSION_MAX_MESSAGE_BYTES,
        send_timeout_s: float = _DEFAULT_SEND_TIMEOUT_S,
        open_timeout_s: float = _DEFAULT_OPEN_TIMEOUT_S,
        close_timeout_s: float = _DEFAULT_CLOSE_TIMEOUT_S,
    ) -> None:
        """Set the engine and the limits for one WebSocket connection.

        Args:
            generator: Streaming engine that owns the model.
            parse_params: Optional converter for the initial request.
            max_variable_input_bytes: Total size limit for variable-length inputs per submit.
            send_timeout_s: Deadline for each socket write in seconds.
            open_timeout_s: Deadline for the first message in seconds.
            close_timeout_s: Deadline for the worker to confirm closure in seconds.
        """
        self._open_timeout_s = open_timeout_s
        self._close_timeout_s = close_timeout_s
        self._closing_tasks: set[asyncio.Task[str | None]] = set()
        self._send_timeout_s = send_timeout_s
        self._generator = generator
        self._parse_params = parse_params or parse_visual_gen_params
        self._max_variable_input_bytes = max_variable_input_bytes

    async def handle(self, websocket: WebSocket) -> None:
        """Serve one connection. Clients wait for opened and for each submit reply."""
        from tensorrt_llm.visual_gen.session import SessionInput
        from tensorrt_llm.visual_gen.session_errors import (
            EngineBusy,
            SessionEnded,
            SessionLeaseExpired,
            SessionQueueFull,
        )

        await websocket.accept()

        send_lock = asyncio.Lock()
        ws_closing = False
        ws_close_sent = False
        terminal_owner: Optional[str] = None
        session: Optional["VisualGenSession"] = None
        close_task: Optional[asyncio.Task[str | None]] = None
        close_deadline: float | None = None

        def _claim_terminal(owner: str) -> bool:
            nonlocal terminal_owner
            if terminal_owner is not None:
                return False
            terminal_owner = owner
            return True

        def _start_engine_close() -> Optional[asyncio.Task[str | None]]:
            nonlocal close_task
            if session is None:
                return None
            if close_task is None:
                target = session

                async def _do_close() -> str | None:
                    try:
                        await target.close_async()
                        # SDK cleanup absorbs worker failure. The wire reply requires confirmation.
                        if target._channel.failure is not None:
                            return "The worker stopped before it confirmed session closure."
                        return None
                    except Exception:
                        logger.error(
                            f"Failed while closing VisualGen streaming session {target.request_id}:\n"
                            f"{traceback.format_exc()}"
                        )
                        return "The engine failed to close the session."

                # Cleanup can outlive the WebSocket after a timeout.
                close_task = asyncio.create_task(_do_close())
                self._closing_tasks.add(close_task)
                close_task.add_done_callback(self._closing_tasks.discard)
            return close_task

        async def _await_engine_close(reply_ready: asyncio.Event | None = None) -> str | None:
            nonlocal close_deadline
            if session is None:
                return None
            loop = asyncio.get_running_loop()
            if close_deadline is None:
                close_deadline = loop.time() + self._close_timeout_s
            # A complete submit can still await admission when the last step ends.
            # Share one deadline with worker cleanup, including the final join.
            try:
                if reply_ready is not None and not reply_ready.is_set():
                    await asyncio.wait_for(reply_ready.wait(), close_deadline - loop.time())
                task = _start_engine_close()
                assert task is not None
                return await asyncio.wait_for(asyncio.shield(task), close_deadline - loop.time())
            except asyncio.TimeoutError:
                waiting_for = "a submit reply" if close_task is None else "closure"
                _start_engine_close()
                return f"Timed out waiting for {waiting_for}. The engine may still be busy."

        async def _close_socket(code: int) -> None:
            try:
                await asyncio.wait_for(websocket.close(code=code), min(self._send_timeout_s, 5.0))
            except (asyncio.TimeoutError, WebSocketDisconnect, OSError, RuntimeError):
                # The peer can stop reading before it receives the close frame.
                pass

        async def _write(send: Awaitable[None]) -> None:
            nonlocal ws_closing, ws_close_sent
            try:
                await asyncio.wait_for(send, self._send_timeout_s)
            except asyncio.TimeoutError as exc:
                # A partial result cannot accept a terminal JSON message. Hold
                # the writer lock until the close attempt finishes.
                ws_closing = True
                _start_engine_close()
                try:
                    await _close_socket(WS_CLOSE_INTERNAL_ERROR)
                finally:
                    ws_close_sent = True
                raise WebSocketDisconnect(code=WS_CLOSE_INTERNAL_ERROR) from exc

        async def _send_json(payload: Dict[str, Any]) -> None:
            await _write(websocket.send_text(json.dumps(payload, allow_nan=False)))

        async def _write_terminal(payload: dict[str, Any], close_code: int) -> None:
            nonlocal ws_closing, ws_close_sent
            async with send_lock:
                if ws_closing:
                    return
                ws_closing = True
                try:
                    await _send_json(payload)
                    await _close_socket(close_code)
                except (WebSocketDisconnect, OSError, RuntimeError):
                    # The peer can disconnect before it reads the terminal message.
                    pass
                finally:
                    ws_close_sent = True

        async def _write_error_and_close(
            code: SessionErrorCode, message: str, close_code: int
        ) -> None:
            error = SessionErrorResponse(code=code, message=message)
            await _write_terminal(error.model_dump(), close_code)

        async def _confirm_engine_close(reply_ready: asyncio.Event | None = None) -> bool:
            error = await _await_engine_close(reply_ready)
            if error is None:
                return True
            await _write_error_and_close("internal", error, WS_CLOSE_INTERNAL_ERROR)
            return False

        # ---- Stage 1: wait for the initial ``open`` message
        try:
            try:
                raw_open = await asyncio.wait_for(
                    _receive_text_frame(websocket), timeout=self._open_timeout_s
                )
            except asyncio.TimeoutError as exc:
                raise _ProtocolError("timed out waiting for the initial 'open' message") from exc
            open_obj = _parse_json_object(raw_open)
            if open_obj["type"] != "open":
                raise _ProtocolError(
                    f"expected 'open' as the first message, got {open_obj['type']!r}"
                )
            open_req = SessionOpenRequest.model_validate(open_obj)
            open_prompt = open_req.prompt
            params = self._parse_params(open_req, self._generator)
            # Release handshake payloads early so large inline media are not
            # retained for the lifetime of a long streaming session.
            del raw_open, open_obj, open_req
        except WebSocketDisconnect:
            return
        except ValidationError as exc:
            await _write_error_and_close(
                "invalid_request", _format_validation_error(exc), WS_CLOSE_POLICY_VIOLATION
            )
            return
        except (_ProtocolError, ValueError) as exc:
            await _write_error_and_close("invalid_request", str(exc), WS_CLOSE_POLICY_VIOLATION)
            return

        # ---- Stage 2: open the engine session (cancel open if client disconnects)
        async def _open_session(open_params: VisualGenParams) -> None:
            nonlocal session
            # Take ownership before watcher cleanup can interrupt the handler.
            session = await self._generator.open_session_async(open_prompt, open_params)

        async def _watch_pre_open_socket() -> None:
            frame = await websocket.receive()
            if frame.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect(code=frame.get("code", WS_CLOSE_NORMAL))
            # Cancelling an open can leave the worker busy. Only an established
            # session can confirm release with a 'closed' reply.
            raise _ProtocolError("wait for 'opened' before sending another command")

        try:
            open_task = asyncio.create_task(_open_session(params))
            pre_open_watch = asyncio.create_task(_watch_pre_open_socket())
            try:
                done_set, _ = await asyncio.wait(
                    {open_task, pre_open_watch}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                for task in (open_task, pre_open_watch):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(open_task, pre_open_watch, return_exceptions=True)
                del params

            if pre_open_watch in done_set:
                pre_open_watch.result()
            open_task.result()
            assert session is not None
            capabilities = session.capabilities
            device_streams = [
                stream.name for stream in capabilities.streams if stream.placement != "host"
            ]
            if device_streams:
                raise _ProtocolError(
                    f"streams {device_streams} use non-host placement; "
                    "/v1/sessions only serves host-placed streams"
                )
            for spec in capabilities.inputs:
                if spec.type == "tensor" and _tensor_size(spec) > SESSION_MAX_MESSAGE_BYTES:
                    raise _ProtocolError(f"input {spec.name!r} exceeds the WebSocket message limit")
                if spec.policy == "live" and not _is_json_expressible(spec.default):
                    raise _ProtocolError(f"live input {spec.name!r} requires a JSON default")

            try:
                opened_payload = SessionOpenedResponse(
                    type="opened",
                    session_id=session.request_id,
                    capabilities=_capability_payload(capabilities),
                ).model_dump(exclude_unset=True)
                async with send_lock:
                    await _send_json(opened_payload)
            except (WebSocketDisconnect, asyncio.CancelledError):
                raise
            except Exception as exc:
                logger.error(
                    f"Unexpected error serializing/sending opened payload:\n"
                    f"{traceback.format_exc()}"
                )
                await _await_engine_close()
                await _write_error_and_close("internal", str(exc), WS_CLOSE_INTERNAL_ERROR)
                return
        except WebSocketDisconnect:
            await _await_engine_close()
            return
        except EngineBusy as exc:
            await _await_engine_close()
            await _write_error_and_close(
                "unavailable",
                str(exc) or "a session is already open",
                WS_CLOSE_TRY_AGAIN_LATER,
            )
            return
        except SessionEnded as exc:
            await _await_engine_close()
            await _write_error_and_close(
                "unavailable",
                str(exc) or "engine is shutting down",
                WS_CLOSE_GOING_AWAY,
            )
            return
        except MemoryError as exc:
            await _await_engine_close()
            await _write_error_and_close(
                "capacity",
                str(exc) or "session exceeds deployment capacity",
                WS_CLOSE_TRY_AGAIN_LATER,
            )
            return
        except (_ProtocolError, ValueError) as exc:
            await _await_engine_close()
            await _write_error_and_close("invalid_request", str(exc), WS_CLOSE_POLICY_VIOLATION)
            return
        except asyncio.CancelledError:
            if session is not None:
                await asyncio.shield(_await_engine_close())
            raise
        except Exception as exc:
            logger.error(
                f"Unexpected error opening VisualGen streaming session:\n{traceback.format_exc()}"
            )
            await _await_engine_close()
            await _write_error_and_close("internal", str(exc), WS_CLOSE_INTERNAL_ERROR)
            return

        # ---- Stage 3: dual-task pump (recv/submit + send/results)
        try:
            has_queued_inputs = bool(capabilities.queue_inputs)
            queued_admitted = 0
            admitted_cond = asyncio.Condition()
            result_send_idle = asyncio.Event()
            result_send_idle.set()
            submit_reply_ready = asyncio.Event()
            submit_reply_ready.set()
            stop_sending = asyncio.Event()
            stop_reading = asyncio.Event()
            active_read_task: Optional[asyncio.Task[Any]] = None

            async def _wake_admitted() -> None:
                async with admitted_cond:
                    admitted_cond.notify_all()

            def _cancel_active_read() -> None:
                if active_read_task is not None and not active_read_task.done():
                    active_read_task.cancel()

            async def _read_cancellable(coro: Any, *, hold_done_on_complete: bool = False) -> Any:
                nonlocal active_read_task
                if stop_reading.is_set():
                    coro.close()
                    raise asyncio.CancelledError

                async def _run_read() -> Any:
                    value = await coro
                    # Clear submit_reply_ready synchronously before the task
                    # completes so _finish_with_done() cannot slip past the
                    # barrier between read completion and _recv_loop resumption.
                    if hold_done_on_complete:
                        submit_reply_ready.clear()
                    return value

                task = asyncio.create_task(_run_read())
                active_read_task = task
                try:
                    return await task
                finally:
                    coro.close()
                    if active_read_task is task:
                        active_read_task = None

            async def _send_submit_reply(payload: dict[str, Any]) -> None:
                async with send_lock:
                    # The lock orders this write before the terminal. Socket writes
                    # have their own timeout and need not delay worker cleanup.
                    submit_reply_ready.set()
                    if not ws_closing:
                        await _send_json(payload)

            async def _send_rejected(reason: SessionRejectedReason, message: str) -> None:
                payload = SessionRejectedResponse(reason=reason, message=message).model_dump()
                await _send_submit_reply(payload)

            def _decode_inputs(
                submit_req: SessionSubmitRequest,
                specs: List[Optional[SessionInputSpec]],
                binary_payloads: Dict[int, bytes],
            ) -> List[SessionInput]:
                session_inputs: List[SessionInput] = []
                for idx, entry in enumerate(submit_req.inputs):
                    spec = specs[idx]
                    assert spec is not None
                    if entry.bytes is not None:
                        raw = binary_payloads.pop(idx)
                        if spec.type == "tensor":
                            value: SessionInputValue = _bytes_to_host_tensor(raw, spec)
                        else:
                            value = raw
                    else:
                        value = entry.value
                    try:
                        session_inputs.append(SessionInput(spec, value))
                    except ValueError as exc:
                        raise _InvalidSubmit(str(exc)) from exc
                return session_inputs

            async def _recv_loop() -> None:
                nonlocal queued_admitted
                try:
                    while not stop_reading.is_set():
                        try:
                            raw_text = await _read_cancellable(
                                _receive_text_frame(websocket),
                                hold_done_on_complete=True,
                            )
                        except asyncio.CancelledError:
                            if stop_reading.is_set():
                                return
                            raise

                        try:
                            msg_obj = _parse_json_object(raw_text)
                            msg_type = msg_obj["type"]

                            if msg_type == "open":
                                raise _ProtocolError("session is already open")

                            if msg_type == "close":
                                try:
                                    SessionCloseRequest.model_validate(msg_obj)
                                except ValidationError as exc:
                                    raise _ProtocolError(_format_validation_error(exc)) from exc
                                submit_reply_ready.set()
                                if not _claim_terminal("client_close"):
                                    return
                                stop_sending.set()
                                await _wake_admitted()
                                await result_send_idle.wait()
                                if await _confirm_engine_close():
                                    await _write_terminal(
                                        SessionClosedResponse().model_dump(), WS_CLOSE_NORMAL
                                    )
                                return

                            if msg_type != "submit":
                                raise _ProtocolError(f"unknown message type {msg_type!r}")

                            try:
                                submit_req = SessionSubmitRequest.model_validate(msg_obj)
                            except ValidationError as exc:
                                raise _ProtocolError(_format_validation_error(exc)) from exc

                            metadata_error, specs, has_queued_in_submit = (
                                _prevalidate_submit_metadata(
                                    submit_req,
                                    capabilities,
                                    self._max_variable_input_bytes,
                                )
                            )
                        except BaseException:
                            submit_reply_ready.set()
                            raise

                        binary_indices = [
                            idx
                            for idx, entry in enumerate(submit_req.inputs)
                            if entry.bytes is not None
                        ]
                        binary_payloads: Dict[int, bytes] = {}
                        frame_error: Optional[str] = metadata_error
                        if binary_indices:
                            # More binary frames still need to arrive; allow ``done``
                            # to cancel an incomplete upload until the final binary
                            # frame completes (which re-clears submit_reply_ready).
                            submit_reply_ready.set()
                            last_binary_idx = binary_indices[-1]
                            try:
                                for idx in binary_indices:
                                    entry = submit_req.inputs[idx]
                                    assert entry.bytes is not None
                                    raw_bytes = await _read_cancellable(
                                        _receive_binary_frame(websocket),
                                        hold_done_on_complete=(idx == last_binary_idx),
                                    )
                                    if frame_error is not None:
                                        del raw_bytes
                                        continue
                                    if len(raw_bytes) != entry.bytes:
                                        frame_error = (
                                            f"input {entry.name!r}: announced {entry.bytes} bytes, "
                                            f"received {len(raw_bytes)}"
                                        )
                                        binary_payloads.clear()
                                        del raw_bytes
                                        continue
                                    binary_payloads[idx] = raw_bytes
                                    del raw_bytes
                            except asyncio.CancelledError:
                                submit_reply_ready.set()
                                if stop_reading.is_set():
                                    return
                                raise
                            except Exception:
                                submit_reply_ready.set()
                                raise
                        try:
                            if frame_error is not None:
                                await _send_rejected("invalid", frame_error)
                                continue

                            try:
                                session_inputs = _decode_inputs(submit_req, specs, binary_payloads)
                            except _InvalidSubmit as exc:
                                await _send_rejected("invalid", str(exc))
                                continue

                            try:
                                advance_index = await session.submit_async(*session_inputs)
                            except SessionQueueFull as exc:
                                await _send_rejected("queue_full", str(exc) or "input queue full")
                                continue
                            except ValueError as exc:
                                await _send_rejected("invalid", str(exc))
                                continue
                            except SessionEnded as exc:
                                await _send_rejected("ended", str(exc) or "session has ended")
                                if stop_reading.is_set():
                                    return
                                continue
                            finally:
                                del session_inputs

                            admitted_payload = SessionAdmittedResponse(
                                advance_index=advance_index
                            ).model_dump()
                            await _send_submit_reply(admitted_payload)
                            if has_queued_in_submit:
                                async with admitted_cond:
                                    queued_admitted = max(queued_admitted, advance_index + 1)
                                    admitted_cond.notify_all()
                        finally:
                            binary_payloads.clear()
                            del submit_req, raw_text, msg_obj
                            submit_reply_ready.set()

                except WebSocketDisconnect:
                    if _claim_terminal("client_disconnect"):
                        stop_sending.set()
                        await _wake_admitted()
                        _start_engine_close()
                except (_ProtocolError, ValidationError) as exc:
                    message = (
                        _format_validation_error(exc)
                        if isinstance(exc, ValidationError)
                        else str(exc)
                    )
                    if _claim_terminal("client_error"):
                        stop_sending.set()
                        await _wake_admitted()
                        await result_send_idle.wait()
                        await _await_engine_close()
                        await _write_error_and_close(
                            "invalid_request", message, WS_CLOSE_POLICY_VIOLATION
                        )
                except asyncio.CancelledError:
                    if stop_reading.is_set():
                        return
                    raise
                except Exception as exc:
                    if stop_reading.is_set() or ws_closing:
                        return
                    logger.error(
                        f"Session {session.request_id}: unexpected error in receive task:\n{traceback.format_exc()}"
                    )
                    if _claim_terminal("internal_error"):
                        stop_sending.set()
                        await _wake_admitted()
                        await result_send_idle.wait()
                        await _await_engine_close()
                        await _write_error_and_close("internal", str(exc), WS_CLOSE_INTERNAL_ERROR)
                finally:
                    submit_reply_ready.set()

            def _copy_result(result: SessionResult) -> tuple[Dict[str, Any], List[bytes]]:
                outputs = result.outputs
                stream_metas: List[SessionResultStreamMeta] = []
                binary_frames: List[bytes] = []
                for stream_spec in capabilities.streams:
                    if stream_spec.name not in outputs:
                        continue
                    tensor = outputs[stream_spec.name]
                    start, count = result.position[stream_spec.name]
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

                # Re-check lease right after copying from shared memory so
                # torn reads never reach the wire.
                _ = result.outputs
                header = SessionResultHeader(
                    sequence=result.sequence,
                    advance_index=result.advance_index,
                    streams=stream_metas,
                ).model_dump()
                return header, binary_frames

            async def _send_result(header: dict[str, Any], frames: list[bytes]) -> None:
                async with send_lock:
                    if ws_closing:
                        return
                    await _send_json(header)
                    for frame in frames:
                        await _write(websocket.send_bytes(frame))

            async def _send_loop() -> None:
                last_sequence = -1
                first_lost: int | None = None

                async def _finish_with_done(sequence: int, error: Optional[str]) -> None:
                    if not _claim_terminal("worker_done"):
                        return
                    stop_reading.set()
                    _cancel_active_read()
                    if not await _confirm_engine_close(submit_reply_ready):
                        return
                    if first_lost is not None:
                        lost = f"result sequence {first_lost} expired before delivery"
                        error = f"{error}. {lost}" if error else lost
                    terminal = SessionDoneResponse(sequence=sequence, error=error)
                    await _write_terminal(terminal.model_dump(), WS_CLOSE_NORMAL)

                try:
                    async with session.results() as results_iter:
                        while not stop_sending.is_set():
                            try:
                                result = await results_iter.__anext__()
                            except StopAsyncIteration:
                                await _finish_with_done(last_sequence + 1, None)
                                return

                            if result.done:
                                await _finish_with_done(result.sequence, result.error)
                                return

                            if stop_sending.is_set():
                                return

                            last_sequence = result.sequence
                            try:
                                header, binary_frames = _copy_result(result)
                            except SessionLeaseExpired:
                                # The engine reports its reason in the terminal result.
                                if first_lost is None:
                                    first_lost = result.sequence
                                continue

                            # Ordering invariant: ``admitted(N)`` precedes ``result(N)``
                            # on the wire for queued-input sessions. Initial results carry
                            # ``advance_index=None`` and are not gated on any submit.
                            if (
                                has_queued_inputs
                                and result.advance_index is not None
                                and result.advance_index >= 0
                            ):
                                async with admitted_cond:
                                    await admitted_cond.wait_for(
                                        lambda: (
                                            stop_sending.is_set()
                                            or queued_admitted > result.advance_index
                                        )
                                    )
                                if stop_sending.is_set():
                                    return

                            result_send_idle.clear()
                            try:
                                await _send_result(header, binary_frames)
                            finally:
                                del binary_frames
                                result_send_idle.set()
                except WebSocketDisconnect:
                    if _claim_terminal("client_disconnect"):
                        stop_reading.set()
                        _cancel_active_read()
                        _start_engine_close()
                except SessionEnded as exc:
                    if _claim_terminal("worker_ended"):
                        stop_reading.set()
                        _cancel_active_read()
                        if not await _confirm_engine_close(submit_reply_ready):
                            return
                        await _write_error_and_close(
                            "unavailable", str(exc) or "session ended", WS_CLOSE_GOING_AWAY
                        )
                except asyncio.CancelledError:
                    if stop_sending.is_set():
                        return
                    raise
                except Exception as exc:
                    logger.error(
                        f"Session {session.request_id}: unexpected error in send task:\n{traceback.format_exc()}"
                    )
                    if _claim_terminal("worker_error"):
                        stop_reading.set()
                        _cancel_active_read()
                        if not await _confirm_engine_close(submit_reply_ready):
                            return
                        await _write_error_and_close("internal", str(exc), WS_CLOSE_INTERNAL_ERROR)

            recv_task = asyncio.create_task(_recv_loop())
            send_task = asyncio.create_task(_send_loop())
            try:
                # If the client disconnects abruptly while send_task is stuck
                # writing to a dead socket, cancel send_task once recv_task exits
                # with client_disconnect.
                done, pending = await asyncio.wait(
                    {recv_task, send_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if ws_close_sent or terminal_owner == "client_disconnect":
                    for task in pending:
                        task.cancel()
                if pending:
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
            await _await_engine_close()
