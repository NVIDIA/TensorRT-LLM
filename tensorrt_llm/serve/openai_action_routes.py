# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Action policy routes of the VisualGen server, ``/v1/actions/*``, mountable on its app.

A session is a REST resource, as a video job is on ``/v1/videos/{video_id}``: a client
opens a session of the served action policy with its settings, posts steps to it, and
deletes it when the episode ends.

* ``GET /v1/actions/metadata``: what a session observes and returns, the defaults and
  parameters it can set, and the session limits.
* ``POST /v1/actions/sessions``: opens a session (``VisualGen.open_action_session_async``)
  and answers 201 with it.
* ``POST /v1/actions/sessions/{session_id}/steps``: runs one step
  (``VisualGen.generate_async``) and answers with its action chunk, the predicted video
  when the step asked for it, the model's extras and the timings.
* ``GET /v1/actions/sessions/{session_id}``: the session.
* ``DELETE /v1/actions/sessions/{session_id}``: ends the session
  (``VisualGen.close_action_session_async``) and answers 204.

The server keeps at most ``ActionPolicySpec.max_sessions`` sessions open, and opening one
more answers 429. A session that goes ``session_idle_timeout_s`` without a step is ended
as a deleted one is, after which its id answers 404 like an id that was never opened.
A session runs one step at a time, and a step that overlaps a running one answers 409.

The routes serve any pipeline that declares an ``ActionPolicySpec`` and hold no per-model
code. A step maps onto ``VisualGen.generate_async`` exactly as an offline step does (see
``tensorrt_llm/_torch/visual_gen/action_policy.py``), and nothing goes through media
storage.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
import traceback
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ValidationError

from tensorrt_llm.logger import logger
from tensorrt_llm.serve._visual_gen_errors import render_visual_gen_validation_error
from tensorrt_llm.serve.openai_protocol import (
    ActionMetadataResponse,
    ActionParameterInfo,
    ActionSession,
    ActionSessionCreateRequest,
    ActionSessionLimits,
    ActionSessionMeta,
    ActionStepRequest,
    ActionStepResponse,
)
from tensorrt_llm.serve.visual_gen_action_utils import (
    MSGPACK_MEDIA_TYPE,
    decode_observation_arrays,
    encode_action_body,
    is_msgpack,
    split_action_inputs,
    to_host_arrays,
    unpack_msgpack,
    wants_msgpack_response,
)
from tensorrt_llm.serve.visual_gen_metrics import (
    VISUAL_GEN_GENERATION_TIMING,
    build_visual_gen_server_timings,
    build_visual_gen_timing_headers,
)

if TYPE_CHECKING:
    # Type-only: the serve process imports the visual_gen runtime only for a
    # VisualGen server.
    from tensorrt_llm._torch.visual_gen.action_policy import ActionPolicySpec
    from tensorrt_llm._utils import AdjustedSteadyClock
    from tensorrt_llm.visual_gen.output import VisualGenOutput
    from tensorrt_llm.visual_gen.params import VisualGenParams
    from tensorrt_llm.visual_gen.visual_gen import VisualGen

__all__ = [
    "ACTION_METADATA_PATH",
    "ACTION_SESSIONS_PATH",
    "ACTION_SESSION_PATH",
    "ACTION_STEPS_PATH",
    "attach_action_routes",
]

ACTION_METADATA_PATH = "/v1/actions/metadata"
ACTION_SESSIONS_PATH = "/v1/actions/sessions"
ACTION_SESSION_PATH = "/v1/actions/sessions/{session_id}"
ACTION_STEPS_PATH = "/v1/actions/sessions/{session_id}/steps"

_NOT_AN_ACTION_POLICY = (
    "The loaded model is not an action policy: /v1/actions/* serves pipelines that "
    "declare an action_policy_spec."
)
_JSON_MEDIA_TYPE = "application/json"
# These routes reject extra_params, so a 422 for an unknown field points to where the
# keys their schemas do not name belong.
_SESSION_FIELD_HINT = "Send the session's parameters in 'settings'."
_STEP_FIELD_HINT = (
    "Send observation keys in 'observation' and this step's parameters in 'parameters'."
)
# The extra parameter that names a step's session; the server sets it from the path.
_SESSION_ID_KEY = "session_id"
# Observation keys a step carries; a session's settings cannot hold them.
_OBSERVATION_KEYS = ("images", "state")


def _monotonic() -> float:
    """Clock of the session idle timeouts; replaced in tests."""
    return time.monotonic()


@dataclass
class _Session:
    """An open session: its settings, its declaration and its idle clock."""

    id: str
    created_at: float  # Unix time
    settings: dict[str, Any]  # as answered: the request's settings with the seed resolved
    fields: dict[str, Any]  # VisualGenParams fields of the settings
    extra_params: dict[str, Any]  # extra parameters of the settings
    spec: ActionPolicySpec
    last_active: float  # _monotonic() of the open, or of the latest step's start or end
    steps: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _timings_ms(server_timings: Mapping[str, float]) -> dict[str, float]:
    """Response ``timings``: the server timings in ms, the engine's time as ``policy_ms``."""
    return {
        ("policy_ms" if name == VISUAL_GEN_GENERATION_TIMING else f"{name}_ms"): seconds * 1e3
        for name, seconds in server_timings.items()
    }


def _jsonable(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_jsonable(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _jsonable(item) for key, item in value.items())
    return False


def _is_parameter(key: str) -> bool:
    """Whether an extra parameter is one a session or a step sets, not an observation key."""
    return key != _SESSION_ID_KEY and key not in _OBSERVATION_KEYS


def _policy_defaults(
    default_generation_params: Mapping[str, Any], extra_param_specs: Mapping[str, Any]
) -> dict[str, Any]:
    """Values a session uses for the parameters it leaves out, as far as JSON can show them."""
    defaults = dict(default_generation_params)
    defaults.update(
        {key: spec.default for key, spec in extra_param_specs.items() if _is_parameter(key)}
    )
    return {key: value for key, value in defaults.items() if value is not None and _jsonable(value)}


def _policy_parameters(extra_param_specs: Mapping[str, Any]) -> dict[str, ActionParameterInfo]:
    """The model-specific parameters a session or a step can set, by name."""
    return {
        key: ActionParameterInfo(
            type=spec.type,
            default=spec.default if _jsonable(spec.default) else None,
            description=spec.description,
        )
        for key, spec in extra_param_specs.items()
        if _is_parameter(key)
    }


def _session_meta(spec: ActionPolicySpec) -> ActionSessionMeta:
    return ActionSessionMeta(
        policy_family=spec.policy_family,
        cameras=list(spec.camera_keys),
        state_dim=spec.state_dim,
        state_layout=spec.state_layout,
        action_horizon=spec.action_horizon,
        action_dim=spec.action_dim,
        action_layout=spec.action_layout,
        predicted_video=spec.predicted_video,
    )


def _step_arrays(output: VisualGenOutput, spec: ActionPolicySpec) -> tuple[Any, Any]:
    """A step's action rows ``[rows, action_dim]`` and predicted video ``[T, H, W, 3]``.

    Either is ``None`` when the pipeline returned none, but a policy that declares
    actions must return them.
    """
    actions = None
    if output.action is not None:
        actions = np.asarray(to_host_arrays(output.action), dtype=np.float32)
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        if actions.ndim != 2 or 0 in actions.shape:
            raise RuntimeError(
                f"the pipeline returned actions of shape {list(np.shape(output.action))}; "
                "expected [rows, action_dim] or [1, rows, action_dim]"
            )
    elif spec.action_dim is not None:
        raise RuntimeError("the pipeline returned no action")
    video = None
    if output.video is not None:
        video = to_host_arrays(output.video)
        if video.ndim == 5 and video.shape[0] == 1:
            video = video[0]
    return actions, video


def _model_body(model: BaseModel) -> dict[str, Any]:
    """A response model as a dict, without the optional fields it leaves unset."""
    body = model.model_dump()
    for key in ("action", "video", "extras", "timings"):
        if key in body and body[key] is None:
            del body[key]
    return body


class _ActionRoutes:
    """Handlers of the action routes for one VisualGen generator, and its open sessions.

    Args:
        generator: The served ``VisualGen``.
        model: The served model name.
        clock: The server's steady clock, which stamps ``request.state.server_arrival_time``.
        create_error_response: The server's error-envelope factory, called by keyword.
    """

    def __init__(
        self,
        *,
        generator: VisualGen,
        model: str,
        clock: AdjustedSteadyClock,
        create_error_response: Callable[..., Response],
    ) -> None:
        self._generator = generator
        self._model = model
        self._clock = clock
        self._create_error_response = create_error_response
        self._sessions: dict[str, _Session] = {}
        # Opens waiting on the workers; each holds a place under max_sessions.
        self._opening = 0
        # Closes of timed-out sessions, held until they finish.
        self._closing: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ helpers

    def _action_policy_spec(self) -> ActionPolicySpec | None:
        """The served pipeline's action policy declaration, from the READY handshake."""
        executor = getattr(self._generator, "executor", None)
        return getattr(executor, "action_policy_spec", None)

    def _error(self, message: str, err_type: str, status: HTTPStatus) -> Response:
        return self._create_error_response(message=message, err_type=err_type, status_code=status)

    def _not_an_action_policy(self) -> Response:
        return self._error(_NOT_AN_ACTION_POLICY, "NotImplementedError", HTTPStatus.NOT_IMPLEMENTED)

    def _session_not_found(self, session_id: str) -> Response:
        return self._error(
            f"Action session {session_id} not found: it was never opened, was deleted, or "
            "timed out.",
            "NotFoundError",
            HTTPStatus.NOT_FOUND,
        )

    def _expire_idle_sessions(self, spec: ActionPolicySpec) -> None:
        """End the sessions idle past the timeout; their pipeline state is freed in the background.

        Runs at the start of every route, so a session times out by the next request
        that reaches the server.
        """
        now = _monotonic()
        expired = [
            session
            for session in self._sessions.values()
            if not session.lock.locked() and now - session.last_active > spec.session_idle_timeout_s
        ]
        for session in expired:
            del self._sessions[session.id]
            logger.info(
                f"Action session {session.id} timed out after "
                f"{spec.session_idle_timeout_s:g} s without a step"
            )
            task = asyncio.get_running_loop().create_task(self._close_in_pipeline(session.id))
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)

    async def _close_in_pipeline(self, session_id: str) -> None:
        """Free a timed-out session's pipeline state; nobody waits, so a failure is logged."""
        try:
            await self._generator.close_action_session_async(session_id).aresult()
        except Exception as exc:
            logger.error(f"Closing action session {session_id} failed: {exc}")

    def _session_body(self, session: _Session) -> dict[str, Any]:
        timeout = session.spec.session_idle_timeout_s
        running = session.lock.locked()
        idle = 0.0 if running else _monotonic() - session.last_active
        return ActionSession(
            id=session.id,
            model=self._model,
            created_at=int(session.created_at),
            status="running" if running else "idle",
            steps=session.steps,
            idle_timeout_s=timeout,
            expires_at=int(time.time() + max(0.0, timeout - idle)),
            settings=session.settings,
            meta=_session_meta(session.spec),
        ).model_dump()

    @staticmethod
    async def _decode_body(raw_request: Request, route: str) -> Any:
        """A JSON or msgpack request body as Python values; msgpack arrays become numpy."""
        content_type = raw_request.headers.get("content-type", "")
        if "multipart/form-data" in content_type.lower():
            raise ValueError(f"{route} takes a JSON or msgpack body, not multipart/form-data")
        body = await raw_request.body()
        if not body:
            return {}
        decode = unpack_msgpack if is_msgpack(content_type) else json.loads
        # Decoded off the event loop: an observation of frame stacks is megabytes.
        return await asyncio.to_thread(decode, body)

    # ------------------------------------------------------------------ routes

    async def metadata(self) -> Response:
        """What a session of the served policy observes and returns, and the session limits.

        ``GET /v1/actions/metadata``, answered from the pipeline's declaration.
        """
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions(spec)
        executor = self._generator.executor
        response = ActionMetadataResponse(
            model=self._model,
            meta=_session_meta(spec),
            defaults=_policy_defaults(
                executor.default_generation_params, executor.extra_param_specs
            ),
            parameters=_policy_parameters(executor.extra_param_specs),
            sessions=ActionSessionLimits(
                max_sessions=spec.max_sessions,
                idle_timeout_s=spec.session_idle_timeout_s,
                open_sessions=len(self._sessions),
            ),
        )
        return JSONResponse(content=response.model_dump())

    def _session_params(self, request: ActionSessionCreateRequest) -> tuple[dict, dict, Any]:
        """The ``VisualGenParams`` fields, extra parameters and params of a session's settings."""
        from tensorrt_llm.visual_gen.params import VisualGenParams

        for key in (_SESSION_ID_KEY, *_OBSERVATION_KEYS):
            if key in request.settings:
                where = (
                    "the server names the session of each step"
                    if key == _SESSION_ID_KEY
                    else "send it in each step's observation"
                )
                raise ValueError(f"'{key}' is not a session setting: {where}")
        fields, extra_params = split_action_inputs({}, request.settings)
        params = VisualGenParams(**fields, extra_params=extra_params or None)
        # Drawn here, not in the engine, so the session reports the seed its episode uses.
        if params.seed is None:
            params.seed = secrets.randbits(63)
            fields["seed"] = params.seed
        return fields, extra_params, params

    async def create_session(self, raw_request: Request) -> Response:
        """Open a session with its settings.

        ``POST /v1/actions/sessions``. The body is JSON or msgpack. The settings are
        checked as a step's parameters are, then the pipeline opens the session. Answers
        201 with the session, or 429 while ``max_sessions`` sessions are open.
        """
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions(spec)
        try:
            try:
                request = ActionSessionCreateRequest.model_validate(
                    await self._decode_body(raw_request, ACTION_SESSIONS_PATH)
                )
                if request.model is not None and request.model != self._model:
                    logger.warning(
                        f"Action session request names model {request.model!r}; "
                        f"serving {self._model!r}."
                    )
                fields, extra_params, params = self._session_params(request)
                if len(self._sessions) + self._opening >= spec.max_sessions:
                    return self._error(
                        f"{spec.max_sessions} action sessions are open, the most this server "
                        "keeps: delete one, or retry after one times out.",
                        "RateLimitError",
                        HTTPStatus.TOO_MANY_REQUESTS,
                    )
                session_id = f"as_{uuid.uuid4().hex}"
                self._opening += 1
                try:
                    handle = self._generator.open_action_session_async(session_id, params)
                    session_spec = await handle.aresult()
                finally:
                    self._opening -= 1
            except ValidationError as exc:
                return render_visual_gen_validation_error(
                    exc, self._create_error_response, unknown_field_hint=_SESSION_FIELD_HINT
                )
            except ValueError as exc:
                logger.error(f"Action session request error: {exc}")
                return self._error(str(exc), "BadRequestError", HTTPStatus.BAD_REQUEST)
            except MemoryError as exc:
                logger.error(f"Action session capacity error: {exc}")
                return self._error(
                    str(exc), "ServiceUnavailableError", HTTPStatus.SERVICE_UNAVAILABLE
                )

            session = _Session(
                id=session_id,
                created_at=time.time(),
                settings={**request.settings, "seed": params.seed},
                fields=fields,
                extra_params=extra_params,
                spec=session_spec,
                last_active=_monotonic(),
            )
            self._sessions[session_id] = session
            logger.info(
                f"Action session {session_id} opened with settings {sorted(session.settings)}"
            )
            return JSONResponse(content=self._session_body(session), status_code=HTTPStatus.CREATED)
        except Exception as exc:
            logger.error(traceback.format_exc())
            return self._error(str(exc), "InternalServerError", HTTPStatus.INTERNAL_SERVER_ERROR)

    async def retrieve_session(self, session_id: str) -> Response:
        """``GET /v1/actions/sessions/{session_id}``: the session, or 404."""
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions(spec)
        session = self._sessions.get(session_id)
        if session is None:
            return self._session_not_found(session_id)
        return JSONResponse(content=self._session_body(session))

    async def delete_session(self, session_id: str) -> Response:
        """End a session and free its pipeline state.

        ``DELETE /v1/actions/sessions/{session_id}``. A running step finishes first.
        Answers 204, or 404 for an id that is not open.
        """
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions(spec)
        session = self._sessions.pop(session_id, None)
        if session is None:
            return self._session_not_found(session_id)
        try:
            # Out of the table first, so no step starts while a running one finishes.
            async with session.lock:
                await self._generator.close_action_session_async(session_id).aresult()
        except Exception as exc:
            logger.error(traceback.format_exc())
            return self._error(
                f"Action session {session_id} was ended, but freeing its state failed: {exc}",
                "InternalServerError",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        logger.info(f"Action session {session_id} deleted after {session.steps} steps")
        return Response(status_code=HTTPStatus.NO_CONTENT)

    @staticmethod
    def _step_inputs(session: _Session, request: ActionStepRequest) -> tuple[str, VisualGenParams]:
        """The prompt and ``VisualGenParams`` of a step: its inputs over the session's settings."""
        from tensorrt_llm.visual_gen.params import VisualGenParams

        observation = decode_observation_arrays(request.observation)
        if _SESSION_ID_KEY in observation or _SESSION_ID_KEY in request.parameters:
            raise ValueError(
                f"'{_SESSION_ID_KEY}' is set by the server: a step belongs to the session in "
                "its path"
            )
        fields, extra_params = split_action_inputs(observation, request.parameters)
        extra_params = {**session.extra_params, **extra_params}
        if session.spec.sessions:
            extra_params[_SESSION_ID_KEY] = session.id
        params = VisualGenParams(**{**session.fields, **fields}, extra_params=extra_params or None)
        return request.task or "", params

    async def step(self, session_id: str, raw_request: Request) -> Response:
        """Run one step of a session.

        ``POST /v1/actions/sessions/{session_id}/steps``. The body is JSON or msgpack;
        the response is msgpack when the request's ``Content-Type`` or ``Accept`` names
        msgpack, JSON otherwise. Errors use the JSON error envelope: 404 for a session
        that is not open, 409 while another step of the session runs.
        """
        request_received = raw_request.state.server_arrival_time
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions(spec)
        session = self._sessions.get(session_id)
        if session is None:
            return self._session_not_found(session_id)
        if session.lock.locked():
            return self._error(
                f"Action session {session_id} is running a step: send the next one after it "
                "returns.",
                "ConflictError",
                HTTPStatus.CONFLICT,
            )
        msgpack_response = wants_msgpack_response(
            raw_request.headers.get("content-type", ""), raw_request.headers.get("accept", "")
        )
        async with session.lock:
            session.last_active = _monotonic()
            try:
                return await self._run_step(
                    session, raw_request, request_received, msgpack_response
                )
            finally:
                session.last_active = _monotonic()

    async def _run_step(
        self,
        session: _Session,
        raw_request: Request,
        request_received: float,
        msgpack_response: bool,
    ) -> Response:
        try:
            # ValueError here is the client's fault and returns 400; anything
            # further down falls through to the outer handler as a 500.
            try:
                request = ActionStepRequest.model_validate(
                    await self._decode_body(raw_request, ACTION_STEPS_PATH)
                )
                # Off the event loop: JSON frame stacks become arrays here.
                prompt, params = await asyncio.to_thread(self._step_inputs, session, request)
                step_id = f"astep_{uuid.uuid4().hex}"
                logger.info(
                    f"Action step {step_id} of {session.id}: prompt={prompt!r}, "
                    f"extra_params={sorted(params.extra_params or {})}"
                )
                handle = await asyncio.to_thread(self._generator.generate_async, prompt, params)
                output = await handle.aresult()
            except ValidationError as exc:
                return render_visual_gen_validation_error(
                    exc, self._create_error_response, unknown_field_hint=_STEP_FIELD_HINT
                )
            except ValueError as exc:
                logger.error(f"Action step error: {exc}")
                return self._error(str(exc), "BadRequestError", HTTPStatus.BAD_REQUEST)
            except MemoryError as exc:
                # A valid request that does not fit this deployment.
                logger.error(f"Action step capacity error: {exc}")
                return self._error(
                    str(exc), "ServiceUnavailableError", HTTPStatus.SERVICE_UNAVAILABLE
                )

            actions, video = _step_arrays(output, session.spec)
            server_timings = build_visual_gen_server_timings(
                output.metrics, total=self._clock.now() - request_received
            )
            body = _model_body(
                ActionStepResponse(
                    id=step_id,
                    session_id=session.id,
                    index=session.steps,
                    model=self._model,
                    action=actions,
                    video=video,
                    extras=to_host_arrays(output.extras) if output.extras else None,
                    timings=_timings_ms(server_timings) if request.return_timing else None,
                )
            )
            session.steps += 1
            # Off the event loop: a predicted video is tens of megabytes.
            content = await asyncio.to_thread(
                encode_action_body,
                body,
                msgpack_body=msgpack_response,
                numpy_arrays=request.output_format != "list",
            )
            return Response(
                content=content,
                media_type=MSGPACK_MEDIA_TYPE if msgpack_response else _JSON_MEDIA_TYPE,
                headers=build_visual_gen_timing_headers(server_timings),
            )
        except Exception as exc:
            logger.error(traceback.format_exc())
            return self._error(str(exc), "InternalServerError", HTTPStatus.INTERNAL_SERVER_ERROR)


def attach_action_routes(
    app: FastAPI,
    *,
    generator: VisualGen,
    model: str,
    clock: AdjustedSteadyClock,
    create_error_response: Callable[..., Response],
) -> None:
    """Mount the action session routes on ``app``.

    Registered with ``add_api_route`` so the app's own route class applies, as it does
    for the other VisualGen routes. A generator whose pipeline declares no action policy
    answers every route with 501.

    Args:
        app: The VisualGen server's app.
        generator: The served ``VisualGen``.
        model: The served model name.
        clock: The server's steady clock, which stamps ``request.state.server_arrival_time``.
        create_error_response: The server's error-envelope factory, called by keyword
            with ``message``, ``err_type`` and ``status_code``.
    """
    routes = _ActionRoutes(
        generator=generator, model=model, clock=clock, create_error_response=create_error_response
    )
    app.add_api_route(ACTION_METADATA_PATH, routes.metadata, methods=["GET"])
    app.add_api_route(ACTION_SESSIONS_PATH, routes.create_session, methods=["POST"])
    app.add_api_route(ACTION_SESSION_PATH, routes.retrieve_session, methods=["GET"])
    app.add_api_route(ACTION_SESSION_PATH, routes.delete_session, methods=["DELETE"])
    app.add_api_route(ACTION_STEPS_PATH, routes.step, methods=["POST"])
