# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authenticated, worker-scoped profile control."""

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from tensorrt_llm.serve._base.routing import make_router
from tensorrt_llm.serve.openai_protocol.control import SwitchProfile
from tensorrt_llm.serve.runtime_control_auth import (
    RuntimeControlReplayCache,
    validate_runtime_control_request,
)

from .serving import ProfileCoordinator


def attach_router(app: FastAPI) -> None:
    worker = getattr(app.state, "ops_serving_worker_profiles", None)
    if worker is None:
        return
    _mount(app, app.state.profile_auth)


def attach_coordinator(app, coordinator, key):
    if not key:
        return
    replay = RuntimeControlReplayCache()

    async def authenticate(request: Request):
        try:
            validate_runtime_control_request(
                key,
                request.method,
                "/switch_worker_profile",
                await request.body(),
                request.headers,
                replay,
            )
        except ValueError as exc:
            raise HTTPException(401, str(exc)) from exc

    app.state.ops_serving_worker_profiles = ProfileCoordinator(coordinator, key)
    _mount(app, authenticate)


def _mount(app, authenticate):
    router = make_router(dependencies=[Depends(authenticate)])

    @router.post("/switch_worker_profile")
    async def switch_worker_profile(command: SwitchProfile, request: Request):
        service = request.app.state.ops_serving_worker_profiles
        try:
            result = await service.switch(command)
        except ValueError as exc:
            info = service.info() if hasattr(service, "info") else {}
            return JSONResponse(dict(info, error=str(exc)), 409)
        return JSONResponse(result, 409 if "error" in result else 200)

    app.include_router(router)
