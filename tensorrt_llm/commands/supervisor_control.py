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

"""Dispatch fenced worker commands from the supervisor that owns the fleet allocation."""

import json
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from tensorrt_llm.executor.standby import STANDBY_ACTIONS
from tensorrt_llm.serve.runtime_control_auth import (
    RuntimeControlReplayCache,
    validate_runtime_control_request,
)
from tensorrt_llm.serve.switch_transaction import (
    InstanceClient,
    InstanceControlError,
    ResourceGroup,
)


def _listen_address(coordinator_url: str, retained: str | None) -> tuple[str, int]:
    if retained:
        previous = urlsplit(f"http://{retained}")
        if not previous.hostname or not previous.port:
            raise ValueError(f"Invalid registered supervisor endpoint {retained!r}")
        return previous.hostname, previous.port

    coordinator = urlsplit(coordinator_url)
    # Bind the interface used to reach the routing owner. UDP connect only selects a route.
    host = coordinator.hostname
    if not host:
        raise ValueError("Coordinator URL must include a hostname")
    errors = []
    for family, kind, proto, _, peer in socket.getaddrinfo(
        host, coordinator.port or 80, type=socket.SOCK_DGRAM
    ):
        try:
            with socket.socket(family, kind, proto) as probe:
                probe.connect(peer)
                return probe.getsockname()[0], 0
        except OSError as exc:
            errors.append(str(exc))
    raise OSError(f"Cannot select a supervisor interface for {host}: {errors}")


@asynccontextmanager
async def worker_control(
    groups: dict[str, ResourceGroup], key: str, coordinator_url: str, address: str | None = None
) -> AsyncIterator[str]:
    """Expose worker lifecycle RPCs for this fleet for the lifetime of its supervisor."""
    endpoints = {
        member.address: (member.control_transport, member.control_address or member.address)
        for group in groups.values()
        for member in group.templates.values()
    }
    worker = InstanceClient(key, endpoints)
    cache = RuntimeControlReplayCache()

    async def dispatch(request: web.Request) -> web.Response:
        body = await request.read()
        try:
            validate_runtime_control_request(
                key, "POST", request.path, body, request.headers, cache
            )
        except ValueError as exc:
            raise web.HTTPUnauthorized(text=str(exc)) from exc
        try:
            command = json.loads(body)
            member, action, params = command["worker"], command["action"], command["params"]
            if not isinstance(member, str) or member not in endpoints:
                raise web.HTTPNotFound(text="Unknown worker")
            if not isinstance(action, str) or (
                action != "status" and action not in STANDBY_ACTIONS
            ):
                raise web.HTTPBadRequest(text="Unknown standby action")
            if not isinstance(params, dict):
                raise web.HTTPBadRequest(text="Worker command parameters must be an object")
        except (ValueError, KeyError, TypeError) as exc:
            raise web.HTTPBadRequest(text="Invalid worker command") from exc
        try:
            result = await worker(member, action, params)
        except InstanceControlError as exc:
            return web.Response(status=exc.status, text=str(exc))
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise web.HTTPBadGateway(text=f"Worker {member}: {exc}") from exc
        return web.json_response(result)

    host, port = _listen_address(coordinator_url, address)
    app = web.Application()
    app.router.add_post("/fleet/command", dispatch)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, host, port).start()
        bound_port = runner.addresses[0][1]
        yield f"[{host}]:{bound_port}" if ":" in host else f"{host}:{bound_port}"
    finally:
        await runner.cleanup()
