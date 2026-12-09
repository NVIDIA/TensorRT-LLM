# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standard grpc.health.v1.Health servicer for trtllm.engine.v1.

Maps ControlService HealthState onto standard grpc.health.v1 service names:
  - "liveness": SERVING iff HealthState != DEAD
  - "readiness", "", "inference" (alias): SERVING iff HealthState in {SERVING, DEGRADED}
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb

HEALTH_SERVICE_NAMES: tuple[str, ...] = ("", "liveness", "readiness", "inference")
_READINESS_SERVICE_NAMES: frozenset[str] = frozenset({"", "readiness", "inference"})

_H_SERVING = health_pb2.HealthCheckResponse.SERVING
_H_NOT_SERVING = health_pb2.HealthCheckResponse.NOT_SERVING
_H_SERVICE_UNKNOWN = health_pb2.HealthCheckResponse.SERVICE_UNKNOWN

_STATE_SERVING = pb.control_pb2.HEALTH_STATE_SERVING
_STATE_DEGRADED = pb.control_pb2.HEALTH_STATE_DEGRADED
_STATE_DEAD = pb.control_pb2.HEALTH_STATE_DEAD
_STATE_STARTING = pb.control_pb2.HEALTH_STATE_STARTING
_STATE_NOT_SERVING = pb.control_pb2.HEALTH_STATE_NOT_SERVING


def health_state_to_grpc_status(service: str, state: int) -> int | None:
    """Map an engine HealthState to a grpc.health.v1 ServingStatus.

    Returns None when ``service`` is not one of the registered service names
    (``""``, ``"liveness"``, ``"readiness"``, ``"inference"``).
    """
    if service == "liveness":
        return _H_NOT_SERVING if state == _STATE_DEAD else _H_SERVING
    if service in _READINESS_SERVICE_NAMES:
        return _H_SERVING if state in (_STATE_SERVING, _STATE_DEGRADED) else _H_NOT_SERVING
    return None


class EngineHealthServicer(health_pb2_grpc.HealthServicer):
    """Publish engine HealthState over grpc.health.v1.Health Check/Watch."""

    def __init__(
        self,
        initial_state: int = _STATE_STARTING,
        on_state_change: Callable[[int], None] | None = None,
    ) -> None:
        self._state: int = int(initial_state)
        self._statuses: dict[str, int] = {
            name: health_state_to_grpc_status(name, self._state) or _H_NOT_SERVING
            for name in HEALTH_SERVICE_NAMES
        }
        self._changed = asyncio.Condition()
        self._shutting_down = False
        self._on_state_change = on_state_change

    @property
    def state(self) -> int:
        return self._state

    async def set_state(self, state: int) -> None:
        """Update the engine HealthState and recompute all registered health service statuses.

        DEAD is sticky: once DEAD, transitions back to non-DEAD states are ignored.
        """
        notify_state: int | None = None
        async with self._changed:
            if self._state == _STATE_DEAD and state != _STATE_DEAD:
                return
            if self._shutting_down and state != _STATE_DEAD:
                return
            new_statuses = {
                name: health_state_to_grpc_status(name, state) or _H_NOT_SERVING
                for name in HEALTH_SERVICE_NAMES
            }
            changed = state != self._state or new_statuses != self._statuses
            self._state = int(state)
            self._statuses = new_statuses
            if changed:
                notify_state = self._state
                self._changed.notify_all()
        if notify_state is not None and callable(self._on_state_change):
            self._on_state_change(notify_state)

    async def enter_graceful_shutdown(self) -> None:
        """Mark readiness/default/inference NOT_SERVING while keeping liveness alive unless DEAD."""
        notify_state: int | None = None
        async with self._changed:
            if self._shutting_down:
                return
            self._shutting_down = True
            if self._state != _STATE_DEAD:
                self._state = _STATE_NOT_SERVING
            self._statuses = {
                name: health_state_to_grpc_status(name, self._state) or _H_NOT_SERVING
                for name in HEALTH_SERVICE_NAMES
            }
            notify_state = self._state
            self._changed.notify_all()
        if notify_state is not None and callable(self._on_state_change):
            self._on_state_change(notify_state)

    async def Check(
        self,
        request: health_pb2.HealthCheckRequest,
        context: grpc.aio.ServicerContext,
    ) -> health_pb2.HealthCheckResponse:
        status = self._statuses.get(request.service)
        if status is None:
            await context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"unknown health service {request.service!r}",
            )
            return health_pb2.HealthCheckResponse()
        return health_pb2.HealthCheckResponse(status=status)

    async def Watch(
        self,
        request: health_pb2.HealthCheckRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[health_pb2.HealthCheckResponse]:
        last_status: int | None = None
        while True:
            async with self._changed:
                status = self._statuses.get(request.service, _H_SERVICE_UNKNOWN)
                shutting_down = self._shutting_down
                if status == last_status:
                    if shutting_down:
                        return
                    await self._changed.wait()
                    continue
                last_status = status
            yield health_pb2.HealthCheckResponse(status=status)
            if shutting_down:
                return


__all__ = [
    "EngineHealthServicer",
    "HEALTH_SERVICE_NAMES",
    "health_state_to_grpc_status",
]
