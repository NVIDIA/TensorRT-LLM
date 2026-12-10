# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private OpenEngine adapter for a managed standby worker."""

import asyncio
from collections.abc import Awaitable, Callable

import grpc

from tensorrt_llm.executor.standby import StandbyConflictError, StandbyDisabledError
from tensorrt_llm.serve.runtime_control_auth import (
    RuntimeControlReplayCache,
    validate_runtime_control_request,
)

from .bindings import standby_pb2 as pb
from .bindings import standby_pb2_grpc as rpc

SERVICE_NAME = "trtllm.openengine.v1.Standby"
CAPABILITY_KEY = "trtllm_standby_control_version"
PROTOCOL_VERSION = 1


class StandbyServicer(rpc.StandbyServicer):
    def __init__(
        self,
        dispatch: Callable[[str, dict], dict],
        key: str,
        refresh_health: Callable[[], Awaitable[None]],
    ) -> None:
        self._dispatch = dispatch
        self._key = key
        self._nonces = RuntimeControlReplayCache()
        self._refresh_health = refresh_health

    def status(self) -> dict:
        return self._dispatch("status", {})

    async def _authorize(
        self,
        method: str,
        request: pb.StandbyCommand | pb.StandbyStatusRequest,
        context: grpc.aio.ServicerContext,
    ) -> None:
        try:
            validate_runtime_control_request(
                self._key,
                "POST",
                f"/{SERVICE_NAME}/{method}",
                request.SerializeToString(deterministic=True),
                dict(context.invocation_metadata()),
                self._nonces,
            )
        except ValueError as error:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, str(error))

    async def _call(
        self, action: str, payload: dict, context: grpc.aio.ServicerContext
    ) -> pb.StandbySnapshot:
        from tensorrt_llm.serve.checkpoint import _PROBE_LOOP

        binding = _PROBE_LOOP.set(asyncio.get_running_loop())
        try:
            result = await asyncio.to_thread(self._dispatch, action, payload)
        except StandbyDisabledError as error:
            await context.abort(grpc.StatusCode.UNIMPLEMENTED, str(error))
        except StandbyConflictError as error:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(error))
        except ValueError as error:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        except TimeoutError as error:
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, str(error))
        except (RuntimeError, OSError) as error:
            await context.abort(grpc.StatusCode.INTERNAL, str(error))
        finally:
            _PROBE_LOOP.reset(binding)
        return pb.StandbySnapshot(
            **{
                field.name: result[field.name]
                for field in pb.StandbySnapshot.DESCRIPTOR.fields
                if result.get(field.name) is not None
            }
        )

    async def Status(
        self, request: pb.StandbyStatusRequest, context: grpc.aio.ServicerContext
    ) -> pb.StandbySnapshot:
        await self._authorize("Status", request, context)
        return await self._call("status", {}, context)

    async def Execute(
        self, request: pb.StandbyCommand, context: grpc.aio.ServicerContext
    ) -> pb.StandbySnapshot:
        await self._authorize("Execute", request, context)
        try:
            action = pb.StandbyAction.Name(request.action).removeprefix("STANDBY_ACTION_").lower()
        except ValueError:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Unknown standby action")
        if request.action == pb.STANDBY_ACTION_UNSPECIFIED:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Standby action is required")
        payload = {
            "expected_instance_id": request.expected_instance_id,
            "group_revision": request.group_revision,
            "operation_id": request.operation_id,
            "command_id": request.command_id,
        }
        if request.HasField("tags"):
            payload["tags"] = list(request.tags.values)
        if request.HasField("timeout_seconds"):
            payload["timeout_seconds"] = request.timeout_seconds
        snapshot = await self._call(action, payload, context)
        await self._refresh_health()
        return snapshot
