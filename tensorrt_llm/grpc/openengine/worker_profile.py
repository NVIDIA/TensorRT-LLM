# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authenticated, worker-local profile operations on the OpenEngine listener."""

import grpc
from pydantic import ValidationError

from tensorrt_llm.serve.api.ops.worker_profiles.serving import WorkerProfileServing
from tensorrt_llm.serve.openai_protocol.control import SwitchProfile
from tensorrt_llm.serve.runtime_control_auth import (
    RuntimeControlReplayCache,
    validate_runtime_control_request,
)

from .bindings import worker_profile_pb2 as pb
from .bindings import worker_profile_pb2_grpc

_SERVICE = pb.DESCRIPTOR.services_by_name["WorkerProfileControl"].full_name


class WorkerProfileControl(worker_profile_pb2_grpc.WorkerProfileControlServicer):
    def __init__(self, worker: WorkerProfileServing, key: str, tp_size: int):
        self.worker = worker
        self._key = key
        self._replay = RuntimeControlReplayCache()
        self._tp_size = tp_size

    async def _authenticate(self, method, request, context):
        try:
            validate_runtime_control_request(
                self._key,
                "POST",
                f"/{_SERVICE}/{method}",
                request.SerializeToString(deterministic=True),
                dict(context.invocation_metadata()),
                self._replay,
            )
        except ValueError:
            await context.abort(
                grpc.StatusCode.UNAUTHENTICATED, "Invalid runtime control signature"
            )

    def _snapshot(self, info) -> pb.WorkerProfile:
        return pb.WorkerProfile(
            worker_id=info["worker_id"],
            profile_epoch=info["profile_epoch"],
            active_profile=info["active_profile"],
            role=info["role"],
            state=info["state"],
            enable_attention_dp=info["enable_attention_dp"],
            data_parallel_size=self._tp_size if info["enable_attention_dp"] else 1,
            profiles=[pb.ExecutionProfile(**profile) for profile in info["profiles"]],
        )

    async def GetWorkerProfile(self, request, context):
        await self._authenticate("GetWorkerProfile", request, context)
        return self._snapshot(self.worker.info())

    async def SwitchWorkerProfile(self, request, context):
        await self._authenticate("SwitchWorkerProfile", request, context)
        if not request.HasField("expected_epoch"):
            return await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "expected_epoch is required"
            )
        try:
            command = SwitchProfile(
                worker_id=request.worker_id,
                expected_epoch=request.expected_epoch,
                target_profile=request.target_profile,
                operation_id=request.operation_id,
            )
        except ValidationError:
            return await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid profile command")
        try:
            result = await self.worker.switch(command)
        except ValueError as error:
            if self.worker.state != "FAILED":
                return await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(error))
            return await context.abort(grpc.StatusCode.INTERNAL, "Worker activation failed")
        except Exception:
            return await context.abort(grpc.StatusCode.INTERNAL, "Worker activation failed")
        if "error" in result:
            return await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, result["error"])
        # A lost reply can be retried after a later switch. Return the original
        # snapshot and rank vote together, never a mixture of two epochs.
        response = pb.SwitchWorkerProfileResponse(
            operation_id=result["operation_id"], worker=self._snapshot(result)
        )
        for receipt in result.get("receipts", ()):
            adp = receipt["enable_attention_dp"]
            response.receipts.add(
                rank=receipt["rank"],
                epoch=receipt["epoch"],
                profile_name=receipt["profile_name"],
                role=receipt["role"],
                enable_attention_dp=adp,
                attention_dp_rank=receipt.get("attention_dp_rank", receipt["rank"] if adp else 0),
                attention_tp=receipt.get("attention_tp", 1 if adp else self._tp_size),
            )
        return response
