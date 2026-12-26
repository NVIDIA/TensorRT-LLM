# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Async RPCs installed by the generated gRPC health client."""

from __future__ import annotations

from typing import TYPE_CHECKING

from grpc_health.v1 import health_pb2_grpc

if TYPE_CHECKING:
    import grpc.aio
    from grpc_health.v1 import health_pb2

    class AsyncHealthStub(health_pb2_grpc.HealthStub):
        Check: grpc.aio.UnaryUnaryMultiCallable[
            health_pb2.HealthCheckRequest, health_pb2.HealthCheckResponse
        ]
        Watch: grpc.aio.UnaryStreamMultiCallable[
            health_pb2.HealthCheckRequest, health_pb2.HealthCheckResponse
        ]
else:
    AsyncHealthStub = health_pb2_grpc.HealthStub
