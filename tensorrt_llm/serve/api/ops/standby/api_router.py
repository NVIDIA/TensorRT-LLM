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
"""Standby HTTP routes."""

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from tensorrt_llm.serve._base.routing import make_router
from tensorrt_llm.serve.api.ops.standby.serving import StandbyServing

router = make_router(prefix="/standby")


@router.get("/status")
async def standby_status(raw_request: Request) -> JSONResponse:
    serving: StandbyServing = raw_request.app.state.ops_serving_standby
    return await serving.respond("status", {})


@router.post("/{action}")
async def standby_command(raw_request: Request, action: str, payload: dict) -> JSONResponse:
    serving: StandbyServing = raw_request.app.state.ops_serving_standby
    return await serving.command(action, payload)


def attach_router(app: FastAPI) -> None:
    serving: StandbyServing = app.state.ops_serving_standby
    app.include_router(router, dependencies=[Depends(serving.authorize)])
