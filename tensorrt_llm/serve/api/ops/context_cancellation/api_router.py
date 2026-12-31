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
"""The LLM worker's reserve and cancel control routes."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from tensorrt_llm.serve._base.routing import make_router
from tensorrt_llm.serve.api.ops.context_cancellation.serving import ContextCancellationServing
from tensorrt_llm.serve.openai_protocol.control import (
    ContextCancellationRequest,
    ContextCancellationReservationRequest,
)

router = make_router(prefix="/internal/context-cancellation")


def _serving(raw_request: Request) -> ContextCancellationServing:
    return raw_request.app.state.ops_serving_context_cancellation


@router.post("/reserve")
async def reserve_context_cancellation(
    request: ContextCancellationReservationRequest, raw_request: Request
) -> JSONResponse:
    """Reserve an identity before a cancellable context request can be admitted.

    Args:
        request: Pairing identity to reserve on the shared worker.
        raw_request: HTTP request carrying purpose-bound authentication.

    Returns:
        A worker-issued token; no model work or resources have been admitted.

    Raises:
        HTTPException: Authentication, capability, admission, or RPC failed.
    """
    return await _serving(raw_request).reserve(request, raw_request.headers)


@router.post("/cancel")
async def cancel_context_cancellation(
    request: ContextCancellationRequest, raw_request: Request
) -> JSONResponse:
    """Queue cancellation; this response is not a physical retirement receipt.

    Args:
        request: Worker-issued context admission/cancellation token.
        raw_request: HTTP request carrying purpose-bound authentication.

    Returns:
        HTTP 202 with not_submitted or queued, not a worker-handled outcome.

    Raises:
        HTTPException: Authentication failed or cancellation is unconfirmed.
    """
    return await _serving(raw_request).cancel(request, raw_request.headers)


def attach_router(app: FastAPI) -> None:
    if not hasattr(app.state, "ops_serving_context_cancellation"):
        raise RuntimeError(
            "Set app.state.ops_serving_context_cancellation before attaching the router"
        )
    app.include_router(router)
