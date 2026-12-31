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
"""Worker operations for authenticated context cancellation requests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from tensorrt_llm.executor.context_cancellation import ContextReservationCapacityError
from tensorrt_llm.executor.rpc import RPCError
from tensorrt_llm.executor.utils import EngineDeadError
from tensorrt_llm.serve.disagg_auth import validate_context_cancellation_auth
from tensorrt_llm.serve.openai_protocol.control import (
    ContextCancellationRequest,
    ContextCancellationReservationRequest,
)


class ContextCancellationServing:
    """Use the receiving frontend's credentials and its shared worker executor."""

    def __init__(
        self,
        *,
        get_auth_key: Callable[[], str | None],
        get_executor: Callable[[], object],
        accepts_context_controls: Callable[[], bool],
    ) -> None:
        self._get_auth_key = get_auth_key
        self._get_executor = get_executor
        self._accepts_context_controls = accepts_context_controls

    async def reserve(
        self, request: ContextCancellationReservationRequest, headers: Mapping[str, str]
    ) -> JSONResponse:
        """Reserve a worker-issued token before request admission."""
        try:
            validate_context_cancellation_auth(
                self._get_auth_key(), "reserve", request.model_dump(), headers
            )
        except ValueError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        reserve = getattr(self._get_executor(), "reserve_context_cancellation", None)
        if not self._accepts_context_controls() or not callable(reserve):
            raise HTTPException(status_code=409, detail="Context cancellation is unsupported")
        try:
            token = await asyncio.to_thread(
                reserve,
                request.disagg_request_id,
                request.authorization_id,
                request.authorization_expires_at_ms,
            )
        except ContextReservationCapacityError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except EngineDeadError as error:
            raise HTTPException(
                status_code=503, detail="Context cancellation worker is unavailable"
            ) from error
        except RPCError as error:
            if isinstance(error.cause, ContextReservationCapacityError):
                raise HTTPException(status_code=503, detail=str(error.cause)) from error
            if isinstance(error.cause, (ValueError, RuntimeError)):
                raise HTTPException(status_code=409, detail=str(error.cause)) from error
            raise HTTPException(
                status_code=503, detail="Context cancellation worker is unavailable"
            ) from error
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return JSONResponse(content={"token": token})

    async def cancel(
        self, request: ContextCancellationRequest, headers: Mapping[str, str]
    ) -> JSONResponse:
        """Queue cancellation without waiting for physical retirement."""
        try:
            validate_context_cancellation_auth(
                self._get_auth_key(), "cancel", request.model_dump(), headers
            )
        except ValueError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        cancel = getattr(self._get_executor(), "cancel_context_cancellation", None)
        if not self._accepts_context_controls() or not callable(cancel):
            raise HTTPException(status_code=409, detail="Context cancellation is unsupported")
        try:
            status = await asyncio.to_thread(cancel, request.token)
        except EngineDeadError as error:
            raise HTTPException(
                status_code=503, detail="Context cancellation worker is unavailable"
            ) from error
        except RPCError as error:
            if isinstance(error.cause, (ValueError, RuntimeError)):
                raise HTTPException(status_code=409, detail=str(error.cause)) from error
            raise HTTPException(
                status_code=503, detail="Context cancellation delivery is unconfirmed"
            ) from error
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if status not in ("not_submitted", "queued"):
            raise HTTPException(
                status_code=503, detail="Context cancellation delivery is unconfirmed"
            )
        return JSONResponse(content={"status": status}, status_code=202)
