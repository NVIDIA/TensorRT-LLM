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
"""Managed worker standby control and pre-header admission checks."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from fastapi import Request
from fastapi.responses import JSONResponse

from tensorrt_llm.executor.rpc import RPCError, RPCTimeout
from tensorrt_llm.llmapi.llm import LLM, RequestOutput
from tensorrt_llm.logger import logger


def standby_configured(generator: object) -> bool:
    return isinstance(generator, LLM) and generator._managed_standby_configured()


async def await_stream_admission(generator: object, promise: RequestOutput) -> None:
    if not standby_configured(generator):
        return
    try:
        await promise._await_admission()
    except (Exception, asyncio.CancelledError):
        try:
            promise.abort()
        except Exception as exc:
            logger.warning("Failed to abort stream: %s", exc)
        raise


async def await_completion_admission(generator: object, promises: list[RequestOutput]) -> None:
    if not standby_configured(generator):
        return
    tasks = [asyncio.create_task(promise._await_admission()) for promise in promises]
    try:
        await asyncio.gather(*tasks)
    except (Exception, asyncio.CancelledError):
        # The completion handler aborts all submitted prompts on failure.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


@dataclass
class StandbyServing:
    generator: LLM
    authorize: Callable[[Request], Awaitable[None]]
    error: Callable[..., JSONResponse]
    rpc_error: Callable[[Exception], JSONResponse]

    async def command(self, action: str, payload: dict) -> JSONResponse:
        from tensorrt_llm.executor.standby import STANDBY_ACTIONS

        if action not in STANDBY_ACTIONS:
            return self.error(404, "Unknown standby action.")
        return await self.respond(action, payload)

    async def respond(self, action: str, payload: dict) -> JSONResponse:
        from tensorrt_llm.executor.standby import (
            STANDBY_COMMAND_RECEIVED_AT,
            StandbyConflictError,
            StandbyDisabledError,
            standby_command_deadline,
        )

        received_at = time.monotonic()
        received = STANDBY_COMMAND_RECEIVED_AT.set(received_at)
        try:
            deadline = standby_command_deadline(action, payload, received_at)
            result = await asyncio.wait_for(
                asyncio.to_thread(self.generator._standby_control, action, payload),
                timeout=max(0.0, deadline - time.monotonic()),
            )
            if action != "status" and (
                result.get("last_error") is not None or result.get("phase") == "FAILED"
            ):
                message = result.get("last_error") or "Standby command failed."
                return self.error(500, message, result)
            return JSONResponse(content=result)
        except (StandbyConflictError, StandbyDisabledError, ValueError) as error:
            code = (
                409
                if isinstance(error, StandbyConflictError)
                else 404
                if isinstance(error, StandbyDisabledError)
                else 400
            )
            return self.error(code, str(error))
        except (asyncio.TimeoutError, TimeoutError, RPCTimeout) as error:
            return self.error(504, str(error) or "Standby command deadline expired.")
        except RPCError as error:
            return self.rpc_error(error)
        finally:
            STANDBY_COMMAND_RECEIVED_AT.reset(received)
