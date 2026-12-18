# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from tensorrt_llm.llmapi.worker_profiles import worker_assignment


class ProfileAdmission:
    """Hold an admission lease through streaming, including pre-enqueue work."""

    def __init__(self, app, worker):
        self.app = app
        self.worker = worker

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not scope["path"].startswith("/v1/")
        ):
            return await self.app(scope, receive, send)
        worker = self.worker
        assignment = Headers(scope=scope).get("x-trtllm-worker-profile")
        if worker.state != "ACTIVE" or assignment != worker.assignment:
            response = JSONResponse({"error": "Stale or unavailable worker profile"}, 409)
            return await response(scope, receive, send)
        token = worker_assignment.set(assignment)
        worker._inflight += 1
        worker._idle.clear()
        try:
            await self.app(scope, receive, send)
        finally:
            worker_assignment.reset(token)
            worker._inflight -= 1
            if not worker._inflight:
                worker._idle.set()
