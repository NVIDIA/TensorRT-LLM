# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared state and helpers of the VisualGen serving classes."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Optional, TypedDict, Union

from fastapi.responses import Response

from tensorrt_llm.serve.api.visual_gen.errors import \
    create_visual_gen_error_response
from tensorrt_llm.serve.api.visual_gen.protocol import (ImageEditRequest,
                                                        ImageGenerationRequest,
                                                        VideoGenerationRequest)
from tensorrt_llm.serve.api.visual_gen.utils import (parse_visual_gen_params,
                                                     path_response_is_disabled,
                                                     request_reads_files)

if TYPE_CHECKING:
    from tensorrt_llm._utils import AdjustedSteadyClock
    from tensorrt_llm.visual_gen.params import VisualGenParams
    from tensorrt_llm.visual_gen.visual_gen import VisualGen, VisualGenResult


class VisualGenServingArgs(TypedDict):
    generator: "VisualGen"
    model: str
    media_storage_path: Path
    adjusted_clock: "AdjustedSteadyClock"
    media_load_executor: ThreadPoolExecutor


class VisualGenBaseServing:
    """Shared state and helpers of the VisualGen serving classes."""

    create_error_response = staticmethod(create_visual_gen_error_response)

    def __init__(self, *, generator: "VisualGen", model: str,
                 media_storage_path: Path,
                 adjusted_clock: "AdjustedSteadyClock",
                 media_load_executor: ThreadPoolExecutor) -> None:
        self.generator = generator
        self.model = model
        self.media_storage_path = media_storage_path
        self._adjusted_steady_clock = adjusted_clock
        self._media_load_executor = media_load_executor

    def _busy_response(self, exc: Exception) -> Response:
        return self.create_error_response(
            message=str(exc) or "A streaming session is currently active",
            err_type="ServiceUnavailableError",
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
        )

    async def _generate(self, prompt: str,
                        params: "VisualGenParams") -> "VisualGenResult":
        """Submit one generation off the event loop; return its handle.

        ``generate_async`` resolves and enqueues synchronously, so it runs in a
        worker thread. Callers await the handle (``await handle.aresult()``) or
        hand it to a background task.
        """
        return await asyncio.to_thread(self.generator.generate_async, prompt,
                                       params)

    async def _parse_visual_gen_params(
        self, request: Union[ImageGenerationRequest, ImageEditRequest,
                             VideoGenerationRequest]
    ) -> "VisualGenParams":
        """Translate a VisualGen request with `parse_visual_gen_params`.

        A request that reads files (a ``format='path'`` reference or an
        upload) is parsed on the media-load pool, which bounds how many
        requests read at once; a read keeps its worker until it finishes,
        even after its request is cancelled. Any other request is parsed
        inline.
        """
        if not request_reads_files(request):
            return parse_visual_gen_params(request, self.generator)
        return await asyncio.get_running_loop().run_in_executor(
            self._media_load_executor, parse_visual_gen_params, request,
            self.generator)

    def _reject_disabled_path(
            self, response_format: Optional[str]) -> Optional[Response]:
        """Return a 400 when ``response_format='path'`` but it is disabled.

        See :func:`path_response_is_disabled`. Returns ``None`` when allowed.
        """
        if response_format != "path":
            return None
        if path_response_is_disabled():
            return self.create_error_response(
                "response_format='path' is disabled on this server "
                "(TRTLLM_MEDIA_DISABLE_PATH_RESPONSE=1); it returns "
                "server-side filesystem paths and is only meaningful for "
                "co-located clients.",
                err_type="BadRequestError",
                status_code=HTTPStatus.BAD_REQUEST,
            )
        return None
