# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Server-sent-event generators shared by the chat serving paths."""

import traceback
from builtins import anext
from typing import AsyncGenerator

from tensorrt_llm._utils import nvtx_mark
from tensorrt_llm.executor.request import PostprocParams
from tensorrt_llm.llmapi.llm import RequestOutput
from tensorrt_llm.logger import logger
from tensorrt_llm.serve.disagg_auth import sanitize_opaque_state_text


async def chat_stream_generator(promise: RequestOutput,
                                postproc_params: PostprocParams, *, server,
                                ctx) -> AsyncGenerator[str, None]:
    try:
        res = await anext(promise)
        ctx.state.server_first_token_time = server._adjusted_steady_clock.now()
        for frame in server._postproc.apply(res, postproc_params):
            yield frame
        async for res in promise:
            for frame in server._postproc.apply(res, postproc_params):
                yield frame
        yield "data: [DONE]\n\n"
        # The stream ends when this generator returns, so a metrics record
        # that no one keeps is built after the stream ends.
        await server._extract_stream_metrics(res, ctx)
        nvtx_mark("generation ends")
    except Exception:
        # Only failures are logged: a consumer that stops reading closes
        # the stream with GeneratorExit, and a client that disconnects
        # cancels it, and neither is an error of this stream.
        logger.error(sanitize_opaque_state_text(traceback.format_exc()))
        raise
