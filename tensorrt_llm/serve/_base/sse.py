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

    def frames(result):
        if server.postproc_worker_enabled:
            return result.outputs[0]._postprocess_result
        return postproc_params.post_processor(result,
                                              postproc_params.postproc_args)

    try:
        res = await anext(promise)
        ctx.state.server_first_token_time = server._adjusted_steady_clock.now()
        for frame in frames(res):
            yield frame
        async for res in promise:
            for frame in frames(res):
                yield frame
        yield "data: [DONE]\n\n"
        await server._extract_metrics(res, ctx)
        nvtx_mark("generation ends")
    except Exception:
        # Only failures are logged: a consumer that stops reading closes
        # the stream with GeneratorExit, and a client that disconnects
        # cancels it, and neither is an error of this stream.
        logger.error(sanitize_opaque_state_text(traceback.format_exc()))
        raise
