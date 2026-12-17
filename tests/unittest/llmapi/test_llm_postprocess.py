# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator

import pytest
from utils.util import skip_ray

from tensorrt_llm import LLM
from tensorrt_llm.sampling_params import SamplingParams

from .llm_postprocess_test_utils import run_llm_with_postprocess_parallel
from .llm_test_utils import global_kvcache_config_no_reuse, prompts
from .model_paths import llama_model_path


@pytest.mark.threadleak(enabled=False)
def test_llm_with_postprocess_parallel():
    run_llm_with_postprocess_parallel(tp_size=1)


@pytest.fixture(scope="module")
def postprocess_llm() -> Iterator[LLM]:
    with LLM(
        model=llama_model_path,
        backend="pytorch",
        kv_cache_config=global_kvcache_config_no_reuse,
        num_postprocess_workers=2,
        postprocess_tokenizer_dir=llama_model_path,
    ) as llm:
        # Start the shared executor's dispatch thread during fixture setup.
        llm.generate("A", SamplingParams(max_tokens=1))
        yield llm


@skip_ray
@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "nonstreaming"])
def test_llm_with_postprocess_parallel_and_result_handler(
    postprocess_llm: LLM, streaming: bool
) -> None:
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocParams
    from tensorrt_llm.serve.postprocess_handlers import ChatPostprocArgs, chat_stream_post_processor

    from .run_llm_with_postproc import get_concatenated_content

    args = ChatPostprocArgs(role="assistant", model=llama_model_path)
    params = PostprocParams(post_processor=chat_stream_post_processor, postproc_args=args)
    chunks = [
        get_concatenated_content([output.outputs[0]._postprocess_result])
        for output in postprocess_llm.generate_async(
            prompts[0],
            sampling_params=SamplingParams(max_tokens=6),
            _postproc_params=params,
            streaming=streaming,
        )
    ]
    assert "".join(chunks) == " D E F G H I"
    if streaming:
        assert sum(bool(chunk) for chunk in chunks) >= 2, chunks
    else:
        assert len(chunks) == 1
