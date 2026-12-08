# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_llm import LLM
from tensorrt_llm.sampling_params import SamplingParams

from .llm_test_utils import (
    global_kvcache_config,
    global_kvcache_config_no_reuse,
    llm_test_harness,
    prompts,
)
from .model_paths import llama_model_path


def run_llm_with_postprocess_parallel(tp_size: int = 1):
    sampling_params = SamplingParams(max_tokens=6)

    postproc_settings = dict(num_postprocess_workers=2, postprocess_tokenizer_dir=llama_model_path)

    llm_test_harness(
        llama_model_path,
        prompts,
        ["D E F G H I J K"],
        sampling_params=sampling_params,
        kv_cache_config=global_kvcache_config,
        tensor_parallel_size=tp_size,
        **postproc_settings,
    )


def run_llm_with_postprocess_parallel_and_result_handler(backend, tp_size: int = 1):
    # avoid import error when running in CI
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocParams
    from tensorrt_llm.llmapi.tokenizer import load_hf_tokenizer
    from tensorrt_llm.serve.postprocess_handlers import ChatPostprocArgs, chat_stream_post_processor

    from .run_llm_with_postproc import get_concatenated_content

    sampling_params = SamplingParams(max_tokens=6)
    tokenizer = load_hf_tokenizer(llama_model_path)
    with LLM(
        model=llama_model_path,
        backend=backend,
        kv_cache_config=global_kvcache_config_no_reuse,
        tensor_parallel_size=tp_size,
        num_postprocess_workers=2,
        postprocess_tokenizer_dir=llama_model_path,
    ) as llm:
        for streaming in (True, False):
            args = ChatPostprocArgs(tokenizer=tokenizer, role="assistant", model=llama_model_path)
            params = PostprocParams(post_processor=chat_stream_post_processor, postproc_args=args)
            outputs = [
                output.outputs[0]._postprocess_result
                for output in llm.generate_async(
                    prompts[0],
                    sampling_params=sampling_params,
                    _postproc_params=params,
                    streaming=streaming,
                )
            ]
            assert get_concatenated_content(outputs) == " D E F G H I", f"{streaming=}"
