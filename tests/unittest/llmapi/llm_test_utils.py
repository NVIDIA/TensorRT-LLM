# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import List, Optional, Union

import pytest
import torch
from gc_utils import assert_resource_freed
from utils.llm_data import llm_models_root
from utils.util import similar

from tensorrt_llm import LLM
from tensorrt_llm.executor import RequestError
from tensorrt_llm.llmapi import KvCacheConfig, RequestOutput
from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer
from tensorrt_llm.sampling_params import BatchedLogitsProcessor, LogitsProcessor, SamplingParams

from .model_paths import default_model_name, get_model_path, llama_model_path


def check_output(
    outputs: List[RequestOutput],
    references: Union[List[str], List[List[str]]],
    *,
    similar_threshold: float = 0.8,
    finish_reasons: Optional[List[str]] = None,
    stop_reasons: Optional[List[Union[int, str]]] = None,
):
    assert len(outputs) == len(references)

    for i, (output, reference) in enumerate(zip(outputs, references)):
        if isinstance(reference, list):
            # N output
            assert len(output.outputs) == len(reference)
            for j, (out, ref) in enumerate(zip(output.outputs, reference)):
                assert similar(out.text, ref, threshold=similar_threshold)
                if finish_reasons is not None:
                    assert out.finish_reason == finish_reasons[i][j]
                if stop_reasons is not None:
                    assert out.stop_reason == stop_reasons[i][j]
        else:
            out = output.outputs[0]
            assert similar(out.text, reference, threshold=similar_threshold)
            if finish_reasons is not None:
                assert out.finish_reason == finish_reasons[i]
            if stop_reasons is not None:
                assert out.stop_reason == stop_reasons[i]


def llm_test_harness(
    model_dir: str,
    inputs: List[str],
    references: List[str],
    *,
    sampling_params: Optional[SamplingParams] = None,
    similar_threshold: float = 0.8,
    **llm_kwargs,
):
    tp_size = llm_kwargs.get("tensor_parallel_size", 1)
    pp_size = llm_kwargs.get("pipeline_parallel_size", 1)
    world_size = tp_size * pp_size
    if world_size > torch.cuda.device_count():
        pytest.skip(
            f"world_size ({world_size}) is greater than available GPUs ({torch.cuda.device_count()})"
        )

    tokenizer = llm_kwargs.pop("tokenizer", None)
    if tokenizer is None:
        tokenizer = model_dir

    with assert_resource_freed(LLM, model_dir, tokenizer, **llm_kwargs) as llm:
        outputs = llm.generate(inputs, sampling_params=sampling_params)
        print(outputs)
        check_output(outputs, references, similar_threshold=similar_threshold)


def llm_check_output(
    llm: LLM,
    inputs: List[str],
    references: List[str],
    *,
    sampling_params: Optional[SamplingParams] = None,
    similar_threshold: float = 0.8,
    finish_reasons: Optional[List[str]] = None,
    stop_reasons: Optional[List[Union[int, str]]] = None,
    **gen_kwargs,
):
    outputs = llm.generate(inputs, sampling_params=sampling_params, **gen_kwargs)
    print(outputs)
    check_output(
        outputs,
        references,
        similar_threshold=similar_threshold,
        finish_reasons=finish_reasons,
        stop_reasons=stop_reasons,
    )
    return outputs


class MyLogitsProcessor(LogitsProcessor):
    def __init__(self, biased_word_id):
        self.biased_word_id = biased_word_id

    def __call__(
        self,
        req_id: int,
        logits: torch.Tensor,
        ids: List[List[int]],
        stream_ptr: int,
        client_id: Optional[int],
    ):
        stream = None if stream_ptr is None else torch.cuda.ExternalStream(stream_ptr)
        with torch.cuda.stream(stream):
            logits[:] = float("-inf")
            logits[..., self.biased_word_id] = 0


def _logits_processor_request() -> tuple[SamplingParams, str, list[int]]:
    """Sampling params whose logits processor forces token "Z" every step.

    Returns:
        The sampling params, the output text they must produce, and the token
        ids they must produce.
    """
    tokenizer = TransformersTokenizer.from_pretrained(llama_model_path)
    biased_word_id = tokenizer.encode("Z", add_special_tokens=False)[-1]
    max_tokens = 6
    sampling_params = SamplingParams(
        max_tokens=max_tokens, logits_processor=MyLogitsProcessor(biased_word_id)
    )

    # The biased token's decoded text (e.g. with or without a leading space)
    # is tokenizer-specific, so derive the expected repeated-token output
    # rather than hardcoding a particular tokenizer's rendering.
    expected_token_ids = [biased_word_id] * max_tokens
    return sampling_params, tokenizer.decode(expected_token_ids), expected_token_ids


def check_logits_processor(llm: LLM) -> None:
    """Check that a per-request logits processor steers every generation step.

    The request's processor forces token "Z" at every step, so the output must
    be exactly that token, ``max_tokens`` times: a fuzzy text match would pass
    when one step skips the processor or the request stops early.

    Args:
        llm: An LLM of ``llama_model_path``.
    """
    sampling_params, expected_output, expected_token_ids = _logits_processor_request()
    output = llm.generate(["A B C"], sampling_params=sampling_params)[0].outputs[0]
    assert output.token_ids == expected_token_ids, output
    assert output.text == expected_output, output


def tinyllama_logits_processor_test_harness(backend=None, **llm_kwargs):
    tp_size = llm_kwargs.get("tensor_parallel_size", 1)
    pp_size = llm_kwargs.get("pipeline_parallel_size", 1)
    world_size = tp_size * pp_size
    if world_size > torch.cuda.device_count():
        pytest.skip(
            f"world_size ({world_size}) is greater than available GPUs ({torch.cuda.device_count()})"
        )

    sampling_params, expected_output, expected_token_ids = _logits_processor_request()
    max_tokens = sampling_params.max_tokens
    processor = sampling_params.logits_processor

    prompt = "A B C"
    if llm_kwargs.get("enable_chunked_prefill", None):
        prompt = prompt * 256
        llm_kwargs["max_num_tokens"] = 256

    # Block reuse is off so the batch below prefills its prompts instead of
    # reusing the blocks of the first run.
    with assert_resource_freed(
        LLM,
        llama_model_path,
        llama_model_path,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.4, enable_block_reuse=False),
        backend=backend,
        **llm_kwargs,
    ) as llm:
        # Every token is forced, so the output must match exactly: a fuzzy
        # match would pass when one token (e.g. the first) misses the
        # processor.
        llm_check_output(
            llm,
            [prompt],
            [expected_output],
            sampling_params=sampling_params,
            similar_threshold=1.0,
        )

        # A processor turns the context-logits plan off, so a step that also
        # gathers context logits holds a row per prompt token. Each request
        # must still be sampled from its own row, and the processor must not
        # edit the returned context logits.
        processed, unprocessed, plain = llm.generate(
            [prompt] * 3,
            [
                SamplingParams(
                    max_tokens=max_tokens, logits_processor=processor, return_context_logits=True
                ),
                SamplingParams(max_tokens=max_tokens, return_context_logits=True),
                SamplingParams(max_tokens=max_tokens),
            ],
        )
        assert processed.outputs[0].token_ids == expected_token_ids
        # The prompts sit at different rows of one batch and, with chunked
        # prefill, are split into chunks at different points, so allow BF16
        # rounding: two requests without a processor differ by up to 0.47
        # there, with logits up to 23. An edited row would hold -inf.
        torch.testing.assert_close(
            processed.context_logits, unprocessed.context_logits, rtol=0.02, atol=1.0
        )
        assert unprocessed.outputs[0].token_ids == plain.outputs[0].token_ids


class MyBatchedLogitsProcessor(BatchedLogitsProcessor):
    def __init__(self, biased_word_id):
        self.biased_word_id = biased_word_id

    def __call__(
        self,
        req_ids: List[int],
        logits: List[torch.Tensor],
        ids: List[List[List[int]]],
        stream_ptr: int,
        client_ids: List[Optional[int]],
    ):
        assert len(req_ids) == len(logits) == len(ids) == len(client_ids)
        with torch.cuda.stream(torch.cuda.ExternalStream(stream_ptr)):
            for rows in logits:
                rows[:] = float("-inf")
                rows[..., self.biased_word_id] = 0


def tinyllama_batched_logits_processor_test_harness(backend=None, **llm_kwargs):
    tokenizer = TransformersTokenizer.from_pretrained(llama_model_path)
    biased_word_id = tokenizer.encode("Z", add_special_tokens=False)[-1]
    max_tokens = 6
    expected_output = tokenizer.decode([biased_word_id] * max_tokens)

    with assert_resource_freed(
        LLM,
        llama_model_path,
        batched_logits_processor=MyBatchedLogitsProcessor(biased_word_id),
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.4),
        backend=backend,
        **llm_kwargs,
    ) as llm:
        # Only the request that opts in is handed to the batched processor.
        outputs = llm.generate(
            ["A B C", "A B C"],
            [
                SamplingParams(max_tokens=max_tokens, apply_batched_logits_processor=True),
                SamplingParams(max_tokens=max_tokens),
            ],
        )
        assert outputs[0].outputs[0].text == expected_output
        assert outputs[1].outputs[0].text != expected_output


def _test_llm_generate_async(model_name=default_model_name, tp_size: int = 1, tokenizer=None):
    llm = LLM(
        model=get_model_path(model_name),
        tokenizer=tokenizer,
        kv_cache_config=global_kvcache_config,
        tensor_parallel_size=tp_size,
    )

    sampling_params = SamplingParams(max_tokens=3, ignore_eos=True)

    def test_async(streaming: bool):
        async def task(prompt: str):
            num_tokens = 0
            async for output in llm.generate_async(
                prompt, streaming=streaming, sampling_params=sampling_params
            ):
                num_tokens = len(output.outputs[0].token_ids)
            assert num_tokens == sampling_params.max_tokens

        async def main():
            tasks = [task(prompt) for prompt in prompts]
            await asyncio.gather(*tasks)

        asyncio.run(main())

    def test_wait(streaming: bool):
        for prompt in prompts:
            future = llm.generate_async(
                prompt, streaming=streaming, sampling_params=sampling_params
            )
            num_tokens = 0
            for output in future:
                num_tokens = len(output.outputs[0].token_ids)
            assert num_tokens == sampling_params.max_tokens

    def test_non_streaming_usage_wait():
        for prompt in prompts:
            output = llm.generate_async(prompt, streaming=False, sampling_params=sampling_params)
            print(output.outputs[0].text)

    def test_future(streaming: bool):
        for prompt in prompts:
            future = llm.generate_async(
                prompt, streaming=streaming, sampling_params=sampling_params
            )
            if streaming is True:
                for output in future:
                    # Do something else and then wait for the result if needed
                    output = output.result(timeout=10)
                    print("future", output.outputs[0].text)
            else:
                # Do something else and then wait for the result if needed
                output = future.result(timeout=10)
                print("future", output.outputs[0].text)

    def test_future_async():
        async def task(prompt: str):
            future = llm.generate_async(prompt, streaming=False, sampling_params=sampling_params)
            output = await future.aresult()
            print("future", output.outputs[0].text)

        async def main():
            tasks = [task(prompt) for prompt in prompts]
            await asyncio.gather(*tasks)

        asyncio.run(main())

    test_async(streaming=True)
    test_async(streaming=False)
    test_wait(streaming=True)
    test_wait(streaming=False)
    test_future(streaming=True)
    test_future(streaming=False)
    test_future_async()
    test_non_streaming_usage_wait()


def _test_llm_capture_request_error(pytorch_backend: bool, tp_size: int = 1):
    llm = LLM(
        model=llama_model_path,
        max_num_tokens=64,
        tensor_parallel_size=tp_size,
    )

    prompt = "A " * 65  # the minimum max_num_tokens is 64
    # Both backends now consistently raise RequestError for max_num_tokens validation
    with pytest.raises(RequestError):
        llm.generate(prompt)


def run_llm_abort_request(llm: LLM, sampling_params: SamplingParams):
    # to make sure LLM run slower for canceling the request to be actually performed
    sampling_params.max_tokens = 100
    sampling_params.end_id = -1  # let it run for a while

    async def task():
        result = llm.generate_async(prompts[0], sampling_params=sampling_params, streaming=True)
        print("to abort")
        result.abort()

        print("waiting for the result")
        # Before it actually abort, we should see some outputs
        outputs = []
        async for output in result:
            print(f"get output: {output}")
            outputs.append(output)
        print(f"get {len(outputs)} remaining outputs")
        print(f"outputs: {outputs}")
        print(f"finish_reason: {outputs[-1].outputs[0].finish_reason}")
        assert 1 <= len(outputs) < 1000  # It should be aborted before the completion
        # NOTE: known issue: only the last output is finished and got the finish_reason
        assert outputs[-1].outputs[-1].finish_reason == "cancelled"

    asyncio.run(task())


sampling_params_for_aborting_request = [
    SamplingParams(),
    # n-returns
    SamplingParams(n=2, top_k=2),
    SamplingParams(n=2, top_k=2, best_of=3),
    SamplingParams(n=3, use_beam_search=True),
    SamplingParams(n=2, best_of=3, use_beam_search=True),
]


prompts = ["A B C"]


global_kvcache_config = KvCacheConfig(free_gpu_memory_fraction=0.4)


# python api does not seem to support extra tokens needed for prompt tuning + reuse.
# disable block reuse for those tests.
# TODO: Add extra tokens to prompt tuning unit tests.
global_kvcache_config_no_reuse = KvCacheConfig(
    free_gpu_memory_fraction=0.4, enable_block_reuse=False
)


cnn_dailymail_path = str(llm_models_root() / "datasets" / "cnn_dailymail")


alpaca_chinese_path = str(llm_models_root() / "datasets" / "silk-road" / "alpaca-data-gpt4-chinese")
