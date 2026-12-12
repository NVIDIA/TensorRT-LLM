# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Optional

import torch

from tensorrt_llm import LLM
from tensorrt_llm.sampling_params import SamplingParams

from .llm_test_utils import global_kvcache_config, global_kvcache_config_no_reuse
from .model_paths import llama_model_path


def return_logprobs_llm_kwargs(streaming: bool = False) -> dict:
    """LLM options that ``check_llm_return_logprobs`` needs.

    Args:
        streaming: Whether the check also streams the request.

    Returns:
        Keyword arguments for ``LLM``.
    """
    return dict(
        # Streaming needs block reuse off, so that context_logits /
        # prompt_logprobs are not dropped in the 2nd reuse of llm.generate().
        kv_cache_config=global_kvcache_config_no_reuse if streaming else global_kvcache_config,
        gather_generation_logits=True,
    )


def llm_return_logprobs_test_harness(
    prompt_logprobs: Optional[int],
    logprobs: Optional[int],
    return_context_logits: bool,
    return_generation_logits: bool,
    tp_size=1,
    streaming=False,
    backend=None,
):
    with LLM(
        llama_model_path,
        tensor_parallel_size=tp_size,
        **return_logprobs_llm_kwargs(streaming),
    ) as llm:
        check_llm_return_logprobs(
            llm,
            prompt_logprobs,
            logprobs,
            return_context_logits,
            return_generation_logits,
            streaming=streaming,
        )


def check_llm_return_logprobs(
    llm: LLM,
    prompt_logprobs: int | None,
    logprobs: int | None,
    return_context_logits: bool,
    return_generation_logits: bool,
    streaming: bool = False,
) -> None:
    """Check the logprobs and logits a request returns.

    Args:
        llm: An LLM built with ``return_logprobs_llm_kwargs(streaming)``.
        prompt_logprobs: Top prompt logprobs to request, if any.
        logprobs: Top generation logprobs to request, if any.
        return_context_logits: Whether to request the context logits.
        return_generation_logits: Whether to request the generation logits.
        streaming: Whether to also stream the request and compare its
            logprobs with the non-streaming ones.
    """
    prompts = ["A B C D E F G H I J K"]
    sampling_params = SamplingParams(
        max_tokens=4,
        ignore_eos=True,
        logprobs=logprobs,
        prompt_logprobs=prompt_logprobs,
        return_context_logits=return_context_logits,
        return_generation_logits=return_generation_logits,
    )

    outputs = llm.generate(prompts, sampling_params)
    assert len(outputs) == len(prompts)
    for output in outputs:
        context_logits = output.context_logits
        generation_logits = output.outputs[0].generation_logits
        logprobs_result = output.outputs[0].logprobs
        prompt_logprobs_result = output.outputs[0].prompt_logprobs
        token_ids = output.outputs[0].token_ids
        assert len(token_ids) == sampling_params.max_tokens
        if prompt_logprobs is None:
            assert not prompt_logprobs_result
        if logprobs is None:
            assert not logprobs_result

        # ensure logits are dropped unless users specify return_context_logits=True
        if not return_context_logits:
            assert context_logits is None

        if not return_generation_logits:
            assert generation_logits is None

        if return_context_logits:
            assert isinstance(context_logits, torch.Tensor)

        if return_generation_logits:
            assert isinstance(generation_logits, torch.Tensor)

        if prompt_logprobs:
            assert prompt_logprobs_result
            prompt_tokens = output.prompt_token_ids[1:] + token_ids[:1]
            assert len(prompt_logprobs_result) == len(prompt_tokens)
            for token, step_logprobs in zip(prompt_tokens, prompt_logprobs_result):
                assert isinstance(step_logprobs, dict)  # top-k entries, not simple floats
                assert len(step_logprobs) in {prompt_logprobs, prompt_logprobs + 1}
                assert token in step_logprobs
                top_ranks = sorted(value.rank for value in step_logprobs.values())[:prompt_logprobs]
                assert top_ranks == list(range(1, prompt_logprobs + 1))

        if logprobs:
            assert logprobs_result
            assert len(logprobs_result) == len(token_ids)
            for token, step_logprobs in zip(token_ids, logprobs_result):
                assert isinstance(step_logprobs, dict)  # top-k entries, not simple floats
                assert len(step_logprobs) in {logprobs, logprobs + 1}
                assert token in step_logprobs
                logprob_items = [(value.logprob, value.rank) for value in step_logprobs.values()]
                sorted_by_rank = sorted(logprob_items, key=lambda x: x[1])
                assert [rank for _, rank in sorted_by_rank[:logprobs]] == list(
                    range(1, logprobs + 1)
                )
                for i in range(logprobs - 1):
                    assert sorted_by_rank[i][0] >= sorted_by_rank[i + 1][0]

    if streaming:

        async def task(id: int, prompt: str):
            logprobs_result_streaming = []
            async for output in llm.generate_async(prompt, sampling_params, streaming=True):
                logprobs_result_streaming += output.outputs[0].logprobs_diff

            # comparing streaming logprobs result to non-streaming
            assert logprobs_result_streaming == logprobs_result
            assert output.outputs[0].prompt_logprobs == prompt_logprobs_result

        async def main():
            tasks = [task(id, prompt) for id, prompt in enumerate(prompts)]
            await asyncio.gather(*tasks)

        asyncio.run(main())
