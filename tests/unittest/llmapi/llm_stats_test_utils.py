# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import os
import time

import pytest
from utils.util import altered_env

from tensorrt_llm import LLM
from tensorrt_llm.sampling_params import SamplingParams

from .llm_test_utils import global_kvcache_config, prompts
from .model_paths import llama_model_path


def is_idle_heartbeat(stats: dict) -> bool:
    """Whether a stats record is the queue snapshot of an idle engine.

    With iteration stats enabled an idle engine keeps reporting such a
    record, so a test that waits for the stats to run dry has to skip them.
    """
    ifb = stats.get("inflightBatchingStats") or {}
    return (
        stats.get("isQueueSnapshot", False)
        and not ifb.get("numScheduledRequests")
        and not ifb.get("numQueuedContextRequests")
        and not ifb.get("numQueuedGenRequests")
        and not stats.get("numActiveRequests")
        and not stats.get("numCompletedRequests")
        and not stats.get("numNewActiveRequests")
    )


_PP_ASYNC_RELAY_ENV = "TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE"


def _inline_pp_relay(pp_size: int) -> contextlib.AbstractContextManager:
    """Keep pipeline parallelism on the inline sample-state relay.

    ``validate_stats`` expects the micro-batch ids of the inline relay, which
    has ``pp_size`` micro-batch slots. The async relay
    (TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE=1) uses more slots and moves the id
    every iteration. The variable is pinned only when the inherited value is
    not the default, so the environment the test-session MPI pools were
    spawned with, and so their reuse, stays unchanged in CI.

    Args:
        pp_size: Pipeline-parallel size of the LLM under test.

    Returns:
        A context manager to build the LLM in.
    """
    if pp_size > 1 and os.environ.get(_PP_ASYNC_RELAY_ENV, "0") != "0":
        return altered_env(**{_PP_ASYNC_RELAY_ENV: "0"})
    return contextlib.nullcontext()


def validate_stats(
    *,
    results,
    pytorch_backend,
    max_tokens,
    prompt_len,
    pp_size=1,
    use_overlap=False,
    enable_chunked_prefill=False,
    enable_iter_req_stats=False,
):
    """Check the iteration stats of one request.

    With ``pp_size > 1`` the micro-batch id checks assume the inline
    sample-state relay (``pp_size`` micro-batch slots); the harnesses build
    their LLMs in ``_inline_pp_relay`` for that.
    """
    assert results
    for iter, result in enumerate(results):
        ifbStats = result["inflightBatchingStats"]
        print(f"iter: {iter}, ifbStats: {ifbStats}")

    # Filter out the results where no requests are scheduled
    results = [r for r in results if r["inflightBatchingStats"]["numScheduledRequests"] > 0]

    context_iterations = 2 if enable_chunked_prefill else 1
    generation_iterations = max_tokens - 1
    assert len(results) == context_iterations + generation_iterations

    microbatch_id = 0
    for iter, result in enumerate(results):
        ifbStats = result["inflightBatchingStats"]

        if iter < context_iterations:
            assert ifbStats["numScheduledRequests"] == 1, f"iter: {iter}"
            assert ifbStats["numContextRequests"] == 1, f"iter: {iter}"
            assert ifbStats["numGenRequests"] == 0, f"iter: {iter}"
            assert result["numActiveRequests"] == 1, f"iter: {iter}"
            assert ifbStats["microBatchId"] == microbatch_id, f"iter: {iter}"
        elif iter < (context_iterations + generation_iterations):
            assert ifbStats["numScheduledRequests"] == 1, f"iter: {iter}"
            assert ifbStats["numContextRequests"] == 0, f"iter: {iter}"
            assert ifbStats["numGenRequests"] == 1, f"iter: {iter}"
            assert result["numActiveRequests"] == 1, f"iter: {iter}"
            assert ifbStats["microBatchId"] == microbatch_id, f"iter: {iter}"

        # In pipeline parallel mode, increment microbatch_id for each context iteration except the last one,
        # since the context chunks can be scheduled in each iteration.
        if pp_size > 1 and iter < context_iterations - 1:
            microbatch_id += 1

        if enable_iter_req_stats:
            assert "requestStats" in result, f"iter: {iter}"
            req_stats = result["requestStats"]
            assert len(req_stats) == 1, f"iter: {iter}"
            req_stat = req_stats[0]
            if iter < (context_iterations - 1):
                # With the overlap scheduler or pipeline parallelism the request
                # stats are one iteration ahead: the first chunk already reports
                # the whole prompt prefilled. Otherwise they show the first
                # chunk: max_num_tokens (32) prefilled.
                stats_ahead = use_overlap or pp_size > 1
                expected_stage = "GENERATION_IN_PROGRESS" if stats_ahead else "CONTEXT_IN_PROGRESS"
                assert req_stat["stage"] == expected_stage, f"iter: {iter}"
                expected_position = prompt_len if stats_ahead else 32
                assert req_stat["contextPrefillPosition"] == expected_position, f"iter: {iter}"
                assert req_stat["numGeneratedTokens"] == 0, f"iter: {iter}"
            elif iter < (context_iterations - 1 + generation_iterations):
                assert req_stat["stage"] == "GENERATION_IN_PROGRESS", f"iter: {iter}"
                assert req_stat["contextPrefillPosition"] == prompt_len, f"iter: {iter}"
                assert req_stat["numGeneratedTokens"] == iter - (context_iterations - 1) + 1, (
                    f"iter: {iter}"
                )
            else:
                assert req_stat["stage"] == "GENERATION_COMPLETE", f"iter: {iter}"
                assert req_stat["contextPrefillPosition"] == prompt_len, f"iter: {iter}"
                assert req_stat["numGeneratedTokens"] == max_tokens, f"iter: {iter}"
            assert req_stat["scheduled"], f"iter: {iter}"

        expected_num_completed = 1 if iter == len(results) - 1 else 0

        # TODO: For some reason, with stats_async and TRT backend, numCompleted is 0 at first iteration
        if pytorch_backend:
            assert result["numCompletedRequests"] == expected_num_completed

            # Per-iteration request-aggregate fields populated by
            # PyExecutor._update_iter_stats inside inflightBatchingStats.
            # Assert presence (a missing key indicates a serializer or
            # RPC-path regression) and sane per-iteration values (a
            # zero-under-load value indicates a mis-wired populate block).
            new_aggregate_keys = (
                "numCtxKvTokens",
                "numGenKvTokens",
                "numQueuedContextRequests",
                "numQueuedCtxTokens",
                "numQueuedGenRequests",
                "numQueuedGenKvTokens",
                "numPausedKvTokens",
            )
            for k in new_aggregate_keys:
                assert k in ifbStats, f"iter {iter}: missing ifbStats key {k}"
                assert isinstance(ifbStats[k], int), (
                    f"iter {iter}: ifbStats key {k} not int (got {type(ifbStats[k])})"
                )
                assert ifbStats[k] >= 0, f"iter {iter}: ifbStats key {k} negative"

            if iter < context_iterations:
                # Prefill iteration: at least one scheduled context request
                # and nonzero numCtxTokens. numCtxTokens is sourced from
                # model_engine.iter_states after _forward_step for this
                # batch, so it is overlap-safe under every scheduler
                # configuration.
                assert ifbStats["numContextRequests"] >= 1, f"iter: {iter}"
                assert ifbStats["numGenRequests"] == 0, f"iter: {iter}"
                assert ifbStats["numCtxTokens"] > 0, f"iter: {iter}"
            else:
                # Generation iteration: at least one decode request with
                # nonzero total KV context length.
                assert ifbStats["numGenRequests"] >= 1, f"iter: {iter}"
                assert ifbStats["numGenKvTokens"] > 0, f"iter: {iter}"
                assert ifbStats["numContextRequests"] == 0, f"iter: {iter}"


def llm_get_stats_test_harness(
    tp_size: int = 1,
    pp_size: int = 1,
    return_context_logits: bool = False,
    pytorch_backend: bool = False,
    use_overlap: bool = False,
    enable_chunked_prefill: bool = False,
    enable_iter_req_stats: bool = False,
):
    if return_context_logits and pytorch_backend:
        pytest.skip("pytorch backend does not support context logits")

    if enable_iter_req_stats and not pytorch_backend:
        pytest.skip("enable_iter_req_stats not supported yet without pytorch backend")

    print("-------------")
    print("return_context_logits: ", return_context_logits)
    print("pytorch_backend: ", pytorch_backend)
    print("use_overlap: ", use_overlap)
    print("enable_chunked_prefill: ", enable_chunked_prefill)
    print("enable_iter_req_stats: ", enable_iter_req_stats)
    print("-------------")

    llm_args_extra = {}
    sampling_args_extra = {}
    if return_context_logits:
        llm_args_extra["gather_generation_logits"] = True
        sampling_args_extra["return_context_logits"] = True

    if enable_chunked_prefill:
        llm_args_extra["enable_chunked_prefill"] = True
        llm_args_extra["max_num_tokens"] = 32

    if pytorch_backend:
        llm_args_extra.update(
            dict(
                enable_iter_perf_stats=True,
                enable_iter_req_stats=enable_iter_req_stats,
                disable_overlap_scheduler=not use_overlap,
            )
        )

    with (
        _inline_pp_relay(pp_size),
        LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            **llm_args_extra,
        ) as llm,
    ):
        max_tokens = 5
        sampling_params = SamplingParams(max_tokens=max_tokens, **sampling_args_extra)

        long_prompts = ["A B C D E F G H I J K L M N O P Q R S T U V W X Y Z " * 2]

        prompt_len = None
        for output in llm.generate(long_prompts, sampling_params=sampling_params):
            print(output)
            prompt_len = len(output.prompt_token_ids)

        time.sleep(2)
        results = llm.get_stats(2)

        validate_stats(
            results=results,
            pp_size=pp_size,
            pytorch_backend=pytorch_backend,
            prompt_len=prompt_len,
            max_tokens=max_tokens,
            use_overlap=use_overlap,
            enable_chunked_prefill=enable_chunked_prefill,
            enable_iter_req_stats=enable_iter_req_stats,
        )

        assert not [r for r in llm.get_stats(0.5) if not is_idle_heartbeat(r)]

        # test that IterationResult()._done is properly set
        _ = llm.generate(prompts, sampling_params=sampling_params)
        assert [r for r in llm.get_stats(2) if not is_idle_heartbeat(r)]


def llm_get_stats_async_test_harness(
    tp_size: int = 1,
    pp_size: int = 1,
    return_context_logits: bool = False,
    pytorch_backend: bool = False,
    use_overlap: bool = False,
    enable_chunked_prefill: bool = False,
    enable_iter_req_stats: bool = False,
):
    if return_context_logits and pytorch_backend:
        pytest.skip("pytorch backend does not support context logits")

    if enable_iter_req_stats and not pytorch_backend:
        pytest.skip("enable_iter_req_stats not supported yet without pytorch backend")

    print("-------------")
    print("return_context_logits: ", return_context_logits)
    print("pytorch_backend: ", pytorch_backend)
    print("use_overlap: ", use_overlap)
    print("enable_chunked_prefill: ", enable_chunked_prefill)
    print("enable_iter_req_stats: ", enable_iter_req_stats)
    print("-------------")

    llm_args_extra = {}
    sampling_args_extra = {}
    if return_context_logits:
        sampling_args_extra["return_context_logits"] = True

    if enable_chunked_prefill:
        llm_args_extra["enable_chunked_prefill"] = True
        llm_args_extra["max_num_tokens"] = 32

    if pytorch_backend:
        llm_args_extra.update(
            dict(
                enable_iter_perf_stats=True,
                enable_iter_req_stats=enable_iter_req_stats,
                disable_overlap_scheduler=not use_overlap,
            )
        )

    with (
        _inline_pp_relay(pp_size),
        LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            **llm_args_extra,
        ) as llm,
    ):
        max_tokens = 6
        sampling_params = SamplingParams(max_tokens=max_tokens, **sampling_args_extra)

        long_prompts = ["A B C D E F G H I J K L M N O P Q R S T U V W X Y Z " * 2]

        prompt_len = None

        async def task0(first_output: asyncio.Event):
            nonlocal prompt_len
            async for output in llm.generate_async(
                long_prompts[0], streaming=True, sampling_params=sampling_params
            ):
                print(output)
                prompt_len = len(output.prompt_token_ids)
                first_output.set()
            assert first_output.is_set(), "generation yielded no outputs"

        async def task1(repetition_index: int, first_output: asyncio.Event):
            results = []
            await first_output.wait()
            completed = 0
            drain_until = None
            while True:
                timeout = 10.0 if drain_until is None else drain_until - time.monotonic()
                if timeout <= 0:
                    break
                received = False
                stats_stream = llm.get_stats_async(timeout)
                async for stats in stats_stream:
                    received = True
                    results.append(stats)
                    if pytorch_backend:
                        completed += stats["numCompletedRequests"]
                        assert completed <= 1, "Multiple completions for one request"
                        if completed:
                            if drain_until is None:
                                # Refetch worker snapshots before submitting the next request.
                                drain_until = time.monotonic() + 0.5
                            # A proxy iterator only drains its current RPC snapshot.
                            stats_stream.set_timeout(0.01)
                            if time.monotonic() >= drain_until:
                                break
                if not pytorch_backend or not received:
                    break

            assert results
            if pytorch_backend:
                assert completed == 1
            if not use_overlap:
                validate_stats(
                    results=results,
                    pp_size=pp_size,
                    pytorch_backend=pytorch_backend,
                    max_tokens=max_tokens,
                    prompt_len=prompt_len,
                    use_overlap=use_overlap,
                    # After the first repetition, context will be reused and there will be no chunking.
                    enable_chunked_prefill=enable_chunked_prefill
                    if repetition_index == 0
                    else False,
                    enable_iter_req_stats=enable_iter_req_stats,
                )

        async def main():
            for repetition_index in range(2):  # test recurrent usage
                first_output = asyncio.Event()
                await asyncio.wait_for(
                    asyncio.gather(task0(first_output), task1(repetition_index, first_output)),
                    timeout=60,
                )

        asyncio.run(main())
