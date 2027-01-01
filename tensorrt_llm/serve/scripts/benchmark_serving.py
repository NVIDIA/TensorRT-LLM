# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adopted from
# https://github.com/vllm-project/vllm/blob/200bbf92e8861e2458a6f90bca73f40cc3b1ad1f/benchmarks/benchmark_serving.py
# SPDX-License-Identifier: Apache-2.0
r"""Benchmark online serving throughput.

On the server side, run one of the following commands:
    TensorRT LLM OpenAI API server
    trtllm-serve <your_model>

On the client side, run:
    python benchmarks/benchmark_serving.py \
        --model <your_model> \
        --dataset-name sharegpt \
        --dataset-path <path to dataset> \
        --request-rate <request_rate> # By default <request_rate> is inf
        --num-prompts <num_prompts> # By default <num_prompts> is 1000

"""
import argparse
import asyncio
import gc
import json
import os
import random
import time
import warnings
from argparse import ArgumentParser as FlexibleArgumentParser
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import aiohttp
import numpy as np
from tqdm.asyncio import tqdm
from transformers import PreTrainedTokenizerBase

# isort: off
from tensorrt_llm.serve.scripts.backend_request_func import (
    AIOHTTP_TIMEOUT, ASYNC_REQUEST_FUNCS, OPENAI_COMPATIBLE_BACKENDS,
    RequestFuncInput, RequestFuncOutput, get_tokenizer)
from tensorrt_llm.serve.scripts.benchmark_dataset import (
    AIMODataset, BurstGPTDataset, ConversationDataset, CustomDataset,
    HuggingFaceDataset, InstructCoderDataset, RandomConversations,
    RandomDataset, RandomImageDataset, SampleRequest, ShareGPTDataset,
    SonnetDataset, VisionArenaDataset)
from tensorrt_llm.serve.scripts.benchmark_utils import (
    convert_to_pytorch_benchmark_format, write_to_json)
from tensorrt_llm.serve.scripts.time_breakdown import RequestTimeBreakdown
# isort: on

MILLISECONDS_TO_SECONDS_CONVERSION = 1000


@dataclass
class BenchmarkMetrics:
    completed: int
    total_input: int
    total_output: int
    request_throughput: float
    request_goodput: float
    output_throughput: float
    total_token_throughput: float
    mean_ttft_ms: float | None
    median_ttft_ms: float | None
    std_ttft_ms: float | None
    percentiles_ttft_ms: list[tuple[float, float | None]]
    mean_tpot_ms: float | None
    median_tpot_ms: float | None
    std_tpot_ms: float | None
    percentiles_tpot_ms: list[tuple[float, float | None]]
    mean_itl_ms: float | None
    median_itl_ms: float | None
    std_itl_ms: float | None
    percentiles_itl_ms: list[tuple[float, float | None]]
    # E2EL stands for end-to-end latency per request.
    # It is the time taken on the client side from sending
    # a request to receiving a complete response.
    mean_e2el_ms: float
    median_e2el_ms: float
    std_e2el_ms: float
    percentiles_e2el_ms: list[tuple[float, float]]
    tput_user: list[float]
    # Energy metrics
    total_energy_j: Optional[float]
    output_tps_per_w: Optional[float]
    total_gpu_power_w: Optional[float]
    # Statistics for avg_decoded_tokens_per_iter across all requests
    mean_avg_decoded_tokens_per_iter: float
    min_avg_decoded_tokens_per_iter: float
    max_avg_decoded_tokens_per_iter: float
    median_avg_decoded_tokens_per_iter: float
    std_avg_decoded_tokens_per_iter: float
    percentiles_avg_decoded_tokens_per_iter: list[tuple[float, float]]
    # Prompt tokens served from the server's KV cache (usage cached_tokens) and
    # the rest, which the server computed; None if the server did not report.
    total_cached_tokens: Optional[int] = None
    cache_hit_ratio: Optional[float] = None
    mean_cached_tokens: Optional[float] = None
    median_cached_tokens: Optional[float] = None
    mean_computed_tokens: Optional[float] = None
    median_computed_tokens: Optional[float] = None


async def get_request(
    input_requests: list[SampleRequest],
    request_rate: float,
    burstiness: float = 1.0,
) -> AsyncGenerator[SampleRequest, None]:
    """
    Asynchronously generates requests at a specified rate
    with OPTIONAL burstiness.

    Args:
        input_requests:
            A list of input requests, each represented as a SampleRequest.
        request_rate:
            The rate at which requests are generated (requests/s).
        burstiness (optional):
            The burstiness factor of the request generation.
            Only takes effect when request_rate is not inf.
            Default value is 1, which follows a Poisson process.
            Otherwise, the request intervals follow a gamma distribution.
            A lower burstiness value (0 < burstiness < 1) results
            in more bursty requests, while a higher burstiness value
            (burstiness > 1) results in a more uniform arrival of requests.
    """
    input_requests: Iterable[SampleRequest] = iter(input_requests)

    # Calculate scale parameter theta to maintain the desired request_rate.
    assert burstiness > 0, (
        f"A positive burstiness factor is expected, but given {burstiness}.")
    theta = 1.0 / (request_rate * burstiness)
    for request in input_requests:
        yield request
        if request_rate == float("inf"):
            # If the request rate is infinity, then we don't need to wait.
            continue

        # Sample the request interval from the gamma distribution.
        # If burstiness is 1, it follows exponential distribution.
        interval = np.random.gamma(shape=burstiness, scale=theta)
        # The next request will be sent after the interval.
        await asyncio.sleep(interval)


def calculate_metrics(
    input_requests: list[SampleRequest],
    outputs: list[RequestFuncOutput],
    dur_s: float,
    tokenizer: PreTrainedTokenizerBase,
    selected_percentile_metrics: list[str],
    selected_percentiles: list[float],
    goodput_config_dict: dict[str, float],
    total_energy: Optional[float] = None,
    total_energy_query_time: Optional[float] = None,
) -> tuple[BenchmarkMetrics, list[int]]:
    actual_output_lens: list[int] = []
    total_input = 0
    completed = 0
    good_completed = 0
    itls: list[float] = []
    tpots: list[float] = []
    all_tpots: list[float | None] = []
    all_ttfts: list[float | None] = []
    ttfts: list[float] = []
    e2els: list[float] = []
    tput_user: list[float] = []
    avg_decoded_tokens_per_iter_list: list[float] = []
    cached_tokens: list[int] = []
    computed_tokens: list[int] = []
    error_counts: dict[str, int] = {}
    for i in range(len(outputs)):
        if outputs[i].exception_type:
            exception_type = outputs[i].exception_type
            error_counts[exception_type] = error_counts.get(exception_type,
                                                            0) + 1
        if outputs[i].success:
            output_len = outputs[i].output_tokens
            if not output_len:
                # We use the tokenizer to count the number of output tokens
                # for some serving backends instead of looking at
                # len(outputs[i].itl) since multiple output tokens may be
                # bundled together
                # Note : this may inflate the output token count slightly
                output_len = len(
                    tokenizer(outputs[i].generated_text,
                              add_special_tokens=False).input_ids)
            actual_output_lens.append(output_len)
            total_input += input_requests[i].prompt_len
            # Non-streaming backends use -1 when TTFT cannot be measured.
            # Keep missing values aligned for per-request SLO evaluation.
            ttft = outputs[i].ttft if outputs[i].ttft >= 0 else None
            all_ttfts.append(ttft)
            tpot = None
            if ttft is not None:
                ttfts.append(ttft)
                # A single-token response has no decode interval. Preserve its
                # zero TPOT for goodput, but exclude it from TPOT statistics.
                tpot = 0.0
                if output_len > 1:
                    tpot = (outputs[i].latency - ttft) / (output_len - 1)
                    tpots.append(tpot)
                itls += outputs[i].itl
            all_tpots.append(tpot)
            e2els.append(outputs[i].latency)
            tput_user.append(output_len / (outputs[i].latency))
            completed += 1
            if outputs[i].cached_tokens is not None:
                cached_tokens.append(outputs[i].cached_tokens)
                computed_tokens.append(input_requests[i].prompt_len -
                                       outputs[i].cached_tokens)

            # Collect avg_decoded_tokens_per_iter for all requests
            if hasattr(outputs[i], 'avg_decoded_tokens_per_iter'
                       ) and outputs[i].avg_decoded_tokens_per_iter is not None:
                avg_decoded_tokens_per_iter_list.append(
                    outputs[i].avg_decoded_tokens_per_iter)
        else:
            actual_output_lens.append(0)

    total_error_count = sum(error_counts.values())
    for exception_type, count in error_counts.items():
        print(f"Error type: {exception_type}, Count: {count} requests")
    print(f"Total failed requests: {total_error_count}")

    if goodput_config_dict:
        valid_metrics = []
        slo_values = []

        if "ttft" in goodput_config_dict:
            valid_metrics.append(all_ttfts)
            slo_values.append(goodput_config_dict["ttft"] /
                              MILLISECONDS_TO_SECONDS_CONVERSION)
        if "tpot" in goodput_config_dict:
            valid_metrics.append(all_tpots)
            slo_values.append(goodput_config_dict["tpot"] /
                              MILLISECONDS_TO_SECONDS_CONVERSION)
        if "e2el" in goodput_config_dict:
            valid_metrics.append(e2els)
            slo_values.append(goodput_config_dict["e2el"] /
                              MILLISECONDS_TO_SECONDS_CONVERSION)

        for req_metric in zip(*valid_metrics):
            is_good_req = all(r is not None and s >= r
                              for s, r in zip(slo_values, req_metric))
            if is_good_req:
                good_completed += 1

    if completed == 0:
        warnings.warn(
            "All requests failed. This is likely due to a misconfiguration "
            "on the benchmark arguments.",
            stacklevel=2)

    # Compute energy-derived metrics
    total_output_tokens = sum(actual_output_lens)
    if total_energy is not None and total_energy > 0:
        output_tps_per_w = total_output_tokens / total_energy
        total_gpu_power_w = total_energy / total_energy_query_time if total_energy_query_time > 0 else 0.0
    else:
        output_tps_per_w = None
        total_gpu_power_w = None

    metrics = BenchmarkMetrics(
        completed=completed,
        total_input=total_input,
        total_output=sum(actual_output_lens),
        request_throughput=completed / dur_s,
        request_goodput=good_completed / dur_s,
        output_throughput=sum(actual_output_lens) / dur_s,
        total_token_throughput=(total_input + sum(actual_output_lens)) / dur_s,
        mean_ttft_ms=float(np.mean(ttfts)) * 1000 if ttfts else None,
        std_ttft_ms=float(np.std(ttfts)) * 1000 if ttfts else None,
        median_ttft_ms=float(np.median(ttfts)) * 1000 if ttfts else None,
        percentiles_ttft_ms=[
            (p, float(np.percentile(ttfts, p)) * 1000 if ttfts else None)
            for p in selected_percentiles
        ],
        mean_tpot_ms=float(np.mean(tpots)) * 1000 if tpots else None,
        std_tpot_ms=float(np.std(tpots)) * 1000 if tpots else None,
        median_tpot_ms=float(np.median(tpots)) * 1000 if tpots else None,
        percentiles_tpot_ms=[
            (p, float(np.percentile(tpots, p)) * 1000 if tpots else None)
            for p in selected_percentiles
        ],
        mean_itl_ms=float(np.mean(itls)) * 1000 if itls else None,
        std_itl_ms=float(np.std(itls)) * 1000 if itls else None,
        median_itl_ms=float(np.median(itls)) * 1000 if itls else None,
        percentiles_itl_ms=[
            (p, float(np.percentile(itls, p)) * 1000 if itls else None)
            for p in selected_percentiles
        ],
        mean_e2el_ms=np.mean(e2els or 0) * 1000,
        std_e2el_ms=np.std(e2els or 0) * 1000,
        median_e2el_ms=np.median(e2els or 0) * 1000,
        percentiles_e2el_ms=[(p, np.percentile(e2els or 0, p) * 1000)
                             for p in selected_percentiles],
        tput_user=np.mean(tput_user or 0),
        total_energy_j=total_energy,
        output_tps_per_w=output_tps_per_w,
        total_gpu_power_w=total_gpu_power_w,
        mean_avg_decoded_tokens_per_iter=np.mean(
            avg_decoded_tokens_per_iter_list or 0),
        min_avg_decoded_tokens_per_iter=np.min(avg_decoded_tokens_per_iter_list)
        if avg_decoded_tokens_per_iter_list else 0.0,
        max_avg_decoded_tokens_per_iter=np.max(avg_decoded_tokens_per_iter_list)
        if avg_decoded_tokens_per_iter_list else 0.0,
        median_avg_decoded_tokens_per_iter=np.median(
            avg_decoded_tokens_per_iter_list or 0),
        std_avg_decoded_tokens_per_iter=np.std(avg_decoded_tokens_per_iter_list
                                               or 0),
        percentiles_avg_decoded_tokens_per_iter=[
            (p, np.percentile(avg_decoded_tokens_per_iter_list or 0, p))
            for p in selected_percentiles
        ],
    )
    if cached_tokens:
        metrics.total_cached_tokens = sum(cached_tokens)
        metrics.cache_hit_ratio = sum(cached_tokens) / (sum(cached_tokens) +
                                                        sum(computed_tokens))
        metrics.mean_cached_tokens = float(np.mean(cached_tokens))
        metrics.median_cached_tokens = float(np.median(cached_tokens))
        metrics.mean_computed_tokens = float(np.mean(computed_tokens))
        metrics.median_computed_tokens = float(np.median(computed_tokens))
    return metrics, actual_output_lens


async def prime_conversations(
    conversations: RandomConversations,
    request_func: Callable,
    make_request_input: Callable[[SampleRequest, bytes], RequestFuncInput],
    streaming: bool,
    max_concurrency: Optional[int],
) -> dict[str, Any]:
    """Send turn 0 of every conversation so its history is in the KV cache."""
    num_conversations = conversations.num_conversations
    concurrency = min(num_conversations, max_concurrency or num_conversations)
    print(f"Priming {num_conversations} conversations, "
          f"{concurrency} at a time...")
    semaphore = asyncio.Semaphore(concurrency)
    start_time = time.perf_counter()
    async with aiohttp.ClientSession(trust_env=True,
                                     timeout=AIOHTTP_TIMEOUT,
                                     connector=aiohttp.TCPConnector(
                                         limit=0,
                                         limit_per_host=0,
                                         force_close=True)) as session:

        async def prime(conversation: int) -> RequestFuncOutput:
            async with semaphore:
                return await request_func(request_func_input=make_request_input(
                    conversations.priming_requests[conversation],
                    conversations.priming_prompt_json(conversation)),
                                          streaming=streaming,
                                          session=session)

        outputs = await asyncio.gather(
            *(prime(conversation) for conversation in range(num_conversations)))
    duration = time.perf_counter() - start_time

    failed = [output for output in outputs if not output.success]
    if failed:
        raise ValueError(
            f"{len(failed)} of {num_conversations} priming requests failed. "
            f"First error: {failed[0].error}")
    prompt_tokens = sum(request.prompt_len
                        for request in conversations.priming_requests)
    reported = [
        output.cached_tokens for output in outputs
        if output.cached_tokens is not None
    ]
    cached_tokens = sum(reported) if reported else None
    print(f"Primed {num_conversations} conversations in {duration:.2f} s: "
          f"{prompt_tokens} prompt tokens, {cached_tokens} served from cache.")
    return {
        "num_conversations": num_conversations,
        "history_len": conversations.priming_requests[0].prompt_len,
        "priming_duration": duration,
        "priming_prompt_tokens": prompt_tokens,
        "priming_cached_tokens": cached_tokens,
    }


async def benchmark(
    backend: str,
    api_url: str,
    base_url: str,
    model_id: str,
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
    input_requests: list[SampleRequest],
    logprobs: Optional[int],
    request_rate: float,
    burstiness: float,
    disable_tqdm: bool,
    profile: bool,
    selected_percentile_metrics: list[str],
    selected_percentiles: list[float],
    ignore_eos: bool,
    goodput_config_dict: dict[str, float],
    max_concurrency: Optional[int],
    lora_modules: Optional[Iterable[str]],
    extra_body: Optional[dict],
    streaming: bool,
    no_test_input: bool = False,
    conversations: Optional[RandomConversations] = None,
):
    if backend in ASYNC_REQUEST_FUNCS:
        request_func = ASYNC_REQUEST_FUNCS[backend]
    else:
        raise ValueError(f"Unknown backend: {backend}")

    def conversation_request_input(request: SampleRequest,
                                   prompt_json: bytes) -> RequestFuncInput:
        return RequestFuncInput(
            model=model_id,
            model_name=model_name,
            prompt=None,
            prompt_json=prompt_json,
            api_url=api_url,
            prompt_len=request.prompt_len,
            output_len=request.expected_output_len,
            logprobs=logprobs,
            ignore_eos=ignore_eos,
            extra_body={
                **(extra_body or {}), "conversation_params": {
                    "conversation_id": request.conversation_id
                }
            },
        )

    # The conversations' priming turns take the place of the test request.
    if not no_test_input and conversations is None:
        print("Starting initial single prompt test run...")
        test_prompt, test_prompt_len, test_output_len, test_mm_content = \
            input_requests[0].prompt, input_requests[0].prompt_len, \
            input_requests[0].expected_output_len, input_requests[0].multi_modal_data

        assert test_mm_content is None or isinstance(
            test_mm_content, list) and all(
                isinstance(item, dict) for item in test_mm_content)
        test_input = RequestFuncInput(
            model=model_id,
            model_name=model_name,
            prompt=test_prompt,
            api_url=api_url,
            prompt_len=test_prompt_len,
            output_len=test_output_len,
            logprobs=logprobs,
            ignore_eos=ignore_eos,
            extra_body=extra_body,
            multi_modal_content=test_mm_content,
        )

        test_output = await request_func(request_func_input=test_input,
                                         streaming=streaming)
        if not test_output.success:
            raise ValueError(
                "Initial test run failed - Please make sure benchmark arguments "
                f"are correctly specified. Error: {test_output.error}")
        else:
            print("Initial test run completed. Starting main benchmark run...")
    else:
        print("Skipping initial test run. Starting main benchmark run...")

    priming_result = {}
    if conversations is not None:
        priming_result = await prime_conversations(conversations, request_func,
                                                   conversation_request_input,
                                                   streaming, max_concurrency)

    if lora_modules:
        # For each input request, choose a LoRA module at random.
        lora_modules = iter(
            [random.choice(lora_modules) \
                for _ in range(len(input_requests))])

    profile_request = input_requests[0] if profile else None
    if profile_request is not None:
        print("Starting profiler...")
        profile_input = RequestFuncInput(
            model=model_id,
            model_name=model_name,
            prompt=profile_request.prompt,
            api_url=base_url + "/start_profile",
            prompt_len=profile_request.prompt_len,
            output_len=profile_request.expected_output_len,
            logprobs=logprobs,
            ignore_eos=ignore_eos,
            extra_body=extra_body,
            multi_modal_content=profile_request.multi_modal_data,
        )
        profile_output = await request_func(request_func_input=profile_input,
                                            streaming=streaming)
        if profile_output.success:
            print("Profiler started")

    if burstiness == 1.0:
        distribution = "Poisson process"
    else:
        distribution = "Gamma distribution"

    print(f"Traffic request rate: {request_rate}")
    print(f"Burstiness factor: {burstiness} ({distribution})")
    print(f"Maximum request concurrency: {max_concurrency}")

    pbar = None if disable_tqdm else tqdm(total=len(input_requests),
                                          desc="Benchmarking")

    # This can be used once the minimum Python version is 3.10 or higher,
    # and it will simplify the code in limited_request_func.
    #    semaphore = (asyncio.Semaphore(max_concurrency)
    #                 if max_concurrency else contextlib.nullcontext())
    semaphore = (asyncio.Semaphore(max_concurrency)
                 if max_concurrency else None)

    async def limited_request_func(request_func_input, streaming, pbar,
                                   session):
        if semaphore is None:
            return await request_func(request_func_input=request_func_input,
                                      streaming=streaming,
                                      pbar=pbar,
                                      session=session)
        async with semaphore:
            return await request_func(request_func_input=request_func_input,
                                      streaming=streaming,
                                      pbar=pbar,
                                      session=session)

    # Query energy metrics before benchmark
    energy_start = await fetch_energy_metrics(base_url)

    benchmark_start_time = time.perf_counter()
    tasks: list[asyncio.Task] = []
    session = aiohttp.ClientSession(trust_env=True,
                                    timeout=AIOHTTP_TIMEOUT,
                                    connector=aiohttp.TCPConnector(
                                        limit=0,
                                        limit_per_host=0,
                                        force_close=True))

    if conversations is not None:
        # Each worker takes an idle conversation, sends its next turn and puts
        # it back, so a conversation never has two turns in flight.
        outputs: list[RequestFuncOutput] = [None] * len(input_requests)
        idle_conversations = deque(range(conversations.num_conversations))

        async def drive_conversations():
            while idle_conversations:
                conversation = idle_conversations.popleft()
                turn = conversations.next_turn(conversation)
                if turn is None:
                    continue
                index, prompt_json = turn
                outputs[index] = await request_func(
                    request_func_input=conversation_request_input(
                        input_requests[index], prompt_json),
                    streaming=streaming,
                    pbar=pbar,
                    session=session)
                idle_conversations.append(conversation)

        num_workers = min(conversations.num_conversations, max_concurrency
                          or conversations.num_conversations)
        await asyncio.gather(*(drive_conversations()
                               for _ in range(num_workers)))
    else:
        i = 0
        async for request in get_request(input_requests, request_rate,
                                         burstiness):
            prompt, prompt_len, output_len, mm_content = request.prompt, \
                request.prompt_len, request.expected_output_len, request.multi_modal_data

            req_model_id, req_model_name = model_id, model_name
            if lora_modules:
                req_lora_module = next(lora_modules)
                req_model_id, req_model_name = req_lora_module, req_lora_module

            request_func_input = RequestFuncInput(
                model=req_model_id,
                model_name=req_model_name,
                prompt=prompt,
                api_url=api_url,
                prompt_len=prompt_len,
                output_len=output_len,
                logprobs=logprobs,
                ignore_eos=ignore_eos,
                extra_body=extra_body,
                multi_modal_content=mm_content,
            )
            tasks.append(
                asyncio.create_task(
                    limited_request_func(request_func_input=request_func_input,
                                         streaming=streaming,
                                         pbar=pbar,
                                         session=session)))
            i += 1
        outputs: list[RequestFuncOutput] = await asyncio.gather(*tasks)

    if profile_request is not None:
        print("Stopping profiler...")
        profile_input = RequestFuncInput(
            model=model_id,
            prompt=profile_request.prompt,
            api_url=base_url + "/stop_profile",
            prompt_len=profile_request.prompt_len,
            output_len=profile_request.expected_output_len,
            logprobs=logprobs,
            multi_modal_content=profile_request.multi_modal_data,
        )
        profile_output = await request_func(request_func_input=profile_input,
                                            streaming=streaming,
                                            session=session)
        if profile_output.success:
            print("Profiler stopped")

    if pbar is not None:
        pbar.close()

    benchmark_duration = time.perf_counter() - benchmark_start_time

    # Query energy metrics after benchmark
    energy_end = await fetch_energy_metrics(base_url)

    # Close the session
    await session.close()

    # Compute energy delta for this benchmark run
    total_energy, total_energy_query_time = None, None
    if (energy_start is not None and energy_end is not None
            and "total_energy_j" in energy_start
            and "total_energy_j" in energy_end):
        total_energy = (energy_end["total_energy_j"] -
                        energy_start["total_energy_j"])
        total_energy_query_time = energy_end["query_time"] - energy_start[
            "query_time"]

    metrics, actual_output_lens = calculate_metrics(
        input_requests=input_requests,
        outputs=outputs,
        dur_s=benchmark_duration,
        tokenizer=tokenizer,
        selected_percentile_metrics=selected_percentile_metrics,
        selected_percentiles=selected_percentiles,
        goodput_config_dict=goodput_config_dict,
        total_energy=total_energy,
        total_energy_query_time=total_energy_query_time,
    )

    print("{s:{c}^{n}}".format(s=' Serving Benchmark Result ', n=50, c='='))
    print("{:<40} {:<10}".format("Total requests:", len(outputs)))
    print("{:<40} {:<10}".format("Successful requests:", metrics.completed))
    print("{:<40} {:<10}".format("Failed requests:",
                                 len(outputs) - metrics.completed))
    print("{:<40} {:<10.2f}".format("Benchmark duration (s):",
                                    benchmark_duration))
    print("{:<40} {:<10}".format("Total input tokens:", metrics.total_input))
    print("{:<40} {:<10}".format("Total generated tokens:",
                                 metrics.total_output))
    print("{:<40} {:<10.2f}".format("Request throughput (req/s):",
                                    metrics.request_throughput))
    if goodput_config_dict:
        print("{:<40} {:<10.2f}".format("Request goodput (req/s):",
                                        metrics.request_goodput))
    print("{:<40} {:<10.2f}".format("Output token throughput (tok/s):",
                                    metrics.output_throughput))
    print("{:<40} {:<10.2f}".format("Total Token throughput (tok/s):",
                                    metrics.total_token_throughput))
    print("{:<40} {:<10.2f}".format("User throughput (tok/s):",
                                    metrics.tput_user))
    if metrics.total_cached_tokens is not None:
        print("{:<40} {:<10}".format("Total cached prompt tokens:",
                                     metrics.total_cached_tokens))
        print("{:<40} {:<10.4f}".format("Cache hit ratio:",
                                        metrics.cache_hit_ratio))
        print("{:<40} {:<10.2f}".format("Mean cached tokens per request:",
                                        metrics.mean_cached_tokens))
        print("{:<40} {:<10.2f}".format("Mean computed tokens per request:",
                                        metrics.mean_computed_tokens))

    if len(outputs) - metrics.completed > 0:
        print(
            f"=======================!FAILED REQUESTS!=======================")
        print(f"Total failed requests: {len(outputs) - metrics.completed}")
        print(
            f"=====================!CHECK LOG FOR ERRORS!====================")

    measured_ttfts = [
        output.ttft if output.success and output.ttft >= 0 else None
        for output in outputs
    ]
    result = {
        "duration": benchmark_duration,
        "completed": metrics.completed,
        "total_input_tokens": metrics.total_input,
        "total_output_tokens": metrics.total_output,
        "request_throughput": metrics.request_throughput,
        "request_goodput:":
        metrics.request_goodput if goodput_config_dict else None,
        "output_throughput": metrics.output_throughput,
        "total_token_throughput": metrics.total_token_throughput,
        "user_throughput": metrics.tput_user,
        "avg_decoded_tokens_per_iter": {
            "mean": metrics.mean_avg_decoded_tokens_per_iter,
            "min": metrics.min_avg_decoded_tokens_per_iter,
            "max": metrics.max_avg_decoded_tokens_per_iter,
            "median": metrics.median_avg_decoded_tokens_per_iter,
            "std": metrics.std_avg_decoded_tokens_per_iter,
            "percentiles": {
                f"p{p}": v
                for p, v in metrics.percentiles_avg_decoded_tokens_per_iter
            }
        },
        "input_lens": [output.prompt_len for output in outputs],
        "output_lens": actual_output_lens,
        "ttfts": measured_ttfts,
        "itls": [output.itl for output in outputs],
        "e2els": [output.latency for output in outputs],
        "generated_texts": [output.generated_text for output in outputs],
        "errors": [output.error for output in outputs],
    }

    if metrics.total_cached_tokens is not None:
        result.update({
            "total_cached_tokens":
            metrics.total_cached_tokens,
            "cache_hit_ratio":
            metrics.cache_hit_ratio,
            "mean_cached_tokens":
            metrics.mean_cached_tokens,
            "median_cached_tokens":
            metrics.median_cached_tokens,
            "mean_computed_tokens":
            metrics.mean_computed_tokens,
            "median_computed_tokens":
            metrics.median_computed_tokens,
            "cached_tokens": [output.cached_tokens for output in outputs],
        })
    if conversations is not None:
        result.update(priming_result)
        result["turns_per_conversation"] = (len(input_requests) /
                                            conversations.num_conversations)

    if metrics.total_energy_j is not None:
        result["energy"] = {
            "total_energy_j": metrics.total_energy_j,
            "output_tps_per_w": metrics.output_tps_per_w,
            "total_gpu_power_w": metrics.total_gpu_power_w,
        }

    def format_metric(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.2f}"

    def process_one_metric(
        # E.g., "ttft"
        metric_attribute_name: str,
        # E.g., "TTFT"
        metric_name: str,
        # E.g., "Time to First Token"
        metric_header: str,
        # E.g., "ms" or "" for no unit
        unit_suffix: str = "ms",
    ):
        # This function prints and adds statistics of the specified metric.
        # Skip if not in selected metrics (except avg_decoded_tokens_per_iter which has its own condition)
        if (metric_attribute_name not in selected_percentile_metrics
                and metric_attribute_name != "avg_decoded_tokens_per_iter"):
            return

        # Build attribute suffix (e.g., "_ms" or "")
        attr_suffix = f"_{unit_suffix}" if unit_suffix else ""
        # Build display unit (e.g., " (ms)" or "")
        display_unit = f" ({unit_suffix})" if unit_suffix else ""

        print("{s:{c}^{n}}".format(s=metric_header, n=50, c='-'))
        print("{:<40} {:<10}".format(
            f"Mean {metric_name}{display_unit}:",
            format_metric(
                getattr(metrics,
                        f"mean_{metric_attribute_name}{attr_suffix}"))))
        print("{:<40} {:<10}".format(
            f"Median {metric_name}{display_unit}:",
            format_metric(
                getattr(metrics,
                        f"median_{metric_attribute_name}{attr_suffix}"))))
        if hasattr(metrics, f"std_{metric_attribute_name}{attr_suffix}"):
            print("{:<40} {:<10}".format(
                f"Std Dev {metric_name}{display_unit}:",
                format_metric(
                    getattr(metrics,
                            f"std_{metric_attribute_name}{attr_suffix}"))))
            result[f"std_{metric_attribute_name}{attr_suffix}"] = getattr(
                metrics, f"std_{metric_attribute_name}{attr_suffix}")
        if hasattr(metrics, f"min_{metric_attribute_name}{attr_suffix}"):
            print("{:<40} {:<10}".format(
                f"Min {metric_name}{display_unit}:",
                format_metric(
                    getattr(metrics,
                            f"min_{metric_attribute_name}{attr_suffix}"))))
            result[f"min_{metric_attribute_name}{attr_suffix}"] = getattr(
                metrics, f"min_{metric_attribute_name}{attr_suffix}")
        if hasattr(metrics, f"max_{metric_attribute_name}{attr_suffix}"):
            print("{:<40} {:<10}".format(
                f"Max {metric_name}{display_unit}:",
                format_metric(
                    getattr(metrics,
                            f"max_{metric_attribute_name}{attr_suffix}"))))
            result[f"max_{metric_attribute_name}{attr_suffix}"] = getattr(
                metrics, f"max_{metric_attribute_name}{attr_suffix}")

        result[f"mean_{metric_attribute_name}{attr_suffix}"] = getattr(
            metrics, f"mean_{metric_attribute_name}{attr_suffix}")
        result[f"median_{metric_attribute_name}{attr_suffix}"] = getattr(
            metrics, f"median_{metric_attribute_name}{attr_suffix}")

        for p, value in getattr(
                metrics, f"percentiles_{metric_attribute_name}{attr_suffix}"):
            p_word = str(int(p)) if int(p) == p else str(p)
            print("{:<40} {:<10}".format(
                f"P{p_word} {metric_name}{display_unit}:",
                format_metric(value)))
            result[f"p{p_word}_{metric_attribute_name}{attr_suffix}"] = value

    # Print avg_decoded_tokens_per_iter statistics if available
    if metrics.mean_avg_decoded_tokens_per_iter > 0.0:
        process_one_metric("avg_decoded_tokens_per_iter",
                           "Avg Decoded Tokens per Iter",
                           "Avg Decoded Tokens per Iter",
                           unit_suffix="")

    process_one_metric("ttft", "TTFT", "Time to First Token")
    process_one_metric("tpot", "TPOT",
                       "Time per Output Token (excl. 1st token)")
    process_one_metric("itl", "ITL", "Inter-token Latency")
    process_one_metric("e2el", "E2EL", "End-to-end Latency")

    if metrics.total_energy_j is not None:
        print("{s:{c}^{n}}".format(s=' Energy Metrics ', n=50, c='-'))
        print("{:<40} {:<10.4f}".format("Total Energy (J):",
                                        metrics.total_energy_j))
        print("{:<40} {:<10.4f}".format(
            "Output Tokens per Second per Watt (tps/W):",
            metrics.output_tps_per_w))
        print("{:<40} {:<10.4f}".format("Total GPU Power (W):",
                                        metrics.total_gpu_power_w))

    print("=" * 50)

    return result


def check_goodput_args(args):
    # Check and parse goodput arguments
    goodput_config_dict = {}
    VALID_NAMES = ["ttft", "tpot", "e2el"]
    if args.goodput:
        goodput_config_dict = parse_goodput(args.goodput)
        for slo_name, slo_val in goodput_config_dict.items():
            if slo_name not in VALID_NAMES:
                raise ValueError(
                    f"Invalid metric name found, {slo_name}: {slo_val}. "
                    "The service level objective name should be one of "
                    f"{str(VALID_NAMES)}. ")
            if slo_val < 0:
                raise ValueError(f"Invalid value found, {slo_name}: {slo_val}. "
                                 "The service level objective value should be "
                                 "non-negative.")
    if args.non_streaming and {"ttft", "tpot"} & goodput_config_dict.keys():
        raise ValueError(
            "TTFT and TPOT goodput objectives require streaming responses. "
            "Use an e2el objective with --non-streaming.")
    return goodput_config_dict


def parse_goodput(slo_pairs):
    goodput_config_dict = {}
    try:
        for slo_pair in slo_pairs:
            slo_name, slo_val = slo_pair.split(":")
            goodput_config_dict[slo_name] = float(slo_val)
    except ValueError as err:
        raise argparse.ArgumentTypeError(
            "Invalid format found for service level objectives. "
            "Specify service level objectives for goodput as \"KEY:VALUE\" "
            "pairs, where the key is a metric name, and the value is a "
            "number in milliseconds.") from err
    return goodput_config_dict


def save_to_pytorch_benchmark_format(args: argparse.Namespace,
                                     results: dict[str, Any],
                                     file_name: str) -> None:
    metrics = [
        "median_ttft_ms", "mean_ttft_ms", "std_ttft_ms", "p99_ttft_ms",
        "mean_tpot_ms", "median_tpot_ms", "std_tpot_ms", "p99_tpot_ms",
        "median_itl_ms", "mean_itl_ms", "std_itl_ms", "p99_itl_ms"
    ]
    # These raw data might be useful, but they are rather big. They can be added
    # later if needed
    ignored_metrics = ["ttfts", "itls", "e2els", "generated_texts", "errors"]
    pt_records = convert_to_pytorch_benchmark_format(
        args=args,
        metrics={
            k: [results[k]]
            for k in metrics if k in results and results[k] is not None
        },
        extra_info={
            k: results[k]
            for k in results if k not in metrics and k not in ignored_metrics
        })
    if pt_records:
        # Don't use json suffix here as we don't want CI to pick it up
        pt_file = f"{os.path.splitext(file_name)[0]}.pytorch.json"
        write_to_json(pt_file, pt_records)


async def fetch_energy_metrics(base_url: str) -> Optional[dict]:
    """Fetch energy metrics from the /energy_metrics endpoint.

    Args:
        base_url: The base URL of the server.

    Returns:
        Dictionary containing energy metrics, or None if unavailable.
    """
    energy_url = f"{base_url}/energy_metrics"

    async with aiohttp.ClientSession(trust_env=True,
                                     timeout=AIOHTTP_TIMEOUT) as session:
        try:
            async with session.get(energy_url) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    return None
        except Exception:
            return None


async def server_uses_speculative_decoding(base_url: str) -> Optional[bool]:
    """Ask the server's ``/v1/models`` whether it runs speculative decoding.

    Returns True or False when the first model card carries the TensorRT-LLM
    ``metadata.speculative_config`` entry, and None when the server does not
    report it (another server, an older TensorRT-LLM, or no answer within five
    seconds).
    """
    models_url = f"{base_url}/v1/models"
    headers = {}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    async with aiohttp.ClientSession(
            trust_env=True, timeout=aiohttp.ClientTimeout(total=5)) as session:
        try:
            async with session.get(models_url, headers=headers) as response:
                if response.status != 200:
                    return None
                payload = await response.json()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            return None
    return speculative_decoding_from_models(payload)


def speculative_decoding_from_models(payload: Any) -> Optional[bool]:
    """Read speculative decoding from a ``/v1/models`` response body."""
    try:
        metadata = payload["data"][0]["metadata"]
    except (KeyError, IndexError, TypeError):
        return None
    if not isinstance(metadata, dict) or "speculative_config" not in metadata:
        return None
    return metadata["speculative_config"] is not None


def _snapshot_perf_metrics(output_dir: str) -> dict[Path, int]:
    directory = Path(output_dir)
    if not directory.exists():
        return {}
    if not directory.is_dir():
        raise ValueError(
            f"Performance metrics output path is not a directory: {output_dir}")
    return {
        path: path.stat().st_size
        for path in directory.glob("perf_metrics-*.jsonl")
    }


def _perf_metrics_files(output_dir: str, offsets: dict[Path,
                                                       int]) -> list[Path]:
    paths = sorted(Path(output_dir).glob("perf_metrics-*.jsonl"))
    by_kind = {}
    for path in paths:
        if path.stat().st_size <= offsets.get(path, 0):
            continue
        kind = path.name.removeprefix("perf_metrics-").split("-", 1)[0]
        by_kind.setdefault(kind, []).append(path)
    if "disagg" in by_kind:
        return by_kind["disagg"]
    if "server" in by_kind:
        return by_kind["server"]
    return []


def _read_new_perf_metrics(
    output_dir: str,
    offsets: dict[Path, int],
    expected_count: int,
    timeout: float = 10,
) -> list[dict]:
    deadline = time.monotonic() + timeout
    records = []
    while time.monotonic() < deadline:
        records = []
        for path in _perf_metrics_files(output_dir, offsets):
            with path.open("r", encoding="utf-8") as metrics_file:
                metrics_file.seek(offsets.get(path, 0))
                for line in metrics_file:
                    if not line.strip():
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        if len(records) >= expected_count:
            return records
        time.sleep(0.1)
    return records


def main(args: argparse.Namespace):
    print(args)
    random.seed(args.seed)
    np.random.seed(args.seed)

    backend = args.backend
    model_id = args.model
    model_name = args.served_model_name
    tokenizer_id = args.tokenizer if args.tokenizer is not None else args.model
    tokenizer_mode = args.tokenizer_mode

    if backend == "openai-chat":
        args.endpoint = "/v1/chat/completions"

    if args.base_url is not None:
        api_url = f"{args.base_url}{args.endpoint}"
        base_url = f"{args.base_url}"
    else:
        api_url = f"http://{args.host}:{args.port}{args.endpoint}"
        base_url = f"http://{args.host}:{args.port}"

    tokenizer = get_tokenizer(tokenizer_id,
                              tokenizer_mode=tokenizer_mode,
                              trust_remote_code=args.trust_remote_code,
                              custom_tokenizer=getattr(args, 'custom_tokenizer',
                                                       None))

    if args.dataset_name is None:
        raise ValueError(
            "Please specify '--dataset-name' and the corresponding "
            "'--dataset-path' if required.")

    conversations = None
    if args.dataset_name == "sonnet":
        dataset = SonnetDataset(dataset_path=args.dataset_path)
        # For the "sonnet" dataset, formatting depends on the backend.
        if args.backend == "openai-chat":
            input_requests = dataset.sample(num_requests=args.num_prompts,
                                            input_len=args.sonnet_input_len,
                                            output_len=args.sonnet_output_len,
                                            prefix_len=args.sonnet_prefix_len,
                                            tokenizer=tokenizer,
                                            return_prompt_formatted=False)
        else:
            assert tokenizer.chat_template or tokenizer.default_chat_template, (
                "Tokenizer/model must have chat template for sonnet dataset.")
            input_requests = dataset.sample(num_requests=args.num_prompts,
                                            input_len=args.sonnet_input_len,
                                            output_len=args.sonnet_output_len,
                                            prefix_len=args.sonnet_prefix_len,
                                            tokenizer=tokenizer,
                                            return_prompt_formatted=True)

    elif args.dataset_name == "hf":
        # all following datasets are implemented from the
        # HuggingFaceDataset base class
        if args.dataset_path in VisionArenaDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = VisionArenaDataset
            args.hf_split = "train"
            args.hf_subset = None
        elif args.dataset_path in InstructCoderDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = InstructCoderDataset
            args.hf_split = "train"
        elif args.dataset_path in ConversationDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = ConversationDataset
        elif args.dataset_path in AIMODataset.SUPPORTED_DATASET_PATHS:
            dataset_class = AIMODataset
            args.hf_split = "train"
        else:
            supported_datasets = set([
                dataset_name for cls in HuggingFaceDataset.__subclasses__()
                for dataset_name in cls.SUPPORTED_DATASET_PATHS
            ])
            raise ValueError(
                f"Unsupported dataset path: {args.dataset_path}. "
                "Huggingface dataset only supports dataset_path"
                f" from one of following: {supported_datasets}. "
                "Please consider contributing if you would "
                "like to add support for additional dataset formats.")
        if dataset_class.IS_MULTIMODAL and backend not in [
                "openai-chat",
        ]:
            # multi-modal benchmark is only available on OpenAI Chat backend.
            raise ValueError(
                "Multi-modal content is only supported on 'openai-chat' backend."
            )
        input_requests = dataset_class(
            dataset_path=args.dataset_path,
            dataset_subset=args.hf_subset,
            dataset_split=args.hf_split,
            random_seed=args.seed,
        ).sample(
            num_requests=args.num_prompts,
            tokenizer=tokenizer,
            output_len=args.hf_output_len,
        )

    elif args.dataset_name == "trtllm_custom":
        input_requests = CustomDataset(
            dataset_path=args.dataset_path, random_seed=args.seed).sample(
                num_requests=args.num_prompts,
                tokenizer=tokenizer,
                output_len=args.trtllm_custom_output_len,
            )

    elif args.dataset_name == "random" and args.random_cached_len > 0:
        if not args.tokenize_on_client:
            raise ValueError(
                "--random-cached-len requires --tokenize-on-client "
                "so that cached prefixes match token for token.")
        if backend != "openai":
            raise ValueError("--random-cached-len requires --backend openai.")
        if (args.random_prefix_len or args.request_rate != float("inf")
                or args.lora_modules or args.profile):
            raise ValueError(
                "--random-cached-len does not support --random-prefix-len, "
                "--request-rate, --lora-modules or --profile.")
        num_conversations = (args.random_num_conversations
                             or args.max_concurrency)
        if num_conversations is None:
            raise ValueError("--random-cached-len requires "
                             "--random-num-conversations or --max-concurrency.")
        conversations = RandomDataset(
            sample_from_sharegpt=False,
            return_text=False,
            random_seed=args.seed).sample_conversations(
                tokenizer=tokenizer,
                num_requests=args.num_prompts,
                num_conversations=num_conversations,
                cached_len=args.random_cached_len,
                range_ratio=args.random_range_ratio,
                input_len=args.random_input_len,
                output_len=args.random_output_len,
            )
        input_requests = conversations.requests

    else:

        def create_dataset_and_sample(dataset_name: str):
            """Factory function to create dataset instance and generate samples."""

            # Dataset factory mapping with lambda functions for lazy evaluation
            dataset_factories = {
                "sharegpt":
                lambda: ShareGPTDataset(download_path=args.download_path,
                                        download_timeout=args.download_timeout,
                                        random_seed=args.seed,
                                        dataset_path=args.dataset_path).
                sample(tokenizer=tokenizer,
                       num_requests=args.num_prompts,
                       output_len=args.sharegpt_output_len),
                "burstgpt":
                lambda: BurstGPTDataset(random_seed=args.seed,
                                        dataset_path=args.dataset_path).
                sample(tokenizer=tokenizer, num_requests=args.num_prompts),
                "random":
                lambda: RandomDataset(sample_from_sharegpt=not args.random_ids,
                                      return_text=not args.tokenize_on_client,
                                      dataset_path=args.dataset_path,
                                      download_path=args.download_path,
                                      download_timeout=args.download_timeout,
                                      random_seed=args.seed).sample(
                                          tokenizer=tokenizer,
                                          num_requests=args.num_prompts,
                                          prefix_len=args.random_prefix_len,
                                          input_len=args.random_input_len,
                                          output_len=args.random_output_len,
                                          range_ratio=args.random_range_ratio),
                "random_image":
                lambda: RandomImageDataset(
                    random_seed=args.seed,
                    return_text=not args.tokenize_on_client,
                ).sample(tokenizer=tokenizer,
                         num_requests=args.num_prompts,
                         prefix_len=args.random_prefix_len,
                         input_len=args.random_input_len,
                         output_len=args.random_output_len,
                         range_ratio=args.random_range_ratio,
                         width=args.random_image_width,
                         height=args.random_image_height,
                         image_size=args.random_image_size,
                         num_images=args.random_num_images),
            }

            if dataset_name not in dataset_factories:
                raise ValueError(
                    f"Unknown dataset: {dataset_name}. "
                    f"Available datasets: {list(dataset_factories.keys())}")

            return dataset_factories[dataset_name]()

        # Check multimodal compatibility before creating dataset
        dataset_class_mapping = {
            "sharegpt": ShareGPTDataset,
            "burstgpt": BurstGPTDataset,
            "random": RandomDataset,
            "random_image": RandomImageDataset,
        }

        dataset_class = dataset_class_mapping.get(args.dataset_name)
        if dataset_class and dataset_class.IS_MULTIMODAL and backend not in [
                "openai-chat"
        ]:
            raise ValueError(
                "Multi-modal content is only supported on 'openai-chat' backend."
            )

        # Create dataset and generate samples
        input_requests = create_dataset_and_sample(args.dataset_name)
    goodput_config_dict = check_goodput_args(args)

    # Collect the sampling parameters.
    sampling_params = {
        k: v
        for k, v in {
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "temperature": args.temperature
        }.items() if v is not None
    }

    # Sampling parameters are only supported by openai-compatible backend.
    if sampling_params and args.backend not in OPENAI_COMPATIBLE_BACKENDS:
        raise ValueError(
            "Sampling parameters are only supported by openai-compatible "
            "backends.")

    if "temperature" not in sampling_params:
        sampling_params["temperature"] = 0.0  # Default to greedy decoding.

    if args.ignore_eos is None:
        # Mirrors trtllm-bench: honor EOS with speculative decoding so the
        # acceptance rate is measured on natural sequences, ignore it otherwise.
        uses_spec_dec = asyncio.run(server_uses_speculative_decoding(base_url))
        args.ignore_eos = (not uses_spec_dec
                           if uses_spec_dec is not None else False)
        print(f"--ignore-eos not given: ignore_eos={args.ignore_eos} "
              f"(server speculative decoding: {uses_spec_dec})")

    # Avoid GC - reduce pause times.
    gc.disable()

    perf_metrics_output_dir = getattr(args, 'save_request_time_breakdown', None)
    perf_metrics_offsets = (_snapshot_perf_metrics(perf_metrics_output_dir)
                            if perf_metrics_output_dir else {})

    benchmark_result = asyncio.run(
        benchmark(
            backend=backend,
            api_url=api_url,
            base_url=base_url,
            model_id=model_id,
            model_name=model_name,
            tokenizer=tokenizer,
            input_requests=input_requests,
            logprobs=args.logprobs,
            request_rate=args.request_rate,
            burstiness=args.burstiness,
            disable_tqdm=args.disable_tqdm,
            profile=args.profile,
            selected_percentile_metrics=args.percentile_metrics.split(","),
            selected_percentiles=[
                float(p) for p in args.metric_percentiles.split(",")
            ],
            ignore_eos=args.ignore_eos,
            goodput_config_dict=goodput_config_dict,
            max_concurrency=args.max_concurrency,
            lora_modules=args.lora_modules,
            extra_body=sampling_params,
            streaming=not args.non_streaming,
            no_test_input=args.no_test_input,
            conversations=conversations,
        ))

    # Save config and results to json
    if args.save_result:
        result_json: dict[str, Any] = {}

        # Setup
        current_dt = datetime.now().strftime("%Y%m%d-%H%M%S")
        result_json["date"] = current_dt
        result_json["backend"] = backend
        result_json["model_id"] = model_id
        result_json["tokenizer_id"] = tokenizer_id
        result_json["num_prompts"] = args.num_prompts

        # Metadata
        if args.metadata:
            for item in args.metadata:
                if "=" in item:
                    kvstring = item.split("=")
                    result_json[kvstring[0].strip()] = kvstring[1].strip()
                else:
                    raise ValueError(
                        "Invalid metadata format. Please use KEY=VALUE format.")

        # Merge with benchmark result
        result_json = {**result_json, **benchmark_result}

        if not args.save_detailed:
            # Remove fields with too many data points
            for field in [
                    "input_lens", "output_lens", "ttfts", "itls", "e2els",
                    "generated_texts", "errors", "cached_tokens"
            ]:
                if field in result_json:
                    del result_json[field]

        # Traffic
        result_json["request_rate"] = (args.request_rate if args.request_rate
                                       < float("inf") else "inf")
        result_json["burstiness"] = args.burstiness
        result_json["max_concurrency"] = args.max_concurrency

        # Save to file
        base_model_id = model_id.split("/")[-1]
        max_concurrency_str = (f"-concurrency{args.max_concurrency}"
                               if args.max_concurrency is not None else "")
        file_name = f"{backend}-{args.request_rate}qps{max_concurrency_str}-{base_model_id}-{current_dt}.json"  #noqa
        if args.result_filename:
            file_name = args.result_filename
        if args.result_dir:
            file_name = os.path.join(args.result_dir, file_name)
        with open(file_name, "w", encoding='utf-8') as outfile:
            json.dump(result_json, outfile)
        save_to_pytorch_benchmark_format(args, result_json, file_name)

    if perf_metrics_output_dir:
        expected_count = benchmark_result["completed"] + (
            conversations.num_conversations
            if conversations is not None else int(not args.no_test_input))
        perf_metrics = _read_new_perf_metrics(perf_metrics_output_dir,
                                              perf_metrics_offsets,
                                              expected_count)
        if not perf_metrics:
            print("No new public-server performance metrics found; "
                  "skipping time breakdown report.")
            return
        if len(perf_metrics) < expected_count:
            print(f"Warning: found {len(perf_metrics)} of "
                  f"{expected_count} expected performance metrics records.")

        current_dt = datetime.now().strftime("%Y%m%d-%H%M%S")
        base_model_id = model_id.split("/")[-1]
        max_concurrency_str = (f"-concurrency{args.max_concurrency}"
                               if args.max_concurrency is not None else "")
        output_stem = (f"{backend}-{args.request_rate}qps{max_concurrency_str}-"
                       f"{base_model_id}-{current_dt}-perf_metrics")
        if args.result_dir:
            output_stem = os.path.join(args.result_dir, output_stem)
        # Reduce the records we already hold rather than writing them out and reading
        # them back: the round trip made the whole breakdown depend on output_stem
        # being writable, so a read-only working directory (no --result-dir) cost the
        # measurement instead of just the artifact.
        analyzer = RequestTimeBreakdown()
        timing_data = analyzer.parse_records(perf_metrics)
        if not timing_data:
            print("No time data found; skipping time breakdown report.")
            return

        # Deliberately not printed as scrapeable "Time Breakdown ..." lines. The
        # perf-sanity harness aggregates the same spans itself from the worker
        # JSONLs, and a second producer of those lines is worse than none: this
        # view is built from the client's copy of the file only, drops spans whose
        # events overlapped (see compute_statistics), and models neither the
        # per-step nor the per-chunk spans. Printing it made the harness's
        # "no breakdown lines were parsed" check pass on the fallback, hiding the
        # aggregation failure the check exists to surface. Written as an artifact
        # instead, for whoever passed --save-request-time-breakdown by hand.
        span_stats = analyzer.compute_statistics(timing_data)

        # Each artifact is written independently: an unwritable output_stem would
        # otherwise raise out of main() and make the client exit non-zero, which the
        # harness reads as a failed benchmark. output_stem is relative to the current
        # directory unless --result-dir was given. Report and continue. span_stats is
        # passed in so the reduction is not run a second time over every request.
        perf_filename = f"{output_stem}.jsonl"
        try:
            with open(perf_filename, "w", encoding="utf-8") as outfile:
                for record in perf_metrics:
                    outfile.write(
                        json.dumps(record, separators=(",", ":")) + "\n")
            print(f"Request performance metrics saved to: {perf_filename}")
        except OSError as exc:
            print(f"Could not write {perf_filename}: {exc}")

        stats_filename = f"{output_stem}-time_breakdown_stats.json"
        try:
            analyzer.export_statistics_json(timing_data,
                                            stats_filename,
                                            span_stats=span_stats)
            print(f"Span statistics saved to: {stats_filename}")
        except OSError as exc:
            print(f"Could not write {stats_filename}: {exc}")

        diagram_filename = f"{output_stem}-time_diagram.html"
        try:
            analyzer.create_timing_diagram(timing_data, diagram_filename)
            print(f"Time diagram saved to: {diagram_filename}")
        except (OSError, ValueError, TypeError) as exc:
            # plotly is a module-scope import of time_breakdown, so ImportError cannot
            # surface here -- it would already have failed this module's import. What can
            # surface is plotly rejecting the figure it was handed (ValueError/TypeError).
            print(f"Could not write {diagram_filename}: {exc}")


if __name__ == "__main__":
    parser = FlexibleArgumentParser(
        description="Benchmark the online serving throughput.")
    parser.add_argument(
        "--backend",
        type=str,
        default="openai",
        choices=list(ASYNC_REQUEST_FUNCS.keys()),
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Server or API base url if not using http host and port.",
    )
    # Use 127.0.0.1 here instead of localhost to force the use of ipv4
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--endpoint",
        type=str,
        default="/v1/completions",
        help="API endpoint.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="sharegpt",
        choices=[
            "sharegpt", "burstgpt", "sonnet", "random", "random_image", "hf",
            "trtllm_custom"
        ],
        help="Name of the dataset to benchmark on.",
    )
    parser.add_argument("--dataset-path",
                        type=str,
                        default=None,
                        help="Path to the sharegpt/sonnet dataset. "
                        "Or the huggingface dataset ID if using HF dataset.")
    parser.add_argument(
        "--download-path",
        type=str,
        default=None,
        help="Path to download dataset if dataset-path is None, "
        "only sharegpt is supported for now")
    parser.add_argument("--download-timeout",
                        type=int,
                        default=180,
                        help="Timeout for downloading datasets")
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum number of concurrent requests. This can be used "
        "to help simulate an environment where a higher level component "
        "is enforcing a maximum number of concurrent requests. While the "
        "--request-rate argument controls the rate at which requests are "
        "initiated, this argument will control how many are actually allowed "
        "to execute at a time. This means that when used in combination, the "
        "actual request rate may be lower than specified with --request-rate, "
        "if the server is not processing requests fast enough to keep up.")

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Name of the model.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        help=
        "Name or path of the tokenizer, if not using the default tokenizer.",  # noqa: E501
    )
    parser.add_argument("--use-beam-search", action="store_true")
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=1000,
        help="Number of prompts to process.",
    )
    parser.add_argument(
        "--logprobs",
        type=int,
        default=None,
        help=("Number of logprobs-per-token to compute & return as part of "
              "the request. If unspecified, then either (1) if beam search "
              "is disabled, no logprobs are computed & a single dummy "
              "logprob is returned for each token; or (2) if beam search "
              "is enabled 1 logprob per token is computed"),
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        default=float("inf"),
        help="Number of requests per second. If this is inf, "
        "then all the requests are sent at time 0. "
        "Otherwise, we use Poisson process or gamma distribution "
        "to synthesize the request arrival times.",
    )
    parser.add_argument(
        "--burstiness",
        type=float,
        default=1.0,
        help="Burstiness factor of the request generation. "
        "Only take effect when request_rate is not inf. "
        "Default value is 1, which follows Poisson process. "
        "Otherwise, the request intervals follow a gamma distribution. "
        "A lower burstiness value (0 < burstiness < 1) results in more "
        "bursty requests. A higher burstiness value (burstiness > 1) "
        "results in a more uniform arrival of requests.",
    )
    parser.add_argument(
        "--non-streaming",
        action="store_true",
        help="Disable streaming mode",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code from huggingface",
    )
    parser.add_argument(
        "--custom-tokenizer",
        type=str,
        default=None,
        help="Custom tokenizer alias (e.g., 'deepseek_v32') or "
        "fully-qualified 'module.path.ClassName' for models whose HF tokenizer "
        "is incompatible with AutoTokenizer.",
    )
    parser.add_argument(
        "--disable-tqdm",
        action="store_true",
        help="Specify to disable tqdm progress bar.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Use Torch Profiler. The endpoint must be launched with "
        "VLLM_TORCH_PROFILER_DIR to enable profiler.",
    )
    parser.add_argument(
        "--save-result",
        action="store_true",
        help="Specify to save benchmark results to a json file",
    )
    parser.add_argument(
        "--save-detailed",
        action="store_true",
        help="When saving the results, whether to include per request "
        "information such as response, error, ttfs, tpots, etc.",
    )
    parser.add_argument(
        "--metadata",
        metavar="KEY=VALUE",
        nargs="*",
        help="Key-value pairs (e.g, --metadata version=0.3.3 tp=1) "
        "for metadata of this run to be saved in the result JSON file "
        "for record keeping purposes.",
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="Specify directory to save benchmark json results."
        "If not specified, results are saved in the current directory.",
    )
    parser.add_argument(
        "--result-filename",
        type=str,
        default=None,
        help="Specify the filename to save benchmark json results."
        "If not specified, results will be saved in "
        "{backend}-{args.request_rate}qps-{base_model_id}-{current_dt}.json"
        " format.",
    )
    parser.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Set ignore_eos flag when sending the benchmark request. "
        "If neither --ignore-eos nor --no-ignore-eos is given, EOS is ignored "
        "when the server's /v1/models reports no speculative decoding, honored "
        "when it reports speculative decoding, and honored when it reports "
        "neither. Warning: ignore_eos is not supported in deepspeed_mii and "
        "tgi.")
    parser.add_argument(
        "--percentile-metrics",
        type=str,
        default="ttft,tpot,itl",
        help="Comma-separated list of selected metrics to report percentils. "
        "This argument specifies the metrics to report percentiles. "
        "Allowed metric names are \"ttft\", \"tpot\", \"itl\", \"e2el\". "
        "Default value is \"ttft,tpot,itl\".")
    parser.add_argument(
        "--metric-percentiles",
        type=str,
        default="99",
        help="Comma-separated list of percentiles for selected metrics. "
        "To report 25-th, 50-th, and 75-th percentiles, use \"25,50,75\". "
        "Default value is \"99\". "
        "Use \"--percentile-metrics\" to select metrics.",
    )
    parser.add_argument(
        "--goodput",
        nargs="+",
        required=False,
        help="Specify service level objectives for goodput as \"KEY:VALUE\" "
        "pairs, where the key is a metric name, and the value is in "
        "milliseconds. Multiple \"KEY:VALUE\" pairs can be provided, "
        "separated by spaces. Allowed request level metric names are "
        "\"ttft\", \"tpot\", \"e2el\". For more context on the definition of "
        "goodput, refer to DistServe paper: https://arxiv.org/pdf/2401.09670 "
        "and the blog: https://hao-ai-lab.github.io/blogs/distserve")

    # group for dataset specific arguments
    sonnet_group = parser.add_argument_group("sonnet dataset options")
    sonnet_group.add_argument(
        "--sonnet-input-len",
        type=int,
        default=550,
        help="Number of input tokens per request, used only for sonnet dataset.",
    )
    sonnet_group.add_argument(
        "--sonnet-output-len",
        type=int,
        default=150,
        help=
        "Number of output tokens per request, used only for sonnet dataset.",
    )
    sonnet_group.add_argument(
        "--sonnet-prefix-len",
        type=int,
        default=200,
        help=
        "Number of prefix tokens per request, used only for sonnet dataset.",
    )

    sharegpt_group = parser.add_argument_group("sharegpt dataset options")
    sharegpt_group.add_argument(
        "--sharegpt-output-len",
        type=int,
        default=None,
        help="Output length for each request. Overrides the output length "
        "from the ShareGPT dataset.")

    random_group = parser.add_argument_group("random dataset options")
    random_group.add_argument(
        "--random-input-len",
        type=int,
        default=1024,
        help=
        "Number of input tokens per request, used only for random sampling.",
    )
    random_group.add_argument(
        "--random-output-len",
        type=int,
        default=128,
        help=
        "Number of output tokens per request, used only for random sampling.",
    )
    random_group.add_argument(
        "--random-range-ratio",
        type=float,
        default=0.0,
        help="Range ratio for sampling input/output length, "
        "used only for random sampling. Must be in the range [0, 1) to define "
        "a symmetric sampling range"
        "[length * (1 - range_ratio), length * (1 + range_ratio)].",
    )
    random_group.add_argument(
        "--random-prefix-len",
        type=int,
        default=0,
        help=("Number of fixed prefix tokens before the random context "
              "in a request. "
              "The total input length is the sum of `random-prefix-len` and "
              "a random "
              "context length sampled from [input_len * (1 - range_ratio), "
              "input_len * (1 + range_ratio)]."),
    )
    random_group.add_argument(
        "--random-ids",
        action="store_true",
        help="Generate random ids instead of sample from ShareGPT dataset.",
    )
    random_group.add_argument(
        "--random-cached-len",
        type=int,
        default=0,
        help="Mean number of prompt tokens per request that the server can "
        "serve from its KV cache. When positive, requests form multi-turn "
        "conversations of random token ids: each turn appends "
        "--random-input-len new tokens to the previous turn's prompt and "
        "sends the conversation id in conversation_params, so a server with "
        "KV cache block reuse computes only the new tokens. Turn 0 of each "
        "conversation primes the cache before the measured run and is not "
        "measured. Requires --tokenize-on-client and --backend openai.",
    )
    random_group.add_argument(
        "--random-num-conversations",
        type=int,
        default=None,
        help="Number of conversations for --random-cached-len; the prompts "
        "are spread evenly over them. Defaults to --max-concurrency.",
    )
    random_group.add_argument(
        "--tokenize-on-client",
        action="store_true",
        help=
        "Tokenize on client instead of server. This option only takes effect with random dataset to let the server run exactly the same ISL specified by cli.",
    )
    random_image_group = parser.add_argument_group(
        "random image dataset options")
    random_image_group.add_argument(
        "--random-image-width",
        type=int,
        default=512,
        help="Width of the image.",
    )
    random_image_group.add_argument(
        "--random-image-height",
        type=int,
        default=512,
        help="Height of the image.",
    )
    random_image_group.add_argument(
        "--random-image-size",
        type=int,
        default=512,
        help="Squared size of the image.",
    )
    random_image_group.add_argument(
        "--random-num-images",
        type=int,
        default=1,
        help="Number of images per request.",
    )

    hf_group = parser.add_argument_group("hf dataset options")
    hf_group.add_argument("--hf-subset",
                          type=str,
                          default=None,
                          help="Subset of the HF dataset.")
    hf_group.add_argument("--hf-split",
                          type=str,
                          default=None,
                          help="Split of the HF dataset.")
    hf_group.add_argument(
        "--hf-output-len",
        type=int,
        default=None,
        help="Output length for each request. Overrides the output lengths "
        "from the sampled HF dataset.",
    )

    trtllm_custom_group = parser.add_argument_group(
        "trtllm_custom dataset options")
    trtllm_custom_group.add_argument(
        "--trtllm-custom-output-len",
        type=int,
        default=None,
        help="Output length for each request. Overrides the per-sample "
        "\"max_tokens\" from the trtllm_custom dataset.",
    )

    sampling_group = parser.add_argument_group("sampling parameters")
    sampling_group.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Top-p sampling parameter. Only has effect on openai-compatible "
        "backends.")
    sampling_group.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling parameter. Only has effect on openai-compatible "
        "backends.")
    sampling_group.add_argument(
        "--min-p",
        type=float,
        default=None,
        help="Min-p sampling parameter. Only has effect on openai-compatible "
        "backends.")
    sampling_group.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Temperature sampling parameter. Only has effect on "
        "openai-compatible backends. If not specified, default to greedy "
        "decoding (i.e. temperature==0.0).")

    parser.add_argument(
        '--tokenizer-mode',
        type=str,
        default="auto",
        choices=['auto', 'slow', 'mistral', 'custom'],
        help='The tokenizer mode.\n\n* "auto" will use the '
        'fast tokenizer if available.\n* "slow" will '
        'always use the slow tokenizer. \n* '
        '"mistral" will always use the `mistral_common` tokenizer. \n*'
        '"custom" will use --tokenizer to select the preregistered tokenizer.')

    parser.add_argument("--served-model-name",
                        type=str,
                        default=None,
                        help="The model name used in the API. "
                        "If not specified, the model name will be the "
                        "same as the ``--model`` argument. ")

    parser.add_argument("--lora-modules",
                        nargs='+',
                        default=None,
                        help="A subset of LoRA module names passed in when "
                        "launching the server. For each request, the "
                        "script chooses a LoRA module at random.")

    parser.add_argument(
        "--no-test-input",
        action="store_true",
        help="Skip initial test run with a single prompt.",
    )

    parser.add_argument(
        "--save-request-time-breakdown",
        nargs="?",
        const=".",
        default=None,
        metavar="PERF_METRICS_OUTPUT_DIR",
        help=("Read JSONL records dumped by the server's "
              "perf_metrics_output_dir, save the benchmark records, and "
              "create an interactive time breakdown diagram. If no directory "
              "is provided, use the current directory."),
    )

    args = parser.parse_args()

    main(args)
