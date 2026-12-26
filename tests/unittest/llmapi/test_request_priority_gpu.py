# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import time

import pytest
from utils.util import skip_ray

from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.llmapi.llm_args import SchedulerConfig, WaitingQueuePolicy
from tensorrt_llm.sampling_params import SamplingParams

from .model_paths import llama_model_path


def _check_priority_order(max_wait_s: float | None = None) -> None:
    def wait_for_queue(llm: LLM, count: int) -> None:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            stats = llm.get_stats(timeout=0.1)
            for row in stats:
                inflight = row["inflightBatchingStats"]
                # An older idle heartbeat can count the blocker itself as queued.
                if (
                    inflight["numGenRequests"] == 1
                    and inflight["numQueuedContextRequests"] == count
                ):
                    return
        pytest.fail(f"Worker did not report the blocker decoding with {count} queued requests")

    with LLM(
        model=llama_model_path,
        max_batch_size=1,
        orchestrator_type="rpc",
        kv_cache_config=KvCacheConfig(enable_block_reuse=False),
        enable_iter_perf_stats=True,
        scheduler_config=SchedulerConfig(
            waiting_queue_policy=WaitingQueuePolicy.PRIORITY, waiting_queue_max_wait_s=max_wait_s
        ),
    ) as llm:
        prompt = "A B C D E F G H I J"
        # The first token confirms that the blocker owns the only batch slot.
        blocker = llm.generate_async(
            prompt, SamplingParams(max_tokens=1500, temperature=0, ignore_eos=True), streaming=True
        )
        next(blocker)
        short = SamplingParams(
            max_tokens=5, temperature=0, ignore_eos=True, return_perf_metrics=True
        )
        if max_wait_s is None:
            low = llm.generate_async(prompt, short)
        else:
            low = llm.generate_async(prompt, short, priority=0.1)
        # RPC submission returns before the worker enqueues the request.
        wait_for_queue(llm, 1)
        if max_wait_s is not None:
            time.sleep(max_wait_s)
        high = llm.generate_async(prompt, short, priority=0.9)
        wait_for_queue(llm, 2)
        blocker.abort()

        assert blocker.result().outputs[0].finish_reason == "cancelled"
        first, second = (high, low) if max_wait_s is None else (low, high)
        first_output = first.result().outputs[0]
        second_output = second.result().outputs[0]
        assert first_output.finish_reason == second_output.finish_reason == "length"
        first_times = first_output.request_perf_metrics.timing_metrics
        second_times = second_output.request_perf_metrics.timing_metrics
        assert (
            first_times.arrival_time
            < first_times.first_scheduled_time
            < second_times.first_scheduled_time
        )
        assert (
            first_times.first_scheduled_time
            < first_times.last_token_time
            < second_times.last_token_time
        )


@pytest.mark.threadleak(enabled=False)
@skip_ray
@pytest.mark.timeout(180)
def test_priority_request_completes_before_low_priority() -> None:
    """With one slot, the queued high-priority request runs before the default-priority one."""
    _check_priority_order()


@pytest.mark.threadleak(enabled=False)
@skip_ray
@pytest.mark.timeout(120)
def test_priority_wait_cap_admits_an_aged_request_first() -> None:
    """An aged low-priority request gets the freed slot before a newer high-priority request."""
    _check_priority_order(max_wait_s=0.25)
