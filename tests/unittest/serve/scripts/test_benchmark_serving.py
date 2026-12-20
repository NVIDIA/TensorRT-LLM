# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from tensorrt_llm.serve.scripts import benchmark_serving
from tensorrt_llm.serve.scripts.backend_request_func import RequestFuncOutput
from tensorrt_llm.serve.scripts.benchmark_dataset import SampleRequest

pytestmark = pytest.mark.cpu_only


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_rate", "count", "expected_sleeps"),
    [
        (2.0, 1, []),
        (2.0, 3, [(1, 0.125), (2, 0.375)]),
        (float("inf"), 3, []),
    ],
    ids=["single", "paced", "unlimited"],
)
async def test_pace_only_between_requests(
    monkeypatch: pytest.MonkeyPatch,
    request_rate: float,
    count: int,
    expected_sleeps: list[tuple[int, float]],
) -> None:
    requests = [SampleRequest(str(i), prompt_len=1, expected_output_len=2) for i in range(count)]
    issued: list[SampleRequest] = []
    sleeps: list[tuple[int, float]] = []

    async def sleep(delay: float) -> None:
        sleeps.append((len(issued), delay))

    rng = Mock()
    rng.gamma.side_effect = [0.125, 0.375, 1.0]
    monkeypatch.setattr(benchmark_serving, "np", SimpleNamespace(random=rng))
    monkeypatch.setattr(benchmark_serving, "asyncio", SimpleNamespace(sleep=sleep))

    async for request in benchmark_serving.get_request(requests, request_rate, burstiness=4.0):
        issued.append(request)

    assert issued == requests
    assert sleeps == expected_sleeps
    assert rng.gamma.call_args_list == [call(shape=4.0, scale=0.125)] * len(expected_sleeps)


async def _run_single_request(request_rate: float) -> dict:
    return await benchmark_serving.benchmark(
        backend="openai",
        api_url="http://localhost/v1/completions",
        base_url="http://localhost",
        model_id="test",
        model_name="test",
        tokenizer=Mock(),
        input_requests=[SampleRequest("prompt", prompt_len=1, expected_output_len=2)],
        logprobs=None,
        request_rate=request_rate,
        burstiness=1.0,
        disable_tqdm=True,
        profile=False,
        selected_percentile_metrics=[],
        selected_percentiles=[],
        ignore_eos=False,
        goodput_config_dict={},
        max_concurrency=None,
        lora_modules=None,
        extra_body=None,
        streaming=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("request_rate", [0.0, -1.0, float("nan")])
async def test_reject_invalid_rate_before_io(
    monkeypatch: pytest.MonkeyPatch, request_rate: float
) -> None:
    unexpected_io = Mock(
        side_effect=AssertionError("The benchmark started I/O for an invalid rate.")
    )
    monkeypatch.setitem(benchmark_serving.ASYNC_REQUEST_FUNCS, "openai", unexpected_io)
    monkeypatch.setattr(benchmark_serving, "fetch_energy_metrics", unexpected_io)
    monkeypatch.setattr(benchmark_serving, "aiohttp", Mock(ClientSession=unexpected_io))
    with pytest.raises(ValueError, match="request_rate"):
        await _run_single_request(request_rate)

    request = SampleRequest("prompt", prompt_len=1, expected_output_len=2)
    with pytest.raises(ValueError, match="request_rate"):
        async for _ in benchmark_serving.get_request([request], request_rate):
            pytest.fail("The generator issued a request with an invalid rate.")


@pytest.mark.asyncio
async def test_report_unchanged_energy_counter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output = RequestFuncOutput(success=True, output_tokens=2, latency=0.025, ttft=-1)
    monkeypatch.setitem(
        benchmark_serving.ASYNC_REQUEST_FUNCS, "openai", AsyncMock(return_value=output)
    )
    readings = [{"total_energy_j": 42.0, "query_time": t} for t in (0.0, 0.025)]
    monkeypatch.setattr(benchmark_serving, "fetch_energy_metrics", AsyncMock(side_effect=readings))
    monkeypatch.setattr(
        benchmark_serving, "time", Mock(perf_counter=Mock(side_effect=[0.0, 0.025]))
    )

    result = await _run_single_request(float("inf"))
    saved = json.loads(json.dumps(result, allow_nan=False))
    assert saved["completed"] == 1
    assert saved["output_throughput"] == pytest.approx(80.0)
    assert saved["energy"] == {
        "total_energy_j": 0.0,
        "output_tps_per_w": None,
        "total_gpu_power_w": None,
    }
    lines = capsys.readouterr().out.splitlines()
    values = {key: value.strip() for key, _, value in (line.partition(":") for line in lines)}
    assert values["Total Energy (J)"] == "0.0000"
    assert values["Output Tokens per Second per Watt (tps/W)"] == "N/A"
    assert values["Total GPU Power (W)"] == "N/A"
