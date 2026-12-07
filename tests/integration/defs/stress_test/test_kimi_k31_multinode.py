# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-node LLM API stress coverage.

The Kimi case uses one aggregate TP8/EP8 engine across two four-GPU GB300 nodes.
Run it through the QA multi-node list, which supplies the eight-rank MPI world
and trtllm-llmapi-launch. The client queues 512 requests against the validated
eight-sequence engine and runs GSM8K on the same engine after sustained load.
Request accounting, latency, throughput and GSM8K samples go to --output-dir;
the QA runner retains the MPI ranks' worker output with the launcher logs.
"""

import asyncio
import json
import math
import time
from pathlib import Path

import pytest
import yaml
from defs.accuracy.accuracy_core import GSM8K
from defs.accuracy.modeling_v2._env import scoped_env_overrides
from defs.accuracy.modeling_v2.kimi_k31._common import _K31Target, skip_not_sm103
from defs.conftest import skip_x86

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm.executor.utils import get_spawn_proxy_process_env
from tensorrt_llm.llmapi.mpi_session import get_mpi_world_size


async def _stress_requests(llm: LLM, config: dict, artifacts: Path) -> None:
    deadline = time.monotonic() + config["timeout"]
    indices = iter(range(config["request_count"]))
    filler = llm.tokenizer.encode("The archivist checks and labels each record. ")
    assert filler
    sampling = SamplingParams(
        max_tokens=config["output_tokens"],
        min_tokens=config["output_tokens"],
        ignore_eos=True,
        temperature=0,
    )
    latencies = []
    completed = 0
    errors = 0
    aborted = 0
    attempted = 0
    started = time.monotonic()
    with (artifacts / "requests.jsonl").open("w") as evidence:

        async def worker() -> None:
            nonlocal completed, errors, aborted, attempted
            for index in indices:
                attempted += 1
                request_started = time.monotonic()
                response = None
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Kimi stress workload exceeded its time budget")
                    prefix = llm.tokenizer.encode(f"Request {index}: continue the archive record. ")
                    prompt = (prefix + filler * math.ceil(config["input_tokens"] / len(filler)))[
                        : config["input_tokens"]
                    ]
                    response = llm.generate_async(prompt, sampling_params=sampling)
                    await asyncio.wait_for(
                        response.aresult(), timeout=min(config["request_timeout"], remaining)
                    )
                    assert len(response.outputs) == 1
                    tokens = len(response.outputs[0].token_ids)
                    assert tokens == config["output_tokens"], (index, tokens)
                    latency = time.monotonic() - request_started
                    latencies.append(latency)
                    completed += 1
                    evidence.write(
                        json.dumps(
                            dict(
                                index=index,
                                request_id=response.request_id,
                                input_tokens=len(prompt),
                                output_tokens=tokens,
                                latency_seconds=latency,
                            )
                        )
                        + "\n"
                    )
                    evidence.flush()
                except asyncio.CancelledError:
                    aborted += 1
                    evidence.write(json.dumps(dict(index=index, aborted=True)) + "\n")
                    evidence.flush()
                    raise
                except (RuntimeError, TimeoutError, AssertionError) as error:
                    errors += 1
                    evidence.write(json.dumps(dict(index=index, error=str(error))) + "\n")
                    evidence.flush()
                    raise
                finally:
                    if response is not None and not response.finished:
                        response.abort()

        workers = [asyncio.create_task(worker()) for _ in range(config["concurrency"])]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            duration = time.monotonic() - started
            ordered = sorted(latencies)
            summary = dict(
                requested=config["request_count"],
                attempted=attempted,
                completed=completed,
                errors=errors,
                aborted=aborted,
                duration_seconds=duration,
                requests_per_second=completed / duration,
                output_tokens_per_second=completed * config["output_tokens"] / duration,
                mean_latency_seconds=sum(latencies) / len(latencies) if latencies else None,
                p95_latency_seconds=ordered[math.ceil(len(ordered) * 0.95) - 1]
                if ordered
                else None,
            )
            (artifacts / "stress_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"Kimi stress summary: {summary}", flush=True)
    assert completed == config["request_count"] and errors == 0


@pytest.mark.timeout(12600)
@pytest.mark.skip_less_mpi_world_size(8)
@pytest.mark.skip_less_device_memory(250000)
@pytest.mark.skipif(
    not get_spawn_proxy_process_env(), reason="Requires the QA eight-rank MPI launcher"
)
@skip_not_sm103
@skip_x86
def test_kimi_k31_pro_tep8(output_dir: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Require complete 8k/1k generations and post-load accuracy across two GB300 nodes."""
    config_path = Path(__file__).parent / "configs" / "kimi_k31_pro_tep8.yaml"
    with config_path.open() as stream:
        config = yaml.safe_load(stream)
    workload = config["stress"]
    for key in (
        "request_count",
        "concurrency",
        "input_tokens",
        "output_tokens",
        "timeout",
        "request_timeout",
    ):
        if type(workload[key]) is not int or workload[key] <= 0:
            raise ValueError(f"Stress {key} must be a positive integer")
    artifacts = Path(output_dir) / "kimi-k31-stress"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    baseline = _K31Target()
    if config["model"] != Path(baseline.MODEL_PATH).name:
        raise ValueError("Stress checkpoint must match the Kimi accuracy baseline")
    if config["nodes"] != 2 or config["gpus_per_node"] != 4 or get_mpi_world_size() != 8:
        raise ValueError("Kimi stress requires eight MPI ranks across two four-GPU nodes")
    if config["max_seq_len"] < workload["input_tokens"] + workload["output_tokens"]:
        raise ValueError("Stress max_seq_len must fit the complete input and output")
    monkeypatch.setenv("INTEGRATION_TEST", "0")
    with scoped_env_overrides({MODELING_V2_VALIDATE_ENV: "1"}) as rank_env:
        kwargs = baseline._llm_kwargs("tep8", config["max_seq_len"], rank_env)
        kwargs["gpus_per_node"] = config["gpus_per_node"]
        with LLM(baseline.MODEL_PATH, **kwargs) as llm:
            warmup = llm.generate_async([1, 42, 43], SamplingParams(max_tokens=16))
            warmup.result(timeout=workload["request_timeout"])
            asyncio.run(_stress_requests(llm, workload, artifacts))
            score = GSM8K(baseline.MODEL_NAME).evaluate(
                llm,
                extra_evaluator_kwargs=dict(log_samples=True, output_path=str(artifacts / "gsm8k")),
            )
            (artifacts / "accuracy.json").write_text(json.dumps(dict(gsm8k=score)) + "\n")
