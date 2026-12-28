# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""YAML-configured two-node disaggregated stress tests.

Each test loads ``configs/<test function name without test_>.yaml``.

Run the same selected case on both nodes, with LLM_MODELS_ROOT set::

    srun --kill-on-bad-exit=1 --nodes=2 --ntasks-per-node=1 \
        python -m pytest stress_test/disaggregated/test_multinode.py \
        --output-dir=/path/to/results -sv

Worker settings and timeouts come from each case's YAML. All phases share
one case budget, including reserved time for server teardown and log archival.
CI controls the outer allocation timeout.
Node 0 owns the context worker, frontend and client; node 1 owns the generation
worker. The nodes need HTTP and NIXL/UCX connectivity and a shared working
filesystem for collecting all process logs.
"""

import json
import math
import os
import re
import socket
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import yaml
from defs.common import enforce_aiperf_error_rate
from defs.conftest import get_sm_version, skip_x86
from defs.deepseek_v41_serving import baseline_env, model_kwargs
from multinode_utils import (
    check_peer,
    log_writer_stack,
    peer_connection,
    shared_log_directory,
    slurm_topology,
    wait_for_signal,
)

if TYPE_CHECKING:
    from openai_server import RemoteDisaggOpenAIServer, RemoteOpenAIServer

    from tensorrt_llm.evaluate.lm_eval import LmEvalEvaluator
    from tensorrt_llm.llmapi import SamplingParams

__extra_import_path__ = ["~/tests/unittest/llmapi/apps"]

pytestmark = [
    skip_x86,
    pytest.mark.skipif(
        get_sm_version() not in (103, 107),
        reason="Requires SM103 (GB300) or SM107 (VR200)",
    ),
    pytest.mark.skip_less_device(4),
    pytest.mark.skip_less_device_memory(180000),
    pytest.mark.timeout(13200),
    pytest.mark.threadleak(enabled=False),
]

CTX_PORT, GEN_PORT, FRONTEND_PORT, CONTROL_PORT = 8001, 8002, 8000, 8003


@dataclass(frozen=True)
class _Workload:
    request_count: int
    concurrency: int
    input_len_mean: int
    input_len_std: int
    output_len_mean: int
    output_len_std: int
    extra_args: list[str]
    max_error_rate: float
    min_cancelled_requests: int | None = None
    min_successful_requests: int = 0

    def __post_init__(self) -> None:
        if self.request_count <= 0 or self.concurrency <= 0:
            raise ValueError("Stress request_count and concurrency must be positive")
        if not 0 <= self.max_error_rate <= 1:
            raise ValueError("Stress max_error_rate must be between 0 and 1")
        if self.min_cancelled_requests is not None and not (
            0 <= self.min_cancelled_requests <= self.request_count
        ):
            raise ValueError("Stress min_cancelled_requests must be between 0 and request_count")
        if not 0 <= self.min_successful_requests <= self.request_count:
            raise ValueError("Stress min_successful_requests must be between 0 and request_count")
        if (self.min_cancelled_requests or 0) + self.min_successful_requests > self.request_count:
            raise ValueError("Stress request count minima must not exceed request_count in total")


@dataclass(frozen=True)
class _AccuracyConfig:
    model_name: str
    ref_accuracy: float
    request_count: int = 1319
    max_retries: int = 0
    threshold: float | None = None
    scores_filter: str | None = None
    min_acceptance_length: float | None = None
    apply_chat_template: bool = False

    def __post_init__(self) -> None:
        if type(self.apply_chat_template) is not bool:
            raise ValueError("Accuracy apply_chat_template must be boolean")
        for name, value in (("ref_accuracy", self.ref_accuracy), ("threshold", self.threshold)):
            if name == "threshold" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"Accuracy {name} must be a finite percentage between 0 and 100")
        if type(self.request_count) is not int or self.request_count <= 0:
            raise ValueError("Accuracy request_count must be a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("Accuracy max_retries must be a nonnegative integer")
        if self.min_acceptance_length is not None and (
            type(self.min_acceptance_length) not in (int, float)
            or not math.isfinite(self.min_acceptance_length)
            or self.min_acceptance_length < 1
        ):
            raise ValueError("Accuracy min_acceptance_length must be finite and at least 1")


@dataclass(frozen=True)
class _StressConfig:
    model: str
    timeouts: dict[str, int]
    worker_config: dict[str, object]
    context_config: dict[str, object]
    generation_config: dict[str, object]
    env: dict[str, str]
    stress: _Workload
    accuracy: _AccuracyConfig

    @classmethod
    def from_yaml(cls, path: Path) -> "_StressConfig":
        with path.open() as stream:
            data = yaml.safe_load(stream)
        if not isinstance(data, dict):
            raise ValueError(f"Stress config must be a YAML mapping: {path}")
        data["stress"] = _Workload(**data["stress"])
        data["accuracy"] = _AccuracyConfig(**data["accuracy"])
        config = cls(**data)
        phases = {
            "case",
            "cleanup",
            "coordination",
            "worker_startup",
            "frontend_startup",
            "stress",
            "accuracy",
            "warmup",
            "post_stress_warmup",
            "peer_completion",
        }
        if set(config.timeouts) != phases or any(
            type(value) is not int or value <= 0 for value in config.timeouts.values()
        ):
            raise ValueError("Timeouts must specify a positive integer for every phase")
        if (
            not 2 * 60 + config.timeouts["peer_completion"]
            < config.timeouts["cleanup"]
            < config.timeouts["case"]
        ):
            raise ValueError("Timeouts must reserve cleanup within the case budget")
        if config.accuracy.min_acceptance_length is not None:
            generation = {**config.worker_config, **config.generation_config}
            if (
                not generation.get("speculative_config")
                or generation.get("per_request_spec_decode_stats") is not True
            ):
                raise ValueError(
                    "Acceptance checking requires speculation and per-request counters"
                )
        return config


@dataclass(frozen=True)
class _TimeBudget:
    deadline: float
    timeouts: dict[str, int]

    def timeout(self, phase: str) -> int:
        remaining = int(self.deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError(
                f"Case work budget exhausted during {phase}; "
                f"{self.timeouts['cleanup']}s reserved for cleanup"
            )
        return min(self.timeouts[phase], remaining)


def _load_stress_config(test_name: str) -> _StressConfig:
    name = test_name.removeprefix("test_")
    return _StressConfig.from_yaml(Path(__file__).parent / "configs" / f"{name}.yaml")


@pytest.fixture
def stress_config(request: pytest.FixtureRequest) -> _StressConfig:
    return _load_stress_config(request.function.__name__)


def _worker_config(config: _StressConfig, generation: bool) -> dict[str, object]:
    overrides = config.generation_config if generation else config.context_config
    if config.model == "GLM-5.3-Flash":
        from defs.accuracy.test_glm53_flash import TestGLM53FlashFP8
        from pydantic import BaseModel

        baseline = TestGLM53FlashFP8._llm_kwargs(
            tp_size=config.worker_config["tensor_parallel_size"],
            ep_size=config.worker_config["moe_expert_parallel_size"],
        )
        baseline = {
            key: value.model_dump(mode="json", exclude_none=True, exclude_unset=True)
            if isinstance(value, BaseModel)
            else value
            for key, value in baseline.items()
        }
    elif config.model == "DeepSeek-V4.1-Flash-NVFP4":
        baseline = model_kwargs()
    else:
        baseline = {}
    common = deepcopy(config.worker_config)
    common["kv_cache_config"] = {
        **baseline.get("kv_cache_config", {}),
        **common["kv_cache_config"],
    }
    return deepcopy({**baseline, **common, **overrides})


def _worker_env(config: _StressConfig) -> dict[str, str]:
    from test_common.cluster_env import apply_ucx_env

    env = baseline_env(dict(os.environ))
    apply_ucx_env(env)
    env = {
        key: value
        for key, value in env.items()
        if not key.startswith(("SLURM_", "OMPI_", "PMI_", "PMIX_"))
        and key not in {"MASTER_ADDR", "MASTER_PORT"}
    }
    env.update(config.env)
    return env


def _check_aiperf_request_counts(artifacts: Path, workload: _Workload) -> int:
    """Validate the complete export and return the client-side success count."""
    min_cancelled_requests = workload.min_cancelled_requests or 0
    min_successful_requests = workload.min_successful_requests
    total = 0
    cancelled = 0
    successful = 0
    with (artifacts / "profile_export.jsonl").open(errors="replace") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or ("metrics" not in record and "error" not in record):
                continue
            error = record.get("error") or {}
            metadata = record.get("metadata") or {}
            phase = metadata.get("benchmark_phase")
            if phase is not None and phase != "profiling":
                continue
            total += 1
            if (
                error.get("code") == 499
                or error.get("type") == "RequestCancellationError"
                or metadata.get("was_cancelled")
            ):
                cancelled += 1
            elif not error:
                successful += 1
    assert total == workload.request_count, (
        f"aiperf recorded {total} requests; expected exactly {workload.request_count}."
    )
    assert cancelled >= min_cancelled_requests, (
        f"aiperf recorded {cancelled} cancelled requests; "
        f"at least {min_cancelled_requests} were required."
    )
    assert successful >= min_successful_requests, (
        f"aiperf recorded {successful} successful requests; "
        f"at least {min_successful_requests} were required."
    )
    return successful


def _print_process_logs(directory: Path, rank: int) -> None:
    from defs.disaggregated.test_disaggregated import print_first_fatal_log_context

    names = ("worker_gen_0.log",) if rank else ("worker_ctx_0.log", "disagg_server.log")
    for name in names:
        path = directory / name
        try:
            print_first_fatal_log_context([SimpleNamespace(log_path=str(path))])
            with path.open(errors="replace") as log:
                tail = "".join(deque(log, maxlen=100))
            print(f"Last 100 lines of {path}:\n{tail}", flush=True)
        except OSError as error:
            print(f"Could not read {path}: {error}", flush=True)


@dataclass
class _Cluster:
    rank: int
    hosts: list[str]
    connection: socket.socket
    worker: "RemoteOpenAIServer"
    frontend: "RemoteDisaggOpenAIServer | None"
    model_path: str
    artifacts: Path
    config: _StressConfig
    budget: _TimeBudget
    succeeded: bool = False

    def check_local(self) -> None:
        self.budget.timeout("case")
        for server in (self.worker, self.frontend):
            if server is not None:
                from test_common.http_utils import fail_if_proc_died

                assert server.proc is not None
                fail_if_proc_died(server.proc, "Local server", [server.log_path])

    def check(self) -> None:
        self.check_local()
        check_peer(self.connection)

    def check_logs(self) -> None:
        self.budget.timeout("case")
        from defs.disaggregated.test_disaggregated import scan_logs_for_fatal_errors

        servers = [server for server in (self.worker, self.frontend) if server is not None]
        findings = scan_logs_for_fatal_errors(servers)
        assert not findings, f"Fatal worker/frontend log errors: {findings}"
        assert self.worker.log_path is not None
        with Path(self.worker.log_path).open(errors="replace") as log:
            assert any("Using KvCacheTransceiverV2" in line for line in log), self.worker.log_path


def _check_accuracy(cluster: _Cluster, server_url: str) -> None:
    from typing import cast

    from defs.accuracy.accuracy_core import GSM8K, HypothesisTestingParams
    from openai import OpenAI

    from tensorrt_llm.llmapi import SamplingParams
    from tensorrt_llm.tokenizer import load_custom_tokenizer, load_hf_tokenizer

    config = cluster.config.accuracy
    workload = cluster.config.stress
    worker = _worker_config(cluster.config, generation=True)
    custom_tokenizer = worker.get("custom_tokenizer")
    tokenizer = (
        load_custom_tokenizer(custom_tokenizer, cluster.model_path, local_files_only=True)
        if custom_tokenizer is not None
        else load_hf_tokenizer(cluster.model_path)
    )
    assert tokenizer is not None
    deadline = time.monotonic() + cluster.budget.timeout("accuracy")
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        OpenAI(
            api_key="unused",
            base_url=f"{server_url}/v1",
            max_retries=config.max_retries,
        ) as client,
    ):
        monkeypatch.setenv("INTEGRATION_TEST", "0")
        monkeypatch.delenv("TRTLLM_ACCURACY_NO_REFERENCE", raising=False)
        monkeypatch.setenv("TLLM_EVAL_MAX_IN_FLIGHT", str(workload.concurrency))
        pool = ThreadPoolExecutor(max_workers=workload.concurrency)
        generation_stats: list[tuple[int, int]] = []
        non_speculative_stats: list[tuple[int, int]] = []
        finish_reasons: list[str] = []
        submitted = 0

        def complete(
            prompt: str, sampling_params: "SamplingParams", prompt_tokens: int
        ) -> SimpleNamespace:
            cluster.check()
            remaining = deadline - time.monotonic()
            if remaining <= 10:
                raise TimeoutError("GSM8K evaluation exceeded its configured timeout")
            response = client.completions.create(
                model=cluster.model_path,
                prompt=prompt,
                max_tokens=sampling_params.max_tokens,
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                seed=sampling_params.seed,
                stop=sampling_params.stop,
                n=1,
                stream=False,
                extra_body={
                    "add_special_tokens": sampling_params.add_special_tokens,
                    "truncate_prompt_tokens": workload.input_len_mean,
                },
                timeout=(remaining - 10) / (config.max_retries + 1),
            )
            assert len(response.choices) == 1
            choice = response.choices[0]
            assert choice.finish_reason in ("stop", "length"), choice
            finish_reasons.append(choice.finish_reason)
            assert response.usage is not None
            assert response.usage.prompt_tokens == min(prompt_tokens, workload.input_len_mean)
            assert 0 < response.usage.completion_tokens <= workload.output_len_mean
            if config.min_acceptance_length is not None:
                stats = getattr(choice, "speculative_decoding", None)
                if stats is None:
                    average = getattr(choice, "avg_decoded_tokens_per_iter", None)
                    tokens = response.usage.completion_tokens
                    assert type(average) in (int, float) and (
                        average == 1 or (tokens == 1 and average == 0)
                    ), "Missing speculative counters without non-speculative decoding evidence"
                    non_speculative_stats.append((tokens, tokens))
                else:
                    assert isinstance(stats, dict), stats
                    steps = stats["num_spec_steps"]
                    accepted = stats["total_accepted_draft_tokens"]
                    assert steps > 0 and accepted >= 0, stats
                    generation_stats.append((steps + accepted, steps))
            return SimpleNamespace(outputs=[SimpleNamespace(text=choice.text)])

        def generate_async(
            prompt: str, sampling_params: "SamplingParams", streaming: bool = False
        ) -> SimpleNamespace:
            nonlocal submitted
            assert not streaming
            submitted += 1
            prompt_tokens = len(
                tokenizer.encode(prompt, add_special_tokens=sampling_params.add_special_tokens)
            )
            future = pool.submit(complete, prompt, sampling_params, prompt_tokens)

            def result(timeout: float | None = None) -> SimpleNamespace:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("GSM8K evaluation exceeded its configured timeout")
                wait_timeout = remaining if timeout is None else max(0.0, min(timeout, remaining))
                return future.result(timeout=wait_timeout)

            return SimpleNamespace(result=result)

        try:
            task = GSM8K(config.model_name)
            task.NUM_SAMPLES = config.request_count
            task.EVALUATE_KWARGS = {**task.EVALUATE_KWARGS, "scores_filter": config.scores_filter}
            hypothesis = HypothesisTestingParams(
                ref_accuracy=config.ref_accuracy,
                threshold=config.threshold,
                num_samples=config.request_count,
                metric_name=task.METRIC_NAME,
                alpha=task.ALPHA,
                beta=task.BETA,
                sigma=task.SIGMA,
                higher_is_better=task.HIGHER_IS_BETTER,
            )
            evaluator = cast(
                "LmEvalEvaluator",
                task.create_evaluator(
                    config.request_count,
                    dict(
                        num_fewshot=5,
                        log_samples=True,
                        output_path=str(cluster.artifacts / "gsm8k"),
                        apply_chat_template=config.apply_chat_template,
                    ),
                ),
            )
            assert evaluator.num_samples == config.request_count
            gsm8k_task = evaluator.task_dict["gsm8k"]
            gsm8k_task.set_config(
                key="generation_kwargs",
                value={
                    **gsm8k_task.config.generation_kwargs,
                    "max_gen_toks": workload.output_len_mean,
                },
            )
            score = evaluator.evaluate(
                SimpleNamespace(tokenizer=tokenizer, generate_async=generate_async),
                sampling_params=SamplingParams(
                    max_tokens=workload.output_len_mean,
                    truncate_prompt_tokens=workload.input_len_mean,
                    temperature=0,
                ),
                streaming=False,
                **task.EVALUATE_KWARGS,
            )
            assert submitted == config.request_count, (submitted, config.request_count)
            assert len(finish_reasons) == submitted
            if time.monotonic() >= deadline:
                raise TimeoutError("GSM8K evaluation exceeded its configured timeout")
            summary = dict(
                score=score,
                task="gsm8k",
                apply_chat_template=config.apply_chat_template,
                request_count=submitted,
                concurrency=workload.concurrency,
                max_batch_size=worker["max_batch_size"],
                max_input_tokens=workload.input_len_mean,
                max_output_tokens=workload.output_len_mean,
                length_limited_requests=finish_reasons.count("length"),
            )
            if config.min_acceptance_length is not None:
                evidence = generation_stats + non_speculative_stats
                assert len(evidence) == submitted, "Incomplete speculative acceptance evidence"
                assert generation_stats, "Missing speculative decoding counters"
                acceptance_length = sum(tokens for tokens, _ in evidence) / sum(
                    iterations for _, iterations in evidence
                )
                summary["acceptance_length"] = acceptance_length
                summary["acceptance_request_count"] = len(evidence)
                summary["non_speculative_request_count"] = len(non_speculative_stats)
                assert acceptance_length >= config.min_acceptance_length, (
                    f"Acceptance length {acceptance_length:.3f} < {config.min_acceptance_length}"
                )
            print(hypothesis.report(score), flush=True)
            hypothesis.assert_passing(score)
            summary.update(ref_accuracy=config.ref_accuracy, threshold=hypothesis.threshold)
            (cluster.artifacts / "accuracy.json").write_text(json.dumps(summary, indent=2) + "\n")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


@pytest.fixture
def disagg_cluster(
    request: pytest.FixtureRequest, output_dir: str, stress_config: _StressConfig
) -> Iterator[_Cluster]:
    timeouts = stress_config.timeouts
    budget = _TimeBudget(time.monotonic() + timeouts["case"] - timeouts["cleanup"], timeouts)
    from defs.common import resolve_llm_model_path
    from openai_server import RemoteDisaggOpenAIServer, RemoteOpenAIServer
    from test_common.http_utils import wait_for_endpoint_ready

    from tensorrt_llm.llmapi.disagg_utils import ServerRole

    rank, hosts = slurm_topology(os.environ)
    model_path = resolve_llm_model_path(stress_config.model)
    test_name = re.sub(r"[^A-Za-z0-9._-]+", "_", request.node.name)[:200]
    artifacts = Path(output_dir) / "disagg-logs" / test_name
    artifacts.mkdir(parents=True, exist_ok=True)
    log_root = Path.cwd() / "disagg-logs"
    with (
        peer_connection(
            rank,
            hosts[0],
            CONTROL_PORT,
            request.node.nodeid,
            log_root,
            timeout=budget.timeout("coordination"),
        ) as connection,
        shared_log_directory(
            rank, connection, log_root, timeout=budget.timeout("coordination")
        ) as work_dir,
    ):
        with log_writer_stack(
            rank, connection, work_dir, timeouts["peer_completion"], destination=artifacts
        ) as servers:
            cluster = None
            try:
                worker = servers.enter_context(
                    RemoteOpenAIServer(
                        model_path,
                        host="0.0.0.0",
                        port=GEN_PORT if rank else CTX_PORT,
                        role=ServerRole.GENERATION if rank else ServerRole.CONTEXT,
                        rank=0,
                        env=_worker_env(stress_config),
                        extra_config=_worker_config(stress_config, generation=bool(rank)),
                        log_path=str(
                            work_dir / ("worker_gen_0.log" if rank else "worker_ctx_0.log")
                        ),
                        wait=False,
                    )
                )
                cluster = _Cluster(
                    rank,
                    hosts,
                    connection,
                    worker,
                    None,
                    model_path,
                    artifacts,
                    stress_config,
                    budget,
                )
                assert worker.log_path is not None
                generation_ready = False

                def check_startup_peer() -> None:
                    nonlocal generation_ready
                    budget.timeout("worker_startup")
                    allowed = b"R" if rank == 0 and not generation_ready else b""
                    if check_peer(connection, allowed=allowed):
                        generation_ready = True

                wait_for_endpoint_ready(
                    f"http://127.0.0.1:{worker.port}/health",
                    timeout=budget.timeout("worker_startup"),
                    server_proc=worker.proc,
                    check_files=[worker.log_path],
                    health_check=check_startup_peer,
                )
                if rank == 0:
                    if not generation_ready:
                        wait_for_signal(
                            connection, b"R", budget.timeout("worker_startup"), cluster.check_local
                        )
                    cluster.frontend = servers.enter_context(
                        RemoteDisaggOpenAIServer(
                            ctx_servers=[f"{hosts[0]}:{CTX_PORT}"],
                            gen_servers=[f"{hosts[1]}:{GEN_PORT}"],
                            port=FRONTEND_PORT,
                            env=_worker_env(stress_config),
                            log_path=str(work_dir / "disagg_server.log"),
                            wait_ready=False,
                            server_start_timeout=budget.timeout("frontend_startup"),
                        )
                    )
                    assert cluster.frontend.log_path is not None
                    wait_for_endpoint_ready(
                        f"http://127.0.0.1:{FRONTEND_PORT}/health",
                        timeout=budget.timeout("frontend_startup"),
                        server_proc=cluster.frontend.proc,
                        additional_server_procs=[(worker.proc, "Context worker")],
                        check_files=[cluster.frontend.log_path, worker.log_path],
                        health_check=cluster.check,
                    )
                else:
                    connection.sendall(b"R")
                yield cluster
            finally:
                if cluster is None or not cluster.succeeded:
                    _print_process_logs(work_dir, rank)


def _generation_counters(url: str) -> tuple[int, int]:
    from urllib.request import urlopen

    from prometheus_client.parser import text_string_to_metric_families

    with urlopen(url, timeout=5) as response:
        metrics = response.read().decode()
    # Successes are split by finish reason. Bytes cover the reporting generation rank.
    requests = "trtllm_request_success_total"
    received = "trtllm_kv_cache_transfer_bytes_total"
    totals = {}
    for family in text_string_to_metric_families(metrics):
        for sample in family.samples:
            if sample.name in (requests, received):
                assert math.isfinite(sample.value) and sample.value >= 0, sample
                totals[sample.name] = totals.get(sample.name, 0) + int(sample.value)
    assert requests in totals, f"Missing {requests} at {url}"
    # The collector creates the labeled byte counter on the first nonzero transfer.
    return totals[requests], totals.get(received, 0)


def _check_kv_progress(samples: list[tuple[int, int]], successful: int, requested: int) -> None:
    # Use completed requests as the clock to exclude startup and export idle time.
    from itertools import pairwise

    windows = 0
    for (prev_count, prev_bytes), (completed, received) in pairwise(samples):
        assert completed >= prev_count and received >= prev_bytes, (
            f"Generation counters decreased: {(prev_count, prev_bytes)} -> {(completed, received)}"
        )
        if completed > prev_count:
            assert received > prev_bytes, (
                f"No KV bytes received across requests {prev_count}..{completed}"
            )
            windows += 1
    assert windows >= 2, "Insufficient KV transfer samples during load"
    covered = samples[-1][0] - samples[0][0]
    # Generation may finish before the worker sees a client cancellation.
    assert successful <= covered <= requested, (
        f"Generation metrics covered {covered} requests, expected {successful}..{requested}"
    )


def _run_stress_test(cluster: _Cluster) -> None:
    """Drive the configured stress load and post-stress server accuracy checks."""
    budget = cluster.budget
    workload = cluster.config.stress
    if cluster.rank == 1:
        wait_for_signal(
            cluster.connection,
            b"D",
            budget.timeout("case"),
            cluster.check_local,
        )
        cluster.check_local()
        cluster.check_logs()
        cluster.connection.sendall(b"P")
        return

    from defs.stress_test.stress_test import (
        ServerConfig,
        create_aiperf_command,
        run_aiperf_process,
        warmup_inference,
    )

    server = ServerConfig(host=cluster.hosts[0], port=FRONTEND_PORT)
    for _ in range(2):
        assert warmup_inference(
            server.url,
            cluster.model_path,
            timeout=budget.timeout("warmup"),
            num_warmup_requests=1,
        )
    artifacts = cluster.artifacts / "aiperf"
    cmd = create_aiperf_command(
        cluster.model_path,
        cluster.model_path,
        workload.request_count,
        workload.concurrency,
        server.url,
        input_len_mean=workload.input_len_mean,
        input_len_std=workload.input_len_std,
        output_len_mean=workload.output_len_mean,
        output_len_std=workload.output_len_std,
        artifact_dir=str(artifacts),
    )
    cmd.extend(workload.extra_args)
    samples = []
    metrics_url = f"http://{cluster.hosts[1]}:{GEN_PORT}/prometheus/metrics"
    progress = cluster.artifacts / "kv_transfer.jsonl"
    next_sample = 0.0

    def check_load(*, force: bool = False) -> None:
        nonlocal next_sample
        cluster.check()
        if force or time.monotonic() >= next_sample:
            completed, received = _generation_counters(metrics_url)
            record = dict(timestamp=time.time(), completed=completed, received_bytes=received)
            with progress.open("a" if samples else "w") as stream:
                stream.write(json.dumps(record) + "\n")
            samples.append((completed, received))
            next_sample = time.monotonic() + 10

    check_load()
    assert run_aiperf_process(
        cmd, time.time(), budget.timeout("stress"), server, health_check=check_load
    )
    check_load(force=True)
    enforce_aiperf_error_rate(
        str(artifacts),
        max_error_rate=workload.max_error_rate,
        expected_records=workload.request_count,
    )
    successful = _check_aiperf_request_counts(artifacts, workload)
    _check_kv_progress(samples, successful, workload.request_count)
    cluster.check()
    cluster.check_logs()
    _check_accuracy(cluster, server.url)
    assert warmup_inference(
        server.url,
        cluster.model_path,
        timeout=budget.timeout("post_stress_warmup"),
        num_warmup_requests=1,
    )
    cluster.check()
    cluster.check_logs()
    cluster.connection.sendall(b"D")
    wait_for_signal(
        cluster.connection, b"P", budget.timeout("peer_completion"), cluster.check_local
    )


def test_deepseek_v41_flash_1p1d_dep4(disagg_cluster: _Cluster) -> None:
    """Gate cross-node KV-transfer stability under 8k/1k load and post-stress accuracy."""
    _run_stress_test(disagg_cluster)
    disagg_cluster.succeeded = True


def test_glm_53_flash_1p1d_dep4(disagg_cluster: _Cluster) -> None:
    """Stress GLM-5.3-Flash context and generation workers on separate nodes."""
    _run_stress_test(disagg_cluster)
    disagg_cluster.succeeded = True


def test_mistral_large4_1p1d_tep4(disagg_cluster: _Cluster) -> None:
    """Stress Mistral Large 4 sparse prefill and cross-node NIXL transfers before GSM8K."""
    _run_stress_test(disagg_cluster)
    disagg_cluster.succeeded = True


def test_muse_spark_open_1p1d_tp4_ep4(disagg_cluster: _Cluster) -> None:
    """Stress attention-TP Muse workers with V2 KV transfer and post-load GSM8K."""
    _run_stress_test(disagg_cluster)
    disagg_cluster.succeeded = True


def test_minimax_m31_flash_1p1d_dep4(disagg_cluster: _Cluster) -> None:
    """QA stress coverage for the built-in MiniMax M3.1 Flash MSA path."""
    _run_stress_test(disagg_cluster)
    disagg_cluster.succeeded = True
