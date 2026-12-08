# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""YAML-configured disaggregated stress tests.

Each test loads ``configs/<test function name without test_>.yaml``.

Run DeepSeek on two nodes, with LLM_MODELS_ROOT set::

    srun --kill-on-bad-exit=1 --nodes=2 --ntasks-per-node=1 \
        python -m pytest stress_test/disaggregated/test_multinode.py::test_deepseek_v41_flash_1p1d_dep4 \
        --output-dir=/path/to/results -sv

Kimi uses the MPI QA entry: four nodes and sixteen ranks under
``trtllm-llmapi-launch``, partitioned into two DEP8 worker groups.

Worker settings and timeouts come from each case's YAML. All phases share
one case budget, including reserved time for server teardown and log archival.
A longer pytest timeout provides the outer safety limit.
The per-node launch uses one node per worker. The MPI launch partitions the QA
worker pool into context and generation groups; each group spans the nodes its
parallelism needs. Both paths share the load, accuracy, health and cleanup gates.
The nodes need HTTP and NIXL/UCX connectivity and a shared working filesystem.
"""

import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from typing import TYPE_CHECKING, TextIO

import pytest
import yaml
from defs.common import enforce_aiperf_error_rate
from defs.conftest import skip_pre_blackwell, skip_x86
from defs.deepseek_v41_serving import baseline_env, model_kwargs
from multinode_utils import (
    archive_logs,
    check_peer,
    log_writer_stack,
    peer_connection,
    shared_log_directory,
    slurm_topology,
    wait_for_signal,
)

if TYPE_CHECKING:
    from mpi4py import MPI
    from openai_server import RemoteDisaggOpenAIServer, RemoteOpenAIServer

    from tensorrt_llm.llmapi import SamplingParams

__extra_import_path__ = ["~/tests/unittest/llmapi/apps"]

pytestmark = [
    skip_x86,
    skip_pre_blackwell,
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
    request_count: int = 1319
    max_retries: int = 3
    quant_algo: str | None = None
    scores_filter: str | None = None
    min_acceptance_length: float | None = None

    def __post_init__(self) -> None:
        if type(self.request_count) is not int or self.request_count <= 0:
            raise ValueError("Accuracy request_count must be a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("Accuracy max_retries must be a nonnegative integer")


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
            "pytest",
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
            < config.timeouts["pytest"]
        ):
            raise ValueError(
                "Timeouts must reserve cleanup within case, with a longer pytest safety limit"
            )
        return config

    @property
    def test_timeout(self) -> int:
        return self.timeouts["pytest"]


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
    if config.model == "Kimi-K3.1-Pro":
        from defs.accuracy.modeling_v2.kimi_k31._common import _K31Target
        from pydantic import BaseModel

        baseline = _K31Target()._llm_kwargs("dep16", 10240, {})
        sparse_attention_algorithm = baseline["sparse_attention_config"].algorithm
        baseline = {
            key: value.model_dump(mode="json", exclude_none=True, exclude_unset=True)
            if isinstance(value, BaseModel)
            else value
            for key, value in baseline.items()
        }
        baseline["sparse_attention_config"]["algorithm"] = sparse_attention_algorithm
    elif config.model == "DeepSeek-V4.1-Flash-NVFP4":
        baseline = model_kwargs(attention_dp=True)
    else:
        raise ValueError(f"Unsupported stress model: {config.model}")
    common = deepcopy(config.worker_config)
    common["kv_cache_config"] = {**baseline["kv_cache_config"], **common["kv_cache_config"]}
    return deepcopy({**baseline, **common, **overrides, "enable_attention_dp": True})


def _worker_env(config: _StressConfig) -> dict[str, str]:
    from test_common.cluster_env import apply_ucx_env

    env = baseline_env(dict(os.environ))
    apply_ucx_env(env)
    env = {
        key: value
        for key, value in env.items()
        if not key.startswith(("SLURM_", "OMPI_", "PMI_", "PMIX_", "TLLM_SPAWN_PROXY_PROCESS"))
        and key not in {"MASTER_ADDR", "MASTER_PORT", "tllm_mpi_size"}
    }
    env.update(config.env)
    return env


@contextmanager
def _mpi_role_output(path: Path) -> Iterator[TextIO]:
    """Append every rank's Python and native output to its role's worker log."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    with (
        os.fdopen(saved_out, "w", buffering=1) as original_out,
        os.fdopen(saved_err, "w", buffering=1) as original_err,
        path.open("a", buffering=1) as stream,
    ):
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        try:
            with redirect_stdout(stream), redirect_stderr(stream):
                yield original_out
        finally:
            stream.flush()
            os.dup2(original_out.fileno(), 1)
            os.dup2(original_err.fileno(), 2)


@contextmanager
def _mpi_backend(
    comm: "MPI.Comm",
    work_dir: Path,
    artifacts: Path,
    rank: int,
    budget: _TimeBudget,
    config: _StressConfig,
) -> Iterator[SimpleNamespace]:
    """Serve one preallocated MPI group for an ordinary HTTP server process."""
    from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionServer, find_free_ipc_addr

    address = find_free_ipc_addr()
    key = secrets.token_hex(32)
    env = {
        **_worker_env(config),
        "TLLM_SPAWN_PROXY_PROCESS": "1",
        "TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR": address,
        "TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY": key,
        "tllm_mpi_size": str(comm.Get_size()),
    }
    ready = Event()
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            server = RemoteMpiCommSessionServer(
                comm=comm, addr=address, hmac_key=bytes.fromhex(key)
            )
            ready.set()
            server.serve()
        except BaseException as error:
            errors.append(error)
            ready.set()

    thread = Thread(target=serve, name=f"stress-mpi-{rank}", daemon=True)

    def check() -> None:
        if errors:
            raise RuntimeError("MPI worker group failed") from errors[0]
        if not thread.is_alive():
            raise RuntimeError("MPI worker group exited while still needed")

    path = work_dir / ("worker_gen_0.log" if rank else "worker_ctx_0.log")
    with _mpi_role_output(path) as original_out:
        thread.start()
        try:
            if not ready.wait(budget.timeout("coordination")):
                raise TimeoutError("MPI worker group did not initialize")
            check()
            yield SimpleNamespace(env=env, check=check, original_out=original_out)
        finally:
            try:
                if ready.is_set() and thread.is_alive() and not errors:
                    # A fresh process has no cached key from the outer CI MPI session.
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            "from tensorrt_llm.llmapi.mgmn_leader_node import stop_server_main; "
                            "raise SystemExit(not stop_server_main(ack_timeout=1, max_attempts=20))",
                        ],
                        env=env,
                        check=True,
                        timeout=60,
                    )
            finally:
                thread.join(timeout=120)
                if thread.is_alive():
                    archive_logs(work_dir, artifacts)
                    comm.Abort(1)
    comm.Barrier()
    if errors:
        raise RuntimeError("MPI worker group failed") from errors[0]


def _run_mpi_stress_case(
    config: _StressConfig, test_name: str, nodeid: str, output_dir: str
) -> int:
    """Run two worker groups inside the MPI ranks allocated by the QA launcher."""
    from mpi4py import MPI
    from mpi4py.futures import MPICommExecutor

    from tensorrt_llm._utils import mpi_comm, set_mpi_comm, set_thread_local_mpi_comm

    ranks = config.worker_config["tensor_parallel_size"]
    gpus_per_node = config.worker_config["gpus_per_node"]
    assert type(ranks) is int and type(gpus_per_node) is int
    assert ranks > 0 and gpus_per_node > 0 and ranks % gpus_per_node == 0
    world = MPI.COMM_WORLD
    assert world.Get_size() == 2 * ranks
    assert MPI.Query_thread() == MPI.THREAD_MULTIPLE
    hosts = world.allgather(socket.gethostname())
    assert len(set(hosts)) == 2 * ranks // gpus_per_node
    assert all(
        len(set(hosts[index : index + gpus_per_node])) == 1
        for index in range(0, len(hosts), gpus_per_node)
    ), hosts
    rank, local_rank = divmod(world.Get_rank(), ranks)
    comm = world.Split(rank, local_rank)
    previous_comm = mpi_comm()
    previous_size = os.environ.get("tllm_mpi_size")
    previous_proxy = os.environ.get("TLLM_SPAWN_PROXY_PROCESS")
    os.environ["tllm_mpi_size"] = str(ranks)
    os.environ["TLLM_SPAWN_PROXY_PROCESS"] = "0"
    set_mpi_comm(comm)
    set_thread_local_mpi_comm(comm)
    try:
        if local_rank:
            work_dir = Path(comm.bcast(None, root=0))
            path = work_dir / ("worker_gen_0.log" if rank else "worker_ctx_0.log")
            with _mpi_role_output(path), MPICommExecutor(comm) as executor:
                assert executor is None
            comm.Barrier()
        else:
            with _disagg_cluster(
                test_name,
                nodeid,
                str(Path(output_dir) / f"role-{rank}"),
                config,
                rank,
                [hosts[0], hosts[ranks]],
                comm,
            ) as cluster:
                _run_stress_test(cluster)
                cluster.succeeded = True
        return world.Get_rank()
    except BaseException:
        # A missing participant must not strand the other ranks in MPI collectives.
        traceback.print_exc()
        world.Abort(1)
        raise
    finally:
        set_mpi_comm(previous_comm)
        set_thread_local_mpi_comm(previous_comm)
        for name, value in (
            ("tllm_mpi_size", previous_size),
            ("TLLM_SPAWN_PROXY_PROCESS", previous_proxy),
        ):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        comm.Free()


def _check_aiperf_request_counts(
    artifacts: Path, min_cancelled_requests: int | None, min_successful_requests: int = 0
) -> None:
    """Require cancellation and successful-generation coverage from a validated export."""
    min_cancelled_requests = min_cancelled_requests or 0
    if min_cancelled_requests < 0 or min_successful_requests < 0:
        raise ValueError("Request count minima must be nonnegative")
    if min_cancelled_requests == 0 and min_successful_requests == 0:
        return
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
            if (
                error.get("code") == 499
                or error.get("type") == "RequestCancellationError"
                or metadata.get("was_cancelled")
            ):
                cancelled += 1
            elif not error:
                successful += 1
    assert cancelled >= min_cancelled_requests, (
        f"aiperf recorded {cancelled} cancelled requests; "
        f"at least {min_cancelled_requests} were required."
    )
    assert successful >= min_successful_requests, (
        f"aiperf recorded {successful} successful requests; "
        f"at least {min_successful_requests} were required."
    )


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
    check_backend: Callable[[], None] | None = None

    def check_local(self) -> None:
        self.budget.timeout("case")
        if self.check_backend is not None:
            self.check_backend()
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
    from defs.accuracy.accuracy_core import GSM8K
    from openai import OpenAI

    from tensorrt_llm.llmapi import SamplingParams
    from tensorrt_llm.llmapi.llm_args import LlmArgs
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
    args = LlmArgs(model=cluster.model_path, speculative_config=worker.get("speculative_config"))
    args.quant_config.quant_algo = config.quant_algo
    args.quant_config.kv_cache_quant_algo = "FP8"
    deadline = time.monotonic() + cluster.budget.timeout("accuracy")
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        OpenAI(
            api_key="unused",
            base_url=f"{server_url}/v1",
            timeout=cluster.config.timeouts["accuracy"],
            max_retries=config.max_retries,
        ) as client,
    ):
        monkeypatch.setenv("INTEGRATION_TEST", "0")
        monkeypatch.delenv("TRTLLM_ACCURACY_NO_REFERENCE", raising=False)
        monkeypatch.setenv("TLLM_EVAL_MAX_IN_FLIGHT", str(workload.concurrency))
        pool = ThreadPoolExecutor(max_workers=workload.concurrency)
        generation_stats: list[tuple[int, int]] = []
        submitted = 0

        def complete(prompt: str, sampling_params: "SamplingParams") -> SimpleNamespace:
            cluster.check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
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
                timeout=max(0.001, remaining - 10) / (config.max_retries + 1),
            )
            assert len(response.choices) == 1
            choice = response.choices[0]
            assert choice.finish_reason in ("stop", "length"), choice
            assert response.usage is not None
            prompt_tokens = len(
                tokenizer.encode(prompt, add_special_tokens=sampling_params.add_special_tokens)
            )
            assert response.usage.prompt_tokens == min(prompt_tokens, workload.input_len_mean)
            assert 0 < response.usage.completion_tokens <= workload.output_len_mean
            if config.min_acceptance_length is not None:
                stats = getattr(choice, "speculative_decoding", None)
                if stats is not None:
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
            future = pool.submit(complete, prompt, sampling_params)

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
            task.MAX_OUTPUT_LEN = workload.output_len_mean
            task.MAX_INPUT_LEN = workload.input_len_mean
            task.EVALUATE_KWARGS = {**task.EVALUATE_KWARGS, "scores_filter": config.scores_filter}
            evaluator = task.create_evaluator(
                config.request_count,
                dict(num_fewshot=5, log_samples=True, output_path=str(cluster.artifacts / "gsm8k")),
            )
            gsm8k_task = evaluator.task_dict["gsm8k"]
            gsm8k_task.set_config(
                key="generation_kwargs",
                value={
                    **gsm8k_task.config.generation_kwargs,
                    "max_gen_toks": workload.output_len_mean,
                },
            )
            score = task.evaluate(
                SimpleNamespace(args=args, tokenizer=tokenizer, generate_async=generate_async),
                sampling_params=SamplingParams(
                    max_tokens=workload.output_len_mean,
                    truncate_prompt_tokens=workload.input_len_mean,
                    temperature=0,
                ),
                prepared_evaluator=evaluator,
            )
            assert submitted == config.request_count, (submitted, config.request_count)
            if time.monotonic() >= deadline:
                raise TimeoutError("GSM8K evaluation exceeded its configured timeout")
            summary = dict(
                score=score,
                request_count=submitted,
                concurrency=workload.concurrency,
                batch_size=worker["max_batch_size"],
                max_input_tokens=workload.input_len_mean,
                max_output_tokens=workload.output_len_mean,
            )
            if config.min_acceptance_length is not None:
                assert generation_stats, "Missing speculative decoding counters"
                acceptance_length = sum(tokens for tokens, _ in generation_stats) / sum(
                    iterations for _, iterations in generation_stats
                )
                summary["acceptance_length"] = acceptance_length
                assert acceptance_length >= config.min_acceptance_length, (
                    f"Acceptance length {acceptance_length:.3f} < {config.min_acceptance_length}"
                )
            (cluster.artifacts / "accuracy.json").write_text(json.dumps(summary, indent=2) + "\n")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


@pytest.fixture
def disagg_cluster(
    request: pytest.FixtureRequest, output_dir: str, stress_config: _StressConfig
) -> Iterator[_Cluster]:
    rank, hosts = slurm_topology(os.environ)
    with _disagg_cluster(
        request.node.name, request.node.nodeid, output_dir, stress_config, rank, hosts
    ) as cluster:
        yield cluster


@contextmanager
def _disagg_cluster(
    test_name: str,
    nodeid: str,
    output_dir: str,
    stress_config: _StressConfig,
    rank: int,
    hosts: list[str],
    comm: "MPI.Comm | None" = None,
) -> Iterator[_Cluster]:
    timeouts = stress_config.timeouts
    budget = _TimeBudget(time.monotonic() + timeouts["case"] - timeouts["cleanup"], timeouts)
    from defs.common import resolve_llm_model_path
    from openai_server import RemoteDisaggOpenAIServer, RemoteOpenAIServer
    from test_common.http_utils import wait_for_endpoint_ready

    from tensorrt_llm.llmapi.disagg_utils import ServerRole

    model_path = resolve_llm_model_path(stress_config.model)
    test_name = re.sub(r"[^A-Za-z0-9._-]+", "_", test_name)[:200]
    artifacts = Path(output_dir) / "disagg-logs" / test_name
    artifacts.mkdir(parents=True, exist_ok=True)
    log_root = Path.cwd() / "disagg-logs"
    with (
        peer_connection(
            rank,
            hosts[0],
            CONTROL_PORT,
            nodeid,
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
            backend = None
            try:
                if comm is not None:
                    comm.bcast(str(work_dir), root=0)
                    backend = servers.enter_context(
                        _mpi_backend(comm, work_dir, artifacts, rank, budget, stress_config)
                    )
                worker = servers.enter_context(
                    RemoteOpenAIServer(
                        model_path,
                        host="0.0.0.0",
                        port=GEN_PORT if rank else CTX_PORT,
                        role=ServerRole.GENERATION if rank else ServerRole.CONTEXT,
                        rank=0,
                        env=backend.env if backend is not None else _worker_env(stress_config),
                        extra_config=_worker_config(stress_config, generation=bool(rank)),
                        log_path=None
                        if backend is not None
                        else str(work_dir / ("worker_gen_0.log" if rank else "worker_ctx_0.log")),
                        wait=False,
                    )
                )
                if backend is not None:
                    worker.log_path = str(
                        work_dir / ("worker_gen_0.log" if rank else "worker_ctx_0.log")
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
                    check_backend=backend.check if backend is not None else None,
                )
                assert worker.log_path is not None
                generation_ready = False

                def check_startup_peer() -> None:
                    nonlocal generation_ready
                    budget.timeout("worker_startup")
                    if backend is not None:
                        backend.check()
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
                    if backend is not None:
                        with redirect_stdout(backend.original_out):
                            _print_process_logs(work_dir, rank)
                    else:
                        _print_process_logs(work_dir, rank)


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
    assert run_aiperf_process(
        cmd, time.time(), budget.timeout("stress"), server, health_check=cluster.check
    )
    enforce_aiperf_error_rate(
        str(artifacts),
        max_error_rate=workload.max_error_rate,
        expected_records=workload.request_count,
    )
    _check_aiperf_request_counts(
        artifacts, workload.min_cancelled_requests, workload.min_successful_requests
    )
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


@pytest.mark.timeout(_load_stress_config("test_deepseek_v41_flash_1p1d_dep4").test_timeout)
@pytest.mark.skip_less_device(4)
@pytest.mark.skip_less_device_memory(140000)
def test_deepseek_v41_flash_1p1d_dep4(disagg_cluster: _Cluster) -> None:
    """Gate cross-node KV-transfer stability under 8k/1k load and post-stress accuracy."""
    _run_stress_test(disagg_cluster)
    disagg_cluster.succeeded = True


@pytest.mark.timeout(_load_stress_config("test_kimi_k31_pro_1p1d_dep8").test_timeout)
@pytest.mark.skip_less_device(4)
@pytest.mark.skip_less_device_memory(250000)
def test_kimi_k31_pro_1p1d_dep8(
    request: pytest.FixtureRequest, output_dir: str, stress_config: _StressConfig
) -> None:
    """Stress two DEP8 worker groups across four four-GPU nodes."""
    from mpi4py import MPI

    from tensorrt_llm.executor.utils import create_mpi_comm_session
    from tensorrt_llm.llmapi.mpi_session import get_mpi_world_size

    ranks = stress_config.worker_config["tensor_parallel_size"]
    assert type(ranks) is int
    assert get_mpi_world_size() == 2 * ranks and MPI.COMM_WORLD.Get_size() == 1, (
        "Run the MPI QA entry through trtllm-llmapi-launch"
    )
    session = create_mpi_comm_session(2 * ranks)
    completed = session.submit_sync(
        _run_mpi_stress_case, stress_config, request.node.name, request.node.nodeid, output_dir
    )
    assert sorted(completed) == list(range(2 * ranks)), completed
