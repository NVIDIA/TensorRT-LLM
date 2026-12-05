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

import concurrent
import contextlib
import copy
import functools
import hashlib
import itertools
import json
import os
import re
import secrets
import socket
import subprocess
import tempfile
import time
from collections import namedtuple
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import openai
import pytest
import requests
import yaml
from datasets import load_dataset
from defs.common import single_host_ucx_env, wait_for_reported_addr
from test_common.disagg_timeout import configure_weight_loading
from test_common.moe_tactics import (cutedsl_grouped_gemm_moe_tactic,
                                     sm100f_moe_tactic_or_cutlass)

from tensorrt_llm.evaluate import LongBenchV2 as LongBenchV2Evaluator
from tensorrt_llm.executor.result import GenerationResultBase
from tensorrt_llm.llmapi import CompletionOutput, RequestOutput, SamplingParams
from tensorrt_llm.llmapi.llm_args import (DFlashDecodingConfig,
                                          DSparkDecodingConfig,
                                          Eagle3DecodingConfig, LlmArgs,
                                          MTPDecodingConfig)
from tensorrt_llm.llmapi.tokenizer import DeepseekV4Tokenizer, load_hf_tokenizer
from tensorrt_llm.quantization import QuantAlgo

from ..conftest import (get_device_count, get_sm_version, llm_models_root,
                        parametrize_with_ids, skip_no_hopper, skip_no_rubin,
                        skip_pre_blackwell, skip_pre_hopper)
from ..trt_test_alternative import popen
from .accuracy_core import (GSM8K, MMLU, QWEN3_5_4B_GSM8K_EVALUATOR_KWARGS,
                            GSM8KInferenceX, LlmapiAccuracyTestHarness,
                            LongBenchV2, acceptance_length_from_iteration_stats,
                            assert_acceptance_length, get_accuracy_task)
from .sparse_offload_accuracy import (LONGBENCH_CASES, assert_concurrent_decode,
                                      assert_host_fetches, assert_token_parity,
                                      expected_gated_schedule,
                                      make_boundary_prompts, read_fetch_events,
                                      wait_for_fetch_events,
                                      wait_for_generation_stats)


class Result(GenerationResultBase):

    def __init__(self, id: int, sampling_params: SamplingParams,
                 outputs: List[CompletionOutput]):
        super().__init__(id, sampling_params)
        self._outputs = outputs
        self._streaming = False

    @property
    def outputs(self) -> List[CompletionOutput]:
        return self._outputs

    def result(self):
        return self


# ``serve_url`` is the disaggregated server's base URL. It defaults to None so
# that callers building a DuckLLM by hand keep working; tests that need to
# reach the workers (e.g. for iteration stats) read it off the harness.
# ``restart_generation`` reloads decode workers without reloading prefill.
DuckLLM = namedtuple(
    'DuckLLM',
    ['args', 'tokenizer', 'generate_async', 'serve_url', 'restart_generation'],
    defaults=(None, None))


def pick_distinct_free_ports(count: int) -> List[int]:
    """``count`` distinct free TCP ports, held open until all are chosen.

    Binding every socket before closing any of them is what makes the ports
    distinct; picking them one at a time can hand back the same port twice.
    """
    socks = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("", 0))
            socks.append(sock)
        return [sock.getsockname()[1] for sock in socks]
    finally:
        for sock in socks:
            sock.close()


def _get_disagg_generation_stats(serve_url: str) -> list[dict[str, Any]]:
    """Read the generation workers' iteration stats.

    The disaggregated server does not proxy ``/metrics``, so the workers are
    resolved through ``/cluster_info`` -- the only authoritative source for
    their addresses, since the harness starts them with ``port=0`` -- and
    polled directly. Only generation workers are asked: the drafter runs
    during decode, so context workers report no speculative iterations.

    Requires ``enable_iter_perf_stats`` and ``max_stats_len: -1`` on the
    generation workers so the engine's stats buffer does not silently drop the
    earlier part of a long run. When the server metrics collector is enabled,
    ``iter_stats_max_iterations: -1`` must also be set for its snapshot buffer.
    """
    info = requests.get(f"{serve_url}/cluster_info", timeout=10)
    info.raise_for_status()
    workers = info.json().get("current_workers", {})
    gen_workers = workers.get("generation_servers", [])
    assert gen_workers, f"No generation workers registered: {workers}"

    stats = []
    for worker in gen_workers:
        # /metrics drains the buffer. Read it before a workload to discard
        # startup statistics, then after the workload to collect its iterations.
        response = requests.get(
            f"http://{worker['host']}:{worker['port']}/metrics", timeout=60)
        response.raise_for_status()
        stats.extend(response.json())
    return stats


def _verify_steps(choice: dict[str, Any]) -> tuple[int, tuple[int, ...]] | None:
    """Return a completion's drafted tokens and its verify steps by accepted drafts.

    Entry ``j`` of the histogram counts the verify steps that accepted ``j``
    drafts. The generation workers must set ``per_request_spec_decode_stats``;
    a request that never drafted reports None.
    """
    stats = choice.get("speculative_decoding")
    if stats is None:
        return None
    return stats["total_draft_tokens"], tuple(stats["acceptance_histogram"])


def _acceptance_kinds(histogram: tuple[int, ...],
                      max_draft_len: int) -> set[str]:
    """Name what a request's verify steps accepted: none, some or all drafts."""
    return {
        "none"
        if accepted == 0 else "all" if accepted >= max_draft_len else "some"
        for accepted, steps in enumerate(histogram) if steps
    }


def compute_disagg_acceptance_length(serve_url: str) -> float:
    """Acceptance length from the generation workers' iteration stats."""
    return acceptance_length_from_iteration_stats(
        _get_disagg_generation_stats(serve_url))


# Timeout for the entire test
DEFAULT_TEST_TIMEOUT = 3600
# Timeout for the server waiting
DEFAULT_SERVER_WAITING_TIMEOUT = 2100
# Timeout for the accuracy evaluation
DEFAULT_ACC_EVALUATION_TIMEOUT = 1500
# Preserve the legacy effectively-unbounded per-request timeout, in seconds.
DEFAULT_REQUEST_TIMEOUT_S = 1_800_000
DEEPSEEKV4_TEST_MAX_BATCH_SIZE = 128


@functools.lru_cache(maxsize=1)
def has_nvlink():
    """
    Check if the system has NVLink connectivity between GPUs.

    Returns:
        bool: True if NVLink is detected, False otherwise.
    """
    try:
        # Execute nvidia-smi nvlink command to query NVLink status
        result = subprocess.run(['nvidia-smi', 'nvlink', '-s'],
                                capture_output=True,
                                text=True,
                                check=False,
                                timeout=60)

        # Check if the command executed successfully
        if result.returncode != 0:
            return False

        # Look for bandwidth information (Link X: XX.XXX GB/s pattern)
        # which indicates active NVLink connections
        if re.search(r'Link \d+:\s+[\d.]+\s+GB/s', result.stdout):
            return True

        return False

    except (FileNotFoundError, subprocess.SubprocessError):
        # nvidia-smi not found or execution failed
        return False
    except Exception:
        # Any other unexpected error
        return False


class MyThreadPoolExecutor(ThreadPoolExecutor):

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.futures: list[concurrent.futures.Future[RequestOutput]] = []

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            for future in self.futures:
                future.result()
            return super().__exit__(exc_type, exc_val, exc_tb)

        for future in self.futures:
            future.cancel()
        self.shutdown(wait=True, cancel_futures=True)
        return False


def run_accuracy_test(llm: "DuckLLM",
                      model_name: str,
                      test_sets: List[Union[str, type]] = ["MMLU", "GSM8K"],
                      extra_evaluator_kwargs: Optional[Dict[type,
                                                            Dict[str,
                                                                 Any]]] = None,
                      extra_acc_spec: Optional[str] = None,
                      sampling_params: Optional[SamplingParams] = None,
                      timeout: int = DEFAULT_ACC_EVALUATION_TIMEOUT):
    start_time = time.time()
    for test_set in test_sets:
        if isinstance(test_set, str):
            test_set = get_accuracy_task(test_set)
        task = test_set(model_name)

        if extra_evaluator_kwargs is not None:
            kwargs = extra_evaluator_kwargs.get(test_set, {})
        else:
            kwargs = {}
        task.evaluate(llm,
                      extra_acc_spec=extra_acc_spec,
                      extra_evaluator_kwargs=kwargs,
                      sampling_params=sampling_params)
    elapsed_time = time.time() - start_time
    if elapsed_time > timeout:
        pytest.fail(
            f"The accuracy evaluation took too long to complete. Expected: {timeout}s, Actual: {elapsed_time:.2f}s"
        )


def _terminate_server_processes(processes: list[subprocess.Popen]) -> None:
    """Give serving processes a bounded opportunity to shut down MPI and transfers."""
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 5
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        except OSError:
            pass


@contextlib.contextmanager
def launch_disaggregated_llm(
    disaggregated_server_config: Dict[str, Any],
    ctx_server_config: Dict[str, Any],
    gen_server_config: Dict[str, Any],
    model_name: str,
    tensor_parallel_size: int = 1,
    ctx_model: str = None,
    gen_model: str = None,
    server_waiting_timeout: int = DEFAULT_SERVER_WAITING_TIMEOUT,
    max_workers: int = 16,
    enable_perf=False,
    extra_env: Optional[Dict[str, str]] = None,
    gen_extra_env: Optional[Dict[str, str]] = None,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    request_max_retries: Optional[int] = None,
    assert_worker_log_contains: str | None = None,
    assert_worker_log_excludes: tuple[str, ...] = (),
    post_loading_readiness_timeout: int | None = None,
):
    temp_dir = tempfile.TemporaryDirectory()
    disaggregated_serving_config_path = os.path.join(
        temp_dir.name, "disaggregated_serving_config.yaml")

    if tensor_parallel_size > 1:
        print(
            f"Using unified tp parameter for testing is not recommended. Please use server configs instead."
        )
    perf_metrics_output_dir = os.path.join(temp_dir.name, "perf_metrics")

    def _apply_perf_flags(cfg: Optional[Dict[str, Any]]):
        if not isinstance(cfg, dict):
            return
        if enable_perf:
            # Only set these if the switch is enabled.
            # Use `setdefault` so explicit per-test overrides are preserved.
            cfg.setdefault("return_perf_metrics", True)
            cfg.setdefault("perf_metrics_output_dir", perf_metrics_output_dir)

    _apply_perf_flags(disaggregated_server_config)
    _apply_perf_flags(ctx_server_config)
    _apply_perf_flags(gen_server_config)

    # Let the kernel assign the port inside trtllm-serve and report it back,
    # rather than reserving one here and racing whoever takes it before the
    # server binds.
    disaggregated_server_config["port"] = 0
    disagg_addr_path = os.path.join(temp_dir.name, "disagg_server.addr")

    # Create service discovery config. The server hosts the HTTP cluster
    # storage on its own port, so the port in *its* copy of cluster_uri is
    # never read (HttpClusterStorageServer.__init__ ignores the URI); only the
    # workers dial it, and they get the resolved address below.
    disagg_cluster = {
        "cluster_uri": "http://localhost:0",
        "cluster_name": "test_cluster",
        "heartbeat_interval_sec": 5,
        "inactive_timeout_sec": 10,
    }

    # Auto-deduce minimal_instances from num_instances
    num_ctx_instances = disaggregated_server_config["context_servers"][
        "num_instances"]
    num_gen_instances = disaggregated_server_config["generation_servers"][
        "num_instances"]
    disagg_cluster["minimal_instances"] = {
        "context_servers": num_ctx_instances,
        "generation_servers": num_gen_instances
    }

    internal_request_auth_key = secrets.token_hex(32)

    # Inject disagg_cluster into server config (for minimal_instances and is_ready check)
    disaggregated_server_config["disagg_cluster"] = disagg_cluster
    disaggregated_server_config["internal_request_auth_key"] = (
        internal_request_auth_key)

    # Inject into worker configs. disagg_cluster is replaced in
    # write_worker_configs below, once the server's real address is known.
    ctx_server_config = {
        **ctx_server_config,
        "internal_request_auth_key": internal_request_auth_key,
    }
    gen_server_config = {
        **gen_server_config,
        "internal_request_auth_key": internal_request_auth_key,
    }

    with open(disaggregated_serving_config_path, "w") as f:
        yaml.dump(disaggregated_server_config, f)
    ctx_server_config_path = os.path.join(temp_dir.name,
                                          "ctx_server_config.yaml")
    gen_server_config_path = os.path.join(temp_dir.name,
                                          "gen_server_config.yaml")

    def write_worker_configs(cluster_uri):
        """Write the worker configs once the server's real address is known."""
        worker_cluster = {**disagg_cluster, "cluster_uri": cluster_uri}
        with open(ctx_server_config_path, "w") as f:
            yaml.dump({
                **ctx_server_config, "disagg_cluster": worker_cluster
            }, f)
        with open(gen_server_config_path, "w") as f:
            yaml.dump({
                **gen_server_config, "disagg_cluster": worker_cluster
            }, f)

    args = LlmArgs(model=model_name, tensor_parallel_size=tensor_parallel_size)

    if "FP4" in model_name:
        args.quant_config.quant_algo = "NVFP4"

    trtllm_serve_path = "trtllm-serve"
    # Common arguments for both servers
    ctx_model = ctx_model or model_name
    gen_model = gen_model or model_name
    ctx_args = [
        trtllm_serve_path,
        ctx_model,
        "--host",
        "localhost",
        "--backend",
        "pytorch",
    ]
    gen_args = [
        trtllm_serve_path,
        gen_model,
        "--host",
        "localhost",
        "--backend",
        "pytorch",
    ]
    gen_tp, gen_pp, gen_cp = gen_server_config.get(
        "tensor_parallel_size", tensor_parallel_size), gen_server_config.get(
            "pipeline_parallel_size",
            1), gen_server_config.get("context_parallel_size", 1)
    ctx_tp, ctx_pp, ctx_cp = ctx_server_config.get(
        "tensor_parallel_size", tensor_parallel_size), ctx_server_config.get(
            "pipeline_parallel_size",
            1), ctx_server_config.get("context_parallel_size", 1)

    ctx_total_gpus = ctx_tp * ctx_pp * ctx_cp
    gen_total_gpus = gen_tp * gen_pp * gen_cp

    # Auto-assign ports for workers (port=0 means dynamic assignment)
    ctx_ports = [0] * num_ctx_instances
    gen_ports = [0] * num_gen_instances

    ctx_servers = []
    current_gpu_offset = 0

    base_env = os.environ.copy()
    if extra_env:
        base_env.update(extra_env)

    kv_cache_perf_dir = os.path.join(temp_dir.name, "kv_cache_perf")

    for i, port in enumerate(ctx_ports):
        env = base_env.copy()
        env.update(single_host_ucx_env())
        if not has_nvlink():
            env["UCX_TLS"] = "^cuda_ipc"
        if enable_perf:
            env["TRTLLM_KVCACHE_TIME_OUTPUT_PATH"] = kv_cache_perf_dir

        env["UCX_MM_ERROR_HANDLING"] = "y"
        gpu_range = range(current_gpu_offset,
                          current_gpu_offset + ctx_total_gpus)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_range))
        current_gpu_offset += ctx_total_gpus

        ctx_server_args = ctx_args + [
            "--port",
            str(port), "--config", ctx_server_config_path, "--server_role",
            "context", f"--tp_size={ctx_tp}", f"--pp_size={ctx_pp}",
            f"--cp_size={ctx_cp}"
        ]
        if "max_num_tokens" in ctx_server_config:
            ctx_server_args.append(
                f"--max_num_tokens={ctx_server_config['max_num_tokens']}")

        ctx_servers.append((env, ctx_server_args))

    gen_servers = []

    for i, port in enumerate(gen_ports):
        env = base_env.copy()
        if gen_extra_env:
            env.update(gen_extra_env)
        env.update(single_host_ucx_env())
        if not has_nvlink():
            env["UCX_TLS"] = "^cuda_ipc"
        if enable_perf:
            env["TRTLLM_KVCACHE_TIME_OUTPUT_PATH"] = kv_cache_perf_dir
        env["UCX_MM_ERROR_HANDLING"] = "y"
        gpu_range = range(current_gpu_offset,
                          current_gpu_offset + gen_total_gpus)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_range))
        current_gpu_offset += gen_total_gpus

        gen_server_args = gen_args + [
            "--port",
            str(port), "--config", gen_server_config_path, "--server_role",
            "generation", f"--tp_size={gen_tp}", f"--pp_size={gen_pp}",
            f"--cp_size={gen_cp}"
        ]
        if "max_num_tokens" in gen_server_config:
            gen_server_args.append(
                f"--max_num_tokens={gen_server_config['max_num_tokens']}")

        gen_servers.append((env, gen_server_args))

    readiness = configure_weight_loading([(worker_env, ctx_total_gpus)
                                          for worker_env, _ in ctx_servers] +
                                         [(worker_env, gen_total_gpus)
                                          for worker_env, _ in gen_servers])
    safety_timeout = (readiness.safety_timeout
                      if readiness is not None else server_waiting_timeout)
    readiness_timeout = (post_loading_readiness_timeout
                         if post_loading_readiness_timeout is not None else
                         server_waiting_timeout)

    worker_log_paths = []
    capture_worker_logs = bool(assert_worker_log_contains
                               or assert_worker_log_excludes)

    @contextlib.contextmanager
    def report_worker_logs_on_failure() -> Iterator[None]:
        try:
            yield
        except BaseException:
            # The server stack closes the log writers before this handler runs;
            # the temporary directory is still alive. Preserve complete logs for
            # startup, workload, and missing-marker failures in pytest capture.
            for log_path in worker_log_paths:
                try:
                    with open(log_path, encoding="utf-8",
                              errors="replace") as log_file:
                        print(f"Worker log ({log_path}):")
                        for line in log_file:
                            print(line, end="")
                except OSError as error:
                    print(f"Could not read worker log {log_path}: {error}")
            raise

    @contextlib.contextmanager
    def multi_popen(server_configs, server_name="", enable_redirect_log=False):
        processes = []
        log_files = []
        try:
            with contextlib.ExitStack() as stack:
                for i, (env, args) in enumerate(server_configs):
                    if readiness is not None and server_name in ("ctx", "gen"):
                        readiness.require_worker_startup_events(env)
                    if enable_redirect_log:
                        log_path = os.path.join(
                            temp_dir.name, f"output_{server_name}_{i}.log")
                        f = open(log_path,
                                 "w+",
                                 encoding="utf-8",
                                 errors="replace")
                        log_files.append(f)
                        worker_log_paths.append(log_path)
                        proc = popen(args, env=env, stdout=f, stderr=f)
                    else:
                        proc = popen(args, env=env)
                    processes.append(stack.enter_context(proc))
                yield processes
        except Exception as e:
            print(
                f"Failed to start disaggregated server processes in multi_popen: {e}"
            )
            raise
        finally:
            for f in log_files:
                f.close()

    server_cmd = [
        trtllm_serve_path, "disaggregated", "-c",
        disaggregated_serving_config_path, "--server_start_timeout",
        str(safety_timeout), "-r", "360000", "--report_addr", disagg_addr_path
    ]
    # The disagg server must come up first: it owns the cluster storage the
    # workers register with, and only it knows the port the kernel handed it.
    with (
            MyThreadPoolExecutor(max_workers=max_workers) as thread_pool,
            temp_dir,
            report_worker_logs_on_failure(),
            contextlib.ExitStack() as server_stack,
    ):
        server_processes = server_stack.enter_context(
            multi_popen([(base_env, server_cmd)], "disagg"))
        address_timeout = server_waiting_timeout
        if readiness is not None:
            address_timeout = readiness.limit_address_timeout(
                address_timeout, time.monotonic())
        _, serve_port = wait_for_reported_addr(disagg_addr_path,
                                               address_timeout,
                                               server_processes[0])
        print(f"Using HTTP service discovery at http://localhost:{serve_port}")
        write_worker_configs(f"http://localhost:{serve_port}")

        ctx_processes = server_stack.enter_context(
            multi_popen(ctx_servers,
                        "ctx",
                        enable_redirect_log=capture_worker_logs))
        generation_stack = server_stack.enter_context(contextlib.ExitStack())
        gen_processes = generation_stack.enter_context(
            multi_popen(gen_servers,
                        "gen",
                        enable_redirect_log=capture_worker_logs))

        def wait_ready() -> None:
            start = time.monotonic()
            deadline = start + safety_timeout
            while time.monotonic() < deadline:
                if readiness is not None:
                    readiness.remaining(start, readiness_timeout,
                                        time.monotonic())
                for process in itertools.chain(ctx_processes, gen_processes,
                                               server_processes):
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"process {process.pid} exited with code {process.returncode}"
                        )
                try:
                    response = requests.get(
                        f"http://localhost:{serve_port}/cluster_info",
                        timeout=10)
                    response.raise_for_status()
                    cluster_info = response.json()
                    if cluster_info.get("is_ready"):
                        if readiness is not None:
                            readiness.require_complete()
                            readiness.remaining(start, readiness_timeout,
                                                time.monotonic())
                        print(f"Cluster ready: {cluster_info}")
                        return
                except requests.exceptions.ConnectionError:
                    pass
                time.sleep(5)
            pytest.fail(f"Server is not ready after {safety_timeout} seconds")

        wait_ready()

        generation_round = 0

        def restart_generation(config: dict[str, Any]) -> None:
            """Reload only decode workers; keep prefill weights and discovery alive."""
            nonlocal gen_server_config, gen_processes, generation_round
            # Device assignments and CLI overrides are fixed for this launch.
            for key in ("tensor_parallel_size", "pipeline_parallel_size",
                        "context_parallel_size", "max_num_tokens"):
                assert config.get(key) == gen_server_config.get(key), key
            _terminate_server_processes(gen_processes)
            generation_stack.close()
            # Do not route a new request to a stale worker during its lease.
            deadline = time.monotonic() + 60
            while True:
                response = requests.get(
                    f"http://localhost:{serve_port}/cluster_info", timeout=10)
                response.raise_for_status()
                workers = response.json().get("current_workers", {})
                if not workers.get("generation_servers"):
                    break
                assert time.monotonic(
                ) < deadline, "Old generation workers did not unregister"
                time.sleep(1)
            gen_server_config = {
                **copy.deepcopy(config),
                "internal_request_auth_key":
                internal_request_auth_key,
            }
            write_worker_configs(f"http://localhost:{serve_port}")
            generation_round += 1
            gen_processes = generation_stack.enter_context(
                multi_popen(gen_servers,
                            f"gen_{generation_round}",
                            enable_redirect_log=capture_worker_logs))
            wait_ready()

        client_kwargs: Dict[str, Any] = {
            "api_key": "1234567890",
            "base_url": f"http://localhost:{serve_port}/v1",
            "timeout": request_timeout_s,
        }
        if request_max_retries is not None:
            client_kwargs["max_retries"] = request_max_retries
        client = openai.OpenAI(**client_kwargs)

        def send_request(prompt: str, sampling_params: SamplingParams,
                         streaming: bool):
            kwargs = {}
            if sampling_params is not None:
                extra_body = {}
                kwargs.update(
                    max_tokens=sampling_params.max_tokens,
                    n=sampling_params.n,
                    best_of=sampling_params.best_of,
                    # NB: 'LLM' (cf. SamplingParams) and OpenAI API
                    #     defaults differ (top_p=0 vs. top_p=1).
                    # FIXME: Because 'LLM' does not permit expressly setting
                    #     top_p=0, diverting to temperature=0.
                    temperature=(sampling_params.temperature
                                 if sampling_params.top_p is not None else 0),
                    top_p=sampling_params.top_p,
                    stop=sampling_params.stop,
                    seed=sampling_params.seed)
                if sampling_params.use_beam_search:
                    extra_body.update(use_beam_search=True)
                if (guided_decoding_params :=
                        sampling_params.guided_decoding) is not None:
                    if (schema := guided_decoding_params.json) is not None:
                        extra_body.update(response_format={
                            "type": "json",
                            "schema": json.loads(schema)
                        })
                    elif guided_decoding_params.json_object:
                        extra_body.update(
                            response_format={"type": "json_object"})
                    else:
                        # TODO: Support other guided decoding types
                        raise ValueError(
                            f"Unsupported guided decoding params: {guided_decoding_params}."
                        )
                if extra_body:
                    kwargs.update(extra_body=extra_body)

            response = client.completions.create(model=model_name,
                                                 prompt=prompt,
                                                 stream=streaming,
                                                 **kwargs)
            result = Result(id=0,
                            sampling_params=sampling_params,
                            outputs=[
                                CompletionOutput(text=choice.text, index=idx)
                                for idx, choice in enumerate(response.choices)
                            ])
            requested_output = RequestOutput._from_generation_result(
                result, prompt=prompt)
            setattr(requested_output, "result", result.result)
            return requested_output

        def generate_async(prompt: str,
                           sampling_params: Optional[SamplingParams] = None,
                           streaming: bool = False):
            future = thread_pool.submit(send_request, prompt, sampling_params,
                                        streaming)
            thread_pool.futures.append(future)
            return future

        def _show_kvcache_time(kv_cache_perf_dir, max_lines=100):
            print(f"kv_cache_perf_dir: {kv_cache_perf_dir}")
            for file in os.listdir(kv_cache_perf_dir):
                print(f"file: {file}")
                print(f"{'-'*25} {file}:{max_lines} {'-'*25}")
                with open(os.path.join(kv_cache_perf_dir, file), "r") as f:
                    for line in f.readlines()[-max_lines:]:
                        print(line.strip())

        tokenizer = load_hf_tokenizer(model_name)
        body_succeeded = False
        try:
            yield DuckLLM(args, tokenizer, generate_async,
                          f"http://localhost:{serve_port}", restart_generation)
            body_succeeded = True
        finally:
            if enable_perf:
                _show_kvcache_time(kv_cache_perf_dir)

            # Gracefully shut down all server processes
            all_processes = list(
                itertools.chain(ctx_processes, gen_processes, server_processes))

            _terminate_server_processes(all_processes)

            # Finish process-tree cleanup before reading logs, while the
            # temporary directory still exists. Preserve any workload failure.
            if capture_worker_logs:
                server_stack.close()
                if body_succeeded:
                    marker_found = assert_worker_log_contains is None
                    for log_path in worker_log_paths:
                        with open(log_path, encoding="utf-8",
                                  errors="replace") as log_file:
                            for line in log_file:
                                if assert_worker_log_contains is not None:
                                    marker_found |= assert_worker_log_contains in line
                                for forbidden in assert_worker_log_excludes:
                                    assert forbidden not in line, (
                                        f"Worker {log_path} used a forbidden fallback: {line}"
                                    )
                    assert marker_found, (
                        f"No worker logged {assert_worker_log_contains!r}; "
                        "the required transfer path was not exercised")


def _test_sparse_offload_long_context(
    disaggregated_server_config: dict[str, Any],
    ctx_server_config: dict[str, Any],
    gen_server_config: dict[str, Any],
    model_path: str,
    *,
    model_name: str,
    index_topk: int,
    unit_tokens: int,
    block_reuse: bool = False,
    max_draft_len: int = 0,
    require_full_decode_batch: bool = False,
    generation_prefix: str = "",
    server_waiting_timeout: int = 1200,
) -> None:
    """Require exact resident/offload tokens and real host fetches.

    Six complete LongBench documents cover the benchmark's domains; answer scores
    are informational. M3 also covers block-boundary continuations, repeated
    requests, and concurrent decoding with equal and unequal output lengths.
    The same prefill worker serves both generation configurations.
    Gated concurrent waves wait for all KV transfers and decode in a fixed
    request order. Paired runs must match their batch schedules and output tokens.
    Gated profiles read each wave's iteration stats until every request is
    counted. With ``require_full_decode_batch``, single-token decode must also match
    the exact schedule implied by the forced output lengths. MTP step counts depend
    on how many draft tokens each verification accepts.

    With ``max_draft_len``, both workers run one-engine MTP. Each serial request
    must then also report the same drafted tokens, and the same number of verify
    steps at each accepted-draft count, in both configurations; each
    configuration must both reject and accept drafts.

    The per-request observer reads native counters around eager fetches. Multi-query
    graph replay is exercised separately in the sparse offload component tests.

    ``generation_prefix`` is appended, as tokens, after the chat template's
    generation prompt. A model whose template cannot disable thinking passes
    the think-end token that opens a direct answer.
    """
    is_m3 = gen_server_config["sparse_attention_config"][
        "algorithm"] == "minimax_m3"
    use_decode_batch_gate = is_m3 or require_full_decode_batch
    output_len = 384 if is_m3 else 256
    answer_len = 2048 if is_m3 else output_len
    tokens_per_block = 128
    max_batch_size = 2
    # The smallest cache offload accepts holds one selection per query token a
    # request feeds a step, plus the tokens in flight.
    queries = 1 + max_draft_len
    units_per_page = tokens_per_block // unit_tokens
    cache_units = (queries * index_topk // units_per_page + 1) * units_per_page
    tokenizer = (DeepseekV4Tokenizer.from_pretrained(model_path)
                 if unit_tokens == 4 else load_hf_tokenizer(model_path))
    assert Path(LongBenchV2.DATASET_DIR).is_dir(), (
        f"Stage LongBench v2 under {LongBenchV2.DATASET_DIR} before running offload CI"
    )
    evaluator = LongBenchV2Evaluator(dataset_path=LongBenchV2.DATASET_DIR,
                                     length="short",
                                     max_input_length=32768,
                                     max_output_length=answer_len)
    by_id = {sample["_id"]: sample for sample in evaluator.dataset}
    samples, prompts = [], []
    for sample_id, (digest, answer) in LONGBENCH_CASES.items():
        assert sample_id in by_id, f"Missing pinned LongBench v2 sample {sample_id}"
        sample = by_id[sample_id]
        assert sample[
            "answer"] == answer, f"LongBench v2 answer changed for {sample_id}"
        text = evaluator._format_prompt(sample, evaluator.templates["0shot"])
        assert hashlib.sha256(text.encode()).hexdigest() == digest, (
            f"LongBench v2 prompt changed for {sample_id}")
        template_args = {
            "thinking_mode": "disabled"
        } if is_m3 else {
            "enable_thinking": False
        }
        prompt = tokenizer.apply_chat_template([{
            "role": "user",
            "content": text
        }],
                                               tokenize=True,
                                               return_dict=False,
                                               add_generation_prompt=True,
                                               **template_args)
        if generation_prefix:
            prompt += tokenizer.encode(generation_prefix,
                                       add_special_tokens=False)
        assert len(prompt) // unit_tokens > index_topk and len(
            prompt
        ) <= 32768, (
            f"{sample_id}: {len(prompt)} tokens do not exercise sparse offload")
        samples.append(sample)
        prompts.append(prompt)
    assert len({sample["domain"] for sample in samples}) == 6
    document_indices = list(range(len(samples)))
    boundary_indices = []
    if is_m3:
        for case_id, prompt in make_boundary_prompts(
                prompts,
                cache_tokens=cache_units * unit_tokens,
                tokens_per_block=tokens_per_block):
            boundary_indices.append(len(samples))
            samples.append({"_id": case_id, "answer": None})
            prompts.append(prompt)
    # The single-row GVR path needs an aligned score width. Round the allocation,
    # never the input document, to a KV page so CR4 widths also stay aligned.
    max_seq_len = (
        (max(map(len, prompts)) + answer_len + tokens_per_block - 1) //
        tokens_per_block * tokens_per_block)
    sparse_config = {
        **gen_server_config["sparse_attention_config"],
        "enable_kv_cache_offload":
        False,
    }
    if not is_m3:
        sparse_config.update(index_topk=index_topk,
                             enable_heuristic_topk=True,
                             use_self_sampling_topk=True,
                             gvr_deterministic_topk=True)
    # Attention DP is off by design: the exact comparison uses TP attention.
    for config in (ctx_server_config, gen_server_config):
        config.update(max_batch_size=max_batch_size,
                      max_seq_len=max_seq_len,
                      enable_autotuner=False,
                      enable_attention_dp=False,
                      cuda_graph_config=None)
        config["kv_cache_config"] = {
            **config["kv_cache_config"],
            "enable_block_reuse": block_reuse,
            "use_kv_cache_manager_v2": True,
            "tokens_per_block": tokens_per_block,
        }
        config["sparse_attention_config"] = copy.deepcopy(sparse_config)
        if unit_tokens == 1:
            config["moe_config"] = {
                **config["moe_config"],
                "disable_finalize_fusion": True,
            }
            if config["kv_cache_config"]["dtype"] == "fp8":
                config["kv_cache_config"][
                    "fp8_context_mla_kv_len_cap"] = max_seq_len
    # Keep prefill identical across paired runs. This profile tests reuse of
    # received decode KV; cached prefill would change the reference computation.
    ctx_server_config["kv_cache_config"]["enable_block_reuse"] = False
    if block_reuse and is_m3:
        # M3 offload publishes received prompts only. Resident decode must use
        # the same policy so it cannot rebase generated KV onto prefill pages.
        gen_server_config["kv_cache_config"]["block_reuse_config"] = {
            "policy": "per_request"
        }
    ctx_server_config.update(enable_chunked_prefill=True, max_num_tokens=8192)
    if use_decode_batch_gate:
        # Fixed prefill chunk shapes keep KV values independent of arrival timing.
        ctx_server_config["max_batch_size"] = 1
    gen_server_config.update(enable_iter_perf_stats=True,
                             max_num_tokens=2048,
                             iter_stats_max_iterations=-1,
                             max_stats_len=-1)
    assert all(len(prompt) // unit_tokens > cache_units for prompt in prompts)
    assert (
        output_len - 1
    ) // unit_tokens > cache_units - queries * index_topk, (
        "Forced decode must append more history than the sparse cache's free slots"
    )
    if max_draft_len:
        # The generation worker verifies and drafts; the context worker runs the same
        # layers so the KV it hands over covers the drafter's.
        for config in (ctx_server_config, gen_server_config):
            config["speculative_config"] = {
                "decoding_type": "MTP",
                "max_draft_len": max_draft_len,
            }
        # Each response then carries its request's verify steps, complete when it
        # arrives. Iteration stats are not: the step that overlaps a request's
        # last one is reported after the response.
        gen_server_config["per_request_spec_decode_stats"] = True
        gen_server_config["disable_overlap_scheduler"] = False
    offload_config = copy.deepcopy(gen_server_config)
    offload_config["sparse_attention_config"]["enable_kv_cache_offload"] = True
    if not max_draft_len:
        offload_config["sparse_attention_config"]["kv_cache_offload_config"] = {
            "gpu_cache_factor": 1.0
        }
    deterministic_env = {
        "TLLM_LOG_LEVEL": "info",
        "TLLM_LOG_LEVEL_BY_MODULE": "info:_torch",
        # The umbrella switch forcibly disables block reuse in the executor.
        # Reuse profiles keep the individual deterministic kernel switches.
        "FORCE_DETERMINISTIC": "0" if block_reuse else "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "FORCE_ATTENTION_KERNEL_DETERMINISTIC": "1",
        "FORCE_MOE_KERNEL_DETERMINISTIC": "1",
        "FORCE_MHC_KERNEL_DETERMINISTIC": "1",
        "FORCE_ALL_REDUCE_DETERMINISTIC": "1",
        "TRTLLM_DISAGG_NO_RETRY": "1",
    }
    if (unit_tokens == 1
            and gen_server_config["kv_cache_config"]["dtype"] == "nvfp4"):
        # Track automatic layout compatibility: https://nvbugs/7123305
        deterministic_env["TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT"] = "residual"
    world_size = gen_server_config["tensor_parallel_size"]
    print(
        f"Sparse offload profile: {model_name}, "
        f"KV={gen_server_config['kv_cache_config']['dtype']}, TP={world_size}, "
        f"reuse={block_reuse}, prompt_tokens={list(map(len, prompts))}, "
        f"max_seq_len={max_seq_len}")
    results = {}
    accepted_drafts = {}
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="sparse-offload-") as directory:
        observer_dir = Path(directory) / "events"
        observer_dir.mkdir()
        batch_control = observer_dir / "batch.json"
        batch_control.write_text(json.dumps({"wave": 0, "prompt_lengths": []}))
        # Python imports sitecustomize in both the serving process and spawned
        # MPI interpreters. The observer itself imports no CUDA/MPI modules early.
        (Path(directory) / "sitecustomize.py").write_text(
            "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            "# SPDX-License-Identifier: Apache-2.0\n"
            "from sparse_offload_observer import install\ninstall()\n")
        observer_env = {
            "TLLM_TEST_SPARSE_OFFLOAD_EVENTS":
            str(observer_dir),
            "PYTHONPATH":
            os.pathsep.join([
                directory,
                str(Path(__file__).parent),
                os.environ.get("PYTHONPATH", "")
            ]),
        }
        if use_decode_batch_gate:
            observer_env["TLLM_TEST_SPARSE_BATCH_CONTROL"] = str(batch_control)
        with launch_disaggregated_llm(
                copy.deepcopy(disaggregated_server_config),
                copy.deepcopy(ctx_server_config),
                copy.deepcopy(gen_server_config),
                model_path,
                server_waiting_timeout=server_waiting_timeout,
                max_workers=max_batch_size,
                extra_env=deterministic_env,
                gen_extra_env=observer_env,
                assert_worker_log_contains=None
                if is_m3 else "self-sampling GVR top-K engaged",
                assert_worker_log_excludes=(
                    "falling back to the CUDA",
                    "using the CUDA radix")) as llm, openai.OpenAI(
                        api_key="1234567890",
                        base_url=f"{llm.serve_url}/v1",
                        timeout=300,
                        max_retries=0) as client:
            wave_number = 0
            batch_schedules = {}

            def request(index: int, forced_tokens: int | None) -> dict:
                limit = answer_len if forced_tokens is None else forced_tokens
                response = client.completions.create(model=model_path,
                                                     prompt=prompts[index],
                                                     max_tokens=limit,
                                                     temperature=0,
                                                     seed=0,
                                                     extra_body={
                                                         "detokenize":
                                                         False,
                                                         "top_k":
                                                         1,
                                                         "ignore_eos":
                                                         forced_tokens
                                                         is not None
                                                     })
                choice = response.choices[0]
                completion = choice.model_dump()
                token_ids = completion["token_ids"]
                assert response.usage.prompt_tokens == len(prompts[index])
                assert response.usage.completion_tokens == len(token_ids)
                assert 0 < len(token_ids) <= limit
                assert choice.finish_reason in ("length", "stop")
                if forced_tokens is not None:
                    assert len(
                        token_ids
                    ) == forced_tokens and choice.finish_reason == "length"
                prediction = tokenizer.decode(token_ids,
                                              skip_special_tokens=True)
                answer = evaluator._extract_answer(
                    evaluator._post_process(prediction))
                if not is_m3 and forced_tokens is None:
                    # M3 answer scores are informational; the other models must
                    # still answer each document they read in full.
                    assert answer is not None, f"No answer for {samples[index]['_id']}: {prediction}"
                return {
                    "id":
                    samples[index]["_id"],
                    "prompt_sha256":
                    hashlib.sha256(json.dumps(
                        prompts[index]).encode()).hexdigest(),
                    "token_ids":
                    token_ids,
                    "finish_reason":
                    choice.finish_reason,
                    "answer":
                    answer,
                    "correct":
                    samples[index]["answer"] is not None
                    and answer == samples[index]["answer"],
                    "verify_steps":
                    _verify_steps(completion),
                }

            def wave(indices: list[int],
                     *,
                     mode: str,
                     forced_output_lengths: list[int] | None = None,
                     concurrent: bool = False) -> tuple[list[dict], list[dict]]:
                nonlocal wave_number
                wave_number += 1
                prompt_lengths = [len(prompts[index]) for index in indices]
                expected_batch_sizes = None
                if concurrent and require_full_decode_batch:
                    assert len(set(prompt_lengths)) == len(prompt_lengths), (
                        "The decode batch gate identifies requests by prompt length"
                    )
                    if not max_draft_len:
                        assert forced_output_lengths is not None, (
                            "Exact decode schedules require forced output lengths"
                        )
                        expected_batch_sizes = expected_gated_schedule(
                            forced_output_lengths)
                control_tmp = batch_control.with_suffix(".tmp")
                control_tmp.write_text(
                    json.dumps({
                        "wave":
                        wave_number,
                        "prompt_lengths":
                        prompt_lengths if concurrent else [],
                    }))
                control_tmp.replace(batch_control)
                print(
                    f"Sparse parity wave {mode}: prompt_tokens={prompt_lengths}, "
                    f"forced_output_lengths={forced_output_lengths}, concurrent={concurrent}"
                )
                _get_disagg_generation_stats(llm.serve_url)
                rows = []
                lengths = ([None] * len(indices) if forced_output_lengths
                           is None else forced_output_lengths)
                calls = list(zip(indices, lengths, strict=True))
                groups = [calls] if concurrent else [[item] for item in calls]
                for group in groups:
                    previous = len(read_fetch_events(observer_dir))
                    start_ns = time.monotonic_ns()
                    if concurrent:
                        with ThreadPoolExecutor(
                                max_workers=max_batch_size) as pool:
                            futures = [
                                pool.submit(request, index, length)
                                for index, length in group
                            ]
                            rows.extend(future.result() for future in futures)
                    else:
                        rows.append(request(*group[0]))
                    if mode == "offload":
                        # Drain cleanup before the next serial request so its
                        # native counter delta cannot include another request.
                        events = wait_for_fetch_events(observer_dir,
                                                       previous=previous,
                                                       expected=world_size *
                                                       len(group))
                        current = [
                            event for event in events
                            if event["first_fetch_ns"] >= start_ns
                        ]
                        assert_host_fetches(
                            current,
                            prompt_lengths=[len(prompts[i]) for i, _ in group],
                            world_size=world_size,
                            index_topk=index_topk,
                            unit_tokens=unit_tokens,
                            queries_per_request=queries)
                        print(
                            f"Native offload evidence: {len(group)} requests, {world_size} ranks, "
                            f"minimum batch-counter miss delta={min(e['misses'] for e in current)}"
                        )
                if use_decode_batch_gate:
                    # Final responses can arrive before their iteration stats.
                    # Gated schedules are compared exactly, and a record left
                    # behind could land in the next wave's trace.
                    stats = wait_for_generation_stats(
                        lambda: _get_disagg_generation_stats(llm.serve_url),
                        expected_requests=len(indices))
                else:
                    stats = _get_disagg_generation_stats(llm.serve_url)
                if concurrent:
                    trace = assert_concurrent_decode(
                        stats,
                        # A step decodes one token per request and, with MTP, its
                        # share of the accepted drafts, so MTP counts the overlap in
                        # tokens rather than steps.
                        min_batched_steps=1
                        if max_draft_len else tokens_per_block,
                        min_batched_tokens=tokens_per_block,
                        require_retirement=len(set(lengths)) > 1,
                        expected_initial_batch_size=len(indices)
                        if use_decode_batch_gate else None,
                        expected_batch_sizes=expected_batch_sizes)
                    batch_schedules.setdefault(mode, []).append(trace)
                return rows, stats

            for mode in ("resident", "offload"):
                phase_start = time.monotonic()
                if mode == "offload":
                    llm.restart_generation(offload_config)
                normal, _ = wave(document_indices, mode=mode)
                repeat_indices = document_indices if (is_m3
                                                      or block_reuse) else [0]
                repeated, repeat_stats = wave(repeat_indices, mode=mode)
                for index, row in zip(repeat_indices, repeated, strict=True):
                    assert_token_parity(normal[index],
                                        row,
                                        label=f"{mode} repeat {row['id']}")
                if block_reuse:
                    cached = sum(
                        sum(stat.get("iterCachedTokensByLevel", ()))
                        for stat in repeat_stats)
                    minimum = sum((len(prompts[index]) - 1) //
                                  tokens_per_block * tokens_per_block
                                  for index in repeat_indices)
                    print(
                        f"Sparse parity reuse {mode}: {cached} cached tokens, "
                        f"minimum={minimum}")
                    assert cached >= minimum, f"Repeated round reused only {cached}/{minimum} tokens"
                boundary, boundary_repeated = [], []
                if boundary_indices:
                    boundary, _ = wave(boundary_indices,
                                       mode=mode,
                                       forced_output_lengths=[output_len] *
                                       len(boundary_indices))
                    replay_indices = boundary_indices[::4]
                    boundary_repeated, _ = wave(
                        replay_indices,
                        mode=mode,
                        forced_output_lengths=[output_len] *
                        len(replay_indices))
                    by_case = {row["id"]: row for row in boundary}
                    for row in boundary_repeated:
                        assert_token_parity(
                            by_case[row["id"]],
                            row,
                            label=f"{mode} boundary repeat {row['id']}")
                stress, _ = wave([0, 1],
                                 mode=mode,
                                 forced_output_lengths=[output_len, output_len],
                                 concurrent=True)
                if is_m3:
                    longest = max(document_indices,
                                  key=lambda index: len(prompts[index]))
                    for pair in ([boundary_indices[0],
                                  longest], [longest, boundary_indices[0]]):
                        mixed, _ = wave(
                            pair,
                            mode=mode,
                            forced_output_lengths=[
                                256 if index == boundary_indices[0] else 512
                                for index in pair
                            ],
                            concurrent=True)
                        stress.extend(mixed)
                results[
                    mode] = normal + repeated + boundary + boundary_repeated + stress
                if max_draft_len:
                    # Serial requests decode alone, so batching cannot change what
                    # they accept.
                    accepted_drafts[mode] = [(row["id"], row["verify_steps"])
                                             for row in normal + repeated]
                    print(f"Verify steps {mode} (drafted, histogram): "
                          f"{[steps for _, steps in accepted_drafts[mode]]}")
                    missing = [
                        row["id"] for row in normal + repeated
                        if row["verify_steps"] is None
                    ]
                    assert not missing, f"{mode}: no speculative decoding stats for {missing}"
                    # Rejected drafts leave written rows that the next step rewrites, so
                    # the requests compared below must both reject and accept drafts.
                    kinds = set().union(*(
                        _acceptance_kinds(row["verify_steps"][1], max_draft_len)
                        for row in normal + repeated))
                    assert "all" in kinds and kinds & {"none", "some"}, (
                        f"{mode}: decode steps must both reject and accept drafts, got {kinds}"
                    )
                correct = sum(row["correct"] for row in normal)
                print(
                    f"LongBench v2 {model_name} {mode}: {correct}/{len(normal)} correct (informational), "
                    f"{len(results[mode])} requests, {time.monotonic() - phase_start:.1f}s"
                )
                if mode == "resident":
                    assert not read_fetch_events(
                        observer_dir), "Resident baseline used offload"
            if use_decode_batch_gate:
                for index, (resident_schedule, offload_schedule) in enumerate(
                        zip(batch_schedules["resident"],
                            batch_schedules["offload"],
                            strict=True)):
                    assert resident_schedule == offload_schedule, (
                        f"Concurrent wave {index}: resident/offload decode batch schedules differ"
                    )
            differences = []
            for resident, offloaded in zip(results["resident"],
                                           results["offload"],
                                           strict=True):
                try:
                    assert_token_parity(resident,
                                        offloaded,
                                        label=f"offload {resident['id']}")
                except AssertionError as error:
                    differences.append(str(error))
            assert not differences, "\n".join(differences)
            if max_draft_len:
                assert accepted_drafts["resident"] == accepted_drafts["offload"], (
                    "Resident and offloaded decode accepted different draft tokens"
                )
    print(f"Sparse offload exact parity: {len(results['resident'])} requests, "
          f"total {time.monotonic() - started:.1f}s including model loading")


def run_parallel_test(model_name: str,
                      model_path: str,
                      *,
                      ctx_pp: int,
                      ctx_tp: int,
                      gen_pp: int,
                      gen_tp: int,
                      ctx_instances: int,
                      gen_instances: int,
                      test_sets: List[LlmapiAccuracyTestHarness],
                      ctx_model: str = None,
                      gen_model: str = None,
                      cache_transceiver_backend: str = "NIXL",
                      trust_remote_code: bool = False,
                      quant_algo: str = None,
                      kv_cache_quant_algo: str = None,
                      max_batch_size: int = None,
                      extra_evaluator_kwargs: Optional[Dict[type,
                                                            Dict[str,
                                                                 Any]]] = None):
    total_ctx_gpus = ctx_tp * ctx_pp * ctx_instances
    total_gen_gpus = gen_tp * gen_pp * gen_instances
    if total_ctx_gpus + total_gen_gpus > get_device_count():
        pytest.skip(
            f"Not enough devices for {ctx_instances} ctx instances (ctx_pp={ctx_pp}*ctx_tp={ctx_tp}) + {gen_instances} gen instances (gen_pp={gen_pp}*gen_tp={gen_tp}), total: {total_ctx_gpus + total_gen_gpus}"
        )

    kv_cache_config = {
        "free_gpu_memory_fraction": 0.5,
        "enable_block_reuse": True
    }
    ctx_server_config = {
        "pipeline_parallel_size": ctx_pp,
        "tensor_parallel_size": ctx_tp,
        "disable_overlap_scheduler": True,
        "kv_cache_config": kv_cache_config,
        "cache_transceiver_config": {
            "backend": cache_transceiver_backend,
        }
    }
    gen_server_config = {
        "tensor_parallel_size": gen_tp,
        "pipeline_parallel_size": gen_pp,
        "disable_overlap_scheduler": True,
        "kv_cache_config": kv_cache_config,
        "cache_transceiver_config": {
            "backend": cache_transceiver_backend,
        }
    }
    if max_batch_size is not None:
        ctx_server_config["max_batch_size"] = max_batch_size
        gen_server_config["max_batch_size"] = max_batch_size
    if trust_remote_code:
        ctx_server_config["trust_remote_code"] = True
        gen_server_config["trust_remote_code"] = True

    # No need to generate URLs - workers will register via service discovery
    disaggregated_server_config = {
        "hostname": "localhost",
        "backend": "pytorch",
        "context_servers": {
            "num_instances": ctx_instances,
        },
        "generation_servers": {
            "num_instances": gen_instances,
        }
    }
    with launch_disaggregated_llm(disaggregated_server_config,
                                  ctx_server_config,
                                  gen_server_config,
                                  model_path,
                                  ctx_model=ctx_model,
                                  gen_model=gen_model) as llm:
        if quant_algo is not None:
            llm.args.quant_config.quant_algo = quant_algo
        if kv_cache_quant_algo is not None:
            llm.args.quant_config.kv_cache_quant_algo = kv_cache_quant_algo
        run_accuracy_test(llm,
                          model_name,
                          test_sets,
                          extra_evaluator_kwargs=extra_evaluator_kwargs)


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_hopper
class TestDeepSeekV3Lite(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V3-Lite"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V3-Lite/bf16"

    @pytest.mark.skip_less_device(2)
    @pytest.mark.skip_less_device_memory(60000)
    @skip_no_hopper
    def test_gen_only_sync(self):
        """Test gen-only synchronous KV transfer with PYTHON NIXL runtime.

        Sets TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP=1 so the gen worker calls
        the blocking request_and_receive_sync path.
        """
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
        }
        gen_server_config = {
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                self.MODEL_PATH,
                # Apply to both servers: gen worker uses sync receive path.
                extra_env={"TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP": "1"},
                request_timeout_s=DEFAULT_REQUEST_TIMEOUT_S,
                request_max_retries=None,
        ) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])

    @skip_no_rubin
    @pytest.mark.skip_less_device(2)
    @pytest.mark.skip_less_device_memory(60000)
    def test_nvfp4_kv_cache_nixl(self):
        """FP4 MLA: the generation worker decodes from an imported NVFP4 cache.

        The context worker keeps a single-copy cache, which cannot run the
        later draft steps of an MTP drafter, so it drafts one token. The
        generation worker drafts three and fills in the drafts it lacks.
        """
        kv_cache_config = {
            "dtype": "nvfp4",
            "use_kv_cache_manager_v2": True,
            "enable_block_reuse": False,
            "free_gpu_memory_fraction": 0.75,
        }
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
            "max_tokens_in_buffer": 8192,
        }
        speculative_config = {"decoding_type": "MTP", "max_draft_len": 3}
        # Each worker tunes the SM107 dense GEMM of the checkpoint's NVFP4
        # linear layers at startup. Profile only the kernel configurations
        # nvMatmulHeuristics ranks highest instead of the full tactic space.
        autotuner_nvmmh_config = {"max_tactics": 5}
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "enable_chunked_prefill": False,
            "cuda_graph_config": None,
            "autotuner_nvmmh_config": autotuner_nvmmh_config,
            "kv_cache_config": kv_cache_config,
            "cache_transceiver_config": cache_transceiver_config,
            "speculative_config": {
                "decoding_type": "MTP",
                "max_draft_len": 1
            },
        }
        gen_server_config = {
            "disable_overlap_scheduler": False,
            "enable_chunked_prefill": False,
            "autotuner_nvmmh_config": autotuner_nvmmh_config,
            "kv_cache_config": kv_cache_config,
            "cache_transceiver_config": cache_transceiver_config,
            "speculative_config": speculative_config,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        context_only_log = "omitting the generation-only V scales and packed V"
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only_mtp",
                assert_worker_log_contains=context_only_log,
                assert_worker_log_excludes=(
                    "nvMatmulHeuristics cannot be imported", ),
        ) as llm:
            # The DuckLLM args do not carry the served quantization, so set
            # the specs the accuracy reference lookup matches on.
            llm.args.quant_config.quant_algo = QuantAlgo.NVFP4
            llm.args.quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
            llm.args.speculative_config = MTPDecodingConfig(max_draft_len=3)
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])

    @pytest.mark.skip_less_device(8)
    @skip_pre_hopper
    def test_symmetric(self):
        ctx_server_config = {"disable_overlap_scheduler": True}
        gen_server_config = {
            "disable_overlap_scheduler": False,
            "enable_iter_perf_stats": True,
            "iter_stats_max_iterations": -1,
            "max_stats_len": -1,
        }
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        ctx_server_config["cache_transceiver_config"] = cache_transceiver_config
        gen_server_config["cache_transceiver_config"] = cache_transceiver_config
        speculative_config = {"decoding_type": "MTP", "max_draft_len": 2}
        ctx_server_config["speculative_config"] = speculative_config
        gen_server_config["speculative_config"] = speculative_config
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config,
                                      gen_server_config,
                                      self.MODEL_PATH,
                                      tensor_parallel_size=4) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["MMLU", "GSM8K"])
            assert_acceptance_length(
                "disagg::TestDeepSeekV3Lite::test_symmetric",
                compute_disagg_acceptance_length(llm.serve_url))

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(8)
    @pytest.mark.parametrize("disable_overlap_scheduler", [True, False],
                             ids=["overlap_off", "overlap_on"])
    @pytest.mark.parametrize("gen_pp,gen_tp,gen_cp,enable_attention_dp", [
        (1, 2, 2, False),
        (1, 2, 2, True),
    ],
                             ids=["pp1tp2cp2", "pp1dp2cp2"])
    @pytest.mark.parametrize("cuda_graph_config", [
        {
            "enable_padding": True,
            "batch_sizes": [1, 2, 4, 8, 16, 32, 64]
        },
    ],
                             ids=["cudagraph:with_padding"])
    @pytest.mark.parametrize("comms_medium", ["fifo_v2"])
    def test_auto_dtype_with_helix(self, comms_medium, cuda_graph_config,
                                   gen_pp, gen_tp, gen_cp, enable_attention_dp,
                                   disable_overlap_scheduler):
        # Parse comms_medium to get use_nccl_for_alltoall and fifo_version.
        if comms_medium == "nccl":
            use_nccl_for_alltoall = True
            fifo_version = 2  # Not used when NCCL is enabled.
        elif comms_medium == "fifo_v1":
            use_nccl_for_alltoall = False
            fifo_version = 1
        elif comms_medium == "fifo_v2":
            use_nccl_for_alltoall = False
            fifo_version = 2
        else:
            raise ValueError(f"Unknown comms_medium: {comms_medium}")
        gen_ep = gen_tp * gen_cp
        kv_cache_config = {
            "free_gpu_memory_fraction": 0.5,
            "enable_block_reuse": False,
            "enable_partial_reuse": False,
            "tokens_per_block": 32,
            "use_kv_cache_manager_v2": True,
        }
        ctx_server_config = {
            "pipeline_parallel_size": 1,
            "tensor_parallel_size": 4,
            "context_parallel_size": 1,
            "disable_overlap_scheduler": True,
            "kv_cache_config": kv_cache_config,
            "enable_chunked_prefill": False,
            "cuda_graph_config": None,
            # NIXL (not DEFAULT) skips the harness's TRTLLM_USE_UCX_KVCACHE=1
            # fallback; the Python transceiver requires NIXL.
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
        }
        gen_server_config = {
            "tensor_parallel_size": gen_tp,
            "pipeline_parallel_size": gen_pp,
            "context_parallel_size": gen_cp,
            "moe_expert_parallel_size": gen_ep,
            "cp_config": {
                "cp_type": "HELIX",
                "tokens_per_block": 32,
                "use_nccl_for_alltoall": use_nccl_for_alltoall,
                "fifo_version": fifo_version,
            },
            "disable_overlap_scheduler": disable_overlap_scheduler,
            "kv_cache_config": kv_cache_config,
            "enable_chunked_prefill": False,
            "cuda_graph_config": cuda_graph_config,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "enable_attention_dp": enable_attention_dp,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                self.MODEL_PATH,
                # A helix transfer deadlock must fail the test, not hold the
                # 8-GPU slot until the class-level pytest timeout.
                request_timeout_s=DEFAULT_ACC_EVALUATION_TIMEOUT,
        ) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["MMLU", "GSM8K"])

    @pytest.mark.skip_less_device(8)
    @parametrize_with_ids("overlap_scheduler", [True, False])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    @pytest.mark.skip_less_device(8)
    def test_auto_dtype(self, overlap_scheduler, mtp_nextn):
        ctx_server_config = {"disable_overlap_scheduler": True}
        gen_server_config = {"disable_overlap_scheduler": not overlap_scheduler}
        ctx_server_config["cache_transceiver_config"] = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        gen_server_config["cache_transceiver_config"] = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        if mtp_nextn > 0:
            ctx_server_config["speculative_config"] = {
                "decoding_type": "MTP",
                "max_draft_len": mtp_nextn
            }
            gen_server_config["speculative_config"] = {
                "decoding_type": "MTP",
                "max_draft_len": mtp_nextn
            }
            gen_server_config["enable_iter_perf_stats"] = True
            gen_server_config["iter_stats_max_iterations"] = -1
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config,
                                      gen_server_config,
                                      self.MODEL_PATH,
                                      tensor_parallel_size=4) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["MMLU", "GSM8K"])
            if mtp_nextn > 0:
                assert_acceptance_length(
                    "disagg::TestDeepSeekV3Lite::test_auto_dtype",
                    compute_disagg_acceptance_length(llm.serve_url))

    @pytest.mark.skip_less_device(2)
    @pytest.mark.skip_less_device_memory(60000)
    @parametrize_with_ids("mtp_nextn", [0, 2])
    # grammar backend is disagg-agnostic (runs on gen worker); backend correctness is covered by aggregated tests
    @pytest.mark.parametrize("backend", ["xgrammar"])
    def test_guided_decoding(self, backend: str, mtp_nextn: int, mocker):
        mocker.patch.dict(os.environ, {"TRTLLM_XGUIDANCE_LENIENT": "1"})
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.8,
            },
            "guided_decoding_backend": backend,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            }
        }
        gen_server_config = {
            "disable_overlap_scheduler": False,
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.8,
            },
            "guided_decoding_backend": backend,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            }
        }
        if mtp_nextn > 0:
            ctx_server_config["speculative_config"] = {
                "decoding_type": "MTP",
                "max_draft_len": mtp_nextn
            }
            gen_server_config["speculative_config"] = {
                "decoding_type": "MTP",
                "max_draft_len": mtp_nextn
            }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["JsonModeEval"])

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(60000)
    @skip_pre_hopper
    @pytest.mark.parametrize(
        "enable_attention_dp,mtp_nextn",
        [(False, 0), (True, 2)],
        ids=["noadp-mtp0", "adp-mtp2"],
    )
    def test_gen_first(self, enable_attention_dp, mtp_nextn):
        """Gen-first MLA coverage on KVCacheManagerV2 + NIXL python; diagonal ADP/MTP combos."""
        kv_cache_config = {
            "enable_block_reuse": False,
            "use_kv_cache_manager_v2": True,
        }
        ctx_server_config = {
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "enable_attention_dp": enable_attention_dp,
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "kv_cache_config": kv_cache_config,
        }
        gen_server_config = {
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "enable_attention_dp": enable_attention_dp,
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "kv_cache_config": kv_cache_config,
        }
        if mtp_nextn > 0:
            spec_config = {
                "decoding_type": "MTP",
                "max_draft_len": mtp_nextn,
            }
            ctx_server_config["speculative_config"] = spec_config
            gen_server_config["speculative_config"] = spec_config
            gen_server_config["enable_iter_perf_stats"] = True
            gen_server_config["iter_stats_max_iterations"] = -1
        disaggregated_server_config = {
            "hostname": "localhost",
            "port": 8000,
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1,
                "urls": ["localhost:8001"]
            },
            "generation_servers": {
                "num_instances": 1,
                "urls": ["localhost:8002"]
            },
            "schedule_style": "generation_first",
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])
            if mtp_nextn > 0:
                assert_acceptance_length(
                    "disagg::TestDeepSeekV3Lite::test_gen_first",
                    compute_disagg_acceptance_length(llm.serve_url))


@skip_pre_hopper
@pytest.mark.skip_less_device_memory(80000)
class TestGPTOSS(LlmapiAccuracyTestHarness):
    extra_evaluator_kwargs = {
        "fewshot_as_multiturn": True,
        "apply_chat_template": True,
    }

    MODEL_PATH = f"{llm_models_root()}/gpt_oss/gpt-oss-120b"

    # Class relaxed to skip_pre_hopper so test_eagle3 can run on H100; this
    # pre-existing case stays Blackwell-only as before.
    @skip_pre_blackwell
    @pytest.mark.skip_less_device(8)
    @pytest.mark.parametrize("block_reuse", [False, True])
    def test_auto_dtype(self, block_reuse, mocker):
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "tensor_parallel_size": 4
        }
        gen_server_config = {
            "disable_overlap_scheduler": False,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "tensor_parallel_size": 4
        }
        ctx_server_config["kv_cache_config"] = {
            "max_attention_window": [128, 32768],
            "enable_block_reuse": block_reuse,
            "enable_partial_reuse": block_reuse,
            "free_gpu_memory_fraction": 0.5,
        }
        gen_server_config["kv_cache_config"] = {
            "max_attention_window": [128, 32768],
            "enable_block_reuse": block_reuse,
            "enable_partial_reuse": block_reuse,
            "free_gpu_memory_fraction": 0.5,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            model_name = "GPT-OSS/120B-MXFP4"
            run_accuracy_test(
                llm,
                model_name,
                test_sets=["GSM8K"],
                extra_evaluator_kwargs={GSM8K: self.extra_evaluator_kwargs})

    # Class relaxed to skip_pre_hopper so test_eagle3 can run on H100; this
    # pre-existing case stays Blackwell-only as before.
    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("use_kv_cache_manager_v2", [True],
                             ids=["cache_mgr_v2"])
    def test_kv_cache_v2_nixl_python(self, use_kv_cache_manager_v2, mocker):
        """GPT-OSS disagg, NIXL Python transceiver (v2), KV cache manager V2 (ctx tp2 + gen tp2)."""
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "tensor_parallel_size": 2,
            "kv_cache_config": {
                "max_attention_window": [128, 32768],
                "enable_block_reuse": False,
                "free_gpu_memory_fraction": 0.5,
                "use_kv_cache_manager_v2": use_kv_cache_manager_v2
            }
        }
        gen_server_config = {
            "disable_overlap_scheduler": False,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "tensor_parallel_size": 2,
            "kv_cache_config": {
                "max_attention_window": [128, 32768],
                "enable_block_reuse": False,
                "free_gpu_memory_fraction": 0.5,
                "use_kv_cache_manager_v2": use_kv_cache_manager_v2
            }
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            model_name = "GPT-OSS/120B-MXFP4"
            run_accuracy_test(
                llm,
                model_name,
                test_sets=["GSM8K"],
                extra_evaluator_kwargs={GSM8K: self.extra_evaluator_kwargs})

    @pytest.mark.skip_less_device(8)
    @parametrize_with_ids("overlap_scheduler", [True, False])
    # Dual TP4 120B-model startup (weights + Eagle3 draft checkpoint loaded
    # on both ctx and gen servers) plus a full, unmocked GSM8K eval (1319
    # samples, up to 8192 output tokens each) needs the 90-minute timeout.
    # Without an explicit max_workers, launch_disaggregated_llm's default of
    # 16 client threads badly underutilizes the servers' much larger
    # max_batch_size, so the eval was throughput-bound on client concurrency
    # rather than on the servers -- 128 workers (matching other full-eval
    # disagg tests in this file) lets the eval actually finish in that time.
    @pytest.mark.timeout(5400)
    def test_eagle3(self, overlap_scheduler, mocker):
        # Eagle3 disagg coverage kept on GPT-OSS; Qwen3.5 has no Eagle3 draft
        # checkpoint yet, so it cannot replace the Llama-3.1-8B Eagle3 case.
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})
        speculative_decoding_config = {
            "decoding_type": "Eagle3",
            "max_draft_len": 3,
            "speculative_model":
            f"{llm_models_root()}/gpt_oss/gpt-oss-120b-Eagle3",
        }
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "speculative_config": speculative_decoding_config,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "tensor_parallel_size": 4,
            "kv_cache_config": {
                "max_attention_window": [128, 32768],
                "enable_block_reuse": True,
                "free_gpu_memory_fraction": 0.5,
            },
            "cuda_graph_config": None,
        }
        gen_server_config = {
            "disable_overlap_scheduler": not overlap_scheduler,
            "speculative_config": speculative_decoding_config,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "tensor_parallel_size": 4,
            "kv_cache_config": {
                "max_attention_window": [128, 32768],
                "enable_block_reuse": False,
                "free_gpu_memory_fraction": 0.5,
            },
            "cuda_graph_config": None,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config,
                                      gen_server_config,
                                      self.MODEL_PATH,
                                      max_workers=128) as llm:
            model_name = "GPT-OSS/120B-MXFP4"
            run_accuracy_test(
                llm,
                model_name,
                test_sets=["GSM8K"],
                extra_evaluator_kwargs={GSM8K: self.extra_evaluator_kwargs})


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_hopper
class TestQwen3_8B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen3/Qwen3-8B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3/Qwen3-8B-FP8"

    @pytest.mark.skip_less_device(2)
    def test_nixl_backend(self):
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": {
                "backend": "NIXL",
            }
        }
        gen_server_config = {
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": {
                "backend": "NIXL",
            }
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])

    @pytest.mark.skip_less_device(2)
    @pytest.mark.parametrize("overlap_scheduler", [False, True])
    @pytest.mark.parametrize("enable_partial_reuse", [True, False])
    def test_auto_dtype(self, overlap_scheduler, enable_partial_reuse):
        kv_cache_config = {
            "enable_block_reuse": True,
            "enable_partial_reuse": enable_partial_reuse,
        }
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
            "cache_transceiver_config": {
                "backend": "DEFAULT",
            },
            "kv_cache_config": kv_cache_config,
        }
        gen_server_config = {
            "disable_overlap_scheduler": overlap_scheduler,
            "cuda_graph_config": None,
            "cache_transceiver_config": {
                "backend": "DEFAULT",
            },
            "kv_cache_config": kv_cache_config,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["MMLU", "GSM8K"])

    def _test_chunked_prefill_helper(self, *, ctx_pp: int):
        # bs=1 will stabilize the result, but the test will be much slower
        max_batch_size = 32

        kv_cache_config = {
            "enable_block_reuse": True,
        }

        ctx_server_config = {
            "pipeline_parallel_size": ctx_pp,
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
            "cache_transceiver_config": {
                "backend": "DEFAULT",
            },
            "enable_chunked_prefill": True,
            "max_num_tokens": 256,
            "max_batch_size": max_batch_size,
            "kv_cache_config": kv_cache_config,
        }
        gen_server_config = {
            "cuda_graph_config": None,
            "cache_transceiver_config": {
                "backend": "DEFAULT",
            },
            "max_batch_size": max_batch_size,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["MMLU", "GSM8K"])

    @pytest.mark.skip_less_device(2)
    def test_chunked_prefill(self):
        self._test_chunked_prefill_helper(ctx_pp=1)

    def _run_helix_test(self, comms_medium, cuda_graph_config, gen_pp, gen_tp,
                        gen_cp, enable_attention_dp, disable_overlap_scheduler):
        # Parse comms_medium to get use_nccl_for_alltoall and fifo_version.
        if comms_medium == "nccl":
            use_nccl_for_alltoall = True
            fifo_version = 2  # Not used when NCCL is enabled.
        elif comms_medium == "fifo_v1":
            use_nccl_for_alltoall = False
            fifo_version = 1
        elif comms_medium == "fifo_v2":
            use_nccl_for_alltoall = False
            fifo_version = 2
        else:
            raise ValueError(f"Unknown comms_medium: {comms_medium}")
        gen_ep = gen_tp * gen_cp
        kv_cache_config = {
            "free_gpu_memory_fraction": 0.5,
            "enable_block_reuse": False,
            "enable_partial_reuse": False,
            "tokens_per_block": 32,
            "use_kv_cache_manager_v2": True,
        }
        # NIXL (not DEFAULT) skips the harness's TRTLLM_USE_UCX_KVCACHE=1
        # fallback; the Python transceiver requires NIXL.
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        ctx_server_config = {
            "pipeline_parallel_size": 1,
            "tensor_parallel_size": 4,
            "context_parallel_size": 1,
            "disable_overlap_scheduler": True,
            "kv_cache_config": kv_cache_config,
            "enable_chunked_prefill": False,
            "cuda_graph_config": None,
            "cache_transceiver_config": cache_transceiver_config.copy(),
        }
        gen_server_config = {
            "tensor_parallel_size": gen_tp,
            "pipeline_parallel_size": gen_pp,
            "context_parallel_size": gen_cp,
            "moe_expert_parallel_size": gen_ep,
            "cp_config": {
                "cp_type": "HELIX",
                "tokens_per_block": 32,
                "use_nccl_for_alltoall": use_nccl_for_alltoall,
                "fifo_version": fifo_version,
            },
            "kv_cache_config": kv_cache_config,
            "enable_chunked_prefill": False,
            "cuda_graph_config": cuda_graph_config,
            "cache_transceiver_config": cache_transceiver_config.copy(),
            "enable_attention_dp": enable_attention_dp,
            "disable_overlap_scheduler": disable_overlap_scheduler,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "port": 8000,
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1,
                "urls": ["localhost:8001"]
            },
            "generation_servers": {
                "num_instances": 1,
                "urls": ["localhost:8002"]
            }
        }
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                self.MODEL_PATH,
                # A helix transfer deadlock must fail the test, not hold the
                # 8-GPU slot until the class-level pytest timeout.
                request_timeout_s=DEFAULT_ACC_EVALUATION_TIMEOUT,
        ) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(8)
    # overlap_on is the regression guard for the helix x overlap-scheduler
    # position_id off-by-one: generation batches are prepared one iteration
    # ahead of py_decoding_iter, and an uncompensated helix position repeats
    # once and corrupts the KV cache from the second decode step on. GSM8K
    # fails hard without the compensation.
    @pytest.mark.parametrize("disable_overlap_scheduler", [True, False],
                             ids=["overlap_off", "overlap_on"])
    @pytest.mark.parametrize("gen_pp,gen_tp,gen_cp,enable_attention_dp", [
        (1, 2, 2, False),
        (1, 2, 2, True),
    ],
                             ids=["pp1tp2cp2", "pp1dp2cp2"])
    @pytest.mark.parametrize("cuda_graph_config", [
        {
            "enable_padding": True,
            "batch_sizes": [1, 2, 4, 8, 16, 32, 64]
        },
    ],
                             ids=["cudagraph:with_padding"])
    @pytest.mark.parametrize("comms_medium", ["fifo_v2"])
    def test_auto_dtype_with_helix(self, comms_medium, cuda_graph_config,
                                   gen_pp, gen_tp, gen_cp, enable_attention_dp,
                                   disable_overlap_scheduler):
        self._run_helix_test(
            comms_medium,
            cuda_graph_config,
            gen_pp,
            gen_tp,
            gen_cp,
            enable_attention_dp,
            disable_overlap_scheduler=disable_overlap_scheduler)

    @pytest.mark.skip_less_device(2)
    @pytest.mark.parametrize("enable_block_reuse", [False, True],
                             ids=["no_reuse", "block_reuse"])
    def test_gen_first(self, enable_block_reuse):
        """Gen-first default V2 accuracy with and without block reuse."""
        kv_cache_config = {
            "enable_block_reuse": enable_block_reuse,
            "enable_partial_reuse": False,
        }
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "kv_cache_config": kv_cache_config,
        }
        gen_server_config = {
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "kv_cache_config": kv_cache_config,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "port": 8000,
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1,
                "urls": ["localhost:8001"]
            },
            "generation_servers": {
                "num_instances": 1,
                "urls": ["localhost:8002"]
            },
            "schedule_style": "generation_first",
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["MMLU"])


@skip_pre_blackwell
@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
class TestQwen3_8BDFlash(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen3/Qwen3-8B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3/Qwen3-8B"
    DRAFT_PATH = f"{llm_models_root()}/Qwen3-8B-DFlash-b16"
    MAX_DRAFT_LEN = 15

    @pytest.mark.skip_less_device(2)
    def test_gsm8k_1p1d_unified_draft_kv(self):
        """DFlash draft KV travels with the target KV from ctx to gen.

        The drafter's layers share the target's KV cache manager, so the
        generation worker drafts from the prompt context computed on the
        context worker. Verified speculative decoding is lossless, so the
        GSM8K score cannot see a drafter that starts from an empty context;
        acceptance length can, so it is gated too.
        """
        speculative_config = {
            "decoding_type": "DFlash",
            "max_draft_len": self.MAX_DRAFT_LEN,
            "speculative_model": self.DRAFT_PATH,
            # The unified draft KV layout requires the TRTLLM drafter backend.
            "attention_backend": "TRTLLM",
        }
        # Both workers run the drafter: the context worker writes the
        # drafter's prompt KV into the shared manager, which is then
        # transferred with the target KV.
        common_server_config = {
            "disable_overlap_scheduler": True,
            "max_batch_size": 16,
            "max_seq_len": 4096,
            "max_num_tokens": 4096,
            "kv_cache_config": {
                "enable_block_reuse": False,
                "free_gpu_memory_fraction": 0.5,
            },
            # KVCacheManagerV2 requires the Python transceiver.
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "speculative_config": speculative_config,
        }
        ctx_server_config = {**common_server_config, "cuda_graph_config": None}
        gen_server_config = {
            **common_server_config,
            "cuda_graph_config": {
                "max_batch_size": 16,
                "enable_padding": True,
            },
            # Acceptance length is read back off this worker's /metrics.
            "enable_iter_perf_stats": True,
            "iter_stats_max_iterations": -1,
            "max_stats_len": -1,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                self.MODEL_PATH,
                extra_env={"TRTLLM_DISAGG_SHARED_DRAFT_KV": "1"},
                assert_worker_log_contains=
                "target and draft KV layers share one KV cache manager") as llm:
            llm.args.speculative_config = DFlashDecodingConfig(
                max_draft_len=self.MAX_DRAFT_LEN,
                speculative_model=self.DRAFT_PATH,
            )
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])

            # Drafting from an empty prompt context costs ~17% acceptance
            # length on this model, well below the 95% floor.
            acceptance_length = compute_disagg_acceptance_length(llm.serve_url)
            print(f"[AL] test_gsm8k_1p1d_unified_draft_kv "
                  f"acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length(
                "TestQwen3_8BDFlash::test_gsm8k_1p1d_unified_draft_kv",
                acceptance_length)


@skip_pre_blackwell
@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
class TestQwen3_30B_A3B(LlmapiAccuracyTestHarness):
    FP4_MODEL = f"{llm_models_root()}/Qwen3/saved_models_Qwen3-30B-A3B_nvfp4_hf"
    FP8_MODEL = f"{llm_models_root()}/Qwen3/saved_models_Qwen3-30B-A3B_fp8_hf"

    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("ctx_pp,gen_tp", [(2, 2)], ids=["ctxpp2gentp2"])
    def test_mixed_ctx_gen_model(self, ctx_pp, gen_tp):
        ctx_model = self.FP4_MODEL
        gen_model = self.FP8_MODEL
        return run_parallel_test("Qwen3/Qwen3-30B-A3B",
                                 ctx_model,
                                 ctx_pp=ctx_pp,
                                 ctx_tp=1,
                                 gen_pp=1,
                                 gen_tp=gen_tp,
                                 test_sets=[GSM8K, MMLU],
                                 ctx_model=ctx_model,
                                 gen_model=gen_model,
                                 ctx_instances=1,
                                 gen_instances=1,
                                 cache_transceiver_backend="NIXL")


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_hopper
class TestQwen3_5_4B(LlmapiAccuracyTestHarness):
    # Restores disagg coverage removed by the Llama-3.1-8B prune (mismatched
    # block reuse, asymmetric PP/TP) with a small model. Eagle3 coverage
    # stays on GPT-OSS until a Qwen3.5 Eagle3 draft checkpoint lands. Beam
    # search coverage moved to TestGPTOSS20B: Qwen3.5 is a hybrid-linear
    # model that always prefers KVCacheManagerV2
    # (Qwen3_5ForCausalLM.get_preferred_kv_cache_manager_version), and V2
    # hybrid Mamba cache managers reject max_beam_width > 1 with no V1
    # fallback (_util.py's _validate_or_fallback_kv_cache_manager_v2).
    MODEL_NAME = "Qwen/Qwen3.5-4B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.5-4B-FP8"

    @pytest.mark.skip_less_device(2)
    def test_mismatched_block_reuse(self, mocker):
        mocker.patch.object(GSM8K, "NUM_SAMPLES", 100)
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "max_batch_size": 256,
            "trust_remote_code": True,
            "kv_cache_config": {
                "enable_block_reuse": True
            },
            "cache_transceiver_config": {
                "backend": "NIXL",
            }
        }
        gen_server_config = {
            "disable_overlap_scheduler": True,
            "max_batch_size": 256,
            "trust_remote_code": True,
            "kv_cache_config": {
                "enable_block_reuse": False
            },
            "cache_transceiver_config": {
                "backend": "NIXL",
            }
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            # MODEL_PATH is the FP8 block-scales checkpoint; the gsm8k.yaml
            # reference for this quant_algo differs from the unquantized one.
            llm.args.quant_config.quant_algo = "FP8_BLOCK_SCALES"
            llm.args.quant_config.kv_cache_quant_algo = "FP8"
            run_accuracy_test(llm,
                              self.MODEL_NAME, [GSM8K],
                              extra_evaluator_kwargs={
                                  GSM8K: QWEN3_5_4B_GSM8K_EVALUATOR_KWARGS
                              })

    @pytest.mark.skip_less_device(4)
    def test_ctx_pp_gen_tp_asymmetric(self, mocker):
        # Replaces the waived TestQwen3_30B_A3B::test_mixed_ctx_gen_model
        # asymmetric PP/TP configuration with a smaller model.
        mocker.patch.object(GSM8K, "NUM_SAMPLES", 100)
        return run_parallel_test(
            self.MODEL_NAME,
            self.MODEL_PATH,
            ctx_pp=2,
            ctx_tp=1,
            gen_pp=1,
            gen_tp=2,
            ctx_instances=1,
            gen_instances=1,
            test_sets=[GSM8K],
            cache_transceiver_backend="NIXL",
            trust_remote_code=True,
            quant_algo="FP8_BLOCK_SCALES",
            kv_cache_quant_algo="FP8",
            # Qwen3.5 is a hybrid-Mamba model: the V2
            # cache manager's live-state quota scales
            # with max_batch_size * pp_size, so the
            # default max_batch_size=2048 combined with
            # ctx_pp=2 overflows the KV cache quota.
            # Other Qwen3.5-4B tests cap this at 32
            # (see test_llm_api_pytorch.py).
            max_batch_size=32,
            extra_evaluator_kwargs={GSM8K: QWEN3_5_4B_GSM8K_EVALUATOR_KWARGS})


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_hopper
class TestGPTOSS20B(LlmapiAccuracyTestHarness):
    MODEL_PATH = f"{llm_models_root()}/gpt_oss/gpt-oss-20b"

    @pytest.mark.skip_less_device(2)
    def test_beam_search(self):
        max_beam_width = 2
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "max_beam_width": max_beam_width,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            }
        }
        gen_server_config = {
            "disable_overlap_scheduler": True,
            "max_beam_width": max_beam_width,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            }
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        sampling_params = SamplingParams(best_of=max_beam_width,
                                         n=1,
                                         temperature=0.0,
                                         use_beam_search=True,
                                         max_tokens=64)
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            output = llm.generate_async(
                "The capital of France is",
                sampling_params=sampling_params).result()
            assert len(output.outputs) == 1
            assert output.outputs[0].text


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(80000)
class TestNemotron3Super120B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "nvidia/Nemotron-Super-V3"
    MODEL_PATH = f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-FP8"

    def _make_configs(self, use_py_transceiver: bool = False):
        cache_transceiver_config = {
            "backend": "NIXL",
        }
        if use_py_transceiver:
            cache_transceiver_config["transceiver_runtime"] = "PYTHON"

        ctx_server_config = {
            "max_batch_size": 32,
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": cache_transceiver_config,
            "tensor_parallel_size": 4,
            "moe_expert_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "kv_cache_config": {
                "enable_block_reuse": False,
                "mamba_ssm_cache_dtype": "float16",
                "free_gpu_memory_fraction": 0.5,
            },
            "moe_config": {
                "tactic": "cutlass"
            }
        }

        gen_server_config = {
            "max_batch_size": 32,
            "disable_overlap_scheduler": False,
            "cache_transceiver_config": cache_transceiver_config,
            "tensor_parallel_size": 4,
            "moe_expert_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "cuda_graph_config": {
                "max_batch_size": 32,
                "enable_padding": True,
            },
            "kv_cache_config": {
                "enable_block_reuse": False,
                "mamba_ssm_cache_dtype": "float16",
                "free_gpu_memory_fraction": 0.5,
            },
            "moe_config": {
                "tactic": "cutlass"
            }
        }

        disaggregated_server_config = {
            "hostname": "localhost",
            "port": 8000,
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1,
                "urls": ["localhost:8001"]
            },
            "generation_servers": {
                "num_instances": 1,
                "urls": ["localhost:8002"]
            }
        }
        return ctx_server_config, gen_server_config, disaggregated_server_config

    @pytest.mark.skip_less_device(8)
    @pytest.mark.parametrize(
        "mtp_nextn,block_reuse,use_py_transceiver",
        [
            (0, False, True),
            (3, True, True),
        ],
        ids=[
            "mtp_nextn=0-block_reuse=False-use_py_transceiver=True",
            "mtp_nextn=3-block_reuse=True-use_py_transceiver=True",
        ],
    )
    def test_auto_dtype(self, mtp_nextn, block_reuse, use_py_transceiver):
        ctx_cfg, gen_cfg, disagg_cfg = self._make_configs(use_py_transceiver)
        if mtp_nextn > 0:
            spec = {"decoding_type": "MTP", "max_draft_len": mtp_nextn}
            ctx_cfg["speculative_config"] = spec
            gen_cfg["speculative_config"] = spec
            gen_cfg["enable_iter_perf_stats"] = True
            gen_cfg["iter_stats_max_iterations"] = -1
        if block_reuse:
            ctx_cfg["kv_cache_config"]["enable_block_reuse"] = True
            gen_cfg["kv_cache_config"]["enable_block_reuse"] = True
            ctx_cfg["kv_cache_config"]["mamba_state_config"] = {
                "periodic_snapshot_interval": 256
            }
            gen_cfg["kv_cache_config"]["mamba_state_config"] = {
                "periodic_snapshot_interval": 256
            }
        with launch_disaggregated_llm(disagg_cfg, ctx_cfg, gen_cfg,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])
            if mtp_nextn > 0:
                assert_acceptance_length(
                    "disagg::TestNemotron3Super120B::test_auto_dtype",
                    compute_disagg_acceptance_length(llm.serve_url))

    @pytest.mark.skip_less_device(8)
    def test_ctx_dp2_gen_tp4(self):
        ctx_cfg, gen_cfg, disagg_cfg = self._make_configs(
            use_py_transceiver=True)
        # corner case: max_batch_size = 1 + dp for ctx to check if dp dummy requests are handled correctly
        ctx_cfg["max_batch_size"] = 1
        ctx_cfg["enable_attention_dp"] = True
        ctx_cfg["tensor_parallel_size"] = 2
        ctx_cfg["moe_expert_parallel_size"] = 2
        gen_cfg["tensor_parallel_size"] = 4
        gen_cfg["moe_expert_parallel_size"] = 4
        gen_cfg["pipeline_parallel_size"] = 1
        with launch_disaggregated_llm(disagg_cfg, ctx_cfg, gen_cfg,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(80000)
class TestQwen3NextInstruct(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen3/Qwen3-Next-80B-A3B-Instruct"
    MODEL_PATH = f"{llm_models_root()}/Qwen3-Next/Qwen3-Next-80B-A3B-Instruct"

    def _make_configs(self, use_py_transceiver: bool):
        cache_transceiver_config = {
            "backend": "NIXL",
        }
        if use_py_transceiver:
            cache_transceiver_config["transceiver_runtime"] = "PYTHON"

        ctx_server_config = {
            "max_batch_size": 32,
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": cache_transceiver_config,
            "tensor_parallel_size": 4,
            "moe_expert_parallel_size": 4,
            "kv_cache_config": {
                "enable_block_reuse": False,
                "mamba_ssm_cache_dtype": "float16",
                "free_gpu_memory_fraction": 0.5,
            },
            "moe_config": {
                "tactic": "cutlass"
            }
        }

        gen_server_config = {
            "max_batch_size": 32,
            "disable_overlap_scheduler": False,
            "cache_transceiver_config": cache_transceiver_config,
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "pipeline_parallel_size": 2,
            "cuda_graph_config": {
                "max_batch_size": 32,
                "enable_padding": True,
            },
            "kv_cache_config": {
                "enable_block_reuse": False,
                "mamba_ssm_cache_dtype": "float16",
                "free_gpu_memory_fraction": 0.5,
            },
            "moe_config": {
                "tactic": "cutlass"
            }
        }

        disaggregated_server_config = {
            "hostname": "localhost",
            "port": 8000,
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1,
                "urls": ["localhost:8001"]
            },
            "generation_servers": {
                "num_instances": 1,
                "urls": ["localhost:8002"]
            }
        }
        return ctx_server_config, gen_server_config, disaggregated_server_config

    @pytest.mark.skip_less_device(8)
    @parametrize_with_ids("use_py_transceiver", [True])
    def test_auto_dtype(self, use_py_transceiver, mocker):
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 512)
        ctx_cfg, gen_cfg, disagg_cfg = self._make_configs(use_py_transceiver)
        with launch_disaggregated_llm(disagg_cfg, ctx_cfg, gen_cfg,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device(4)
@pytest.mark.skip_less_device_memory(145000)
@pytest.mark.skip_less_host_memory(98304)
class TestQwen3_8_Flash_Next(LlmapiAccuracyTestHarness):
    """Block-FP8 Qwen3.8-Flash-Next over the Python NIXL transceiver."""

    MODEL_NAME = "Qwen/Qwen3.8-Flash-Next"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.8-Flash-Next-FP8"

    # Match the aggregate accuracy run: the chat template thinks by default,
    # so cap the trace and ask for the bare answer to fit the output budget.
    GSM8K_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        system_prompt=("Use at most three short reasoning sentences, then "
                       "end with `#### NUMBER`. Do not restate the problem."),
        chat_template_kwargs=dict(enable_thinking=True,
                                  reasoning_effort="xhigh"),
    )

    @pytest.mark.parametrize("snapshot_policy", [
        None,
        "interval",
        pytest.param("offsets", marks=pytest.mark.disagg_weight_loading(7200)),
    ],
                             ids=[
                                 "no_reuse", "prefix_cache",
                                 "prefix_cache_offsets"
                             ])
    def test_fp8_nixl_python(self, mocker, snapshot_policy):
        """Tensor/expert-parallel-2 context to attention-DP2 generation.

        The handoff carries the QSA index state, the Gated DeltaNet state, and
        the replicated PLE n-gram and convolution state alongside the KV pages.

        The two sides shard recurrent state differently on purpose. The context
        side splits Gated DeltaNet state across both ranks, while attention DP
        leaves it unsharded on the generation side (MambaPolicy._mamba_tp
        returns 1), so the transfer exercises the sharded-to-replicated path.
        PLE state stays replicated on both sides throughout.

        With block reuse the context worker restores part of its recurrent
        state from a snapshot instead of computing it, so the transferred state
        is only correct if the snapshot carries the PLE roles too. The two
        reuse variants place snapshots differently: at a fixed token interval,
        or at offsets measured from the prompt start and end.
        """
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        kv_cache_config = {
            "enable_block_reuse": snapshot_policy is not None,
            "mamba_ssm_cache_dtype": "bfloat16",
            "free_gpu_memory_fraction": 0.5,
        }
        # Attention pages alone cannot restore GDN or PLE state, so the runtime
        # turns reuse back off unless a snapshot placement is configured.
        if snapshot_policy == "interval":
            kv_cache_config["mamba_state_config"] = {
                "periodic_snapshot_interval": 256
            }
        elif snapshot_policy == "offsets":
            kv_cache_config["mamba_state_config"] = {
                "additional_snapshot_offsets_from_start": [256],
                "additional_snapshot_offsets_from_end": [0],
            }
        common_config = {
            "trust_remote_code": True,
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "max_batch_size": 16,
            "cache_transceiver_config": cache_transceiver_config,
            # The SM103 modeling_v2 context target accepts the backend literal
            # but honors no tactic.
            "moe_config": {
                "backend": "TRTLLM"
            },
            "kv_cache_config": kv_cache_config,
        }
        ctx_server_config = {
            **common_config,
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
        }
        gen_server_config = {
            **common_config,
            "enable_attention_dp": True,
            "enable_lm_head_tp_in_adp": True,
            "disable_overlap_scheduler": False,
            "cuda_graph_config": {
                "max_batch_size": 16,
                "enable_padding": True,
            },
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "port": 8000,
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1,
                "urls": ["localhost:8001"]
            },
            "generation_servers": {
                "num_instances": 1,
                "urls": ["localhost:8002"]
            }
        }

        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 512)
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                self.MODEL_PATH,
                extra_env={"TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD": "1"},
        ) as llm:
            run_accuracy_test(
                llm,
                self.MODEL_NAME, ["GSM8K"],
                extra_evaluator_kwargs={GSM8K: self.GSM8K_EVALUATOR_KWARGS})


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(80000)
class TestGLM52NVFP4(LlmapiAccuracyTestHarness):
    MODEL_NAME = "zai-org/GLM-5.2"
    MODEL_PATH = f"{llm_models_root()}/GLM-5.2-NVFP4"

    @pytest.mark.skip_less_device(8)
    @pytest.mark.parametrize("use_kv_cache_manager_v2", [True],
                             ids=["cache_mgr_v2"])
    def test_nvfp4_nixl(self, use_kv_cache_manager_v2):
        kv_cache_config = {
            "free_gpu_memory_fraction": 0.7,
            "enable_block_reuse": False,
            "use_kv_cache_manager_v2": use_kv_cache_manager_v2,
        }
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        moe_config = {
            "tactic": sm100f_moe_tactic_or_cutlass("cutedsl.grouped_gemm")
        }
        speculative_config = {
            "decoding_type": "MTP",
            "max_draft_len": 1,
        }
        ctx_server_config = {
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
            "disable_overlap_scheduler": True,
            "enable_chunked_prefill": True,
            "cuda_graph_config": None,
            "trust_remote_code": True,
            "max_seq_len": 8192,
            "kv_cache_config": kv_cache_config,
            "moe_config": moe_config,
            "speculative_config": speculative_config,
            "autotuner_nvmmh_config": {},
            "cache_transceiver_config": cache_transceiver_config,
        }
        gen_server_config = {
            "tensor_parallel_size": 4,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
            "disable_overlap_scheduler": False,
            "enable_chunked_prefill": True,
            "trust_remote_code": True,
            "max_seq_len": 8192,
            "kv_cache_config": kv_cache_config,
            "moe_config": moe_config,
            "speculative_config": speculative_config,
            "autotuner_nvmmh_config": {},
            "cache_transceiver_config": cache_transceiver_config,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config,
                                      gen_server_config,
                                      self.MODEL_PATH,
                                      max_workers=128) as llm:
            # launch_disaggregated_llm builds a bare LlmArgs for the DuckLLM,
            # so the specs used for the accuracy reference lookup must be
            # filled in to match the registered entry (NVFP4 + FP8 KV cache
            # + MTP).
            llm.args.quant_config.kv_cache_quant_algo = "FP8"
            llm.args.speculative_config = MTPDecodingConfig(
                max_draft_len=speculative_config["max_draft_len"])
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])

    @pytest.mark.timeout(1800)
    @pytest.mark.skip_less_device(4)
    @parametrize_with_ids("kv_dtype", ["fp8", "nvfp4"])
    def test_kv_cache_offload(self, kv_dtype: str) -> None:
        """LongBench v2 tokens match with MLA latent history offloaded.

        Each decode step fetches the indexer-selected tokens into a GPU cache.
        Only a decode-only worker can offload, so the context server keeps its
        history resident.
        """
        self._run_kv_cache_offload(kv_dtype=kv_dtype)

    @pytest.mark.timeout(1800)
    @pytest.mark.skip_less_device(4)
    def test_kv_cache_offload_mtp(self) -> None:
        """LongBench v2 tokens and accepted drafts match with MTP over offloaded history.

        One-engine MTP verifies the sampled token and its drafts in every decode
        step, resolving their selections together, and the MTP layer's latent is
        offloaded as its own selection.
        """
        self._run_kv_cache_offload(kv_dtype="fp8", max_draft_len=3)

    def _run_kv_cache_offload(self,
                              *,
                              kv_dtype: str,
                              max_draft_len: int = 0) -> None:
        # Both servers use the same KV dtype for transfer and decode.
        kv_cache_config = {
            "dtype": kv_dtype,
            "free_gpu_memory_fraction": 0.7,
            "enable_block_reuse": False,
            "use_kv_cache_manager_v2": True,
        }
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        # _test_sparse_offload_long_context disables finalize fusion.
        moe_config = {
            "tactic": cutedsl_grouped_gemm_moe_tactic(fused_finalize=False)
        }
        ctx_server_config = {
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 2,
            "disable_overlap_scheduler": True,
            "enable_chunked_prefill": True,
            "cuda_graph_config": None,
            "trust_remote_code": True,
            "kv_cache_config": kv_cache_config,
            "moe_config": moe_config,
            "cache_transceiver_config": cache_transceiver_config,
        }
        gen_server_config = {
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 2,
            "disable_overlap_scheduler": False,
            "enable_chunked_prefill": True,
            "trust_remote_code": True,
            "kv_cache_config": kv_cache_config,
            "moe_config": moe_config,
            "cache_transceiver_config": cache_transceiver_config,
            "sparse_attention_config": {
                "algorithm": "dsa",
                "enable_kv_cache_offload": True,
            },
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            }
        }
        _test_sparse_offload_long_context(disaggregated_server_config,
                                          ctx_server_config,
                                          gen_server_config,
                                          self.MODEL_PATH,
                                          model_name=self.MODEL_NAME,
                                          index_topk=2048,
                                          unit_tokens=1,
                                          max_draft_len=max_draft_len)


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_blackwell
class TestGLM53FlashFP8(LlmapiAccuracyTestHarness):
    MODEL_NAME = "zai-org/GLM-5.3-Flash"
    MODEL_PATH = f"{llm_models_root()}/GLM-5.3-Flash"

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(250000)
    def test_tep2_dep2_mtp(self):
        """GSM8K over one TEP2 context server and one DEP2 generation server.

        The FP8 weights take about 154 GB per GPU at TP2, so both servers fit
        on one 4-GPU GB300 node. MTP runs on both servers; the generation
        server adds attention DP. The batch size bounds the recurrent (KDA)
        state that the cache manager reserves per request slot.
        """
        kv_cache_config = {
            "free_gpu_memory_fraction": 0.5,
            "enable_block_reuse": False,
            "tokens_per_block": 128,
        }
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        speculative_config = {
            "decoding_type": "MTP",
            "max_draft_len": 3,
        }
        common_server_config = {
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 2,
            "trust_remote_code": True,
            "disable_mm_encoder": True,
            "max_batch_size": 64,
            "max_num_tokens": 8192,
            "max_seq_len": 8192,
            "enable_chunked_prefill": True,
            "kv_cache_config": kv_cache_config,
            "cache_transceiver_config": cache_transceiver_config,
            "speculative_config": speculative_config,
        }
        ctx_server_config = {
            **common_server_config,
            "enable_attention_dp": False,
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
        }
        gen_server_config = {
            **common_server_config,
            "enable_attention_dp": True,
            "disable_overlap_scheduler": False,
            # Each attention-DP rank prefills its own batch and the MoE gathers
            # every rank's tokens.
            "max_num_tokens": 4096,
            "cuda_graph_config": {
                "enable_padding": True,
                "max_batch_size": 64,
            },
            # Acceptance length is read back off this worker's /metrics.
            "enable_iter_perf_stats": True,
            "iter_stats_max_iterations": -1,
            "max_stats_len": -1,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                self.MODEL_PATH,
                max_workers=128,
                assert_worker_log_contains="Using KvCacheTransceiverV2") as llm:
            # The disaggregated LLM carries bare LlmArgs; fill in the spec the
            # accuracy reference is registered under (FP8 block scales + MTP).
            llm.args.quant_config.quant_algo = QuantAlgo.FP8_BLOCK_SCALES
            llm.args.speculative_config = MTPDecodingConfig(
                max_draft_len=speculative_config["max_draft_len"])
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])

            acceptance_length = compute_disagg_acceptance_length(llm.serve_url)
            print(f"[AL] TestGLM53FlashFP8::test_tep2_dep2_mtp "
                  f"acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length("TestGLM53FlashFP8::test_tep2_dep2_mtp",
                                     acceptance_length)


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_blackwell
class TestDeepSeekV4Flash(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V4-Flash"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Flash"

    @pytest.mark.skip_less_device(4)
    def test_auto_dtype(self):
        # Disagg smoke test: CTX TP=2 + GEN TP=2 = 4 GPUs.
        # NVFP4 weights ~71 GB/rank at TP=2, leaving ~107 GB for KV on B200.
        # MoE: TRTLLM-Gen on the SM100 family, CUTLASS on other GPUs.
        # V4 uses pure-Python KVCacheManagerV2; needs Python transceiver.
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        ctx_server_config = {
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "disable_overlap_scheduler": True,
            "max_batch_size": DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
            "max_seq_len": 4096,
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
            },
            "cache_transceiver_config": cache_transceiver_config,
        }
        gen_server_config = {
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "enable_attention_dp": True,
            "disable_overlap_scheduler": True,
            "max_batch_size": DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
            "max_seq_len": 4096,
            "moe_config": {
                "tactic": sm100f_moe_tactic_or_cutlass("trtllm_gen"),
            },
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
            },
            "cache_transceiver_config": cache_transceiver_config,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        # V4-Flash 148GB weight prefetch + warmup needs >35 min, default wait timeout times out.
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config,
                                      gen_server_config,
                                      self.MODEL_PATH,
                                      server_waiting_timeout=3600) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)

    @pytest.mark.skip_less_device(4)
    def test_gen_first(self):
        """Gen-first quick validation for DSv4-Flash on KVCacheManagerV2 + NIXL python."""
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        ctx_server_config = {
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "disable_overlap_scheduler": True,
            "max_batch_size": DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
            "max_seq_len": 4096,
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
            },
            "cache_transceiver_config": cache_transceiver_config,
        }
        gen_server_config = {
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "enable_attention_dp": True,
            "disable_overlap_scheduler": True,
            "max_batch_size": DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
            "max_seq_len": 4096,
            "moe_config": {
                "tactic": sm100f_moe_tactic_or_cutlass("trtllm_gen"),
            },
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
            },
            "cache_transceiver_config": cache_transceiver_config,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
            "schedule_style": "generation_first",
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config,
                                      gen_server_config,
                                      self.MODEL_PATH,
                                      server_waiting_timeout=3600) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)

    @pytest.mark.timeout(1800)
    @pytest.mark.skip_less_device(4)
    def test_kv_cache_offload(self) -> None:
        """LongBench v2 tokens match with FP8 ratio-4 history offloaded.

        Each decode step fetches the indexer-selected units into a GPU cache.
        Only a decode-only worker can offload, so the context server keeps its
        history resident.
        """
        self._run_kv_cache_offload(kv_dtype="fp8", block_reuse=False)

    @pytest.mark.timeout(3600)
    @pytest.mark.skip_less_device(4)
    def test_kv_cache_offload_block_reuse(self) -> None:
        """Repeated LongBench v2 prompts match and reuse the offloaded NVFP4 cache."""
        self._run_kv_cache_offload(kv_dtype="nvfp4", block_reuse=True)

    @pytest.mark.timeout(1800)
    @pytest.mark.skip_less_device(4)
    def test_kv_cache_offload_mtp(self) -> None:
        """LongBench v2 tokens and accepted drafts match with FP8 ratio-4 history offloaded.

        One-engine MTP verifies a draft token beside the sampled one in every decode
        step and keeps a prefix of them, so what a step leaves in the offloaded history
        follows what it accepts.
        """
        self._run_kv_cache_offload(kv_dtype="fp8",
                                   block_reuse=False,
                                   max_draft_len=1)

    def _run_kv_cache_offload(self,
                              *,
                              kv_dtype: str,
                              block_reuse: bool,
                              max_draft_len: int = 0) -> None:
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        # Both servers use the same KV layout for transfer and decode.
        kv_cache_config = {
            "dtype": kv_dtype,
            "free_gpu_memory_fraction": 0.5,
        }
        ctx_server_config = {
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "disable_overlap_scheduler": True,
            "kv_cache_config": kv_cache_config,
            "cache_transceiver_config": cache_transceiver_config,
        }
        gen_server_config = {
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "disable_overlap_scheduler": True,
            "moe_config": {
                "tactic": sm100f_moe_tactic_or_cutlass("trtllm_gen"),
            },
            "kv_cache_config": kv_cache_config,
            "cache_transceiver_config": cache_transceiver_config,
            "sparse_attention_config": {
                "algorithm": "deepseek_v4",
                "enable_kv_cache_offload": True,
            },
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        _test_sparse_offload_long_context(
            disaggregated_server_config,
            ctx_server_config,
            gen_server_config,
            self.MODEL_PATH,
            model_name=self.MODEL_NAME,
            index_topk=512,
            unit_tokens=4,
            block_reuse=block_reuse,
            max_draft_len=max_draft_len,
            require_full_decode_batch=True,
        )


@pytest.mark.timeout(14400)
@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(140000)
class TestDeepSeekV4FlashDSpark(LlmapiAccuracyTestHarness):
    # Same target model as TestDeepSeekV4Flash above (identical architecture,
    # 43 layers), so the accuracy reference is looked up under the plain
    # V4-Flash entry. This checkpoint additionally ships the DSpark drafter
    # weights for target layers 40-42, and has the routed experts cast
    # MXFP4 -> NVFP4 (its own cast_mxfp4_to_nvfp4.log reports the cast as
    # bit-lossless, so the score must not move relative to the native export).
    MODEL_NAME = "deepseek-ai/DeepSeek-V4-Flash"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Flash-nvfp4-DSpark"

    @pytest.mark.skip_less_device(8)
    def test_gsm8k_1p1d_dep4(self):
        """Full GSM8K over 1 ctx + 1 gen on a single 8-GPU node.

        Weights are ~165 GiB, i.e. ~42 GiB/rank at TP=4, so both the DEP4
        context worker and the DEP4 generation worker fit in one 8x B200
        (178 GiB/GPU) node with ~130 GiB/rank left for KV cache and the
        DSpark drafter's activations.

        DSpark runs on the generation worker only: the drafter proposes
        tokens during decode, so on the context worker -- which only ever
        prefills and hands the KV cache off -- it would load weights and
        warm up for a phase that never runs.
        """
        model_path = self.MODEL_PATH
        # V4 uses the pure-Python KVCacheManagerV2 and Python transceiver.
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        # The drafter runs between target steps and its hidden-state capture
        # needs a whole-sequence prefill, hence no overlap scheduler and no
        # chunked prefill on either worker -- the same pairing the aggregate
        # TestDeepSeekV4ProDSpark::test_gsm8k_megamoe_deepgemm uses.
        moe_tactic = "cutedsl.mega_moe"
        common_server_config = {
            "attn_backend": "TRTLLM",
            "tensor_parallel_size": 4,
            "moe_expert_parallel_size": 4,
            "enable_attention_dp": True,
            # MegaMoE CuTe DSL is the backend that serves the NVFP4 export.
            "moe_config": {
                "tactic": moe_tactic
            },
            "max_batch_size": DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
            "max_seq_len": 4096,
            "max_num_tokens": 4096,
            "enable_chunked_prefill": False,
            "disable_overlap_scheduler": True,
            "kv_cache_config": {
                "enable_block_reuse": False,
                "free_gpu_memory_fraction": 0.5,
            },
            "cache_transceiver_config": cache_transceiver_config,
        }
        ctx_server_config = {**common_server_config}
        gen_server_config = {
            **common_server_config,
            "cuda_graph_config": {
                "max_batch_size": DEEPSEEKV4_TEST_MAX_BATCH_SIZE
            },
            "speculative_config": {
                "decoding_type": "DSpark",
                "max_draft_len": 5,
                "speculative_model": model_path,
                # A target tactic does not reach the drafter; pin it to the
                # same implementation.
                "moe_tactic": moe_tactic,
            },
            # Acceptance length is read back off this worker's /metrics.
            # Without return_perf_metrics the server never builds its tee
            # buffer (openai_server.py gates it on the Prometheus collector),
            # so /metrics drains the engine's iteration-stats queue directly
            # and nothing is dropped. iter_stats_max_iterations is therefore
            # inert here, and is set defensively: it becomes load-bearing the
            # moment anything turns the collector on -- e.g.
            # launch_disaggregated_llm(enable_perf=True) -- where the 1000
            # default would silently drop the start of a full GSM8K run.
            "enable_iter_perf_stats": True,
            "iter_stats_max_iterations": -1,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        # MegaMoE CuTe DSL builds its EP ProcessGroup by reusing MASTER_ADDR
        # / MASTER_PORT when both are set (ensure_cutedsl_torch_distributed in
        # tensorrt_llm/_torch/distributed/initialization.py), and only falls
        # back to picking a free port when they are not. Under a launcher that
        # exports them -- Slurm in CI -- the context and generation workers are
        # two independent 4-rank jobs on one node that both inherit the *same*
        # endpoint, so neither group ever forms: CI showed 68 failed bootstraps
        # against a single host:port and the generation worker never
        # registered. Hand each worker its own port so the two rendezvous
        # cannot collide. The DeepGEMM sibling avoids this by requiring
        # RANK/WORLD_SIZE to be set too before trusting the launcher's
        # endpoint.
        ctx_master_port, gen_master_port = pick_distinct_free_ports(2)

        # Same long-init reason as TestDeepSeekV4Flash above, plus DSpark
        # makes generation startup substantially slower than context startup.
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                model_path,
                server_waiting_timeout=3600,
                max_workers=64,
                extra_env={"MASTER_PORT": str(ctx_master_port)},
                gen_extra_env={"MASTER_PORT": str(gen_master_port)}) as llm:
            # launch_disaggregated_llm builds a bare LlmArgs for the DuckLLM,
            # so the specs behind the accuracy reference lookup have to be
            # filled in to match the registered entry. MIXED_PRECISION is what
            # the checkpoint's hf_quant_config declares: NVFP4 routed experts,
            # attention / shared experts / head left alone.
            llm.args.quant_config.quant_algo = "MIXED_PRECISION"
            llm.args.speculative_config = DSparkDecodingConfig(
                max_draft_len=5,
                speculative_model=model_path,
            )
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"], timeout=7200)

            # Verified speculative decoding is lossless, so the score above
            # cannot see a degraded drafter -- one that proposes garbage is
            # rejected every step and only costs speed. Gate on acceptance
            # length too, or this test covers everything except the feature
            # it exists to exercise.
            #
            # The baseline in references/acceptance_length.yaml is the mean of
            # 4 runs of this exact configuration (4.024/4.075/4.084/4.112).
            # Across 13 runs total -- also spanning max_batch_size 64 and an
            # FP8 KV variant -- AL stayed within 4.019-4.112 (sd 0.032), so
            # min_al 3.8701 sits ~6 sd below the mean and 3.8% below the
            # lowest value ever observed. Recorded here because
            # acceptance_length.yaml cannot hold comments: the
            # TRTLLM_POPULATE_ACCEPTANCE_LENGTH path rewrites it through
            # yaml.safe_dump, which drops them.
            acceptance_length = compute_disagg_acceptance_length(llm.serve_url)
            print(f"[AL] test_gsm8k_1p1d_dep4 "
                  f"acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length(
                "TestDeepSeekV4FlashDSpark::test_gsm8k_1p1d_dep4",
                acceptance_length)


@pytest.mark.timeout(14400)
@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(140000)
@pytest.mark.disagg_weight_loading(7200)
class TestDeepSeekV4FlashBase(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V4-Flash-Base"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Flash-Base"

    @pytest.mark.skip_less_device(4)
    def test_auto_dtype(self):
        # Disagg smoke test: CTX TP=2 + GEN TP=2 = 4 GPUs.
        # FP8 weights ~71 GB/rank at TP=4 → ~142 GB/rank at TP=2; requires
        # ≥140 GB per GPU (fits on B300 288 GB, tight on B200 178 GB).
        # TRTLLM-Gen MoE: the CUTLASS FP8 block-scale path is Hopper-only.
        # Compact batching keeps KV cache ~1 GB/rank (default ~100 GB requires fully-clean GPU memory).
        # V4 uses pure-Python KVCacheManagerV2; needs Python transceiver.
        cache_transceiver_config = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
        ctx_server_config = {
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "disable_overlap_scheduler": True,
            "max_batch_size": 16,
            "max_num_tokens": 4096,
            "max_seq_len": 4096,
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
            },
            "cache_transceiver_config": cache_transceiver_config,
        }
        gen_server_config = {
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "enable_attention_dp": True,
            "disable_overlap_scheduler": True,
            "max_batch_size": DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
            "max_num_tokens": 4096,
            "max_seq_len": 4096,
            "moe_config": {
                "tactic": "trtllm_gen",
            },
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
            },
            "cache_transceiver_config": cache_transceiver_config,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        post_loading_timeout = 5400 if get_sm_version() == 107 else None
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                self.MODEL_PATH,
                server_waiting_timeout=3600,
                post_loading_readiness_timeout=post_loading_timeout) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)


@pytest.mark.timeout(DEFAULT_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(200000)
class TestDeepSeekR1(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-R1"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1-0528-FP4-v2"

    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("use_kv_cache_manager_v2", [True],
                             ids=["cache_mgr_v2"])
    def test_kv_cache_v2_nixl_python(self, use_kv_cache_manager_v2):
        """Test with KV cache manager v2, block_reuse=False, backend=NIXL, transceiver_runtime=PYTHON."""
        max_num_tokens = 8192
        moe_config = {"tactic": "trtllm_gen", "max_num_tokens": max_num_tokens}
        ctx_server_config = {
            "disable_overlap_scheduler": True,
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": use_kv_cache_manager_v2
            },
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "enable_autotuner": False,
        }
        gen_server_config = {
            "disable_overlap_scheduler": False,
            "moe_config": moe_config,
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": use_kv_cache_manager_v2
            },
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "enable_autotuner": False,
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1,
            },
            "generation_servers": {
                "num_instances": 1,
            }
        }
        with launch_disaggregated_llm(disaggregated_server_config,
                                      ctx_server_config, gen_server_config,
                                      self.MODEL_PATH) as llm:
            run_accuracy_test(llm, self.MODEL_NAME, ["GSM8K"])


def _run_minimax_m3_kv_cache_offload(model_path: str,
                                     model_name: str,
                                     kv_dtype: str,
                                     *,
                                     block_reuse: bool,
                                     generation_prefix: str = "") -> None:
    """The MiniMax-M3 family's offload parity profile: CTX TP2/EP2 -> GEN TP2/EP2."""
    common = {
        "tensor_parallel_size": 2,
        "moe_expert_parallel_size": 2,
        "modeling_v2": "off",
        "trust_remote_code": True,
        "disable_overlap_scheduler": True,
        "moe_config": {
            "backend": "CUTLASS"
        },
        "kv_cache_config": {
            "dtype": kv_dtype,
            "free_gpu_memory_fraction": 0.6
        },
        "cache_transceiver_config": {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
            "kv_transfer_timeout_ms": 600000,
        },
        "sparse_attention_config": {
            "algorithm": "minimax_m3",
            "implementation": "msa",
            "indexer_kv_dtype": "fp8",
        },
    }
    disagg = {
        "hostname": "localhost",
        "backend": "pytorch",
        "context_servers": {
            "num_instances": 1
        },
        "generation_servers": {
            "num_instances": 1
        },
    }
    _test_sparse_offload_long_context(
        disagg,
        copy.deepcopy(common),
        copy.deepcopy(common),
        model_path,
        model_name=model_name,
        index_topk=16 * 2,
        unit_tokens=128,
        block_reuse=block_reuse,
        generation_prefix=generation_prefix,
    )


@skip_pre_blackwell
class TestMiniMaxM3(LlmapiAccuracyTestHarness):

    @pytest.mark.timeout(3600)
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("kv_dtype", ["fp8"])
    def test_kv_cache_offload_block_reuse(self, kv_dtype: str) -> None:
        """M3 repeated prompts reuse received KV and match resident decode exactly."""
        _run_minimax_m3_kv_cache_offload(
            f"{llm_models_root()}/MiniMax-M3-NVFP4",
            "nvidia/MiniMax-M3-NVFP4",
            kv_dtype,
            block_reuse=True)

    @pytest.mark.skip_less_device(6)
    @pytest.mark.skip_less_device_memory(140000)
    def test_nvfp4_eagle3_disagg_head_mismatched_bounce(self) -> None:
        """Check M3 Eagle3 accuracy and acceptance over C++ NIXL bounce."""
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import \
            msa_package_available

        assert msa_package_available(), "MSA kernels are required for this test"
        model_name = "nvidia/MiniMax-M3-NVFP4"
        model_path = f"{llm_models_root()}/MiniMax-M3-NVFP4"
        max_draft_len = 3
        # CTX TP2/EP2 -> GEN TP4/EP1: two versus one KV heads per rank.
        # Both workers use the Python V2 transceiver with the C++ NIXL agent.
        speculative_config = {
            "decoding_type": "Eagle3",
            "max_draft_len": max_draft_len,
            "speculative_model": f"{llm_models_root()}/MiniMax-M3-EAGLE3-GQA",
        }
        common_config = {
            "speculative_config": speculative_config,
            "sparse_attention_config": {
                "algorithm": "minimax_m3",
                "implementation": "msa",
                "indexer_kv_dtype": "fp8",
            },
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
                "kv_cache_bounce_size_mb": 512,
                # Relax the admission gates for this short CI workload.
                # The production defaults remain 1024 descriptors / 16 KiB.
                "agent_bounce_params": {
                    "min_descriptor_count": "1",
                    "max_average_descriptor_size": "1MB",
                },
                "kv_transfer_timeout_ms": 600000,
            },
            # Stays on a backend literal: on SM103 and SM107 the MiniMax-M3
            # modeling_v2 targets serve these deployments and honor no
            # tactic, so a tactic would build the built-in model.
            "moe_config": {
                "backend": "CUTLASS"
            },
            "scheduler_config": {
                "capacity_scheduler_policy": "MAX_UTILIZATION"
            },
            "enable_autotuner": True,
            # InferenceX thinking output needs a 16K sequence budget.
            "max_seq_len": 16384,
            "trust_remote_code": True,
        }
        kv_cache_common = {
            "dtype": "fp8",
            "tokens_per_block": 128,
            "use_kv_cache_manager_v2": True,
            "event_buffer_max_size": 0,
            # Leave headroom for the graphs and bounce arena on B200.
            "free_gpu_memory_fraction": 0.7,
        }
        ctx_server_config = {
            **common_config,
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "disable_overlap_scheduler": False,
            "enable_attention_dp": False,
            "enable_chunked_prefill": True,
            "kv_cache_config": {
                **kv_cache_common, "enable_block_reuse": True
            },
            "max_batch_size": 4,
            "max_num_tokens": 32768,
            "cuda_graph_config": None,
            # Validate bounce transfer with eager prefill until the MiniMax-M3
            # PCG port is ready. Re-enable context PCG with that port.
            "torch_compile_config": None,
        }
        gen_server_config = {
            **common_config,
            "tensor_parallel_size": 4,
            "moe_expert_parallel_size": 1,
            "disable_overlap_scheduler": False,
            "enable_attention_dp": False,
            "enable_lm_head_tp_in_adp": False,
            "kv_cache_config": {
                **kv_cache_common, "enable_block_reuse": False
            },
            "max_batch_size": 16,
            # Decode-only token budget: (1 + draft_len) verify tokens per
            # request x max_batch_size (the production sweep's value is
            # its no-spec arm's).
            "max_num_tokens": (1 + max_draft_len) * 16,
            "num_postprocess_workers": 4,
            "stream_interval": 100,
            "enable_iter_perf_stats": True,
            # Keep the entire acceptance probe if a metrics collector is enabled.
            "iter_stats_max_iterations": -1,
            "max_stats_len": -1,
            "cuda_graph_config": {
                "enable_padding": True,
                "batch_sizes": [1, 2, 4, 8, 16],
            },
        }
        disaggregated_server_config = {
            "hostname": "localhost",
            "backend": "pytorch",
            "context_servers": {
                "num_instances": 1
            },
            "generation_servers": {
                "num_instances": 1
            },
        }
        with launch_disaggregated_llm(
                disaggregated_server_config,
                ctx_server_config,
                gen_server_config,
                model_path,
                extra_env={
                    "TRTLLM_USE_PY_NIXL_KVCACHE": "0",
                    "TRTLLM_KV_TRANSFER_NUM_THREADS": "4",
                    "TLLM_LOG_LEVEL_BY_MODULE": "debug:executor",
                },
                assert_worker_log_contains="bounce path engaged",
                server_waiting_timeout=1800) as llm:
            # The launcher builds bare client LlmArgs, without the worker's
            # FP8 KV or Eagle3 settings, and infers NVFP4 from the model name.
            # Match the workers and checkpoint for accuracy reference lookup.
            llm.args.quant_config.quant_algo = QuantAlgo.MIXED_PRECISION
            llm.args.quant_config.kv_cache_quant_algo = "FP8"
            llm.args.speculative_config = Eagle3DecodingConfig(
                **speculative_config)
            task = GSM8KInferenceX(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs={
                              "chat_template_kwargs": {
                                  "thinking_mode": "enabled"
                              }
                          })

            # Match main's aggregated acceptance probe: 200 chat GSM8K
            # questions, greedy decoding, 512 output tokens. Accuracy alone
            # cannot detect a corrupted drafter cache: verification rejects it.
            info = requests.get(f"{llm.serve_url}/cluster_info", timeout=30)
            info.raise_for_status()
            info = info.json()
            gen_worker = info["current_workers"]["generation_servers"][0]
            gen_url = f'{gen_worker["host"]}:{gen_worker["port"]}'
            questions = [
                r["question"]
                for r in load_dataset(GSM8K.DATASET_DIR, "main", split="test")
            ][:200]
            chat_prompts = [
                llm.tokenizer.apply_chat_template([{
                    "role": "user",
                    "content": q
                }],
                                                  tokenize=False,
                                                  add_generation_prompt=True)
                for q in questions
            ]
            # Drain the accuracy workload before starting the probe.
            response = requests.get(f"http://{gen_url}/metrics", timeout=30)
            response.raise_for_status()
            probe_params = SamplingParams(max_tokens=512, temperature=0)
            for future in [
                    llm.generate_async(prompt, probe_params)
                    for prompt in chat_prompts
            ]:
                future.result()
            response = requests.get(f"http://{gen_url}/metrics", timeout=30)
            response.raise_for_status()
            records = response.json()
            drafted = accepted = steps = 0
            for record in records:
                stats = record.get("specDecodingStats") or {}
                drafted += stats.get("numDraftTokens", 0)
                accepted += stats.get("numAcceptedTokens", 0)
                steps += stats.get("numRequestsWithDraftTokens", 0)
            assert drafted > 0 and steps > 0, "no speculative iterations in /metrics"
            chat_rate = accepted / drafted
            chat_length = 1 + accepted / steps
            print(f"MiniMax-M3 Eagle3 disagg chat-GSM8K acceptance: rate="
                  f"{chat_rate:.3f}, mean acceptance length="
                  f"{chat_length:.3f} ({steps} spec iterations)")
            assert chat_rate > 0.80, \
                f"Eagle3 chat-GSM8K acceptance rate too low: " \
                f"{chat_rate:.3f} (threshold 0.80, reference 0.839 from " \
                f"the drafter card)"
            assert chat_length > 3.4, \
                f"Eagle3 chat-GSM8K acceptance length too low: " \
                f"{chat_length:.3f} (threshold 3.4, reference 3.518 from " \
                f"the drafter card)"


@skip_pre_blackwell
class TestMiniMaxM31Flash(LlmapiAccuracyTestHarness):
    MODEL_NAME = "MiniMaxAI/MiniMax-M3.1-Flash"
    MODEL_PATH = f"{llm_models_root()}/MiniMax-M3.1-Flash"

    @pytest.mark.timeout(3600)
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("kv_dtype", ["nvfp4"])
    def test_kv_cache_offload_block_reuse(self, kv_dtype: str) -> None:
        """Every layer is sparse and offloaded; repeated prompts reuse received KV."""
        # The chat template has an adaptive thinking mode only. MiniMax-M3's template
        # disables thinking by opening the answer with the think-end token, so the
        # prompts here end with it too.
        _run_minimax_m3_kv_cache_offload(self.MODEL_PATH,
                                         self.MODEL_NAME,
                                         kv_dtype,
                                         block_reuse=True,
                                         generation_prefix="</mm:think>")
