# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import asyncio
import csv
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from collections import deque, namedtuple
from dataclasses import dataclass
from typing import Any, Optional

import aiohttp
import numpy as np
import pytest
import requests
import yaml
from defs.common import get_free_port_in_ci as get_free_port
from defs.common import (parse_gsm8k_output, resolve_llm_model_path,
                         wait_for_reported_addr, wait_for_server)
from defs.conftest import (get_sm_version, llm_models_root, skip_arm,
                           skip_no_hopper, skip_no_sm100f, skip_pre_blackwell,
                           skip_pre_hopper)
from defs.deepseek_v41_gsm8k import GSM8K_TEST_TIMEOUT
from defs.trt_test_alternative import check_call, check_output, print_info
from disagg_test_utils import (ProcessWrapper, resolve_server_start_timeout,
                               run_ctx_worker, run_disagg_server,
                               run_gen_worker, terminate,
                               wait_for_disagg_server_ready)
from test_common.perf_metrics_utils import (get_timing_metrics,
                                            validate_timing_metrics,
                                            wait_for_perf_metrics_jsonl)

from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger

MAMBA_BS1_CONCURRENCY2_MODEL = "NVIDIA-Nemotron-Nano-9B-v2"


@dataclass
class TestConfig:
    """Configuration for disaggregated test."""
    model_path: str
    test_desc: str
    request_count: int
    accuracy_threshold: float
    incomplete_threshold: float = 1.0
    speculative_model_path: Optional[str] = None
    cancellation_rate: Optional[int] = None
    cancellation_delay: Optional[float] = None
    concurrency: int = 512

    def __str__(self):
        return self.test_desc


def apply_pre_hopper_nccl_workaround(env: dict) -> None:
    """Keep NCCL off PCIe peer-to-peer on pre-Hopper CI nodes.

    The 8xL40S CI nodes run with the AMD IOMMU in DMA translation mode, so
    PCIe P2P writes across the host bridge fault (``AMD-Vi IO_PAGE_FAULT``)
    and never land. NCCL still picks its P2P/CUMEM transport there, and the
    first PP send/recv or TP collective in the warmup forward hangs the
    worker before it can register with the disagg server
    (https://nvbugs/6728119). Restricting P2P to PCIe-switch peers makes NCCL
    fall back to SHM on those nodes; NVLink platforms are unaffected.
    """
    if get_sm_version() < 90:
        env.setdefault("NCCL_P2P_LEVEL", "PXB")


# Fatal patterns whose presence in worker/server logs after a stress run
# indicates the cluster did not stay healthy and the test should be failed.
# Only genuinely fatal conditions belong here — transient request-level errors
# like "Cluster is not ready" / "Internal server error" are (a) expected during
# the autotuner warmup phase (whose results are discarded) and (b) already
# gated for the measured phase by incomplete_rate/server_rejected, so scanning
# the whole log for them would false-positive on warmup churn.
_FATAL_LOG_PATTERNS = (
    "Hang detected on rank",
    "out of memory",
)


def archive_process_logs(work_dir, log_output_dir):
    """Copy the cluster's saved log files into log_output_dir for CI upload.

    In CI, log_output_dir is pytest's --output-dir (the stage directory), which
    is tarred and uploaded to Artifactory as results-<stage>.tar.gz, so logs
    copied here survive the test and are downloadable from the CI job. Each
    test gets its own subdirectory, named after PYTEST_CURRENT_TEST.

    Returns the destination directory, or None if nothing was copied.
    """
    if not log_output_dir or not os.path.isdir(work_dir):
        return None
    test_name = os.environ.get("PYTEST_CURRENT_TEST", "disagg")
    test_name = test_name.split("::")[-1].split(" ")[0]
    test_name = re.sub(r"[^A-Za-z0-9._-]+", "_", test_name)[:200]
    dest = os.path.join(log_output_dir, "disagg-logs", test_name)
    os.makedirs(dest, exist_ok=True)
    copied = 0
    for name in sorted(os.listdir(work_dir)):
        if not name.endswith(".log"):
            continue
        try:
            shutil.copy2(os.path.join(work_dir, name), dest)
            copied += 1
        except OSError as e:
            print(f"Could not archive {name}: {e}")
    if copied == 0:
        return None
    print(f"Archived {copied} disagg log file(s) to {dest}", flush=True)
    return dest


def scan_logs_for_fatal_errors(processes):
    """Scan saved process logs for fatal disagg/worker error patterns.

    Returns a dict mapping log path -> {pattern: count} for any pattern that
    appears at least once. Skips processes that did not save a log file.
    """
    findings: dict[str, dict[str, int]] = {}
    for proc in processes:
        log_path = getattr(proc, "log_path", None)
        if not log_path or not os.path.exists(log_path):
            continue
        counts = {pat: 0 for pat in _FATAL_LOG_PATTERNS}
        try:
            with open(log_path, "r", errors="replace") as f:
                for line in f:
                    for pat in _FATAL_LOG_PATTERNS:
                        if pat in line:
                            counts[pat] += 1
        except OSError:
            continue
        hits = {pat: c for pat, c in counts.items() if c > 0}
        if hits:
            findings[log_path] = hits
    return findings


def print_first_fatal_log_context(processes,
                                  context_lines=20,
                                  *,
                                  patterns=_FATAL_LOG_PATTERNS):
    """Print the lines around the FIRST fatal-pattern match in each log.

    The last-N-lines tail printed on failure usually shows only post-crash
    shutdown spam ("LLM is shutting down" storms); the root cause — e.g. the
    OOM traceback with the allocation site — is at the first match, often
    thousands of lines earlier. Streams each log to avoid loading multi-GB
    worker logs into memory.
    """
    for proc in processes:
        log_path = getattr(proc, "log_path", None)
        if not log_path or not os.path.exists(log_path):
            continue
        before = deque(maxlen=context_lines)
        after = []
        matched = None
        try:
            with open(log_path, "r", errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    if matched is None:
                        pat = next((p for p in patterns if p in line), None)
                        if pat is None:
                            before.append(line)
                            continue
                        matched = (lineno, pat)
                        after.append(line)
                    else:
                        after.append(line)
                        if len(after) > context_lines:
                            break
        except OSError:
            continue
        if matched is None:
            continue
        lineno, pat = matched
        logger.error(f"-------- {log_path}: first fatal pattern '{pat}' at "
                     f"line {lineno} (+/-{context_lines} lines) --------")
        for line in [*before, *after]:
            if line.strip():
                logger.error(line.rstrip())


def _crashed_workers(workers):
    return [
        w for w in workers
        if w.process.poll() is not None and w.process.poll() != 0
    ]


def build_worker_diag(workers, disagg_server):
    """Check worker processes and logs for crashes/fatal errors.

    Returns a diagnostic string describing any problems found, or an empty
    string if all workers are healthy.
    """
    all_procs = list(workers) + [disagg_server]
    crashed = _crashed_workers(workers)
    fatal = scan_logs_for_fatal_errors(all_procs)
    diag = ""
    if crashed:
        parts = [
            f"{w.log_path or 'worker'} (rc={w.process.poll()})" for w in crashed
        ]
        diag += f" Workers exited abnormally: {parts}."
    if fatal:
        diag += f" Fatal log findings: {fatal}."
    return diag


def get_default_disagg_cluster_config():
    """Get default disaggregated cluster configuration."""
    return {
        "cluster_name": "test_cluster",
        "heartbeat_interval_sec": 1,
        "inactive_timeout_sec": 2
    }


# Production service-discovery timings, matching the DisaggClusterConfig
# defaults in tensorrt_llm/llmapi/disagg_utils.py. The tight 1s/2s defaults
# above keep short functional tests snappy, but at stress-level concurrency
# they leave <1s of heartbeat slack while the worker heartbeat task, the
# cluster-storage /expire handler, and the expiry sweep all share event loops
# saturated by request traffic — so workers get spuriously expired and the
# router flaps "Cluster is not ready" (nvbugs/6472256). Stress runners must
# use these production values instead.
PRODUCTION_CLUSTER_TIMINGS = {
    "heartbeat_interval_sec": 5,
    "inactive_timeout_sec": 10,
}


def build_worker_config(base_config: dict[str, Any],
                        server_type_config: dict[str, Any],
                        disagg_cluster: dict[str, Any]) -> dict[str, Any]:
    """
    Build worker configuration by merging base config with server-type specific config.

    Args:
        base_config: Full YAML config (top-level)
        server_type_config: context_servers or generation_servers section
        disagg_cluster: Service discovery config (injected by test)

    Returns:
        dict: Worker configuration for trtllm-serve
    """
    # Fields to exclude from worker configs (not worker execution settings)
    EXCLUDE_FROM_WORKER = {
        'hostname',
        'port',
        'num_workers',
        'num_instances',
        'urls',
        'router',
        'model',
        'context_servers',
        'generation_servers',
        'conditional_disagg_config',
    }

    # Start with top-level fields (exclude server-only)
    worker_config = {
        k: v
        for k, v in base_config.items() if k not in EXCLUDE_FROM_WORKER
    }

    # Merge server-type specific config (overrides top-level)
    worker_config.update({
        k: v
        for k, v in server_type_config.items() if k not in EXCLUDE_FROM_WORKER
    })

    # Convert top-level free_gpu_memory_fraction into kv_cache_config
    if 'free_gpu_memory_fraction' in worker_config:
        frac = worker_config.pop('free_gpu_memory_fraction')
        if 'kv_cache_config' not in worker_config:
            worker_config['kv_cache_config'] = {}
        worker_config['kv_cache_config'].setdefault('free_gpu_memory_fraction',
                                                    frac)

    # Add service discovery config
    worker_config['disagg_cluster'] = disagg_cluster

    return worker_config


def get_test_config(test_desc, example_dir, test_root):
    """Get config file path for a test description."""
    test_configs_root = f"{test_root}/test_configs"
    config_map = {
        "2_ranks_diff_max_tokens":
        f"{test_configs_root}/disagg_config_diff_max_tokens.yaml",
        "2_ranks":
        f"{test_configs_root}/disagg_config.yaml",
        "gen_only":
        f"{test_configs_root}/disagg_config_gen_only.yaml",
        "gen_only_bs1":
        f"{test_configs_root}/disagg_config_gen_only_bs1.yaml",
        "gen_only_insufficient_kv":
        f"{test_configs_root}/disagg_config_gen_only_insufficient_kv.yaml",
        "kv_cache_aware":
        f"{test_configs_root}/disagg_config_gen_only_kv_cache_aware.yaml",
        "round_robin":
        f"{test_configs_root}/disagg_config_round_robin.yaml",
        "load_balancing":
        f"{test_configs_root}/disagg_config_load_balancing.yaml",
        "conversation":
        f"{test_configs_root}/disagg_config_conversation.yaml",
        "multi_orchestrator":
        f"{test_configs_root}/disagg_config_multi_orchestrator.yaml",
        "4_ranks":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp1.yaml",
        "cuda_graph":
        f"{test_configs_root}/disagg_config_cuda_graph_padding.yaml",
        "mixed":
        f"{test_configs_root}/disagg_config_mixed.yaml",
        "overlap":
        f"{test_configs_root}/disagg_config_overlap.yaml",
        "overlap_gen_first":
        f"{test_configs_root}/disagg_config_overlap_gen_first.yaml",
        "overlap_gen_first_pp4":
        f"{test_configs_root}/disagg_config_overlap_gen_first_pp4.yaml",
        "overlap_transceiver_runtime_python":
        f"{test_configs_root}/disagg_config_overlap_transceiver_runtime_python.yaml",
        "overlap_transceiver_runtime_python_bounce":
        f"{test_configs_root}/disagg_config_overlap_transceiver_runtime_python_bounce.yaml",
        "tool_calls":
        f"{test_configs_root}/disagg_config_overlap.yaml",
        "perf_metrics":
        f"{test_configs_root}/disagg_config_metrics.yaml",
        "load_balance":
        f"{test_configs_root}/disagg_config_load_balance.yaml",
        "cache_aware_balance":
        f"{test_configs_root}/disagg_config_cache_aware_balance.yaml",
        "conditional":
        f"{test_configs_root}/disagg_config_conditional.yaml",
        "ngram":
        f"{test_configs_root}/disagg_config_ngram.yaml",
        "sa":
        f"{test_configs_root}/disagg_config_sa.yaml",
        "ctxpp2_genpp2":
        f"{test_configs_root}/disagg_config_ctxpp2_genpp2.yaml",
        "ctxtp2_genpp2":
        f"{test_configs_root}/disagg_config_ctxtp2_genpp2.yaml",
        "ctxpp2_gentp2":
        f"{test_configs_root}/disagg_config_ctxpp2_gentp2.yaml",
        "ctxtp2pp2_gentp2pp2":
        f"{test_configs_root}/disagg_config_ctxtp2pp2_gentp2pp2.yaml",
        "ctxpp4_genpp4":
        f"{test_configs_root}/disagg_config_ctxpp4_genpp4.yaml",
        "ctxpp4_gentp4":
        f"{test_configs_root}/disagg_config_ctxpp4_gentp4.yaml",
        "deepseek_v3_lite_fp8_nixl":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_nixl.yaml",
        "deepseek_v3_lite_fp8_tp1":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp1_deepseek_v3_lite.yaml",
        "deepseek_v3_lite_fp8_tp1_mtp":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp1_deepseek_v3_lite_one_mtp.yaml",
        "deepseek_v3_lite_fp8_attention_dp":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp.yaml",
        "deepseek_v3_lite_fp8_attention_dp_gen_only":
        f"{test_configs_root}/disagg_config_gentp2_deepseek_v3_lite_attention_dp_gen_only.yaml",
        "deepseek_v3_lite_fp_8_attention_dp_overlap":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp_overlap.yaml",
        "deepseek_v3_lite_fp8_attention_dp_overlap_cuda_graph":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp_overlap_cuda_graph.yaml",
        "deepseek_v3_lite_fp8_overlap_cuda_graph":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_overlap_cuda_graph.yaml",
        "deepseek_v3_lite_fp8_attention_dp_one":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp_one.yaml",
        "deepseek_v3_lite_fp8_attention_dp_one_mtp":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_deepseek_v3_lite_attention_dp_one_mtp.yaml",
        "deepseek_v3_lite_fp8_tp1_attention_dp_overlap_one_mtp":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp1_deepseek_v3_lite_one_mtp_attention_dp_overlap.yaml",
        "deepseek_v3_lite_bf16_cache_aware_balance":
        f"{test_configs_root}/disagg_config_cache_aware_balance_deepseek_v3.yaml",
        "deepseek_v3_lite_bf16_conditional":
        f"{test_configs_root}/disagg_config_conditional_deepseek_v3.yaml",
        "deepseek_v3_lite_bf16_conditional_v2":
        f"{test_configs_root}/disagg_config_conditional_deepseek_v3_v2.yaml",
        "deepseek_v3_lite_fp8_tp1_two_mtp":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp1_deepseek_v3_lite_two_mtp.yaml",
        "deepseek_v3_lite_fp8_ctxpp2_gentp2_one_mtp":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp1_deepseek_v3_lite_one_mtp_ctxpp2_gentp2.yaml",
        "deepseek_v3_lite_fp8_ctxtp2ep2pp2_gentp4_one_mtp_block_reuse":
        f"{test_configs_root}/disagg_config_ctxtp2ep2pp2_gentp4_deepseek_v3_lite_one_mtp_block_reuse.yaml",
        "deepseek_v3_lite_fp8_ctxtp2ep2pp2_gentp4_one_mtp_block_reuse_chunked":
        f"{test_configs_root}/disagg_config_ctxtp2ep2pp2_gentp4_deepseek_v3_lite_one_mtp_block_reuse_chunked.yaml",
        "deepseek_v3_lite_bf16_empty_batch":
        f"{test_configs_root}/disagg_config_deepseek_v3_lite_empty_batch.yaml",
        "llama4_kv_cache_overflow":
        f"{test_configs_root}/disagg_config_llama4_kv_cache_overflow.yaml",
        "deepseek_v3_lite_bf16_tllm_gen_helix":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp1cp2_deepseek_v3_lite_bf16_tllm_gen.yaml",
        "deepseek_r1_v2_fp4_stress":
        f"{test_configs_root}/disagg_config_ctxtp4_gentp4_deepseek_r1_v2_fp4_tllm.yaml",
        "deepseek_r1_v2_fp4_mtp_stress":
        f"{test_configs_root}/disagg_config_ctxtp4_gentp4_deepseek_r1_v2_fp4_tllm_mtp.yaml",
        "gpt_oss_120b_trtllm_stress":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_gptoss_tllm.yaml",
        "gpt_oss_120b_eagle_triton_stress":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_gptoss_eagle_triton.yaml",
        "gpt_oss_120b_eagle_trtllm_stress":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_gptoss_eagle_trtllm.yaml",
        "gpt_oss_120b_triton_stress":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_gptoss_triton.yaml",
        "qwen3_5_4b_fp8_stress":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp1_qwen3_5_4b_fp8_tllm.yaml",
        "glm5_nvfp4_tp4_ep4_dp_stress":
        f"{test_configs_root}/disagg_config_ctxtp4ep4_gentp4ep4_glm5_nvfp4_dp_tllm.yaml",
        "qwen3_32b_fp8_stress":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp4_qwen3_32b_fp8.yaml",
        "req120-conc64-qwen3_32b_fp8_mixed_stress":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp4_qwen3_32b_fp8.yaml",
        "req10k-conc512-qwen3_32b_fp8_mixed_stress":
        f"{test_configs_root}/disagg_config_ctxtp1_gentp4_qwen3_32b_fp8.yaml",
        "gpt_oss_120b_harmony":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_gptoss_tllm.yaml",
        "gpt_oss_20b_kv_cache_aware":
        f"{test_configs_root}/disagg_config_cache_reuse.yaml",
        "cancel_stress_test":
        f"{test_configs_root}/disagg_config_cancel_stress_test.yaml",
        "qwen3_8b":
        f"{test_configs_root}/disagg_config_ctxtp2_gentp2_qwen3_8b.yaml",
        "mamba_conc_greater_than_mbs":
        f"{test_configs_root}/disagg_config_mamba_conc_greater_than_mbs.yaml",
        "mamba_bs1_concurrency2":
        f"{test_configs_root}/disagg_config_mamba_bs1_concurrency2.yaml",
    }

    if test_desc not in config_map:
        raise ValueError(f"Invalid test description: {test_desc}, "
                         f"valid descriptions are: {config_map.keys()}")

    return config_map[test_desc]


def setup_model_symlink(llm_venv, model_root, dest_subpath):
    """Create symlink for model in test working directory.

    Args:
        llm_venv: Virtual environment object with get_working_directory()
        model_root: Source model directory path
        dest_subpath: Destination subdirectory (relative to working dir)
    """
    dst = f"{llm_venv.get_working_directory()}/{dest_subpath}"
    if not os.path.islink(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(model_root, dst, target_is_directory=True)


ClientTestSet = namedtuple('ClientTestSet', [
    'completion', 'completion_streaming', 'chat', 'chat_streaming',
    'verify_completion', 'verify_streaming_completion', 'verify_chat',
    'verify_streaming_chat'
])


def get_client_test_set(test_desc):
    """Get the set of client tests to run for a given test description."""
    if test_desc == "tool_calls":
        return ClientTestSet(completion=False,
                             completion_streaming=False,
                             chat=True,
                             chat_streaming=False,
                             verify_completion=False,
                             verify_streaming_completion=False,
                             verify_chat=False,
                             verify_streaming_chat=False)
    if test_desc == "gpt_oss_20b_kv_cache_aware":
        return ClientTestSet(completion=False,
                             completion_streaming=False,
                             chat=True,
                             chat_streaming=False,
                             verify_completion=False,
                             verify_streaming_completion=False,
                             verify_chat=False,
                             verify_streaming_chat=False)
    if test_desc == "gpt_oss_120b_harmony":
        return ClientTestSet(completion=True,
                             completion_streaming=True,
                             chat=True,
                             chat_streaming=True,
                             verify_completion=True,
                             verify_streaming_completion=True,
                             verify_chat=False,
                             verify_streaming_chat=False)
    if test_desc.startswith("overlap"):
        return ClientTestSet(completion=True,
                             completion_streaming=True,
                             chat=True,
                             chat_streaming=True,
                             verify_completion=True,
                             verify_streaming_completion=True,
                             verify_chat=True,
                             verify_streaming_chat=False)
    return ClientTestSet(completion=True,
                         completion_streaming=True,
                         chat=False,
                         chat_streaming=False,
                         verify_completion=True,
                         verify_streaming_completion=True,
                         verify_chat=False,
                         verify_streaming_chat=False)


def run_client_tests(example_dir,
                     config_file,
                     test_desc,
                     num_iters,
                     env,
                     server_start_timeout,
                     prompt_file,
                     extra_endpoints_test,
                     server_url,
                     workers_proc,
                     server_proc,
                     client_output_dir,
                     use_ray=False,
                     client_test_set=None):
    """Run client tests against the disaggregated server.

    Client outputs go to client_output_dir, not to the cwd: concurrent QA jobs
    run from one shared checkout and can overwrite each other's files there.
    """
    if client_test_set is None:
        client_test_set = get_client_test_set(test_desc)

    def output_path(file_name):
        return os.path.join(client_output_dir, file_name)

    client_dir = f"{example_dir}/clients"
    for _ in range(num_iters):
        client_cmd = [
            'python3', f'{client_dir}/disagg_client.py', '-c', f'{config_file}',
            '-p', f'{client_dir}/{prompt_file}', '--ignore-eos',
            '--server-start-timeout',
            str(server_start_timeout)
        ]
        if prompt_file.startswith("long_"):
            # Use max_tokens 4 for long prompts to reduce test time
            client_cmd.extend(['--max-tokens', '4'])

        # Prepare poll processes
        worker_processes = []
        if use_ray:
            for proc in workers_proc:
                # Ray passes context managers, SD passes raw Popen objects
                if hasattr(proc, '__enter__'):
                    worker_processes.append(proc.__enter__())
                else:
                    worker_processes.append(proc)
        else:
            worker_processes = [workers_proc]

        poll_procs = worker_processes + [server_proc]

        # Run completion test (non-streaming)
        if client_test_set.completion:
            completion_output = output_path('output.json')
            completion_client_cmd = client_cmd + ['-o', completion_output]
            check_call(completion_client_cmd, env=env, poll_procs=poll_procs)

        # Streaming client run
        if client_test_set.completion_streaming:
            streaming_output = output_path('output_streaming.json')
            streaming_client_cmd = client_cmd + [
                '--streaming', '-o', streaming_output
            ]
            check_call(streaming_client_cmd, env=env, poll_procs=poll_procs)

        # Run chat completion test
        if client_test_set.chat:
            chat_file_name = 'output_tool_calls.json' if test_desc == "tool_calls" else 'output_chat.json'
            chat_output = output_path(chat_file_name)
            chat_client_cmd = client_cmd + ['-e', 'chat', '-o', chat_output]
            check_call(chat_client_cmd, env=env, poll_procs=poll_procs)

        # Run streaming chat completion test
        if client_test_set.chat_streaming:
            streaming_chat_output = output_path('output_streaming_chat.json')
            streaming_chat_client_cmd = client_cmd + [
                '-e', 'chat', '--streaming', '-o', streaming_chat_output
            ]
            check_call(streaming_chat_client_cmd,
                       env=env,
                       poll_procs=poll_procs)

        # Skip output verification for long prompts or tool call tests
        if prompt_file.startswith(
                "long_") or prompt_file == "tool_call_prompts.json":
            continue

        if extra_endpoints_test is not None:
            extra_endpoints_test(server_url)

        # Verify outputs
        not_expected_strings = ["Berlin Berlin"]

        output_files = []
        if client_test_set.completion and client_test_set.verify_completion:
            output_files.append('output.json')
        if client_test_set.completion_streaming and client_test_set.verify_streaming_completion:
            output_files.append('output_streaming.json')
        if client_test_set.chat and client_test_set.verify_chat:
            # Streaming chat completion output not verified due to known bug
            output_files.append('output_chat.json')
        if client_test_set.chat_streaming and client_test_set.verify_streaming_chat:
            output_files.append('output_streaming_chat.json')

        if test_desc.endswith("gen_only") or test_desc.startswith("gen_only"):
            continue

        for output_file in output_files:
            with open(output_path(output_file), 'r') as f:
                content = f.read()
                if ("deepseek_v3_lite" in test_desc
                        or "qwen3_32b_fp8" in test_desc
                        or output_file == "output_chat.json"):
                    # Different models (and endpoints) phrase the continuation
                    # of the raw asyncio prompt differently, and repeated
                    # attempts to pin down the exact wording have proven
                    # fragile across CI runs: e.g. qwen3_32b_fp8's near-tied
                    # greedy tokens flip with the GPU type and with the ctx/gen
                    # TP sizes (https://nvbugs/6770977). Match
                    # case-insensitively on the prompt's own keywords instead
                    # of an exact phrase.
                    lowered_content = content.lower()
                    assert "berlin" in lowered_content, (
                        f"Expected 'Berlin' not found in {output_file}")
                    assert "asyncio" in lowered_content, (
                        f"Expected 'asyncio' not found in {output_file}")
                    for not_expected_string in not_expected_strings:
                        assert not_expected_string not in content, (
                            f"Unexpected string '{not_expected_string}' found in {output_file}"
                        )
                    continue
                elif "gpt_oss_120b" in test_desc:
                    expected_strings = [
                        "The capital of Germany is Berlin",
                        "Using `asyncio` in Python"
                    ]
                else:
                    # Qwen3-0.6B (migrated from TinyLlama onto this default
                    # path) answers the raw asyncio prompt with a
                    # reasoning-style continuation instead of repeating it
                    # verbatim; accept its actual phrasing alongside the
                    # original expectation.
                    expected_strings = [
                        "The capital of Germany is Berlin",
                        [
                            "Asyncio is a Python library",
                            "advantages of using asyncio",
                        ],
                    ]
                for expected_string in expected_strings:
                    if isinstance(expected_string, list):
                        # At least one of the strings in the list should be found in the content
                        assert any(
                            string in content for string in expected_string
                        ), f"None of the strings in {expected_string} found in {output_file}"
                    else:
                        assert expected_string in content, f"Expected string '{expected_string}' not found in {output_file}"
                for not_expected_string in not_expected_strings:
                    assert not_expected_string not in content, f"Unexpected string '{not_expected_string}' found in {output_file}"


def verify_usage_with_cache_reuse(server_url: str, model: str):
    """Verify repeated requests report context-side usage after cache reuse."""
    prompt = "Explain why a repeated disaggregated request should reuse cached KV blocks."
    max_tokens = 4
    timeout = aiohttp.ClientTimeout(total=120)

    async def send_request(session: aiohttp.ClientSession, endpoint: str):
        if endpoint == "completions":
            payload = {
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
            }
        else:
            payload = {
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": prompt,
                }],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
            }

        async with session.post(f"{server_url}/v1/{endpoint}",
                                json=payload,
                                timeout=timeout) as resp:
            assert resp.status == 200, \
                f"{endpoint} request failed with {resp.status}: {await resp.text()}"
            return await resp.json()

    def validate_usage(endpoint: str, first_response: dict[str, Any],
                       second_response: dict[str, Any]):
        first_usage = first_response.get("usage")
        second_usage = second_response.get("usage")
        print(f"[usage_check] {endpoint} first_usage={first_usage}")
        print(f"[usage_check] {endpoint} second_usage={second_usage}")
        assert first_usage is not None, f"{endpoint} first response missing usage"
        assert second_usage is not None, f"{endpoint} second response missing usage"
        assert second_usage["prompt_tokens"] == first_usage["prompt_tokens"], \
            (f"{endpoint} prompt_tokens mismatch: second={second_usage['prompt_tokens']} "
             f"!= first={first_usage['prompt_tokens']}")
        assert second_usage["completion_tokens"] == max_tokens, \
            (f"{endpoint} completion_tokens mismatch: "
             f"got={second_usage['completion_tokens']} expected={max_tokens}")
        assert second_usage["total_tokens"] == (
            second_usage["prompt_tokens"] + second_usage["completion_tokens"]), \
            (f"{endpoint} total_tokens mismatch: "
             f"got={second_usage['total_tokens']} expected="
             f"{second_usage['prompt_tokens'] + second_usage['completion_tokens']}")

        prompt_tokens_details = second_usage.get("prompt_tokens_details")
        assert prompt_tokens_details is not None, \
            f"{endpoint} second response missing prompt_tokens_details"
        print(
            f"[usage_check] {endpoint} prompt_tokens_details={prompt_tokens_details}"
        )
        assert prompt_tokens_details["cached_tokens"] == (
            second_usage["prompt_tokens"] - 1), \
            (f"{endpoint} cached_tokens mismatch: "
             f"got={prompt_tokens_details['cached_tokens']} "
             f"expected={second_usage['prompt_tokens'] - 1}")

    async def check_usage():
        async with aiohttp.ClientSession() as session:
            for endpoint in ("completions", "chat/completions"):
                first_response = await send_request(session, endpoint)
                second_response = await send_request(session, endpoint)
                validate_usage(endpoint, first_response, second_response)

    asyncio.run(check_usage())


# TODO: add test for disaggregated server prometheus metrics
def fetch_prometheus_metrics(server_url: str):
    import requests
    response = requests.get(f"{server_url}/prometheus/metrics", timeout=10)
    assert response.status_code == 200
    return response.text


def setup_disagg_cluster(
    config_file: str,
    model_name: str | None = None,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    server_start_timeout: int | None = None,
    schedule_style: str | None = None,
    save_log: bool = False,
    startup_callback=None,
    startup_tick: int = 30,
    perf_metrics_output_dir: str | None = None,
    disagg_cluster_overrides: dict[str, Any] | None = None,
    ctx_env: dict[str, str] | None = None,
    gen_env: dict[str, str] | None = None,
    share_gpu: bool = False,
    config_overrides: dict[str, Any] | None = None,
    log_output_dir: str | None = None,
    share_jit_builds: bool = False,
) -> tuple[dict[str, Any], list[ProcessWrapper], list[ProcessWrapper],
           ProcessWrapper, int, str]:
    """Load config, launch the workers and the disagg server, wait for ready.

    Args:
        config_file: Path to disaggregated server config YAML
        model_name: Model path override (defaults to config's 'model' field)
        env: Environment variables to pass to subprocess (workers and disagg server)
        server_start_timeout: Timeout in seconds for server to become ready;
            None picks one from the config (see resolve_server_start_timeout)
        schedule_style: Disagg schedule style ('context_first' or 'generation_first')
        disagg_cluster_overrides: Entries merged over
            get_default_disagg_cluster_config(), e.g. PRODUCTION_CLUSTER_TIMINGS
            for stress runs (cluster_uri/minimal_instances are still derived below)
        config_overrides: Entries merged into the config (a dict value is merged into the
            section), e.g. {"model": "m", "context_servers": {"router": {"type": "kv_cache_aware"}}}
        save_log: Redirect each worker's and the server's output to a file in
            work_dir instead of the inherited stdout
        log_output_dir: With save_log, directory the logs are copied to if
            startup fails (CI's --output-dir, so they get uploaded)
        share_jit_builds: Give the workers one TLLM_JIT_SHARE_DIR in work_dir,
            so a kernel that every server's warmup tunes is built once instead
            of concurrently in each process

    Returns:
        tuple: (config, ctx_workers, gen_workers, disagg_server, server_port, work_dir),
        where server_port is the port the disagg server bound
    """
    ctx_env = (ctx_env or env or os.environ).copy()
    gen_env = (gen_env or env or os.environ).copy()
    for worker_env in (ctx_env, gen_env):
        apply_pre_hopper_nccl_workaround(worker_env)

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    for key, value in (config_overrides or {}).items():
        if isinstance(value, dict):
            config.setdefault(key, {}).update(value)
        else:
            config[key] = value
    server_start_timeout = resolve_server_start_timeout(config,
                                                        server_start_timeout)

    if perf_metrics_output_dir is not None:
        config["perf_metrics_output_dir"] = perf_metrics_output_dir
        for servers in ("context_servers", "generation_servers"):
            config.setdefault(
                servers,
                {})["perf_metrics_output_dir"] = perf_metrics_output_dir

    speculative_config = config.get("speculative_config")
    if isinstance(speculative_config, dict):
        speculative_model = speculative_config.get("speculative_model")
        if speculative_model:
            speculative_config["speculative_model"] = resolve_llm_model_path(
                speculative_model)

    disagg_cluster = get_default_disagg_cluster_config()
    if disagg_cluster_overrides:
        disagg_cluster.update(disagg_cluster_overrides)
    server_host = config.get("hostname", "localhost")
    if save_log:
        log_base = os.path.join(cwd or ".", "disagg-logs")
        os.makedirs(log_base, exist_ok=True)
        work_dir = tempfile.mkdtemp(dir=log_base)
    else:
        work_dir = tempfile.mkdtemp()
    logger.info(f"Disagg cluster work_dir (worker logs): {work_dir}")
    ctx_worker_env = ctx_env or env
    gen_worker_env = gen_env or env
    if share_jit_builds:
        jit_share = {"TLLM_JIT_SHARE_DIR": os.path.join(work_dir, "jit_share")}
        ctx_worker_env = {**(ctx_worker_env or os.environ), **jit_share}
        gen_worker_env = {**(gen_worker_env or os.environ), **jit_share}
    server_env = env
    report_addr = None
    if config.get("num_workers", 1) > 1:
        # trtllm-serve rejects port 0 for a fleet, whose frontends share one
        # public port, so that port and the coordinator's are picked here.
        server_port = get_free_port()
        coordinator_port = get_free_port()
        while coordinator_port == server_port:
            coordinator_port = get_free_port()
        disagg_cluster[
            "cluster_uri"] = f"http://{server_host}:{coordinator_port}"
        server_env = (env or os.environ).copy()
        server_env["TRTLLM_DISAGG_COORDINATOR_PORT"] = str(coordinator_port)
    else:
        # The server binds a kernel-assigned port and writes it to report_addr,
        # so no other process can take the port between choosing and binding
        # it. The server hosts the cluster storage on its own port and never
        # reads the port in its copy of cluster_uri; the workers get the
        # reported address.
        server_port = 0
        report_addr = os.path.join(work_dir, "disagg_server.addr")
        disagg_cluster["cluster_uri"] = f"http://{server_host}:0"

    # Auto-deduce minimal_instances from num_instances
    ctx_servers = config.get("context_servers", {})
    gen_servers = config.get("generation_servers", {})
    num_ctx_instances = ctx_servers.get("num_instances", 1)
    num_gen_instances = gen_servers.get("num_instances", 1)
    disagg_cluster["minimal_instances"] = {
        "context_servers": num_ctx_instances,
        "generation_servers": num_gen_instances
    }

    # Calculate GPUs per worker instance: tp * pp * cp
    gpus_per_ctx = (ctx_servers.get("tensor_parallel_size", 1) *
                    ctx_servers.get("pipeline_parallel_size", 1) *
                    ctx_servers.get("context_parallel_size", 1))
    gpus_per_gen = (gen_servers.get("tensor_parallel_size", 1) *
                    gen_servers.get("pipeline_parallel_size", 1) *
                    gen_servers.get("context_parallel_size", 1))

    internal_request_auth_key = config.get(
        "internal_request_auth_key") or secrets.token_hex(32)

    cluster_start = time.perf_counter()
    print("[startup] cluster_launch_to_ready: start", flush=True)

    model = model_name or config.get("model")
    if model:
        model = resolve_llm_model_path(model)
    ctx_workers = []
    gen_workers = []
    disagg_server = None
    next_device = 0

    import torch
    num_gpus = torch.cuda.device_count()

    try:
        ctx_worker_config = build_worker_config(config, ctx_servers,
                                                disagg_cluster)
        gen_worker_config = build_worker_config(config, gen_servers,
                                                disagg_cluster)
        server_config = {
            "hostname":
            server_host,
            "port":
            server_port,
            "num_workers":
            config.get("num_workers", 1),
            "disagg_cluster":
            disagg_cluster,
            "context_servers": {
                "router": ctx_servers.get("router", {})
            },
            "generation_servers": {
                "router": gen_servers.get("router", {})
            },
            "conditional_disagg_config":
            config.get("conditional_disagg_config", None),
            "perf_metrics_max_requests":
            config.get("perf_metrics_max_requests", 0),
            "perf_metrics_output_dir":
            config.get("perf_metrics_output_dir", None),
            "return_perf_metrics":
            config.get("return_perf_metrics", False),
            "internal_request_auth_key":
            internal_request_auth_key,
        }
        if schedule_style:
            server_config["schedule_style"] = schedule_style
        server_launch_kwargs = dict(save_log=save_log, env=server_env, cwd=cwd)
        if report_addr is not None:
            # The workers register with the server, so a server on a
            # kernel-assigned port starts first and they get the port it
            # reports.
            disagg_server = run_disagg_server(server_config,
                                              work_dir,
                                              server_port,
                                              report_addr=report_addr,
                                              **server_launch_kwargs)
            _, server_port = wait_for_reported_addr(report_addr,
                                                    server_start_timeout,
                                                    disagg_server.process)
            disagg_server.port = server_port
            disagg_cluster = dict(
                disagg_cluster,
                cluster_uri=f"http://{server_host}:{server_port}")

        # Build worker configs and launch workers
        # The server may have selected its port above.
        ctx_worker_config["disagg_cluster"] = disagg_cluster
        gen_worker_config["disagg_cluster"] = disagg_cluster
        ctx_worker_config[
            "internal_request_auth_key"] = internal_request_auth_key
        gen_worker_config[
            "internal_request_auth_key"] = internal_request_auth_key

        for i in range(num_ctx_instances):
            device_ids = ",".join(
                str(d) for d in dict.fromkeys((next_device + j) % num_gpus
                                              for j in range(gpus_per_ctx)))
            w = run_ctx_worker(model,
                               ctx_worker_config,
                               work_dir,
                               port=0,
                               device=device_ids,
                               env=ctx_worker_env,
                               save_log=save_log,
                               worker_index=i)
            ctx_workers.append(w)
            log_suffix = f", logging to {w.log_path}" if w.log_path else ""
            print(
                f"Launching ctx worker {i + 1}/{num_ctx_instances} on device {device_ids}, pid={w.process.pid}{log_suffix}"
            )
            next_device += gpus_per_ctx

        if share_gpu:
            next_device = 0
        for i in range(num_gen_instances):
            device_ids = ",".join(
                str(d) for d in dict.fromkeys((next_device + j) % num_gpus
                                              for j in range(gpus_per_gen)))
            w = run_gen_worker(model,
                               gen_worker_config,
                               work_dir,
                               port=0,
                               device=device_ids,
                               env=gen_worker_env,
                               save_log=save_log,
                               worker_index=i)
            gen_workers.append(w)
            log_suffix = f", logging to {w.log_path}" if w.log_path else ""
            print(
                f"Launching gen worker {i + 1}/{num_gen_instances} on device {device_ids}, pid={w.process.pid}{log_suffix}"
            )
            next_device += gpus_per_gen

        if disagg_server is None:
            # A fleet's public and coordinator ports are picked above, so its
            # server starts after the workers.
            disagg_server = run_disagg_server(server_config, work_dir,
                                              server_port,
                                              **server_launch_kwargs)

        all_workers = ctx_workers + gen_workers

        async def _wait_with_ticker():
            start = time.monotonic()
            last_tick = start

            async def _tick():
                nonlocal last_tick
                last_worker_count = 0
                last_status_log = start

                while True:
                    await asyncio.sleep(1)
                    now = time.monotonic()
                    if startup_callback and now - last_tick >= startup_tick:
                        startup_callback(now - start)
                        last_tick = now

                    if now - last_status_log >= 10:
                        elapsed = int(now - start)
                        remaining = int(server_start_timeout - elapsed)
                        print(
                            f"[startup] {elapsed}s elapsed, "
                            f"{max(remaining, 0)}s left until timeout "
                            f"(timeout={server_start_timeout}s, "
                            f"workers registered: {last_worker_count}/"
                            f"{num_ctx_instances + num_gen_instances})",
                            flush=True,
                        )
                        last_status_log = now

                    # Detect workers that have exited (crash/OOM).
                    dead = [
                        w for w in all_workers if w.process.poll() is not None
                    ]
                    if dead:
                        details = ", ".join(
                            f"{w.log_path or 'unknown'} (rc={w.process.poll()})"
                            for w in dead)
                        raise RuntimeError(
                            f"{len(dead)} worker(s) exited during startup: "
                            f"{details}")

                    # Track worker registration count for the status log.
                    try:
                        timeout = aiohttp.ClientTimeout(total=2)
                        async with aiohttp.ClientSession(
                                timeout=timeout) as session:
                            async with session.get(
                                    f"http://localhost:{server_port}/cluster_info"
                            ) as info_resp:
                                if info_resp.status == 200:
                                    workers = (await info_resp.json()).get(
                                        "current_workers", {})
                                    count = (len(
                                        workers.get("context_servers", [])) +
                                             len(
                                                 workers.get(
                                                     "generation_servers", [])))
                                    if count > last_worker_count:
                                        last_worker_count = count
                    except (aiohttp.ClientError, asyncio.TimeoutError):
                        pass

            # Run the readiness poller and the watchdog concurrently.
            # asyncio.wait(FIRST_COMPLETED) means whichever finishes first
            # (success or exception) immediately cancels the other, so a dead
            # worker detected by _tick() doesn't leave wait_for_disagg_server_ready
            # polling silently for up to server_start_timeout seconds.
            ready_task = asyncio.create_task(
                wait_for_disagg_server_ready(server_port,
                                             timeout=server_start_timeout))
            tick_task = asyncio.create_task(_tick())

            done, pending = await asyncio.wait(
                [ready_task, tick_task],
                return_when=asyncio.FIRST_COMPLETED,
            )

            for t in pending:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass

            # Re-raise the first exception. Prefer tick_task's message (it names
            # the dead worker); fall back to ready_task (timeout error).
            for t in [tick_task, ready_task]:
                if t in done and not t.cancelled() and t.exception(
                ) is not None:
                    raise t.exception()

        asyncio.run(_wait_with_ticker())
        print(
            f"[startup] cluster_launch_to_ready: done in {time.perf_counter() - cluster_start:.3f}s",
            flush=True)
    except BaseException:
        print(
            f"[startup] cluster_launch_to_ready: failed after {time.perf_counter() - cluster_start:.3f}s",
            flush=True)
        terminate(*ctx_workers, *gen_workers, disagg_server)
        if save_log:
            archive_process_logs(work_dir, log_output_dir)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)
        raise

    return config, ctx_workers, gen_workers, disagg_server, server_port, work_dir


def run_disaggregated_test(example_dir,
                           test_desc,
                           num_iters=5,
                           env=None,
                           prompt_file="prompts.json",
                           extra_endpoints_test=None,
                           model_path=None,
                           cwd=None,
                           disagg_schedule_style=None,
                           post_client_test=None,
                           assert_gen_log_contains=None,
                           perf_metrics_output_dir=None,
                           ctx_env=None,
                           gen_env=None,
                           share_gpu=False,
                           server_start_timeout=None,
                           assert_ctx_log_contains=None,
                           config_overrides=None,
                           share_jit_builds=False):
    """Run disaggregated test using service discovery instead of MPI.

    If assert_ctx_log_contains or assert_gen_log_contains is set (a substring or a tuple of them),
    worker logs are captured and, after the client tests, at least one worker of each specified
    role must log each substring (used to prove an intended code path actually engaged instead of
    silently falling back).
    """
    if mpi_disabled():
        pytest.skip(
            "https://nvbugs/5584607 Ray orchestrator is not supported with NIXL(DEFAULT) cache transceiver backend."
        )

    run_env = env.copy() if env else os.environ.copy()
    ctx_run_env = run_env.copy()
    if ctx_env:
        ctx_run_env.update(ctx_env)
    gen_run_env = run_env.copy()
    if gen_env:
        gen_run_env.update(gen_env)

    config_file = get_test_config(test_desc, example_dir,
                                  os.path.dirname(__file__))
    assert_worker_logs = (assert_ctx_log_contains is not None
                          or assert_gen_log_contains is not None)
    config, ctx_workers, gen_workers, disagg_server, server_port, work_dir = \
        setup_disagg_cluster(config_file, model_name=model_path, env=run_env, cwd=cwd,
                             server_start_timeout=server_start_timeout,
                             schedule_style=disagg_schedule_style,
                             save_log=assert_worker_logs,
                             perf_metrics_output_dir=perf_metrics_output_dir,
                             ctx_env=ctx_run_env, gen_env=gen_run_env,
                             share_gpu=share_gpu,
                             config_overrides=config_overrides,
                             share_jit_builds=share_jit_builds)

    server_host = config.get("hostname", "localhost")
    # The client gets the same budget as the readiness wait in
    # setup_disagg_cluster: both resolve it from this post-override config.
    server_start_timeout = resolve_server_start_timeout(config,
                                                        server_start_timeout)

    success = False
    try:
        server_url = f"http://{server_host}:{server_port}"

        # Create a temporary client config file with the correct server port
        client_config = config.copy()
        client_config["port"] = server_port
        client_config["hostname"] = server_host
        temp_fd, client_config_file = tempfile.mkstemp(suffix='.yaml',
                                                       dir=work_dir)
        with os.fdopen(temp_fd, 'w') as f:
            yaml.dump(client_config, f)

        # collect all worker processes for monitoring
        all_worker_procs = [w.process for w in ctx_workers
                            ] + [w.process for w in gen_workers]

        # run client tests
        run_client_tests(
            example_dir,
            client_config_file,
            test_desc,
            num_iters,
            run_env,
            server_start_timeout,  # timeout
            prompt_file,
            extra_endpoints_test,
            server_url,
            all_worker_procs,
            disagg_server.process,
            client_output_dir=work_dir,
            use_ray=True)
        if post_client_test is not None:
            post_client_test(server_url)
        for role, workers, markers in (
            ("context", ctx_workers, assert_ctx_log_contains),
            ("generation", gen_workers, assert_gen_log_contains),
        ):
            if markers is None:
                continue
            # Fail loudly if the marker is absent: the code path the test means to
            # exercise never ran and something else silently took its place.
            logs = []
            for w in workers:
                if w.log_path and os.path.exists(w.log_path):
                    with open(w.log_path, 'r', errors='replace') as f:
                        logs.append(f.read())
            for marker in ((markers, )
                           if isinstance(markers, str) else markers):
                assert any(marker in log for log in logs), (
                    f"expected marker {marker!r} in a {role}-worker log, "
                    f"but none of {len(logs)} log(s) contained it "
                    f"(the intended code path did not engage)")
        success = True
    finally:
        terminate(*ctx_workers, *gen_workers, disagg_server)
        # When the marker assertion is active the worker logs are file-based
        # (save_log=True). Preserve work_dir on the failure path so the first
        # failures on the newly enabled stages arrive with logs to read.
        if success or not assert_worker_logs:
            shutil.rmtree(work_dir, ignore_errors=True)


def test_disaggregated_diff_max_tokens(disaggregated_test_root,
                                       disaggregated_example_root, llm_venv):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "2_ranks_diff_max_tokens",
                           env=llm_venv._new_env,
                           prompt_file="long_prompts.json",
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_single_gpu(disaggregated_test_root,
                                  disaggregated_example_root, llm_venv):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    env = llm_venv._new_env.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    run_disaggregated_test(disaggregated_example_root,
                           "2_ranks",
                           env=env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def _verify_mamba_bs1_concurrency2(server_url: str) -> None:

    async def run() -> None:
        timeout = aiohttp.ClientTimeout(total=120)
        prompts = (
            "Write one sentence about disaggregated inference.",
            "Write one sentence about recurrent-state transfer.",
        )

        async def send(session: aiohttp.ClientSession, prompt: str) -> None:
            payload = {
                "model": MAMBA_BS1_CONCURRENCY2_MODEL,
                "prompt": prompt,
                "max_tokens": 16,
                "temperature": 0,
                "ignore_eos": True,
            }
            async with session.post(f"{server_url}/v1/completions",
                                    json=payload,
                                    timeout=timeout) as response:
                body = await response.json()
                assert response.status == 200, body
                assert body.get("choices"), body

        async with aiohttp.ClientSession() as session:
            await asyncio.gather(*(send(session, prompt) for prompt in prompts))

    asyncio.run(run())


@skip_pre_blackwell
@pytest.mark.timeout(900)
def test_disaggregated_mamba_bs1_concurrency2(disaggregated_example_root,
                                              llm_venv):
    model_path = f"{llm_models_root()}/{MAMBA_BS1_CONCURRENCY2_MODEL}"
    env = llm_venv._new_env.copy()
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../.."))
    env["LLM_ROOT"] = repo_root
    env["PYTHONPATH"] = os.pathsep.join(path for path in (repo_root,
                                                          env.get("PYTHONPATH"))
                                        if path)
    env.pop("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", None)
    env["TRTLLM_NIXL_NUM_THREADS"] = "1"
    worker_env = {"TRTLLM_DISAGG_BENCHMARK_GEN_ONLY": "1"}
    run_disaggregated_test(
        disaggregated_example_root,
        "mamba_bs1_concurrency2",
        num_iters=0,
        env=env,
        model_path=model_path,
        cwd=llm_venv.get_working_directory(),
        post_client_test=_verify_mamba_bs1_concurrency2,
        ctx_env=worker_env,
        gen_env=worker_env,
        share_gpu=True,
        server_start_timeout=600,
    )


def test_disaggregated_qwen3_multi_orchestrator(disaggregated_test_root,
                                                disaggregated_example_root,
                                                llm_venv):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    env = llm_venv._new_env.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    run_disaggregated_test(disaggregated_example_root,
                           "multi_orchestrator",
                           num_iters=1,
                           env=env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_benchmark_gen_only(disaggregated_test_root,
                                          disaggregated_example_root, llm_venv):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    env = llm_venv._new_env.copy()
    env['TRTLLM_DISAGG_BENCHMARK_GEN_ONLY'] = '1'
    run_disaggregated_test(disaggregated_example_root,
                           "gen_only",
                           env=env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.parametrize("router_type",
                         ["load_balancing", "kv_cache_aware", "conversation"])
def test_disaggregated_router(disaggregated_test_root,
                              disaggregated_example_root, llm_venv,
                              router_type):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           router_type,
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_benchmark_gen_only_insufficient_kv(
        disaggregated_test_root, disaggregated_example_root, llm_venv):
    """Test that gen-only benchmark mode raises an error when KV cache is too small to hold all benchmark requests, instead of hanging forever."""
    import openai

    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    env = llm_venv._new_env.copy()
    env['TRTLLM_DISAGG_BENCHMARK_GEN_ONLY'] = '1'
    env['TLLM_BENCHMARK_REQ_QUEUES_SIZE'] = '64'

    config_file = get_test_config("gen_only_insufficient_kv",
                                  disaggregated_example_root,
                                  os.path.dirname(__file__))
    config, ctx_workers, gen_workers, disagg_server, server_port, work_dir = \
        setup_disagg_cluster(config_file,
                             model_name=qwen_model_root,
                             env=env,
                             cwd=llm_venv.get_working_directory())

    try:
        client = openai.OpenAI(api_key="tensorrt_llm",
                               base_url=f"http://localhost:{server_port}/v1")

        # Send 64 concurrent requests to trigger the benchmark fill loop
        # and the insufficient KV cache error.
        import concurrent.futures

        def send_request():
            try:
                stream = client.completions.create(
                    model="Qwen3/Qwen3-0.6B",
                    prompt="What is the capital of Germany?",
                    max_tokens=10,
                    temperature=0.0,
                    stream=True)
                # Must iterate the stream to receive SSE error chunks
                chunks = []
                for chunk in stream:
                    chunks.append(chunk.choices[0].text)
                return "".join(chunks)
            except Exception as e:
                return e

        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
            futures = [pool.submit(send_request) for _ in range(64)]
            results = [f.result(timeout=120) for f in futures]

        errors = [r for r in results if isinstance(r, Exception)]
        # The executor's fail-fast message must reach a client; any other
        # exception (connection refused, worker crash) is a different failure.
        fail_fast_errors = [
            e for e in errors
            if "Insufficient KV cache for gen-only benchmark mode" in str(e)
        ]
        assert fail_fast_errors, \
            f"Expected the insufficient-KV fail-fast error, got: {errors!r}"
    finally:
        terminate(*ctx_workers, *gen_workers, disagg_server)
        shutil.rmtree(work_dir, ignore_errors=True)


@pytest.mark.skip_less_device(4)
def test_disaggregated_genbs1(disaggregated_test_root,
                              disaggregated_example_root, llm_venv):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    env = llm_venv._new_env.copy()
    env['TRTLLM_DISAGG_BENCHMARK_GEN_ONLY'] = '1'
    run_disaggregated_test(disaggregated_example_root,
                           "gen_only_bs1",
                           env=env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(2)
def test_disaggregated_multi_gpu(disaggregated_test_root,
                                 disaggregated_example_root, llm_venv):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "4_ranks",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_cuda_graph(disaggregated_test_root, llm_venv,
                                  disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "cuda_graph",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_mixed(disaggregated_test_root, llm_venv,
                             disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "mixed",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_overlap(disaggregated_test_root, llm_venv,
                               disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    def post_client_test(server_url: str):
        verify_usage_with_cache_reuse(server_url, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "overlap",
                           env=llm_venv._new_env,
                           post_client_test=post_client_test,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@skip_pre_hopper
@pytest.mark.parametrize("ctx_pp", [
    pytest.param(1, marks=pytest.mark.skip_less_device(2), id="ctx_pp1"),
    pytest.param(4, marks=pytest.mark.skip_less_device(8), id="ctx_pp4"),
])
def test_disaggregated_overlap_gen_first(disaggregated_test_root,
                                         disaggregated_example_root, llm_venv,
                                         ctx_pp):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    src_dst_dict = {
        qwen_model_root: f"{llm_venv.get_working_directory()}/Qwen3/Qwen3-0.6B",
    }
    for src, dst in src_dst_dict.items():
        if not os.path.islink(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst, target_is_directory=True)

    def post_client_test(server_url: str):
        verify_usage_with_cache_reuse(server_url, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(
        disaggregated_example_root,
        "overlap_gen_first" if ctx_pp == 1 else "overlap_gen_first_pp4",
        env=llm_venv._new_env,
        model_path=qwen_model_root,
        cwd=llm_venv.get_working_directory(),
        disagg_schedule_style="generation_first",
        post_client_test=post_client_test)


def test_disaggregated_overlap_transceiver_runtime_python(
        disaggregated_test_root, llm_venv, disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    env = llm_venv._new_env.copy()
    run_disaggregated_test(disaggregated_example_root,
                           "overlap_transceiver_runtime_python",
                           env=env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(4)
def test_disaggregated_context_first_bf16_ownership(
        disaggregated_test_root: str, llm_venv: Any,
        disaggregated_example_root: str) -> None:
    """Exercise serving activation and output through two real TP2 executors.

    Args:
        disaggregated_test_root: Fixture preparing the integration test assets.
        llm_venv: Runtime environment with the tested TRT-LLM installation.
        disaggregated_example_root: Existing disaggregated serving/client harness.

    This verifies activation and successful serving, not outstanding-DMA fencing
    or replacement after a fatal transfer. Native module tests cover retirement.
    """
    model_root = resolve_llm_model_path("Qwen3/Qwen3-0.6B")
    setup_model_symlink(llm_venv, model_root, "Qwen3/Qwen3-0.6B")
    env = llm_venv._new_env.copy()
    env.update({
        "TRTLLM_ENABLE_KV_TRANSFER_LIFECYCLE_ENFORCEMENT": "1",
        "TRTLLM_DISAGG_NO_RETRY": "1",
        "TRTLLM_USE_PY_NIXL_KVCACHE": "0",
        "TRTLLM_NIXL_KVCACHE_BACKEND": "UCX",
        "TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP": "0",
        "TRTLLM_DISAGG_LAYERWISE": "0",
        "TRTLLM_ENABLE_FP4_MLA_KV_OWNERSHIP_BRIDGE": "0",
    })
    worker_config = {
        "dtype": "bfloat16",
        "tensor_parallel_size": 2,
        "pipeline_parallel_size": 1,
        "context_parallel_size": 1,
        "enable_attention_dp": False,
        "kv_cache_config": {
            "use_kv_cache_manager_v2": True,
            "free_gpu_memory_fraction": 0.2,
            "enable_partial_reuse": False,
        },
        "cache_transceiver_config": {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
            "kv_transfer_timeout_ms": 60000,
            "kv_cache_bounce_size_mb": 0,
            "agent_bounce_buffer_enable": False,
            "enable_pipelined_transfer": False,
        },
    }
    run_disaggregated_test(
        disaggregated_example_root,
        "overlap_transceiver_runtime_python",
        env=env,
        model_path=model_root,
        cwd=llm_venv.get_working_directory(),
        disagg_schedule_style="context_first",
        config_overrides={
            "context_servers": worker_config,
            "generation_servers": worker_config,
        },
        assert_ctx_log_contains="Context-first BF16 KV ownership ENABLED",
        assert_gen_log_contains="Context-first BF16 KV ownership ENABLED")


# Exercises the disaggregated KV-cache transfer path with the Python cache transceiver runtime
# while the KV-cache pool itself is allocated from fabric (MNNVL) VMM memory via
# TRTLLM_KVCACHE_POOL_USE_FABRIC_MEMORY=1. Restricted to GB200/GB300 since those are the only
# platforms with MNNVL fabric-memory support; on other devices the env var would silently fall
# back to a non-fabric allocation, which would defeat the purpose of this test.
@pytest.mark.skip_device_not_contain(["GB200", "GB300"])
def test_disaggregated_overlap_transceiver_runtime_python_fabric_memory(
        disaggregated_test_root, llm_venv, disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    env = llm_venv._new_env.copy()
    env["TRTLLM_KVCACHE_POOL_USE_FABRIC_MEMORY"] = "1"
    run_disaggregated_test(disaggregated_example_root,
                           "overlap_transceiver_runtime_python",
                           env=env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_device_not_contain(["GB200", "GB300"])
def test_disaggregated_overlap_transceiver_runtime_python_bounce(
        disaggregated_test_root, llm_venv, disaggregated_example_root):
    """Verify output correctness and C++ agent bounce engagement on fabric-capable GPUs."""
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    env = llm_venv._new_env.copy()
    env["TRTLLM_USE_PY_NIXL_KVCACHE"] = "0"
    run_disaggregated_test(
        disaggregated_example_root,
        "overlap_transceiver_runtime_python_bounce",
        env=env,
        model_path=qwen_model_root,
        cwd=llm_venv.get_working_directory(),
        ctx_env={"TLLM_LOG_LEVEL_BY_MODULE": "debug:executor"},
        assert_ctx_log_contains="bounce path engaged for write")


def test_disaggregated_perf_metrics(disaggregated_test_root, llm_venv,
                                    disaggregated_example_root, tmp_path):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    perf_metrics_output_dir = str(tmp_path / "perf_metrics")

    def extra_endpoints_test(_server_url: str):
        item = get_timing_metrics(perf_metrics_output_dir)
        gen_timing = item["gen_perf_metrics"]["perf_metrics"]["timing_metrics"]
        # JSONL omits kv_cache_size for zero-byte transfers (e.g. block reuse).
        assert {"kv_cache_transfer_start",
                "kv_cache_transfer_end"} <= gen_timing.keys()
        validate_timing_metrics(item, "Python transceiver perf_metrics test")

    run_disaggregated_test(disaggregated_example_root,
                           "perf_metrics",
                           env=llm_venv._new_env,
                           extra_endpoints_test=extra_endpoints_test,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory(),
                           perf_metrics_output_dir=perf_metrics_output_dir)


def test_disaggregated_chat_completion_tool_calls(disaggregated_test_root,
                                                  llm_venv,
                                                  disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "tool_calls",
                           num_iters=1,
                           prompt_file="tool_call_prompts.json",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_kv_cache_time_output(disaggregated_test_root, llm_venv,
                                            disaggregated_example_root,
                                            tmp_path):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    output_path = str(tmp_path / "cache_time")
    env = llm_venv._new_env.copy()
    env["TRTLLM_KVCACHE_TIME_OUTPUT_PATH"] = output_path
    run_disaggregated_test(disaggregated_example_root,
                           "perf_metrics",
                           env=env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())
    assert os.path.isdir(output_path)
    # Python writes task rows per instance/rank and a separate generation
    # summary. Match requests across both workers instead of relying on UUIDs.
    task_rows = []
    summary_rows = []
    for filename in sorted(os.listdir(output_path)):
        if not filename.endswith(".csv"):
            continue
        with open(os.path.join(output_path, filename), newline="") as f:
            reader = csv.DictReader(f)
            if filename.endswith("_gen_transfer_summary.csv"):
                assert reader.fieldnames == [
                    "timestamp", "RequestID", "gen_side_transfer_time(ms)",
                    "kv_cache_size"
                ]
                summary_rows.extend(reader)
            else:
                assert reader.fieldnames == [
                    "timestamp", "task_type", "unique_rid", "peer_rank",
                    "transfer_size_bytes", "avg_segment_size_bytes",
                    "transfer_entry_count", "prepare_args_latency_ms",
                    "queue_latency_ms", "transfer_latency_ms",
                    "task_latency_ms", "throughput_mbs"
                ]
                task_rows.extend(reader)

    send_rows = [row for row in task_rows if row["task_type"] == "KVSendTask"]
    recv_rows = [row for row in task_rows if row["task_type"] == "KVRecvTask"]
    assert send_rows, f"No Python send task metrics in {output_path}"
    assert recv_rows, f"No Python receive task metrics in {output_path}"
    assert summary_rows, f"No generation transfer summaries in {output_path}"
    recv_ids = {row["unique_rid"] for row in recv_rows}
    # Repeated prompts may reuse all blocks. Require an actual transfer among
    # the matched requests, while permitting zero-byte rows for cache hits.
    sent_ids = {
        row["unique_rid"]
        for row in send_rows if int(row["transfer_size_bytes"]) > 0
    }
    summary_ids = {
        row["RequestID"]
        for row in summary_rows if int(row["kv_cache_size"]) > 0
    }
    assert sent_ids & recv_ids & summary_ids
    for row in send_rows:
        assert int(row["transfer_size_bytes"]) >= 0
        assert int(row["transfer_entry_count"]) >= 0
        assert float(row["avg_segment_size_bytes"]) >= 0
        for field in ("prepare_args_latency_ms", "queue_latency_ms",
                      "transfer_latency_ms", "task_latency_ms",
                      "throughput_mbs"):
            assert float(row[field]) >= 0, row
        assert float(row["task_latency_ms"]) >= float(
            row["transfer_latency_ms"])
    for row in recv_rows:
        assert float(row["task_latency_ms"]) >= 0, row
    for row in summary_rows:
        assert float(row["gen_side_transfer_time(ms)"]) >= 0, row
        assert int(row["kv_cache_size"]) >= 0, row


def test_disaggregated_load_balance(disaggregated_test_root, llm_venv,
                                    disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "load_balance",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_cache_aware_balance(disaggregated_test_root, llm_venv,
                                           disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "cache_aware_balance",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_conditional(disaggregated_test_root, llm_venv,
                                   disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")

    run_disaggregated_test(disaggregated_example_root,
                           "conditional",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_ngram(disaggregated_test_root, llm_venv,
                             disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")
    run_disaggregated_test(disaggregated_example_root,
                           "ngram",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


def test_disaggregated_sa(disaggregated_test_root, llm_venv,
                          disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")
    run_disaggregated_test(disaggregated_example_root,
                           "sa",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(4)
def test_disaggregated_ctxpp2_genpp2(disaggregated_test_root, llm_venv,
                                     disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")
    run_disaggregated_test(disaggregated_example_root,
                           "ctxpp2_genpp2",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(4)
def test_disaggregated_ctxtp2_genpp2(disaggregated_test_root, llm_venv,
                                     disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")
    run_disaggregated_test(disaggregated_example_root,
                           "ctxtp2_genpp2",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(4)
def test_disaggregated_ctxpp2_gentp2(disaggregated_test_root, llm_venv,
                                     disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")
    run_disaggregated_test(disaggregated_example_root,
                           "ctxpp2_gentp2",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(8)
def test_disaggregated_ctxtp2pp2_gentp2pp2(disaggregated_test_root, llm_venv,
                                           disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")
    run_disaggregated_test(disaggregated_example_root,
                           "ctxtp2pp2_gentp2pp2",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(8)
def test_disaggregated_ctxpp4_genpp4(disaggregated_test_root, llm_venv,
                                     disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")
    run_disaggregated_test(disaggregated_example_root,
                           "ctxpp4_genpp4",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(8)
def test_disaggregated_ctxpp4_gentp4(disaggregated_test_root, llm_venv,
                                     disaggregated_example_root):
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    setup_model_symlink(llm_venv, qwen_model_root, "Qwen3/Qwen3-0.6B")
    run_disaggregated_test(disaggregated_example_root,
                           "ctxpp4_gentp4",
                           env=llm_venv._new_env,
                           model_path=qwen_model_root,
                           cwd=llm_venv.get_working_directory())


@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_tp1_single_gpu(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_tp1",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_tp1_single_gpu_mtp(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_tp1_mtp",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(4)
@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_ctxpp2_gentp2_one_mtp(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    #add one mtp layer, pp rank0 will have 15 layer, pp rank 1 will have 16 layers.
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_ctxpp2_gentp2_one_mtp",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(8)
@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_ctxtp2ep2pp2_gentp4_one_mtp_block_reuse(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(
        disaggregated_example_root,
        "deepseek_v3_lite_fp8_ctxtp2ep2pp2_gentp4_one_mtp_block_reuse",
        env=llm_venv._new_env,
        model_path=deepseek_v3_model_root,
        cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(8)
@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_ctxtp2ep2pp2_gentp4_one_mtp_block_reuse_long_prompt(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    # NVBug 5991576: repeated long prompts with PP+disagg+block_reuse
    # trigger scheduler hang due to reusable token budget miscalculation.
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(
        disaggregated_example_root,
        "deepseek_v3_lite_fp8_ctxtp2ep2pp2_gentp4_one_mtp_block_reuse_chunked",
        num_iters=5,
        prompt_file="long_prompts.json",
        env=llm_venv._new_env,
        model_path=deepseek_v3_model_root,
        cwd=llm_venv.get_working_directory())


@skip_arm
@skip_pre_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_nixl(disaggregated_test_root,
                                                 disaggregated_example_root,
                                                 llm_venv,
                                                 deepseek_v3_model_root):

    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")
    env = llm_venv._new_env.copy()
    env["TRTLLM_USE_NIXL_KVCACHE"] = "1"
    env["UCX_MM_ERROR_HANDLING"] = "y"

    # @skip_pre_hopper (SM >= 90), not @skip_no_hopper (SM == 90): placement is
    # controlled by the test lists (l0_dgx_h100, l0_dgx_b200 pre_merge,
    # l0_dgx_b300), which cover Hopper and Blackwell. The old Hopper-only
    # @skip_no_hopper silently skipped this test on its B200/B300 registrations;
    # skip_pre_hopper keeps those live while still gating out pre-Hopper.
    #
    # On SM100/103 this test doubles as the decode-only smoke for the CuTe DSL
    # MLA decode FMHA lib: a disagg generation server runs decode-only batches,
    # and gen TP2 yields the 16 heads/rank the lib's bf16-KV path admits at any
    # batch size (the fp8 checkpoint keeps a bf16 KV cache). Select the lib
    # explicitly on the generation server. Require its kernel-compile marker (logged
    # at INFO) in a generation-worker log: correct client output alone would
    # not distinguish the CuTe DSL path from a silent fallback to another FMHA
    # library.
    gen_env = None
    assert_gen_log_contains = None
    # Default readiness budget. On Blackwell (SM100/103) the CuTe DSL MLA decode
    # JIT and autotuner warmup deterministically push cold-start readiness to
    # ~370s: every observed B200/B300 run overran the 300s default, so raise it
    # to the 1200s budget other disagg tests already use (a real hang still
    # fails at 1200s). H100 registers in ~138s and its 300s-mark failures are
    # dominated by a separate UCX/NIXL issue, not slow warmup, so keep 300s
    # there rather than delaying those failures.
    server_start_timeout = 300
    if get_sm_version() in (100, 103):
        gen_env = {
            "TLLM_LOG_LEVEL": "INFO",
            "TLLM_FMHA_LIBS": "cute_dsl_mla,fallback"
        }
        assert_gen_log_contains = "CuteDSL MLA decode: compiling kernel variant"
        server_start_timeout = 1200

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_nixl",
                           env=env,
                           gen_env=gen_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory(),
                           assert_gen_log_contains=assert_gen_log_contains,
                           server_start_timeout=server_start_timeout)


@skip_no_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_attention_dp(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_attention_dp",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@skip_no_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_attention_dp_gen_only(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    env = llm_venv._new_env.copy()
    env['TRTLLM_DISAGG_BENCHMARK_GEN_ONLY'] = '1'
    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_attention_dp_gen_only",
                           env=env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@skip_pre_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_attention_dp_overlap(
        disaggregated_test_root, llm_venv, disaggregated_example_root,
        deepseek_v3_model_root):
    """Attention DP with the overlap scheduler and the servers' scheduling fields.

    A long prompt reaches the generation workers trimmed to its tail and must still be answered.
    """
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    def trimmed_prompt_answer(server_url):
        import requests

        with open(
                f"{disaggregated_example_root}/clients/long_prompts.json") as f:
            prompt = json.load(f)[0]
        # Longer than gen_prompt_tail_tokens: the generation workers get only its tail.
        prompt += ("\n\nQuestion: What is the capital of Germany?\n"
                   "Answer: The capital of Germany is")
        response = requests.post(f"{server_url}/v1/completions",
                                 json={
                                     "model": "DeepSeek-V3-Lite/fp8",
                                     "prompt": prompt,
                                     "max_tokens": 8,
                                     "temperature": 0
                                 },
                                 timeout=600)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["usage"]["prompt_tokens"] > 256, result["usage"]
        text = result["choices"][0]["text"]
        assert "berlin" in text.lower(), text

    run_disaggregated_test(
        disaggregated_example_root,
        "deepseek_v3_lite_fp_8_attention_dp_overlap",
        num_iters=1,
        env=llm_venv._new_env,
        gen_env={"TLLM_LOG_LEVEL": "INFO"},
        model_path=deepseek_v3_model_root,
        cwd=llm_venv.get_working_directory(),
        server_start_timeout=1200,
        post_client_test=trimmed_prompt_answer,
        assert_gen_log_contains=(
            "max_gen_init_admissions_per_pass=1",
            "prompt tail trimming: first trimmed request sends 256"))


@skip_no_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_attention_dp_overlap_cuda_graph(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(
        disaggregated_example_root,
        "deepseek_v3_lite_fp8_attention_dp_overlap_cuda_graph",
        env=llm_venv._new_env,
        model_path=deepseek_v3_model_root,
        cwd=llm_venv.get_working_directory())


@skip_no_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_overlap_cuda_graph(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_overlap_cuda_graph",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@skip_no_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_attention_dp_one(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_attention_dp_one",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@skip_no_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_attention_dp_one_mtp(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_attention_dp_one_mtp",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@skip_no_hopper
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_tp1_attention_dp_overlap_one_mtp(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):

    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(
        disaggregated_example_root,
        "deepseek_v3_lite_fp8_tp1_attention_dp_overlap_one_mtp",
        env=llm_venv._new_env,
        model_path=deepseek_v3_model_root,
        cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(4)
@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-bf16'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_bf16_cache_aware_balance(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/bf16")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_bf16_cache_aware_balance",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(2)
@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-bf16'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_bf16_conditional(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/bf16")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_bf16_conditional",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


# V2 variant of the conditional disagg test: KV manager V2 + Python NIXL transceiver.
@pytest.mark.skip_less_device(2)
@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-bf16'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_bf16_conditional_v2(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root, tmp_path):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/bf16")

    perf_metrics_output_dir = str(tmp_path / "perf_metrics")

    def _check_routed_recorded(_server_url: str):
        records = wait_for_perf_metrics_jsonl(perf_metrics_output_dir,
                                              expected_count=3,
                                              timeout=60)
        assert any(
            {"ctx_perf_metrics", "gen_perf_metrics"} <= record.keys()
            for record in records
        ), "new prompt did not produce routed context and generation metrics"

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_bf16_conditional_v2",
                           env=llm_venv._new_env,
                           post_client_test=_check_routed_recorded,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory(),
                           perf_metrics_output_dir=perf_metrics_output_dir)


@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-fp8'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_fp8_tp1_two_mtp(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/fp8")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_fp8_tp1_two_mtp",
                           env=llm_venv._new_env,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


@pytest.fixture(scope="module")
def benchmark_root():
    llm_root = os.getenv("LLM_ROOT")
    return os.path.join(llm_root, "tensorrt_llm", "serve", "scripts")


@pytest.fixture(scope="module")
def shared_gpt_path():
    DEFAULT_LLM_MODEL_ROOT = os.path.join("/scratch.trt_llm_data", "llm-models")
    LLM_MODELS_ROOT = os.environ.get("LLM_MODELS_ROOT", DEFAULT_LLM_MODEL_ROOT)
    return os.path.join(LLM_MODELS_ROOT, "datasets",
                        "ShareGPT_V3_unfiltered_cleaned_split.json")


@pytest.fixture(scope="function")
def benchmark_model_root(request):
    models_root = llm_models_root()
    if (request.param == "DeepSeek-V3-Lite-fp8"):
        model_path = os.path.join(models_root, "DeepSeek-V3-Lite", "fp8")
    elif (request.param == "DeepSeek-V3-Lite-bf16"):
        model_path = os.path.join(models_root, "DeepSeek-V3-Lite", "bf16")
    else:
        raise ValueError(f"Failed to find the model: {request.param}")
    return model_path


def run_disaggregated_benchmark(example_dir,
                                config_file,
                                benchmark_root,
                                benchmark_model_root,
                                shared_gpt_path,
                                env=None,
                                random_input_len=16,
                                random_output_len=64,
                                num_prompts=100,
                                max_concurrency=32,
                                skip_warmup=False,
                                model_path=None,
                                cwd=None,
                                server_start_timeout: int | None = None):
    """Run disaggregated test with given configuration."""
    run_env = env.copy() if env else os.environ.copy()
    run_env["UCX_MM_ERROR_HANDLING"] = "y"

    config, ctx_workers, gen_workers, disagg_server, server_port, work_dir = \
        setup_disagg_cluster(config_file,
                             model_name=model_path,
                             env=run_env,
                             cwd=cwd,
                             server_start_timeout=server_start_timeout)

    server_host = config.get("hostname", "localhost")

    try:
        # Start Benchmark
        benchmark_script = os.path.join(benchmark_root, "benchmark_serving.py")
        benchmark_cmd = [
            'python3',
            benchmark_script,
            '--model',
            benchmark_model_root,
            '--tokenizer',
            benchmark_model_root,
            '--dataset-name',
            'random',
            '--dataset-path',
            shared_gpt_path,
            '--random-input-len',
            str(random_input_len),
            '--random-output-len',
            str(random_output_len),
            '--random-prefix-len',
            '0',
            '--num-prompts',
            str(num_prompts),
            '--max-concurrency',
            str(max_concurrency),
            '--host',
            server_host,
            '--port',
            str(server_port),
            '--ignore-eos',
            '--no-test-input',
            '--percentile-metrics',
            'e2el,ttft',
        ]
        # warm up
        if not skip_warmup:
            check_call(benchmark_cmd, env=env)
        output = check_output(benchmark_cmd, env=env)
        e2el_pattern = r"Median E2EL \(ms\):\s*(\d+\.?\d*)"
        ttft_pattern = r"Median TTFT \(ms\):\s*(\d+\.?\d*)"
        e2el_match = re.search(e2el_pattern, output)
        ttft_match = re.search(ttft_pattern, output)
        if e2el_match and ttft_match:
            median_e2el = float(e2el_match.group(1))
            median_ttft = float(ttft_match.group(1))
            return median_e2el, median_ttft
        else:
            raise ValueError("No benchmark result found")

    except Exception:
        logger.error("Benchmark test failed")
        raise
    finally:
        terminate(*ctx_workers, *gen_workers, disagg_server)
        shutil.rmtree(work_dir, ignore_errors=True)


def get_config_for_benchmark(model_root, backend):
    serve_config = {
        "model": model_root,
        "hostname": "localhost",
        "port": get_free_port(),
        "backend": "pytorch",
        "context_servers": {
            "num_instances": 1,
            "max_batch_size": 2,
            "max_num_tokens": 384,
            "max_seq_len": 384,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "disable_overlap_scheduler": True,
            "cache_transceiver_config": {
                "backend": backend,
            },
            "urls": [f"localhost:{get_free_port()}"]
        },
        "generation_servers": {
            "num_instances": 1,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "max_batch_size": 2,
            "max_num_tokens": 384,
            "max_seq_len": 384,
            "cache_transceiver_config": {
                "backend": backend,
            },
            "urls": [f"localhost:{get_free_port()}"]
        }
    }
    return serve_config


def enforce_aiperf_error_rate(artifact_dir,
                              max_error_rate,
                              expected_records=None):
    """Fail if the fraction of non-cancellation request errors exceeds max_error_rate.

    aiperf exits 0 and counts HTTP 500s as completed requests, so without this
    gate a mid-run server error storm (e.g. "Cluster is not ready" readiness
    flapping, nvbugs/6472256) passes silently. Reads aiperf's per-record export
    (profile_export.jsonl in artifact_dir), where each line carries an optional
    "error" object with code/type/message. Intentional client-side cancellations
    (HTTP 499 / RequestCancellationError) are excluded from both the numerator
    and the denominator — stress tests cancel a fraction of requests on purpose.

    Record schema validated against aiperf==0.8.0 (the pin in
    requirements-dev.txt): each JSONL line is a MetricRecordInfo object
    ({"metadata", "metrics", "error"}), and both cancellation construction
    sites in aiperf's aiohttp client emit exactly error.code == 499 with
    error.type == "RequestCancellationError". Reference gate output from the
    35000-request DeepSeek R1 FP4 validation run (cancellation_rate=10):
    [aiperf-gate] non-cancellation errors: 0/31561 (0.00%), cancelled: 3439.

    The export must be substantive for the gate to pass: an empty or
    unparsable export, an all-cancelled record set, or a record count far
    below expected_records fails loudly instead of degrading into a silent
    pass (a broken export is itself evidence of a broken run).
    """
    export_path = os.path.join(artifact_dir, "profile_export.jsonl")
    # Explicit raise (not assert): asserts are stripped under python -O, which
    # would defer the failure to open() without this diagnostic.
    if not os.path.exists(export_path):
        raise FileNotFoundError(
            f"aiperf per-record export not found at {export_path}; cannot "
            "enforce the request error-rate gate. If this aiperf "
            "version/export level does not produce it, pass "
            "max_error_rate=None explicitly.")
    total = 0
    cancelled = 0
    decode_failures = 0
    non_request = 0
    # (code, type) -> [count, example message]
    error_counts: dict[tuple, list] = {}
    with open(export_path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                decode_failures += 1
                continue
            if not isinstance(record, dict) or ("metrics" not in record
                                                and "error" not in record):
                # Non-request records would inflate the denominator and
                # under-report the rate. The aiperf==0.8.0 record export is
                # request-only, but stay robust to future metadata additions.
                non_request += 1
                continue
            total += 1
            error = record.get("error")
            # Schema-drift fallback: per-record metadata carries was_cancelled
            # independently of the error object's code/type, so a cancelled
            # request is excluded even if a future aiperf changes the error
            # shape (or omits the error object for cancellations entirely).
            metadata = record.get("metadata") or {}
            was_cancelled = bool(metadata.get("was_cancelled"))
            if not error:
                if was_cancelled:
                    cancelled += 1
                continue
            code = error.get("code")
            err_type = error.get("type")
            if (code == 499 or err_type == "RequestCancellationError"
                    or was_cancelled):
                cancelled += 1
                continue
            entry = error_counts.setdefault((code, err_type),
                                            [0, error.get("message", "")])
            entry[0] += 1
    # Substantiveness checks: never let a broken export read as a clean run.
    # A single truncated trailing line is tolerated; wholesale parse failure
    # means the record format changed and the gate can no longer be trusted.
    if decode_failures > max(1, (total + decode_failures) // 100):
        raise AssertionError(
            f"{export_path}: {decode_failures} of {total + decode_failures} "
            "lines failed to parse as JSON — the export is corrupt or the "
            "aiperf record format changed; refusing to compute an error rate "
            "from it.")
    if total == 0:
        raise AssertionError(
            f"{export_path} contained no parseable request records — the "
            "benchmark produced no per-request accounting, which itself "
            "indicates a broken run.")
    if expected_records is not None and total < expected_records * 0.9:
        raise AssertionError(
            f"{export_path} contained only {total} records but "
            f"~{expected_records} were expected — per-request accounting is "
            "incomplete; refusing to compute an error rate from it.")
    considered = total - cancelled
    if considered <= 0:
        raise AssertionError(
            f"all {total} records in {export_path} were classified as "
            "cancelled — implausible at the configured cancellation rate and "
            "indicates a broken run or cancellation-classification drift.")
    errors = sum(count for count, _ in error_counts.values())
    error_rate = errors / considered
    print(
        f"[aiperf-gate] non-cancellation errors: {errors}/{considered} "
        f"({error_rate:.2%}), cancelled: {cancelled}, "
        f"decode failures: {decode_failures}, "
        f"non-request records: {non_request}, "
        f"threshold: {max_error_rate:.2%}",
        flush=True)
    if error_rate > max_error_rate:
        breakdown = "\n".join(
            f"  code={code} type={err_type}: {count} (e.g. {message[:200]})"
            for (code, err_type), (count, message) in sorted(
                error_counts.items(), key=lambda kv: -kv[1][0]))
        raise AssertionError(
            f"aiperf request error rate {error_rate:.2%} exceeds threshold "
            f"{max_error_rate:.2%} ({errors} non-cancellation errors out of "
            f"{considered} requests; {cancelled} intentional cancellations "
            f"excluded). Error breakdown:\n{breakdown}")


def run_disaggregated_aiperf(config_file,
                             model_path,
                             server_start_timeout=1200,
                             input_tokens=128,
                             output_tokens=100,
                             input_tokens_stddev=0,
                             output_tokens_stddev=0,
                             concurrency=1,
                             endpoint_type='chat',
                             request_count=None,
                             warmup_request_count=10,
                             streaming=True,
                             random_seed=100,
                             accuracy_test=False,
                             threshold=0.8,
                             cancellation_rate=None,
                             cancellation_delay=None,
                             max_error_rate=0.05,
                             env=None,
                             cwd=None,
                             log_output_dir=None):
    """Run disaggregated test with genai-perf for performance/stress testing.

    Args:
        config_file: Path to disaggregated server config YAML
        model_path: Path to model for tokenizer
        server_start_timeout: Timeout in seconds for server startup
        input_tokens: Mean synthetic input tokens
        output_tokens: Mean output tokens to generate
        concurrency: Number of concurrent requests
        endpoint_type: 'chat' or 'completions'
        request_count: Total requests (if None, uses concurrency*1024 or num_dataset_entries)
        warmup_request_count: Number of warmup requests
        streaming: Whether to use streaming mode
        random_seed: Random seed for reproducibility
        accuracy_test: Whether to run accuracy test
        threshold: Threshold for accuracy test
        max_error_rate: Fail if the fraction of non-cancellation request
            errors recorded by aiperf exceeds this (None disables the gate)
        env: Environment variables dict
        cwd: Working directory
        log_output_dir: If set, the full worker/server logs are copied there
            when the run fails (pass the output_dir fixture so CI uploads them)
    """
    run_env = env.copy()
    run_env["UCX_MM_ERROR_HANDLING"] = "y"

    config, ctx_workers, gen_workers, disagg_server, server_port, work_dir = \
        setup_disagg_cluster(config_file, model_name=model_path, env=run_env, cwd=cwd,
                             server_start_timeout=server_start_timeout,
                             save_log=True,
                             log_output_dir=log_output_dir,
                             disagg_cluster_overrides=PRODUCTION_CLUSTER_TIMINGS)

    server_host = config.get("hostname", "localhost")
    artifact_dir = os.path.join(cwd or ".", "benchmark-results")

    failed = False
    try:
        # Wait for server to be ready
        if not wait_for_server(
                server_host, server_port, timeout_seconds=server_start_timeout):
            raise RuntimeError(
                f"Disaggregated server did not become ready within {server_start_timeout} seconds"
            )

        # Build base command (using aiperf instead of genai-perf)
        aiperf_cmd = [
            'aiperf', 'profile', '--model', model_path, '--tokenizer',
            model_path, '--endpoint-type', endpoint_type
        ]

        # Add endpoint path based on type
        if endpoint_type == 'chat':
            aiperf_cmd.extend(['--endpoint', '/v1/chat/completions'])

        # Add streaming flag if enabled
        if streaming:
            aiperf_cmd.append('--streaming')

        # Add common parameters
        aiperf_cmd.extend([
            '--url',
            f'{server_host}:{server_port}',
            '--synthetic-input-tokens-mean',
            str(input_tokens),
            '--synthetic-input-tokens-stddev',
            str(input_tokens_stddev),
            '--output-tokens-mean',
            str(output_tokens),
            '--output-tokens-stddev',
            str(output_tokens_stddev),
            '--extra-inputs',
            'ignore_eos:true',
        ])
        # When output length is fixed (stddev == 0) pin max/min tokens so the
        # server returns exactly output_tokens. When non-zero, let aiperf
        # sample the per-request max_tokens from the mean/stddev distribution.
        if output_tokens_stddev == 0:
            aiperf_cmd.extend([
                '--extra-inputs',
                f'max_tokens:{output_tokens}',
                '--extra-inputs',
                f'min_tokens:{output_tokens}',
            ])
        aiperf_cmd.extend([
            '--concurrency',
            str(concurrency),
            '--warmup-request-count',
            str(warmup_request_count),
        ])

        # Use request-count or num-dataset-entries
        if request_count is not None:
            aiperf_cmd.extend(['--request-count', str(request_count)])
        else:
            # Default: use num-dataset-entries for compatibility
            aiperf_cmd.extend(['--num-dataset-entries', '64'])

        if cancellation_rate is not None:
            aiperf_cmd.extend(
                ['--request-cancellation-rate',
                 str(cancellation_rate)])
        if cancellation_delay is not None:
            aiperf_cmd.extend(
                ['--request-cancellation-delay',
                 str(cancellation_delay)])

        aiperf_cmd.extend(
            ['--random-seed',
             str(random_seed), '--artifact-dir', artifact_dir])

        # Run aiperf
        all_worker_procs = [w.process for w in ctx_workers + gen_workers]
        check_call(aiperf_cmd,
                   env=env,
                   poll_procs=all_worker_procs + [disagg_server.process])

        # Catch cases where aiperf finished but the disagg cluster was unhealthy
        # during the run (e.g. context-side hangs, KV transfer timeouts) which
        # would otherwise be swallowed because aiperf records 500s as completed.
        fatal_findings = scan_logs_for_fatal_errors(
            [*ctx_workers, *gen_workers, disagg_server])
        if fatal_findings:
            summary = "\n".join(f"  {path}: " +
                                ", ".join(f"{pat}={cnt}"
                                          for pat, cnt in hits.items())
                                for path, hits in fatal_findings.items())
            raise AssertionError(
                "Fatal error patterns detected in disaggregated worker/server "
                f"logs:\n{summary}")

        # Gate on the per-request error rate from aiperf's record export:
        # aiperf exits 0 even when the server returns 500s for a large share
        # of requests, so this is the only check that catches a mid-run error
        # storm on this path (the fatal-pattern scan above is hang/OOM only).
        if max_error_rate is not None:
            # aiperf 0.8.0 derives the request count from concurrency when
            # --request-count is not passed (max(10, concurrency * 2) for
            # synthetic datasets; --num-dataset-entries only sizes the prompt
            # pool). Mirror that so the completeness check also covers the
            # default request mode instead of silently disabling.
            expected_records = (request_count if request_count is not None else
                                max(10, concurrency * 2))
            enforce_aiperf_error_rate(artifact_dir,
                                      max_error_rate,
                                      expected_records=expected_records)

        if accuracy_test:
            accuracy_test_result, accuracy_value = run_accuracy_test(
                model_path=model_path,
                server_url=f"http://{server_host}:{server_port}",
                concurrency=concurrency,
                max_retries=3,
                timeout=1200,
                max_gen_toks=256,
                max_length=4096)

            if not accuracy_test_result:
                raise AssertionError(
                    "Accuracy test failed to complete (likely worker hang or "
                    "crash); inspect saved logs under work_dir "
                    f"({work_dir}): worker_ctx_*.log, worker_gen_*.log, "
                    "disagg_server.log")
            if accuracy_value < threshold:
                raise AssertionError(
                    f"Accuracy test failed: accuracy value {accuracy_value} is less than test threshold {threshold}"
                )

            # Re-scan logs after the accuracy run to catch issues (e.g.
            # cluster-not-ready, internal server errors) that only surfaced
            # while lm_eval was driving the server.
            fatal_findings = scan_logs_for_fatal_errors(
                [*ctx_workers, *gen_workers, disagg_server])
            if fatal_findings:
                summary = "\n".join(f"  {path}: " +
                                    ", ".join(f"{pat}={cnt}"
                                              for pat, cnt in hits.items())
                                    for path, hits in fatal_findings.items())
                raise AssertionError(
                    "Fatal error patterns detected in disaggregated "
                    f"worker/server logs after accuracy run:\n{summary}")

    except BaseException:
        # Print the context around the first fatal-pattern match (the root
        # cause, e.g. an OOM traceback) and the tail of each captured
        # worker/server log to aid triage.
        print_first_fatal_log_context(
            [*ctx_workers, *gen_workers, disagg_server])
        for proc in [*ctx_workers, *gen_workers, disagg_server]:
            log_path = getattr(proc, "log_path", None)
            if not log_path or not os.path.exists(log_path):
                continue
            logger.error(f"-------- {log_path} (last 30 lines) --------")
            try:
                with open(log_path, "r", errors="replace") as f:
                    for line in deque(f, maxlen=30):
                        if line.strip():
                            logger.error(line.rstrip())
            except OSError:
                pass
        failed = True
        raise
    finally:
        terminate(*ctx_workers, *gen_workers, disagg_server)
        if failed:
            # The log writers are closed now, so the files are complete. Copy
            # them into the CI output directory before work_dir is removed.
            archive_process_logs(work_dir, log_output_dir)
        shutil.rmtree(work_dir, ignore_errors=True)


def run_accuracy_test(model_path: str, server_url: str, concurrency: int,
                      max_retries: int, timeout: int, max_gen_toks: int,
                      max_length: int) -> tuple[bool, float]:
    """
    Run accuracy test using lm_eval with GSM8K dataset

    Args:
        model_path: Path of the model being tested
        server_config: Server configuration containing URL and port
        concurrency: Concurrency for accuracy tests
        max_retries: Max retries for accuracy tests
        timeout: Timeout for accuracy tests
        max_gen_toks: Max generation tokens for accuracy tests
        max_length: Max length for accuracy tests

    Returns:
        tuple: (Boolean indicating whether the accuracy test completed successfully, accuracy value)
    """
    logger.info(f"=== Running ACCURACY TEST (GSM8K) ===")

    tmp_dir = tempfile.TemporaryDirectory()
    tmp_gsm8k_local_config = os.path.join(tmp_dir.name, "gsm8k_local.yaml")

    gsm8k_local_config_path = os.path.join(
        os.path.dirname(__file__), '../../lm_eval_configs/gsm8k_local.yaml')

    with open(gsm8k_local_config_path, 'r', encoding='utf-8') as f:
        config_content = f.read()

    # Replace LLM_MODELS_ROOT with actual path
    config_content = config_content.replace('LLM_MODELS_ROOT',
                                            llm_models_root())

    # Write modified config to temp file
    with open(tmp_gsm8k_local_config, 'w', encoding='utf-8') as f:
        f.write(config_content)

    # Create lm_eval command
    lm_eval_cmd = [
        "lm_eval",
        "--model",
        "local-completions",
        "--tasks",
        "gsm8k_local",
        "--include_path",
        tmp_dir.name,
        "--model_args",
        f"model={model_path},base_url={server_url}/v1/completions,"
        f"num_concurrent={concurrency},"
        f"max_retries={max_retries},"
        f"tokenized_requests=False,"
        f"timeout={timeout},"
        f"max_gen_toks={max_gen_toks},"
        f"max_length={max_length}",
    ]

    test_start_time = time.time()
    accuracy_value = 0.0

    try:
        # Run lm_eval process with timeout monitoring
        print_info(f"Running lm_eval command: {' '.join(lm_eval_cmd)}")

        # Use subprocess.run to capture output directly
        result = subprocess.run(lm_eval_cmd,
                                capture_output=True,
                                text=True,
                                timeout=timeout)

        print_info(f"Accuracy test result is: {result}")

        # lm_eval's async request retry path crashes on certain transport-level
        # errors with "UnboundLocalError: cannot access local variable 'outputs'".
        # When this happens individual requests are silently dropped but the
        # process can still exit 0, so the score is computed against a partial
        # set. Treat the presence of this trace as an inconclusive run.
        combined_output = (result.stdout or "") + (result.stderr or "")
        if ("UnboundLocalError" in combined_output
                and "outputs" in combined_output):
            logger.warning(
                "lm_eval reported UnboundLocalError on 'outputs' "
                "(request retry crashed); treating accuracy run as failed")
            return False, accuracy_value

        # Check if process completed successfully
        if result.returncode == 0:
            test_end_time = time.time()
            duration = int(test_end_time - test_start_time)
            logger.info(
                f"Accuracy test completed successfully in {duration} seconds")

            # Parse accuracy value from output
            output_text = result.stdout
            accuracy_value = parse_gsm8k_output(output_text)
            if accuracy_value is not None:
                return True, accuracy_value
            else:
                return False, accuracy_value
        else:
            logger.warning(
                f"lm_eval exited with non-zero code: {result.returncode}")
            logger.warning(f"stderr: {result.stderr}")
            return False, accuracy_value

    except subprocess.TimeoutExpired:
        logger.warning(f"Accuracy test timed out after {timeout} seconds")
        return False, accuracy_value
    except Exception as e:
        logger.warning(f"Error during accuracy test: {str(e)}")
        return False, accuracy_value


@pytest.mark.skip_less_device(3)
@skip_pre_hopper
@pytest.mark.parametrize("benchmark_model_root", ['DeepSeek-V3-Lite-bf16'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_bf16_empty_batch(
        disaggregated_example_root, llm_venv, benchmark_model_root,
        benchmark_root, shared_gpt_path):

    setup_model_symlink(llm_venv, benchmark_model_root, "DeepSeek-V3-Lite/bf16")

    test_desc = "deepseek_v3_lite_bf16_empty_batch"
    config_file = get_test_config(test_desc, disaggregated_example_root,
                                  os.path.dirname(__file__))

    env = llm_venv._new_env.copy()
    e2el, ttft = run_disaggregated_benchmark(
        disaggregated_example_root,
        config_file,
        benchmark_root,
        benchmark_model_root,
        shared_gpt_path,
        env=env,
        num_prompts=10,
        max_concurrency=10,
        random_input_len=384,
        random_output_len=1536,
        skip_warmup=True,
        model_path=benchmark_model_root,
        cwd=llm_venv.get_working_directory())
    print(f"E2EL: {e2el} ms, TTFT: {ttft} ms")

    assert e2el > 0 and ttft > 0


@pytest.mark.skip_less_device(8)
@pytest.mark.skip_less_device_memory(140000)
@pytest.mark.parametrize(
    "model_path",
    ['llama4-models/nvidia/Llama-4-Maverick-17B-128E-Instruct-FP8'])
def test_llama4_long_context_kv_cache_overflow(disaggregated_test_root,
                                               disaggregated_example_root,
                                               llm_venv, model_path):
    """Verify long-context KV cache transfer with the Python transceiver.

    Retains long-context coverage from https://nvbugspro.nvidia.com/bug/5555681.
    """
    models_root = llm_models_root()
    llama4_model_root = os.path.join(models_root, model_path)

    # Create symlink to match config file path
    setup_model_symlink(llm_venv, llama4_model_root, model_path)

    config_file = get_test_config("llama4_kv_cache_overflow",
                                  disaggregated_example_root,
                                  os.path.dirname(__file__))

    run_disaggregated_aiperf(config_file=config_file,
                             model_path=llama4_model_root,
                             server_start_timeout=1200,
                             input_tokens=128000,
                             output_tokens=100,
                             env=llm_venv._new_env,
                             cwd=llm_venv.get_working_directory())


@skip_pre_blackwell
@pytest.mark.timeout(2400)
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("prompt_file", ["prompts.json"], ids=["short_prompt"])
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-bf16'],
                         indirect=True)
def test_disaggregated_deepseek_v3_lite_bf16_tllm_gen_helix(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root, prompt_file):
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/bf16")

    run_disaggregated_test(disaggregated_example_root,
                           "deepseek_v3_lite_bf16_tllm_gen_helix",
                           env=llm_venv._new_env,
                           prompt_file=prompt_file,
                           model_path=deepseek_v3_model_root,
                           cwd=llm_venv.get_working_directory())


# Its config pins moe_config.tactic trtllm_gen (SM100 family only).
@skip_no_sm100f
@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("model_path", ['gpt_oss/gpt-oss-120b'])
def test_disaggregated_gpt_oss_120b_harmony(disaggregated_test_root,
                                            disaggregated_example_root,
                                            llm_venv, model_path):
    model_dir = f"{llm_models_root()}/{model_path}"
    setup_model_symlink(llm_venv, model_dir, model_path)

    env = llm_venv._new_env.copy()
    tiktoken_vocab = os.path.join(llm_models_root(), "datasets",
                                  "tiktoken_vocab")
    env["TIKTOKEN_RS_CACHE_DIR"] = tiktoken_vocab
    env["TIKTOKEN_ENCODINGS_BASE"] = tiktoken_vocab

    run_disaggregated_test(disaggregated_example_root,
                           "gpt_oss_120b_harmony",
                           env=env,
                           model_path=model_dir,
                           cwd=llm_venv.get_working_directory(),
                           server_start_timeout=600)


@skip_pre_hopper
@pytest.mark.skip_less_device(2)
@pytest.mark.parametrize("model_path", ['gpt_oss/gpt-oss-20b'])
def test_disaggregated_gpt_oss_20b_kv_cache_aware(disaggregated_test_root,
                                                  disaggregated_example_root,
                                                  llm_venv, model_path):
    """gpt-oss (Harmony) behind kv_cache_aware routers serves a chat request."""
    model_dir = f"{llm_models_root()}/{model_path}"
    setup_model_symlink(llm_venv, model_dir, model_path)

    env = llm_venv._new_env.copy()
    tiktoken_vocab = os.path.join(llm_models_root(), "datasets",
                                  "tiktoken_vocab")
    env["TIKTOKEN_RS_CACHE_DIR"] = tiktoken_vocab
    env["TIKTOKEN_ENCODINGS_BASE"] = tiktoken_vocab

    def chat_and_fingerprints(server_url: str) -> None:
        reply = requests.post(f"{server_url}/v1/chat/completions",
                              json={
                                  "model":
                                  model_path,
                                  "messages": [{
                                      "role":
                                      "user",
                                      "content":
                                      "Say hi in three words."
                                  }],
                                  "max_tokens":
                                  32,
                                  "temperature":
                                  0
                              },
                              timeout=120)
        assert reply.status_code == 200, reply.text
        message = reply.json()["choices"][0]["message"]
        assert message.get("content") or message.get("reasoning_content")
        info = requests.get(f"{server_url}/cluster_info", timeout=30).json()
        for role in ("context", "generation"):
            assert info["render_fingerprints"][role], role

    run_disaggregated_test(disaggregated_example_root,
                           "gpt_oss_20b_kv_cache_aware",
                           env=env,
                           model_path=model_dir,
                           cwd=llm_venv.get_working_directory(),
                           post_client_test=chat_and_fingerprints,
                           config_overrides={
                               "model": model_path,
                               "context_servers": {
                                   "router": {
                                       "type": "kv_cache_aware"
                                   }
                               }
                           },
                           server_start_timeout=600)


@skip_pre_hopper
@pytest.mark.skip_less_device(8)
@pytest.mark.parametrize("model_path", ['Qwen3/Qwen3-32B-FP8'])
def test_disaggregated_qwen3_32b_fp8(disaggregated_test_root,
                                     disaggregated_example_root, llm_venv,
                                     model_path):
    model_dir = resolve_llm_model_path(model_path)
    setup_model_symlink(llm_venv, model_dir, model_path)

    # Cold-cache startup on B200 takes 544-700s, mostly autotuner warmup, past
    # the 300s default (https://nvbugs/6888251).
    run_disaggregated_test(disaggregated_example_root,
                           "qwen3_32b_fp8_stress",
                           env=llm_venv._new_env,
                           model_path=model_dir,
                           cwd=llm_venv.get_working_directory(),
                           server_start_timeout=900,
                           share_jit_builds=True)


def _deepseek_v41_completion(server_url: str, model: str, prompt: str,
                             streaming: bool,
                             **extra_body) -> tuple[str, dict[str, int]]:
    import requests
    from defs.deepseek_v41_serving import MAX_OUTPUT_TOKENS

    body = dict(model=model,
                prompt=prompt,
                temperature=0,
                top_p=1,
                max_tokens=MAX_OUTPUT_TOKENS,
                stream=streaming,
                **extra_body)
    if streaming:
        body["stream_options"] = {"include_usage": True}
    with requests.post(f"{server_url}/v1/completions",
                       json=body,
                       stream=streaming,
                       timeout=600) as response:
        response.raise_for_status()
        if not streaming:
            payload = response.json()
            assert payload["choices"][0]["finish_reason"] == "stop", payload
            return payload["choices"][0]["text"], payload["usage"]
        text, usage, finished, done = "", {}, False, False
        # Consume metrics events after [DONE] so the response closes cleanly.
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                continue
            payload = json.loads(data)
            assert "error" not in payload, payload
            if payload.get("usage"):
                usage = payload["usage"]
            for choice in payload.get("choices", []):
                text += choice.get("text", "")
                if choice.get("finish_reason") is not None:
                    assert choice["finish_reason"] == "stop", choice
                    finished = True
        assert done and finished, "Streaming response did not finish cleanly"
        return text, usage


def _deepseek_v41_handoff(metrics_dir: str, transfer_dir: str,
                          seen_ids: set[str], *, attention_dp: bool) -> str:
    import csv
    from pathlib import Path

    # Requests are sequential, with one context, generation and proxy record each.
    records = wait_for_perf_metrics_jsonl(metrics_dir,
                                          3 * (len(seen_ids) + 1),
                                          timeout=60)
    proxies = [
        r for r in records if "ctx_server" in r
        and str(r.get("disagg_request_id", "")) not in seen_ids
    ]
    assert len(proxies) == 1, proxies
    proxy = proxies[0]
    request_id = str(proxy["disagg_request_id"])
    assert request_id and proxy["status"] == "complete", proxy
    workers = [
        r for r in records if "request_id" in r
        and str(r.get("disagg_request_id", "")) == request_id
    ]
    assert len(workers) == 2, workers
    # Local request IDs can collide across the two worker executors.
    generation = []
    for path in Path(metrics_dir).glob("perf_metrics-generation-*.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                if str(record.get("disagg_request_id", "")) == request_id:
                    generation.append(record)
    assert len(generation) == 1, generation
    assert all(r["status"] == "complete" for r in workers), workers
    # Header-derived proxy metrics do not carry worker-local or context IDs.
    ctx_request_id = generation[0]["ctx_request_id"]
    assert all(r["ctx_request_id"] == ctx_request_id for r in workers), workers
    timing = generation[0]["perf_metrics"]["timing_metrics"]
    assert timing["kv_cache_size"] > 0, timing
    assert 0 < timing["kv_cache_transfer_start"] <= timing[
        "kv_cache_transfer_end"], timing
    deadline = time.monotonic() + 10
    while True:
        ranks = []
        for path in Path(transfer_dir).glob("*_gen_transfer_summary.csv"):
            rank = int(
                path.name.removesuffix("_gen_transfer_summary.csv").rsplit(
                    "_", 1)[-1])
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    if row["RequestID"] == request_id:
                        # TP records a consensus total; DP records the receiving rank's bytes.
                        assert int(row["kv_cache_size"]) > 0, row
                        ranks.append(rank)
        if attention_dp and len(ranks) == 1 and ranks[0] in range(4):
            return request_id
        if not attention_dp and sorted(ranks) == [0, 1, 2, 3]:
            return request_id
        assert time.monotonic() < deadline, (request_id, ranks)
        time.sleep(0.1)


@pytest.mark.timeout(GSM8K_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device(8)
@pytest.mark.parametrize("model_path", ['DeepSeek-V4.1-Flash-NVFP4'])
def test_disaggregated_deepseek_v41_gsm8k_ctxtp4_gentp4(llm_venv, model_path,
                                                        tmp_path) -> None:
    """Check GSM8K accuracy, DSpark AL, and NIXL handoff on TP4/EP4 workers."""
    _run_deepseek_v41_gsm8k(llm_venv, model_path, tmp_path, attention_dp=False)


@pytest.mark.timeout(GSM8K_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device(8)
@pytest.mark.parametrize("model_path", ['DeepSeek-V4.1-Flash-NVFP4'])
def test_disaggregated_deepseek_v41_gsm8k_ctxdp4_gendp4(llm_venv, model_path,
                                                        tmp_path) -> None:
    """Check GSM8K accuracy, DSpark AL, and NIXL handoff on attention DP4/EP4 workers."""
    _run_deepseek_v41_gsm8k(llm_venv, model_path, tmp_path, attention_dp=True)


@pytest.mark.timeout(GSM8K_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device(6)
@pytest.mark.parametrize("model_path", ['DeepSeek-V4.1-Flash-NVFP4'])
def test_disaggregated_deepseek_v41_gsm8k_ctxcep2_gendp4(
        llm_venv, model_path, tmp_path) -> None:
    """Check GSM8K accuracy and NIXL handoff from an attention-CP2 context worker without DSpark."""
    _run_deepseek_v41_gsm8k(llm_venv,
                            model_path,
                            tmp_path,
                            attention_dp=True,
                            ctx_attention_cp_size=2)


def _run_deepseek_v41_gsm8k(llm_venv,
                            model_path,
                            tmp_path,
                            *,
                            attention_dp: bool,
                            ctx_attention_cp_size: int = 0) -> None:
    from defs.deepseek_v41_serving import baseline_env, model_kwargs

    from tensorrt_llm.tokenizer.deepseek_v41 import DeepseekV41Tokenizer

    model_dir = resolve_llm_model_path(model_path)
    tokenizer = DeepseekV41Tokenizer.from_pretrained(model_dir,
                                                     trust_remote_code=True,
                                                     local_files_only=True)
    config = {
        "model": model_dir,
        "hostname": "localhost",
        "backend": "pytorch",
        "return_perf_metrics": True
    }
    for role in ("context_servers", "generation_servers"):
        config[role] = model_kwargs(attention_dp=attention_dp) | {
            "num_instances": 1,
            "speculative_config": {
                "decoding_type": "DSpark",
                "max_draft_len": 5,
            },
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
        }
        # Both workers share one node. The KV cache manager V2 auto host tier
        # only counts its own TP ranks, so each worker would pin half of the
        # free host memory and the two together would pin all of it; that
        # page-population stalls for over an hour. A fixed small host tier
        # keeps the V2 suspend/resume path available without oversubscribing.
        config[role]["kv_cache_config"]["host_cache_size"] = 2 * (1 << 30)
    config["context_servers"].update(cuda_graph_config=None,
                                     disable_overlap_scheduler=True)
    if ctx_attention_cp_size:
        # The context worker splits every chunk over its attention-CP group,
        # keeps a KV replica per rank, and presents as TP to the generation
        # worker, which keeps `attention_dp`.
        config["context_servers"].update(
            tensor_parallel_size=ctx_attention_cp_size,
            moe_expert_parallel_size=ctx_attention_cp_size,
            enable_attention_dp=False,
            enable_attention_cp=True,
            attention_cp_config={"min_split_tokens": 256})
        for role in ("context_servers", "generation_servers"):
            config[role]["speculative_config"] = None
    config_path = tmp_path / "disagg.yaml"
    config_path.write_text(yaml.safe_dump(config))
    metrics_dir, transfer_dir = str(tmp_path / "metrics"), str(tmp_path /
                                                               "transfers")
    env = baseline_env(llm_venv._new_env) | {
        "TRTLLM_NIXL_KVCACHE_BACKEND": "UCX",
        "TRTLLM_NIXL_NUM_THREADS": "1",
        "TRTLLM_KVCACHE_TIME_OUTPUT_PATH": transfer_dir,
        "TLLM_ENABLE_CACHE_TRANSFER_PERF_INFO": "1",
    }
    if ctx_attention_cp_size:
        env["TLLM_ATTENTION_CP_CONSISTENCY_CHECK"] = "1"
    _, ctx_workers, gen_workers, server, port, _ = setup_disagg_cluster(
        str(config_path),
        model_name=model_dir,
        env=env,
        cwd=str(tmp_path),
        server_start_timeout=5400,
        save_log=True,
        perf_metrics_output_dir=metrics_dir)
    try:
        _check_deepseek_v41_gsm8k(f"http://localhost:{port}",
                                  model_dir,
                                  tokenizer,
                                  tmp_path,
                                  metrics_dir=metrics_dir,
                                  transfer_dir=transfer_dir,
                                  attention_dp=attention_dp,
                                  dspark=not ctx_attention_cp_size)
        assert not build_worker_diag(ctx_workers + gen_workers, server)
        for worker in ctx_workers + gen_workers:
            with open(worker.log_path) as log:
                assert "Using KvCacheTransceiverV2" in log.read(
                ), worker.log_path
    except Exception:
        print_first_fatal_log_context(
            [*ctx_workers, *gen_workers, server],
            patterns=_FATAL_LOG_PATTERNS +
            ("Assertion `", "Assertion failed:", "CUDA error:"))
        raise
    finally:
        terminate(*ctx_workers, *gen_workers, server)


def _check_deepseek_v41_gsm8k(server_url: str,
                              model_dir: str,
                              tokenizer,
                              tmp_path,
                              *,
                              metrics_dir: str,
                              transfer_dir: str,
                              attention_dp: bool,
                              dspark: bool = True) -> set[str]:
    """Apply the same accuracy and handoff gates to local or multinode workers."""
    from defs.deepseek_v41_gsm8k import evaluate_gsm8k_server
    from defs.deepseek_v41_serving import MAX_NUM_TOKENS, build_smoke_cases

    seen_ids = set()
    with (tmp_path / "requests.jsonl").open("w") as evidence:
        for case in build_smoke_cases(tokenizer):
            outputs = []
            for streaming in (False, True):
                text, usage = _deepseek_v41_completion(server_url, model_dir,
                                                       case.prompt, streaming)
                request_id = _deepseek_v41_handoff(metrics_dir,
                                                   transfer_dir,
                                                   seen_ids,
                                                   attention_dp=attention_dp)
                seen_ids.add(request_id)
                evidence.write(
                    json.dumps(
                        dict(name=case.name,
                             stream=streaming,
                             text=text,
                             usage=usage,
                             disagg_request_id=request_id)) + "\n")
                evidence.flush()
                assert text.strip() == case.expected, (case.name, text)
                assert usage["completion_tokens"] > 1, (case.name, usage)
                if case.name == "long_recall":
                    assert usage["prompt_tokens"] > 4096 > MAX_NUM_TOKENS, usage
                outputs.append(text)
            assert outputs[0] == outputs[1], (case.name, outputs)
    evaluate_gsm8k_server(server_url,
                          model_dir,
                          tokenizer,
                          tmp_path / "gsm8k",
                          dspark=dspark)
    return seen_ids


@pytest.mark.timeout(GSM8K_TEST_TIMEOUT)
@skip_pre_blackwell
@pytest.mark.skip_less_device(6)
@pytest.mark.parametrize("model_path", ['DeepSeek-V4.1-Flash-NVFP4'])
def test_disaggregated_deepseek_v41_long_context_ctxcep2_gendp4(
        llm_venv, model_path, tmp_path) -> None:
    """Check long-prompt recall and multi-turn prefix reuse on an attention-CP2 context worker."""
    from defs.deepseek_v41_serving import (LONG_CONTEXT_MAX_SEQ_LEN,
                                           baseline_env, model_kwargs)

    from tensorrt_llm.tokenizer.deepseek_v41 import DeepseekV41Tokenizer

    model_dir = resolve_llm_model_path(model_path)
    tokenizer = DeepseekV41Tokenizer.from_pretrained(model_dir,
                                                     trust_remote_code=True,
                                                     local_files_only=True)
    config = {
        "model": model_dir,
        "hostname": "localhost",
        "backend": "pytorch",
        "return_perf_metrics": True
    }
    for role, tp_size in (("context_servers", 2), ("generation_servers", 4)):
        config[role] = model_kwargs(tp_size, attention_dp=True) | {
            "num_instances": 1,
            "max_seq_len": LONG_CONTEXT_MAX_SEQ_LEN,
            "cache_transceiver_config": {
                "backend": "NIXL",
                "transceiver_runtime": "PYTHON",
            },
        }
        kv_cache_config = config[role]["kv_cache_config"]
        # Size the pools from free memory; the baseline token cap holds no long prompt.
        del kv_cache_config["max_tokens"]
        # A fixed host tier, as in _run_deepseek_v41_gsm8k: both workers share the node.
        kv_cache_config["host_cache_size"] = 2 * (1 << 30)
    ctx = config["context_servers"]
    ctx.update(cuda_graph_config=None,
               disable_overlap_scheduler=True,
               speculative_config=None,
               max_num_tokens=16384)
    # Repeated prompts and later turns must hit the context worker's prefix cache.
    ctx["kv_cache_config"]["enable_block_reuse"] = True
    ctx.update(enable_attention_dp=False,
               enable_attention_cp=True,
               attention_cp_config={"min_split_tokens": 1024})
    config_path = tmp_path / "disagg.yaml"
    config_path.write_text(yaml.safe_dump(config))
    metrics_dir, transfer_dir = str(tmp_path / "metrics"), str(tmp_path /
                                                               "transfers")
    env = baseline_env(llm_venv._new_env) | {
        "TRTLLM_NIXL_KVCACHE_BACKEND": "UCX",
        "TRTLLM_NIXL_NUM_THREADS": "1",
        "TRTLLM_KVCACHE_TIME_OUTPUT_PATH": transfer_dir,
        "TLLM_ENABLE_CACHE_TRANSFER_PERF_INFO": "1",
        "TLLM_ATTENTION_CP_CONSISTENCY_CHECK": "1",
    }
    _, ctx_workers, gen_workers, server, port, _ = setup_disagg_cluster(
        str(config_path),
        model_name=model_dir,
        env=env,
        cwd=str(tmp_path),
        server_start_timeout=5400,
        save_log=True,
        perf_metrics_output_dir=metrics_dir)
    try:
        _check_deepseek_v41_long_context(f"http://localhost:{port}",
                                         model_dir,
                                         tokenizer,
                                         metrics_dir=metrics_dir,
                                         transfer_dir=transfer_dir)
        assert not build_worker_diag(ctx_workers + gen_workers, server)
    except Exception:
        print_first_fatal_log_context(
            [*ctx_workers, *gen_workers, server],
            patterns=_FATAL_LOG_PATTERNS +
            ("Assertion `", "Assertion failed:", "CUDA error:"))
        raise
    finally:
        terminate(*ctx_workers, *gen_workers, server)


def _deepseek_v41_ctx_reused_blocks(metrics_dir: str, request_id: str) -> int:
    from pathlib import Path

    for path in Path(metrics_dir).glob("perf_metrics-context-*.jsonl"):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if str(record.get("disagg_request_id", "")) == request_id:
                return record["perf_metrics"]["kv_cache_metrics"][
                    "num_reused_blocks"]
    raise AssertionError(f"No context record for request {request_id}")


def _check_deepseek_v41_long_context(server_url: str, model_dir: str, tokenizer,
                                     *, metrics_dir: str,
                                     transfer_dir: str) -> None:
    """Recall facts from long prompts, reuse prefixes over turns, then mix lengths."""
    from concurrent.futures import ThreadPoolExecutor

    from defs.deepseek_v41_serving import (TOKENS_PER_BLOCK, archive_document,
                                           archive_question, build_smoke_cases)

    def chat(messages: list[dict[str, str]]) -> str:
        return tokenizer.apply_chat_template(messages,
                                             tokenize=False,
                                             enable_thinking=False,
                                             add_generation_prompt=True)

    def num_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    seen_ids = set()

    def complete(prompt: str, streaming: bool, **extra_body) -> tuple[str, int]:
        text, _ = _deepseek_v41_completion(server_url, model_dir, prompt,
                                           streaming, **extra_body)
        request_id = _deepseek_v41_handoff(metrics_dir,
                                           transfer_dir,
                                           seen_ids,
                                           attention_dp=True)
        seen_ids.add(request_id)
        return text.strip(), _deepseek_v41_ctx_reused_blocks(
            metrics_dir, request_id)

    def assert_reused(reused_blocks: int, cached_prompt_tokens: int, label):
        # Reuse stops short of the prompt end by the bounded-replay rows.
        assert reused_blocks * TOKENS_PER_BLOCK >= 0.9 * cached_prompt_tokens, (
            label, reused_blocks, cached_prompt_tokens)

    # A fact in the first sentence; the repeated prompt must reuse its prefix.
    for index, target in enumerate((32768, 131072, 180000)):
        ledger, number = 47 + index, str(31337 + 7919 * index)
        assert num_tokens(number) > 1, number
        prompt = chat([{
            "role":
            "user",
            "content":
            archive_document(tokenizer, [(ledger, number)], target) +
            archive_question(ledger),
        }])
        length = num_tokens(prompt)
        conversation = {
            "conversation_params": {
                "conversation_id": f"ledger-{ledger}"
            }
        }
        for streaming in (False, True):
            text, reused = complete(prompt, streaming, **conversation)
            assert text == number, (length, streaming, text)
            if streaming:
                assert_reused(reused, length, ("repeat", length))

    # Three turns over one document; each turn extends the previous prompt.
    facts = [(11, "52817"), (22, "70493"), (33, "18266")]
    document = archive_document(tokenizer, facts, 120000)
    conversation = {"conversation_params": {"conversation_id": "archive"}}
    messages, previous_tokens = [], 0
    for turn, (ledger, number) in enumerate(facts):
        question = archive_question(ledger)
        messages.append({
            "role":
            "user",
            "content":
            document + question if turn == 0 else question
        })
        prompt = chat(messages)
        text, reused = complete(prompt, False, **conversation)
        assert text == number, (turn, text)
        if turn:
            assert_reused(reused, previous_tokens, ("turn", turn))
        previous_tokens = num_tokens(prompt)
        messages.append({"role": "assistant", "content": text})

    # One batch mixing split long prompts with prompts placed whole on a rank.
    jobs = []
    for index in range(2):
        ledger, number = 61 + index, str(24680 + 1357 * index)
        jobs.append((chat([{
            "role":
            "user",
            "content":
            archive_document(tokenizer, [(ledger, number)], 65536) +
            archive_question(ledger),
        }]), number))
    jobs += [(case.prompt, case.expected)
             for case in build_smoke_cases(tokenizer)
             if case.name != "long_recall"]
    with ThreadPoolExecutor(len(jobs)) as pool:
        texts = list(
            pool.map(
                lambda job: _deepseek_v41_completion(server_url, model_dir, job[
                    0], False)[0], jobs))
    for (_, expected), text in zip(jobs, texts):
        assert text.strip() == expected, (expected, text)


# The configs these Blackwell cases load pin moe_config.tactic trtllm_gen, whose
# implementations run on the SM100 family only.
@pytest.mark.timeout(12600)
@pytest.mark.parametrize("test_config", [
    pytest.param(TestConfig(model_path='DeepSeek-R1/DeepSeek-R1-0528-FP4-v2',
                            test_desc='deepseek_r1_v2_fp4_stress',
                            request_count=35000,
                            accuracy_threshold=0.92,
                            cancellation_rate=10,
                            cancellation_delay=0.5),
                 marks=(pytest.mark.skip_less_device(8), skip_no_sm100f)),
    pytest.param(TestConfig(model_path='DeepSeek-R1/DeepSeek-R1-0528-FP4-v2',
                            test_desc='deepseek_r1_v2_fp4_mtp_stress',
                            request_count=35000,
                            accuracy_threshold=0.90,
                            cancellation_rate=10,
                            cancellation_delay=0.5),
                 marks=(pytest.mark.skip_less_device(8), skip_no_sm100f)),
    pytest.param(TestConfig(model_path='gpt_oss/gpt-oss-120b',
                            test_desc='gpt_oss_120b_trtllm_stress',
                            request_count=60000,
                            accuracy_threshold=0.42,
                            cancellation_rate=10,
                            cancellation_delay=0.5),
                 marks=(pytest.mark.skip_less_device(4), skip_no_sm100f)),
    pytest.param(
        TestConfig(
            model_path='gpt_oss/gpt-oss-120b',
            test_desc='gpt_oss_120b_eagle_triton_stress',
            request_count=60000,
            accuracy_threshold=0.42,
            speculative_model_path='gpt_oss/gpt-oss-120b-Eagle3',
            cancellation_rate=10,
            cancellation_delay=0.5,
        ),
        marks=(pytest.mark.skip_less_device(8), skip_no_hopper),
    ),
    pytest.param(
        TestConfig(
            model_path='gpt_oss/gpt-oss-120b',
            test_desc='gpt_oss_120b_eagle_trtllm_stress',
            request_count=60000,
            accuracy_threshold=0.42,
            speculative_model_path='gpt_oss/gpt-oss-120b-Eagle3',
            cancellation_rate=10,
            cancellation_delay=0.5,
        ),
        marks=(pytest.mark.skip_less_device(8), skip_no_sm100f),
    ),
    pytest.param(TestConfig(model_path='gpt_oss/gpt-oss-120b',
                            test_desc='gpt_oss_120b_triton_stress',
                            request_count=30000,
                            accuracy_threshold=0.42,
                            cancellation_rate=10,
                            cancellation_delay=0.5),
                 marks=(pytest.mark.skip_less_device(4), skip_no_hopper)),
    pytest.param(TestConfig(model_path='Qwen3.5-4B-FP8',
                            test_desc='qwen3_5_4b_fp8_stress',
                            request_count=3000,
                            accuracy_threshold=0.72,
                            cancellation_rate=10,
                            cancellation_delay=0.5),
                 marks=(pytest.mark.skip_less_device(2), skip_no_hopper)),
    pytest.param(TestConfig(model_path='GLM-5-NVFP4',
                            test_desc='glm5_nvfp4_tp4_ep4_dp_stress',
                            request_count=35000,
                            accuracy_threshold=0.90,
                            cancellation_rate=10,
                            cancellation_delay=0.5),
                 marks=(pytest.mark.skip_less_device(8), skip_no_sm100f)),
    pytest.param(TestConfig(
        model_path='Qwen3/Qwen3-32B-FP8',
        test_desc='qwen3_32b_fp8_stress',
        request_count=10000,
        accuracy_threshold=0.42,
        speculative_model_path='Zhi-Create-Qwen3-32B-Eagle3',
        cancellation_rate=10,
        cancellation_delay=0.5),
                 marks=(pytest.mark.skip_less_device(8), skip_pre_hopper)),
],
                         ids=lambda x: x.test_desc)
@pytest.mark.parametrize("concurrency", [512], ids=lambda x: f"conc{x}")
@pytest.mark.parametrize("output_tokens", [1024],
                         ids=lambda x: f"output{x//1000}k")
@pytest.mark.parametrize("input_tokens", [8192],
                         ids=lambda x: f"input{x//1000}k")
def test_disaggregated_stress_test(disaggregated_test_root,
                                   disaggregated_example_root, llm_venv,
                                   test_config, input_tokens, output_tokens,
                                   concurrency, output_dir):
    # Unpack configuration from dataclass
    model_path = test_config.model_path
    test_desc = test_config.test_desc
    model_dir = resolve_llm_model_path(model_path)
    setup_model_symlink(llm_venv, model_dir, model_path)

    config_file = get_test_config(test_desc, disaggregated_example_root,
                                  os.path.dirname(__file__))

    # Resolve speculative_model to an absolute path for worker processes.
    if test_config.speculative_model_path is not None:
        spec_model_dir = f"{llm_models_root()}/{test_config.speculative_model_path}"
        setup_model_symlink(llm_venv, spec_model_dir,
                            test_config.speculative_model_path)
        with open(config_file, 'r') as f:
            patched_config = yaml.safe_load(f)
        patched_sections = []
        # Check top-level speculative_config first (current YAML layout), then
        # fall back to per-server blocks for older config shapes.
        top_spec = patched_config.get('speculative_config')
        if isinstance(top_spec, dict) and 'speculative_model' in top_spec:
            top_spec['speculative_model'] = spec_model_dir
            patched_sections.append('top-level')
        else:
            for section in ('context_servers', 'generation_servers'):
                spec = patched_config.get(section, {}).get('speculative_config')
                if spec is not None and 'speculative_model' in spec:
                    spec['speculative_model'] = spec_model_dir
                    patched_sections.append(section)
        if not patched_sections:
            raise AssertionError(
                f"{test_desc} sets speculative_model_path, but no "
                "speculative_config.speculative_model field was patched")
        patched_path = os.path.join(llm_venv.get_working_directory(),
                                    f"{test_desc}_patched.yaml")
        with open(patched_path, 'w') as f:
            yaml.safe_dump(patched_config, f)
        config_file = patched_path

    run_disaggregated_aiperf(config_file=config_file,
                             model_path=model_dir,
                             server_start_timeout=7200,
                             input_tokens=input_tokens,
                             output_tokens=output_tokens,
                             input_tokens_stddev=0,
                             output_tokens_stddev=output_tokens // 10,
                             concurrency=concurrency,
                             endpoint_type='completions',
                             request_count=test_config.request_count,
                             warmup_request_count=10,
                             streaming=False,
                             accuracy_test=True,
                             threshold=test_config.accuracy_threshold,
                             cancellation_rate=test_config.cancellation_rate,
                             cancellation_delay=test_config.cancellation_delay,
                             env=llm_venv._new_env,
                             cwd=llm_venv.get_working_directory(),
                             log_output_dir=output_dir)


def run_cancel_stress_test(server_url: str,
                           num_bursts: int = 5,
                           requests_per_burst: int = 32,
                           prompt_len_range: tuple = (2000, 8000),
                           cancel_after_range: tuple = (0.01, 0.1)):
    """
    Stress test that sends requests with large contexts and cancels them
    during prefill to test resource cleanup under cancellation.

    Args:
        server_url: The server URL (e.g., "http://localhost:8000")
        num_bursts: Number of request bursts to send
        requests_per_burst: Number of concurrent requests per burst
        prompt_len_range: (min, max) prompt length in tokens
        cancel_after_range: (min, max) seconds to wait before cancelling
    """
    import asyncio
    import random
    import time

    import aiohttp

    async def spam_and_cancel(session, req_id, url, prompt_len_range,
                              cancel_after_range):
        """Send a request and cancel it during prefill."""
        prompt_len = random.randint(prompt_len_range[0], prompt_len_range[1])
        prompt = "test " * (prompt_len // 5)

        payload = {
            "model": "test-model",
            "prompt": prompt,
            "max_tokens": 10,
            "stream": True
        }

        try:
            cancel_after = random.uniform(cancel_after_range[0],
                                          cancel_after_range[1])
            start = time.time()
            async with session.post(
                    f"{url}/v1/completions",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=60)) as resp:
                async for line in resp.content:
                    if time.time() - start > cancel_after:
                        # Force disconnect during prefill
                        break
        except Exception:
            pass  # Connection abort is expected

    async def run_bursts():
        async with aiohttp.ClientSession() as session:
            for burst_idx in range(num_bursts):
                tasks = [
                    spam_and_cancel(session, i, server_url, prompt_len_range,
                                    cancel_after_range)
                    for i in range(requests_per_burst)
                ]
                await asyncio.gather(*tasks)
                logger.info(
                    f"Completed burst {burst_idx + 1}/{num_bursts} ({requests_per_burst} requests)"
                )
                await asyncio.sleep(0.05)

    asyncio.run(run_bursts())


# ---------------------------------------------------------------------------
# Mixed-stress client (TRTLLM-12154)
#
# Exercises in-batch feature mixing: structured output (xgrammar JSON schema)
# alongside free-text, varied temperature, varied input length, and
# cancellations — all in the same scheduling step.
#
# Architecture:
#   run_disaggregated_mixed_stress  — cluster wrapper (mirrors run_disaggregated_cancel_test)
#     └─ _run_mixed_stress_async    — asyncio entry point
#          └─ _send_mixed_request   — per-request coroutine (mirrors spam_and_cancel)
#
# Per-request spec dec toggling is NOT supported in the PyTorch backend
# (py_disable_speculative_decoding is only settable batch-wide, not via the
# HTTP API), so spec dec is a server-startup knob only and is not a profile
# dimension here.
# ---------------------------------------------------------------------------


@dataclass
class _MixedStressProfile:
    """One request variant in the mixed-stress run."""
    name: str
    weight: float  # relative sampling weight; normalised at runtime
    input_len_range: tuple  # (min_tokens, max_tokens) for synthetic prompt
    output_len: int
    temperature: float
    # JSON schema passed as response_format. None → free-text completion.
    structured_output_schema: dict
    # Whether this request is cancelled mid-stream (excluded from accuracy).
    cancel: bool
    # Fixed prompt to send verbatim. None → synthetic filler sized to
    # input_len_range. Structured profiles need a real instruction so the
    # model has content to emit; otherwise guided decoding degenerates into
    # whitespace padding that never closes the JSON.
    prompt: str = None
    # Free-text accuracy criteria (ignored for structured/cancel):
    #   expected_substring set → success requires it in the output (real
    #     correctness check; use with temperature=0 for determinism).
    #   min_content_chars > 0  → success requires that many non-whitespace
    #     chars (a "produced real content" check for stochastic profiles;
    #     tolerant of run-on generation that hits the length cap, which is
    #     legitimate at high temperature).
    #   neither                → loose: success once the stream completes
    #     (for context-stress profiles whose output content is secondary).
    expected_substring: str = None
    min_content_chars: int = 0
    # When False, the profile still drives load (and counts toward
    # incomplete_rate) but is excluded from the accuracy metric — for pure
    # input/length stress where output content isn't validated.
    count_accuracy: bool = True


def _profile_accuracy_metric(profile):
    """Which per-request field measures this profile's accuracy.

    Returns the result key to sum in the accuracy numerator ("json_valid" for
    structured output, "success" for free-text/long-context), or None if the
    profile is excluded from accuracy entirely (cancellations, pure stress
    profiles). This is the single source of truth for accuracy bucketing — the
    aggregation derives from it rather than matching on profile names.
    """
    if profile.cancel or not profile.count_accuracy:
        return None
    if profile.structured_output_schema is not None:
        return "json_valid"
    return "success"


# Default profile mix. Weights are relative; they are normalised in
# _run_mixed_stress_async.
_DEFAULT_MIXED_STRESS_PROFILES = [
    _MixedStressProfile(
        name='free_text_low_temp',
        weight=25.0,
        input_len_range=(512, 2048),  # unused: prompt is fixed below
        output_len=256,
        temperature=0.0,
        structured_output_schema=None,
        cancel=False,
        # Greedy + known-answer prompt → deterministic correctness check.
        prompt="What is the capital of France? Answer in one word.",
        expected_substring="paris",
    ),
    _MixedStressProfile(
        name='free_text_high_temp',
        weight=15.0,
        input_len_range=(512, 2048),  # unused: prompt is fixed below
        output_len=256,
        temperature=1.0,
        structured_output_schema=None,
        cancel=False,
        # Open-ended generative prompt → reliably produces real text at high
        # temperature (it will run to the length cap, which is fine). No exact
        # content to check; require that it produced real (non-whitespace)
        # content rather than empty/degenerate output.
        prompt="Write a short story about a traveler who discovers a "
        "hidden village in the mountains.",
        min_content_chars=50,
    ),
    _MixedStressProfile(
        name='structured_output',
        weight=30.0,
        input_len_range=(256, 1024),  # unused: prompt is fixed below
        output_len=256,
        temperature=0.0,
        # A concrete instruction that matches the schema below. The model needs
        # real content to emit; with a filler prompt it just pads whitespace
        # until the token cap and never closes the JSON.
        prompt=("Create a JSON object with a key \"pets\" whose value is an "
                "array of 4 to 5 objects, each with a \"name\" (a pet's name) "
                "and a \"species\". Respond with only the JSON object."),
        structured_output_schema={
            "type": "object",
            "properties": {
                "pets": {
                    "type": "array",
                    "minItems": 4,
                    "maxItems": 5,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "maxLength": 20
                            },
                            "species": {
                                "type": "string",
                                "maxLength": 20
                            },
                        },
                        "required": ["name", "species"],
                    },
                }
            },
            "required": ["pets"],
        },
        cancel=False,
    ),
    _MixedStressProfile(
        name='long_context',
        weight=15.0,
        input_len_range=(6000, 8192),
        output_len=256,
        temperature=0.7,
        structured_output_schema=None,
        cancel=False,
    ),
    _MixedStressProfile(
        name='mid_length_stress',
        weight=20.0,
        input_len_range=(512, 2048),
        output_len=256,
        temperature=0.7,
        structured_output_schema=None,
        cancel=False,
        # Pure input-length stress over the mid range (the accuracy-checked
        # free-text profiles now use fixed short prompts). Output content is
        # not validated, so keep it out of the accuracy metric; it still
        # counts toward incomplete_rate.
        count_accuracy=False,
    ),
    _MixedStressProfile(
        name='cancel',
        weight=15.0,
        input_len_range=(2000, 8000),
        output_len=64,
        temperature=0.7,
        structured_output_schema=None,
        cancel=True,
    ),
]


async def _send_mixed_request(session,
                              server_url: str,
                              profile: _MixedStressProfile,
                              results: list,
                              model_name: str = "test-model") -> None:
    """Send one request according to profile and record the outcome.

    Three behaviors keyed on profile:
    - cancel: stream until cancel_after seconds then disconnect (success stays False)
    - structured_output: drain full stream, assemble text, validate JSON schema
    - free-text / long-context: drain full stream, mark success
    """
    import random

    if profile.prompt is not None:
        prompt = profile.prompt
    else:
        prompt_len = random.randint(*profile.input_len_range)
        prompt = "test " * (prompt_len // 5)

    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": profile.output_len,
        "temperature": profile.temperature,
        "stream": True,
    }
    if profile.structured_output_schema is not None:
        payload["response_format"] = {
            "type": "json",
            "schema": profile.structured_output_schema,
        }

    should_cancel = profile.cancel
    cancel_after = random.uniform(0.01, 0.1) if should_cancel else None

    result = {
        "profile": profile.name,
        "success": False,
        "json_valid": None,
        "latency_ms": 0.0,
        "cancelled": should_cancel,
        "timed_out": False,
        "server_rejected": False,
        "rejection_detail": None,  # diagnostic: HTTP status or exception class
    }

    start = time.monotonic()
    try:
        async with session.post(
                f"{server_url}/v1/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=120)) as resp:
            assembled = []
            finish_reason = None
            done_received = False
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[len("data:"):].strip()
                if chunk == "[DONE]":
                    done_received = True
                    break
                if cancel_after is not None and time.monotonic(
                ) - start > cancel_after:
                    break  # force disconnect during generation
                try:
                    data = json.loads(chunk)
                    choice = data.get("choices", [{}])[0]
                    fr = choice.get("finish_reason")
                    if fr is not None:
                        finish_reason = fr
                    assembled.append(choice.get("text", ""))
                except (json.JSONDecodeError, IndexError, KeyError):
                    pass

            # done_received: server sent explicit SSE terminator
            # finish_reason check: server ended with a final chunk carrying
            # finish_reason (trtllm-serve does not send data: [DONE])
            completed = done_received or finish_reason in ("stop", "length")
            text = "".join(assembled)
            if not should_cancel and completed:
                if profile.structured_output_schema is not None:
                    try:
                        parsed = json.loads(text)
                        required = profile.structured_output_schema.get(
                            "required", [])
                        result["json_valid"] = all(k in parsed
                                                   for k in required)
                    except json.JSONDecodeError:
                        result["json_valid"] = False
                    result["success"] = result["json_valid"]
                elif profile.expected_substring is not None:
                    # Deterministic correctness check (greedy profiles).
                    result["success"] = (profile.expected_substring.lower()
                                         in text.lower())
                elif profile.min_content_chars > 0:
                    # Stochastic profile: no exact content to match, but require
                    # real (non-whitespace) output rather than empty/degenerate.
                    content_chars = sum(1 for c in text if not c.isspace())
                    result["success"] = (content_chars
                                         >= profile.min_content_chars)
                else:
                    # Loose: stream completed (context/length-stress profiles).
                    result["success"] = True
            elif not should_cancel and not completed:
                # Server closed the stream without a valid completion
                # (e.g. kv_transfer_timeout cancellation, error response).
                result["server_rejected"] = True
                result[
                    "rejection_detail"] = f"http_{resp.status}_incomplete_stream"
    except asyncio.TimeoutError:
        if not should_cancel:
            # 120s aiohttp client timeout: server never responded in time.
            result["timed_out"] = True
        # else: cancel-break may race the deadline; ignore the timeout.
    except (aiohttp.ClientError, OSError) as e:
        if not should_cancel:
            # Transport error on a non-cancel request (e.g. abrupt RST from
            # server-side cancellation). HTTP error statuses do not reach here
            # (the response is streamed, not raise_for_status'd) — those flow
            # through the incomplete-stream path above.
            result["server_rejected"] = True
            result["rejection_detail"] = f"{type(e).__name__}({e})"
        # else: connection abort on intentional cancel is expected
    finally:
        result["latency_ms"] = (time.monotonic() - start) * 1000
        results.append(result)


async def _run_mixed_stress_async(
        server_url: str,
        profiles: list,
        total_requests: int,
        concurrency: int,
        model_name: str = "test-model",
        progress_callback=None,
        progress_interval: int = 30,
        workers=None,
        early_abort_rejection_rate: float = 0.05) -> dict:
    """Drive total_requests requests at the given concurrency level.

    Returns a summary dict with per-profile counts and overall metrics:

    accuracy_score = (free_text_successes + json_valid_count)
                     / completed_non_cancel_requests
    Cancelled, timed-out, and server-rejected requests are excluded from the
    accuracy denominator — accuracy reflects only requests that finished.

    incomplete_rate = (timed_out + server_rejected) / non_cancelled_total
    timed_out: client-side 120s aiohttp timeout (server never responded).
    server_rejected: server closed stream without valid completion (e.g.
        kv_transfer_timeout cancellation, error response, connection reset).
    Both are reported individually for diagnostics and summed as incomplete_rate
    for gating.
    """
    import random

    weights = [p.weight for p in profiles]
    sem = asyncio.Semaphore(concurrency)
    results = []

    async def bounded(coro):
        async with sem:
            await coro

    abort_reason = []

    async def _progress_monitor(gather_task):
        start = time.monotonic()
        while True:
            await asyncio.sleep(progress_interval)
            done = len(results)
            if done >= total_requests:
                break
            elapsed = time.monotonic() - start
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total_requests - done) / rate if rate > 0 else float('inf')
            eta_str = f"{eta:.0f}s" if eta != float('inf') else "unknown"
            print(
                f"[mixed-stress] {done}/{total_requests} "
                f"({100 * done / total_requests:.0f}%) "
                f"elapsed={elapsed:.0f}s rate={rate:.1f} req/s ETA={eta_str}",
                flush=True)
            if progress_callback:
                progress_callback(done, total_requests, rate, eta)

            # Early-abort checks: worker crash or high rejection rate.
            reason = None
            if workers:
                crashed = _crashed_workers(workers)
                if crashed:
                    parts = [
                        f"{w.log_path or 'worker'} (rc={w.process.poll()})"
                        for w in crashed
                    ]
                    reason = f"worker(s) crashed: {parts}"
            if reason is None and done > 0:
                rejected = sum(1 for r in results if r["server_rejected"])
                if rejected / done > early_abort_rejection_rate:
                    reason = (
                        f"rejection rate {rejected}/{done} "
                        f"({100*rejected/done:.0f}%) exceeds "
                        f"{100*early_abort_rejection_rate:.0f}% threshold")
            if reason:
                abort_reason.append(reason)
                print(f"[mixed-stress] aborting early: {reason}", flush=True)
                gather_task.cancel()
                return

    async with aiohttp.ClientSession() as session:
        chosen_profiles = random.choices(profiles,
                                         weights=weights,
                                         k=total_requests)
        tasks = [
            bounded(
                _send_mixed_request(session, server_url, p, results,
                                    model_name)) for p in chosen_profiles
        ]

        async def _run_all():
            await asyncio.gather(*tasks)

        gather_task = asyncio.create_task(_run_all())
        monitor = asyncio.create_task(_progress_monitor(gather_task))
        try:
            await gather_task
        except asyncio.CancelledError:
            pass
        finally:
            monitor.cancel()

    # Aggregate
    per_profile: dict = {}
    for r in results:
        p = per_profile.setdefault(
            r["profile"], {
                "total": 0,
                "success": 0,
                "json_valid": 0,
                "cancelled": 0,
                "timed_out": 0,
                "server_rejected": 0,
                "rejection_details": {},
            })
        p["total"] += 1
        for key in ("success", "json_valid", "cancelled", "timed_out",
                    "server_rejected"):
            if r[key]:
                p[key] += 1
        if r["rejection_detail"]:
            rd = p["rejection_details"]
            rd[r["rejection_detail"]] = rd.get(r["rejection_detail"], 0) + 1

    def _completed(v):
        return v["total"] - v["cancelled"] - v["timed_out"] - v[
            "server_rejected"]

    metric_by_name = {p.name: _profile_accuracy_metric(p) for p in profiles}
    accuracy_ok = 0
    accuracy_denom = 0
    for k, v in per_profile.items():
        metric = metric_by_name.get(k)
        # Annotate each profile with its accuracy contribution so callers can
        # spot a category that silently produced nothing. metric is None for
        # profiles excluded from accuracy (e.g. cancellations).
        v["accuracy_metric"] = metric
        if metric is None:
            v["accuracy_completed"] = 0
            v["accuracy_ok"] = 0
            v["accuracy_rate"] = None
            continue
        ok = v[metric]
        completed = _completed(v)
        v["accuracy_completed"] = completed
        v["accuracy_ok"] = ok
        v["accuracy_rate"] = (ok / completed) if completed > 0 else None
        accuracy_ok += ok
        accuracy_denom += completed
    accuracy_score = accuracy_ok / accuracy_denom if accuracy_denom > 0 else 0.0

    total_non_cancelled = sum(v["total"] - v["cancelled"]
                              for v in per_profile.values())
    total_timed_out = sum(v["timed_out"] for v in per_profile.values())
    total_server_rejected = sum(v["server_rejected"]
                                for v in per_profile.values())
    incomplete_rate = ((total_timed_out + total_server_rejected) /
                       total_non_cancelled if total_non_cancelled > 0 else 0.0)

    # Merge per-profile rejection_details into a global breakdown
    all_rejection_details: dict = {}
    for v in per_profile.values():
        for reason, count in v["rejection_details"].items():
            all_rejection_details[reason] = (
                all_rejection_details.get(reason, 0) + count)

    return {
        "per_profile": per_profile,
        "accuracy_score": accuracy_score,
        "incomplete_rate": incomplete_rate,
        "timed_out": total_timed_out,
        "server_rejected": total_server_rejected,
        "rejection_details": all_rejection_details,
        "aborted_early": abort_reason or None,
    }


async def _warmup_requests(server_url: str, profiles: list, count: int,
                           concurrency: int, model_name: str) -> None:
    """Send `count` requests and discard their results to warm the cluster.

    The first request of each shape pays a one-time autotuner/compile cost
    (~20s host-steps observed on B200). Running those here, before the measured
    run, keeps them out of the accuracy/incomplete accounting and out of the
    heartbeat-eviction path (a worker stuck in a 20s step exceeds even the 10s
    PRODUCTION_CLUSTER_TIMINGS inactive timeout and gets evicted under a
    high-concurrency flood). Failures are ignored — the only goal is to
    trigger the autotuner across the profile mix.
    """
    import random

    weights = [p.weight for p in profiles]
    sem = asyncio.Semaphore(concurrency)
    sink: list = []  # discarded; _send_mixed_request swallows its own errors

    async def bounded(coro):
        async with sem:
            await coro

    async with aiohttp.ClientSession() as session:
        chosen = random.choices(profiles, weights=weights, k=count)
        tasks = [
            bounded(
                _send_mixed_request(session, server_url, p, sink, model_name))
            for p in chosen
        ]
        await asyncio.gather(*tasks, return_exceptions=True)


def run_disaggregated_mixed_stress(example_dir: str,
                                   config_file: str,
                                   model_path: str,
                                   total_requests: int = 10000,
                                   concurrency: int = 512,
                                   accuracy_threshold: float = 0.42,
                                   incomplete_threshold: float = 0.05,
                                   per_profile_min_sample: int = 10,
                                   warmup_request_count: int = None,
                                   profiles: list = None,
                                   server_start_timeout: int = 600,
                                   env=None,
                                   cwd=None,
                                   startup_callback=None,
                                   progress_callback=None,
                                   share_jit_builds: bool = False) -> None:
    """Run the Qwen3-32B FP8 Eagle3 mixed-stress test.

    Spins up a disaggregated cluster, drives total_requests heterogeneous
    requests (free-text, structured output, varied length, cancellations) at
    the given concurrency, checks accuracy_score >= accuracy_threshold, then
    verifies server health via disagg_client.py.

    Mirrors run_disaggregated_cancel_test for cluster setup/teardown.

    Default total_requests is 10000, a conservative starting point chosen
    to keep CI runtime manageable. The target workload (TRTLLM-12154) runs
    20-100k requests per stability run; 10k covers the feature-mixing code
    paths without the full wall-clock cost.

    Request phase scales roughly linearly with request count on 8x B200:
    the 60-request smoke variant runs in ~2 min of requests, a 5k run in
    ~14 min, and the 10k full variant ~32 min (plus ~1.5 min server
    startup). Each request profile is validated for real content
    (structured JSON schema, greedy known-answer, generative min-content),
    so a healthy cluster scores ~1.0 accuracy.

    Default concurrency is 512 rather than the ~32 typical of production
    stability runs. Higher concurrency exercises more in-flight request
    overlap and is more likely to surface scheduler/KV-cache/dispatcher
    races. Validated against the target workload spec (TRTLLM-12154).
    """
    if profiles is None:
        profiles = _DEFAULT_MIXED_STRESS_PROFILES

    run_env = env.copy() if env else os.environ.copy()
    run_env["UCX_MM_ERROR_HANDLING"] = "y"

    setup_start = time.monotonic()
    config, ctx_workers, gen_workers, disagg_server, server_port, work_dir = \
        setup_disagg_cluster(config_file, model_name=model_path, env=run_env,
                             cwd=cwd, server_start_timeout=server_start_timeout,
                             save_log=True, startup_callback=startup_callback,
                             disagg_cluster_overrides=PRODUCTION_CLUSTER_TIMINGS,
                             share_jit_builds=share_jit_builds)
    print(f"[startup] cluster ready in {time.monotonic() - setup_start:.1f}s",
          flush=True)

    server_host = config.get("hostname", "localhost")
    server_url = f"http://{server_host}:{server_port}"

    try:
        if not wait_for_server(
                server_host, server_port, timeout_seconds=server_start_timeout):
            raise RuntimeError(
                f"Disaggregated server did not become ready within "
                f"{server_start_timeout}s")

        # Pay the one-time autotuner cost before the measured run. The first
        # request of each shape triggers a ~20s autotuner host-step; left in
        # the measured run at high concurrency, a worker stuck in that step
        # exceeds even the 10s PRODUCTION_CLUSTER_TIMINGS inactive timeout
        # and is evicted mid-run, causing "Cluster is not ready" 500s.
        # Default count = ~20s at the ~6 req/s observed in the 5k B200 run;
        # results are discarded.
        if warmup_request_count is None:
            warmup_request_count = 120
        print(
            f"[mixed-stress] warmup: {warmup_request_count} requests "
            f"(results discarded)",
            flush=True)
        asyncio.run(
            _warmup_requests(server_url, profiles, warmup_request_count,
                             concurrency, model_path))

        summary = asyncio.run(
            _run_mixed_stress_async(
                server_url,
                profiles,
                total_requests,
                concurrency,
                model_name=model_path,
                progress_callback=progress_callback,
                workers=ctx_workers + gen_workers,
                early_abort_rejection_rate=incomplete_threshold))

        print(
            f"Mixed stress summary: "
            f"accuracy={summary['accuracy_score']:.3f} "
            f"incomplete_rate={summary['incomplete_rate']:.3f} "
            f"(timed_out={summary['timed_out']} "
            f"server_rejected={summary['server_rejected']})\n"
            f"per_profile:\n{json.dumps(summary['per_profile'], indent=2)}",
            flush=True)
        if summary["rejection_details"]:
            print(
                f"Mixed stress rejection breakdown:\n"
                f"{json.dumps(summary['rejection_details'], indent=2)}",
                flush=True)

        # Per-profile accuracy rates. Pooled accuracy can hide a category that
        # silently produced nothing (e.g. structured output scoring 0% while
        # free-text carries the average), so surface each profile's rate and
        # fail on any profile that had enough completions but zero successes.
        dead_profiles = []
        for name, v in summary["per_profile"].items():
            if v["accuracy_metric"] is None:
                continue
            rate = v["accuracy_rate"]
            rate_str = f"{rate:.3f}" if rate is not None else "n/a"
            print(
                f"[mixed-stress] profile {name}: "
                f"{v['accuracy_ok']}/{v['accuracy_completed']} "
                f"({v['accuracy_metric']}) rate={rate_str}",
                flush=True)
            if (v["accuracy_completed"] >= per_profile_min_sample
                    and v["accuracy_ok"] == 0):
                dead_profiles.append(f"{name} (0/{v['accuracy_completed']})")

        if summary["aborted_early"]:
            raise RuntimeError(f"[mixed-stress] aborted early: "
                               f"{'; '.join(summary['aborted_early'])}")

        if dead_profiles:
            raise AssertionError(
                f"Mixed stress: profile(s) produced zero successful results "
                f"despite >= {per_profile_min_sample} completed requests: "
                f"{dead_profiles}. A whole request category is silently "
                f"failing while pooled accuracy stays above threshold.")

        score = summary["accuracy_score"]
        if score < accuracy_threshold:
            raise AssertionError(
                f"Mixed stress accuracy {score:.3f} below threshold "
                f"{accuracy_threshold:.3f}. Per-profile: "
                f"{summary['per_profile']}")

        incomplete = summary["incomplete_rate"]
        if incomplete > incomplete_threshold:
            raise AssertionError(
                f"Mixed stress incomplete_rate {incomplete:.3f} above threshold "
                f"{incomplete_threshold:.3f} "
                f"(timed_out={summary['timed_out']} "
                f"server_rejected={summary['server_rejected']} "
                f"details={summary['rejection_details']})")

        # Verify server still healthy after the stress run.
        # Probe /v1/chat/completions (not /v1/models) — the known failure mode
        # is the event loop dying while /v1/models keeps returning 200.
        client_config = config.copy()
        client_config["port"] = server_port
        client_config["hostname"] = server_host
        temp_fd, client_config_file = tempfile.mkstemp(suffix='.yaml',
                                                       dir=work_dir)
        with os.fdopen(temp_fd, 'w') as f:
            yaml.dump(client_config, f)

        client_dir = f"{example_dir}/clients"
        client_cmd = [
            'python3', f'{client_dir}/disagg_client.py', '-c',
            client_config_file, '-p', f'{client_dir}/prompts.json',
            '--ignore-eos', '--server-start-timeout',
            str(server_start_timeout)
        ]
        all_worker_procs = [w.process for w in ctx_workers + gen_workers]
        check_call(client_cmd,
                   env=run_env,
                   poll_procs=all_worker_procs + [disagg_server.process])

    except Exception:
        logger.error("Mixed stress test failed")
        raise
    finally:
        diag = build_worker_diag(ctx_workers + gen_workers, disagg_server)
        if diag:
            print(f"[mixed-stress] worker health:{diag}", flush=True)
        terminate(*ctx_workers, *gen_workers, disagg_server)
    if diag:
        raise AssertionError(f"Mixed stress detected worker failure.{diag}")


def run_disaggregated_cancel_test(example_dir,
                                  test_desc,
                                  env=None,
                                  num_bursts=64,
                                  requests_per_burst=64,
                                  server_start_timeout=1200,
                                  model_path=None,
                                  cwd=None):
    """Run disaggregated test with request cancellation stress test."""
    run_env = env.copy()

    config_file = get_test_config(test_desc, example_dir,
                                  os.path.dirname(__file__))
    config, ctx_workers, gen_workers, disagg_server, server_port, work_dir = \
        setup_disagg_cluster(config_file, model_name=model_path, env=run_env, cwd=cwd,
                             server_start_timeout=server_start_timeout)

    server_host = config.get("hostname", "localhost")
    server_url = f"http://{server_host}:{server_port}"

    try:
        # Wait for server to be ready
        if not wait_for_server(
                server_host, server_port, timeout_seconds=server_start_timeout):
            raise RuntimeError(
                f"Disaggregated server did not become ready within {server_start_timeout} seconds"
            )

        # Run the cancel stress test
        run_cancel_stress_test(server_url,
                               num_bursts=num_bursts,
                               requests_per_burst=requests_per_burst)

        # Create a temporary client config with the correct dynamic port
        client_config = config.copy()
        client_config["port"] = server_port
        client_config["hostname"] = server_host
        temp_fd, client_config_file = tempfile.mkstemp(suffix='.yaml',
                                                       dir=work_dir)
        with os.fdopen(temp_fd, 'w') as f:
            yaml.dump(client_config, f)

        # Verify server is still healthy after stress test by sending a normal request
        client_dir = f"{example_dir}/clients"
        client_cmd = [
            'python3', f'{client_dir}/disagg_client.py', '-c',
            client_config_file, '-p', f'{client_dir}/prompts.json',
            '--ignore-eos', '--server-start-timeout',
            str(server_start_timeout)
        ]
        all_worker_procs = [w.process for w in ctx_workers + gen_workers]
        check_call(client_cmd,
                   env=env,
                   poll_procs=all_worker_procs + [disagg_server.process])

    except Exception:
        logger.error("Cancel test failed")
        raise
    finally:
        terminate(*ctx_workers, *gen_workers, disagg_server)
        shutil.rmtree(work_dir, ignore_errors=True)


@pytest.mark.skip_less_device(4)
@pytest.mark.skip_less_device_memory(40000)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-bf16'],
                         indirect=True)
def test_disaggregated_cancel_large_context_requests(disaggregated_test_root,
                                                     disaggregated_example_root,
                                                     llm_venv,
                                                     deepseek_v3_model_root):
    """
    Test that the disaggregated server handles request cancellations gracefully.

    This test sends bursts of requests with large contexts and cancels them
    during prefill to stress test resource cleanup.
    """
    setup_model_symlink(llm_venv, deepseek_v3_model_root,
                        "DeepSeek-V3-Lite/bf16")

    run_disaggregated_cancel_test(disaggregated_example_root,
                                  "cancel_stress_test",
                                  env=llm_venv._new_env,
                                  num_bursts=5,
                                  requests_per_burst=32,
                                  model_path=deepseek_v3_model_root,
                                  cwd=llm_venv.get_working_directory())


@pytest.mark.skip_less_device(4)
def test_disaggregated_logprobs_serving(disaggregated_test_root,
                                        disaggregated_example_root, llm_venv):
    """Test logprobs via OpenAI API in disaggregated serving with multi-GPU TP.

    Covers the RCCA scenario (NVBug 5926823): disaggregated + streaming + logprobs,
    where the context worker returns prefill result (request_type=generation_only)
    to the generation worker. Ensures LogProbStorage flows correctly across the
    context/gen boundary without AttributeError on cum_log_probs.
    """

    async def iter_sse_chunks(resp):
        """Yield parsed JSON chunks from an OpenAI SSE stream."""
        async for line in resp.content:
            decoded = line.decode("utf-8").strip()
            if not decoded.startswith("data: "):
                continue
            data_str = decoded[len("data: "):]
            if data_str == "[DONE]":
                break
            try:
                yield json.loads(data_str)
            except json.JSONDecodeError:
                continue

    async def collect_streaming_logprobs(resp, api_type):
        """Parse SSE stream and return (tokens, logprobs) lists."""
        tokens, logprobs = [], []
        async for chunk in iter_sse_chunks(resp):
            choices = chunk.get("choices", [])
            if not choices:
                continue
            lp_data = choices[0].get("logprobs")
            if not lp_data:
                continue
            if api_type == "completions":
                tokens.extend(lp_data.get("tokens", []))
                logprobs.extend(lp_data.get("token_logprobs", []))
            else:
                for item in lp_data.get("content", []):
                    tokens.append(item.get("token"))
                    logprobs.append(item.get("logprob"))
        return tokens, logprobs

    def extract_logprobs(result, api_type):
        """Extract (tokens, logprobs) from non-streaming OpenAI response."""
        choices = result.get("choices", [])
        assert len(choices) > 0, "Response should have choices"
        if api_type == "completions":
            lp_data = choices[0].get("logprobs")
            assert lp_data is not None, "Response should contain logprobs"
            tokens = lp_data.get("tokens", [])
            logprobs = lp_data.get("token_logprobs", [])
            assert len(tokens) == len(logprobs), (
                f"count mismatch: {len(logprobs)} logprobs "
                f"for {len(tokens)} tokens")
            return tokens, logprobs
        lp_obj = choices[0].get("logprobs")
        assert lp_obj is not None, "Response should contain logprobs"
        content = lp_obj.get("content", [])
        tokens = [item.get("token") for item in content]
        logprobs = [item.get("logprob") for item in content]
        return tokens, logprobs

    model_path = "Qwen3/Qwen3-8B"
    model_dir = f"{llm_models_root()}/{model_path}"
    setup_model_symlink(llm_venv, model_dir, model_path)

    config_file = get_test_config("qwen3_8b", disaggregated_example_root,
                                  os.path.dirname(__file__))

    env = llm_venv._new_env.copy()
    ctx_workers, gen_workers, disagg_server, work_dir = [], [], None, None
    config, ctx_workers, gen_workers, disagg_server, server_port, work_dir = \
        setup_disagg_cluster(config_file, env=env,
                             model_name=model_dir,
                             cwd=llm_venv.get_working_directory(),
                             server_start_timeout=600)

    server_host = config.get("hostname", "localhost")
    server_url = f"http://{server_host}:{server_port}"
    model_name = model_path
    max_tokens = 20
    timeout = aiohttp.ClientTimeout(total=120)
    # Use emoji prompt to also stress-test multi-byte tokenizer handling
    prompt = "I love coding 🚀 and AI."

    async def check_logprobs():
        async with aiohttp.ClientSession() as session:
            for api_type in ("completions", "chat"):
                url = (f"{server_url}/v1/completions"
                       if api_type == "completions" else
                       f"{server_url}/v1/chat/completions")

                def make_payload(prompt, stream, _api_type=api_type):
                    base = {
                        "max_tokens": max_tokens,
                        "logprobs": 1 if _api_type == "completions" else True,
                        "stream": stream,
                        "temperature": 0
                    }
                    if _api_type == "completions":
                        return {"model": model_name, "prompt": prompt, **base}
                    return {
                        "model": model_name,
                        "messages": [{
                            "role": "user",
                            "content": prompt
                        }],
                        **base
                    }

                # 1) Streaming vs non-streaming consistency check.
                # Block reuse is on, and a cold prefill is not bit-identical
                # to a reused prefix. Issue the non-streaming request twice
                # and keep the second result so both sides of the comparison
                # hit the reuse path.
                for _ in range(2):
                    async with session.post(url,
                                            json=make_payload(prompt, False),
                                            timeout=timeout) as resp:
                        assert resp.status == 200, \
                            f"[{api_type}] non-streaming: {await resp.text()}"
                        ns_tokens, ns_logprobs = extract_logprobs(
                            await resp.json(), api_type)

                async with session.post(url,
                                        json=make_payload(prompt, True),
                                        timeout=timeout) as resp:
                    assert resp.status == 200, \
                        f"[{api_type}] streaming: {await resp.text()}"
                    st_tokens, st_logprobs = \
                        await collect_streaming_logprobs(resp, api_type)

                assert ns_tokens == st_tokens, (
                    f"[{api_type}] streaming vs non-streaming tokens mismatch")
                assert len(ns_logprobs) == len(st_logprobs), (
                    f"[{api_type}] logprobs length: "
                    f"{len(ns_logprobs)} vs {len(st_logprobs)}")
                comparable = 0
                for i, (n, s) in enumerate(
                        zip(ns_logprobs, st_logprobs, strict=True)):
                    if n is None or s is None:
                        continue
                    comparable += 1
                    rtol, atol = (1e-3, 1e-4) if api_type == "chat" else (1e-4,
                                                                          1e-5)
                    assert np.isclose(n, s, rtol=rtol, atol=atol), \
                        f"[{api_type}] logprob mismatch at {i}: {n} vs {s}"
                assert comparable > 0, (
                    f"[{api_type}] no comparable logprobs found")

                # 2) Chat API with top_logprobs (requires gather_generation_logits)
                if api_type == "chat":
                    top_lp_payload = {
                        "model": model_name,
                        "messages": [{
                            "role": "user",
                            "content": prompt
                        }],
                        "max_tokens": max_tokens,
                        "logprobs": True,
                        "top_logprobs": 3,
                        "stream": False,
                        "temperature": 0,
                    }
                    async with session.post(f"{server_url}/v1/chat/completions",
                                            json=top_lp_payload,
                                            timeout=timeout) as resp:
                        assert resp.status == 200, (
                            f"[chat/top_logprobs] {resp.status}: "
                            f"{await resp.text()}")
                        result = await resp.json()
                    lp_obj = result["choices"][0].get("logprobs")
                    assert lp_obj is not None, "top_logprobs response should have logprobs"
                    content = lp_obj.get("content", [])
                    assert len(
                        content) > 0, "top_logprobs content should be non-empty"
                    for item in content:
                        top_lps = item.get("top_logprobs")
                        assert top_lps is not None and len(top_lps) > 0, (
                            f"top_logprobs should be non-empty when requested: {item}"
                        )
                        for tl in top_lps:
                            assert "token" in tl and "logprob" in tl, (
                                f"top_logprob entry missing token/logprob: {tl}"
                            )
                            assert tl["logprob"] <= 0.0, (
                                f"top_logprob {tl['logprob']} should be <= 0")

    try:
        asyncio.run(check_logprobs())
    finally:
        terminate(*ctx_workers, *gen_workers, disagg_server)
        if work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


@pytest.mark.skip_less_device(8)
@skip_pre_blackwell
@pytest.mark.parametrize("model_path",
                         ['NVIDIA-Nemotron-3-Super-120B-A12B-FP8'])
def test_disaggregated_mamba_conc_greater_than_mbs(disaggregated_example_root,
                                                   llm_venv, model_path,
                                                   benchmark_root,
                                                   shared_gpt_path):
    model_dir = f"{llm_models_root()}/{model_path}"
    setup_model_symlink(llm_venv, model_dir, model_path)

    config_file = get_test_config("mamba_conc_greater_than_mbs",
                                  disaggregated_example_root,
                                  os.path.dirname(__file__))

    env = llm_venv._new_env.copy()
    e2el, ttft = run_disaggregated_benchmark(
        disaggregated_example_root,
        config_file,
        benchmark_root,
        model_dir,
        shared_gpt_path,
        env=env,
        num_prompts=40,
        max_concurrency=4,
        random_input_len=1024,
        random_output_len=1024,
        skip_warmup=True,
        model_path=model_dir,
        cwd=llm_venv.get_working_directory(),
        # Cold FlashInfer JIT on all 8 ranks pushes startup to ~480-505 s on
        # B300; 900 s leaves headroom.
        server_start_timeout=900)
    print(f"E2EL: {e2el} ms, TTFT: {ttft} ms")


@pytest.mark.parametrize(
    "test_config",
    [
        # Smoke run: 120 requests at 64 concurrency (matching the warmup
        # count), ~3 min request phase on B200. Used as L0 post-merge gate. A
        # healthy cluster scores ~1.0 accuracy (every profile validates real
        # content), so 0.9 leaves margin for a rare flaky request while still
        # catching a regression.
        pytest.param(TestConfig(
            model_path='Qwen3/Qwen3-32B-FP8',
            test_desc='req120-conc64-qwen3_32b_fp8_mixed_stress',
            request_count=120,
            concurrency=64,
            accuracy_threshold=0.9,
            speculative_model_path='Zhi-Create-Qwen3-32B-Eagle3'),
                     marks=(pytest.mark.skip_less_device(8), skip_pre_hopper)),
        # Full stress run: 10k requests at 512 concurrency.
        # Estimated wall-clock ~40 min (server startup + ~32 min request
        # phase); 512 concurrency exercises more in-flight overlap.
        pytest.param(TestConfig(
            model_path='Qwen3/Qwen3-32B-FP8',
            test_desc='req10k-conc512-qwen3_32b_fp8_mixed_stress',
            request_count=10000,
            concurrency=512,
            accuracy_threshold=0.9,
            speculative_model_path='Zhi-Create-Qwen3-32B-Eagle3'),
                     marks=(pytest.mark.skip_less_device(8), skip_pre_hopper)),
    ],
    ids=lambda x: x.test_desc)
def test_disaggregated_mixed_stress_test(disaggregated_test_root,
                                         disaggregated_example_root, llm_venv,
                                         test_config):
    model_path = test_config.model_path
    test_desc = test_config.test_desc
    model_dir = resolve_llm_model_path(model_path)
    setup_model_symlink(llm_venv, model_dir, model_path)

    config_file = get_test_config(test_desc, disaggregated_example_root,
                                  os.path.dirname(__file__))

    if test_config.speculative_model_path is not None:
        spec_model_dir = f"{llm_models_root()}/{test_config.speculative_model_path}"
        setup_model_symlink(llm_venv, spec_model_dir,
                            test_config.speculative_model_path)
        with open(config_file, 'r') as f:
            patched_config = yaml.safe_load(f)
        patched_sections = []
        # Check top-level speculative_config first (current YAML layout), then
        # fall back to per-server blocks for older config shapes.
        top_spec = patched_config.get('speculative_config')
        if isinstance(top_spec, dict) and 'speculative_model' in top_spec:
            top_spec['speculative_model'] = spec_model_dir
            patched_sections.append('top-level')
        else:
            for section in ('context_servers', 'generation_servers'):
                spec = patched_config.get(section, {}).get('speculative_config')
                if spec is not None and 'speculative_model' in spec:
                    spec['speculative_model'] = spec_model_dir
                    patched_sections.append(section)
        if not patched_sections:
            raise AssertionError(
                f"{test_desc} sets speculative_model_path, but no "
                "speculative_config.speculative_model field was patched")
        patched_path = os.path.join(llm_venv.get_working_directory(),
                                    f"{test_desc}_patched.yaml")
        with open(patched_path, 'w') as f:
            yaml.safe_dump(patched_config, f)
        config_file = patched_path

    run_disaggregated_mixed_stress(
        example_dir=disaggregated_example_root,
        config_file=config_file,
        model_path=model_dir,
        total_requests=test_config.request_count,
        concurrency=test_config.concurrency,
        accuracy_threshold=test_config.accuracy_threshold,
        incomplete_threshold=test_config.incomplete_threshold,
        server_start_timeout=600,
        env=llm_venv._new_env,
        cwd=llm_venv.get_working_directory(),
        share_jit_builds=True)
