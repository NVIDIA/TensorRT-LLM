# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-node disaggregated serving through the core performance harness."""

import os
from pathlib import Path

import pytest
import yaml

from ..conftest import get_device_count
from .test_perf import MultiMetricPerfTest
from .utils import PerfServeScriptTestCmds

CASES = [
    "deepseek_v41_flash_nvfp4_dspark-serve-pytorch-streaming-float4-maxbs:8-maxnt:2048-kv_frac:0.6-input_output_len:1024,1024-reqs:40-con:8-ep:4-tp:8-gpus:8-cfg:v41_flash_dep4",
    "glm_5.3_flash_fp8_mtp-serve-pytorch-streaming-float8-maxbs:64-maxnt:4096-kv_frac:0.5-input_output_len:1024,1024-reqs:40-con:8-ep:2-tp:4-gpus:4-cfg:glm53_flash_fp8,decoding_type=MTP,max_draft_len=3,max_seq_len=8192",
]


def get_worker_configs(model_name: str) -> tuple[dict, dict]:
    """Return bounded context/generation configs for one node's two workers."""
    if model_name == "deepseek_v41_flash_nvfp4_dspark":
        from ..deepseek_v41_serving import model_kwargs

        ctx = model_kwargs(attention_dp=True)
        gen = model_kwargs(attention_dp=True)
        for worker in (ctx, gen):
            worker["kv_cache_config"]["host_cache_size"] = 2 * (1 << 30)
        ctx.update(cuda_graph_config=None, disable_overlap_scheduler=True, speculative_config=None)
        gen["speculative_config"] = {
            "decoding_type": "DSpark",
            "max_draft_len": 5,
        }
    elif model_name == "glm_5.3_flash_fp8_mtp":
        common = {
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "moe_expert_parallel_size": 2,
            "trust_remote_code": True,
            "disable_mm_encoder": True,
            "max_batch_size": 64,
            "max_seq_len": 8192,
            "enable_chunked_prefill": True,
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
                "enable_block_reuse": False,
                "tokens_per_block": 128,
            },
            "speculative_config": {
                "decoding_type": "MTP",
                "max_draft_len": 3,
            },
        }
        ctx = dict(
            common,
            max_num_tokens=8192,
            enable_attention_dp=False,
            disable_overlap_scheduler=True,
            cuda_graph_config=None,
        )
        gen = dict(
            common,
            max_num_tokens=4096,
            enable_attention_dp=True,
            disable_overlap_scheduler=False,
            cuda_graph_config={
                "enable_padding": True,
                "max_batch_size": 64,
            },
        )
    else:
        raise ValueError(f"No single-node disaggregated recipe for {model_name}")
    for worker in (ctx, gen):
        worker["num_instances"] = 1
        worker["cache_transceiver_config"] = {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        }
    return ctx, gen


class SingleNodeDisaggCommands(PerfServeScriptTestCmds):
    """Reuse core clients and metrics with the local disaggregated launcher."""

    def __init__(self, commands: PerfServeScriptTestCmds, model_name: str, model_path: str):
        super().__init__(
            commands.server_cmd,
            commands.client_cmds,
            commands.data_cmds,
            commands.server_env,
            commands.server_timeout,
            commands.warmup_passes,
            commands._server_log_dir,
        )
        self.model_name = model_name
        self.model_path = model_path
        self._workers = []
        self._router = None

    def start_server(self) -> None:
        from ..disaggregated.test_disaggregated import setup_disagg_cluster

        if self._router is not None:
            return
        ctx, gen = get_worker_configs(self.model_name)
        log_dir = Path(self._server_log_dir or os.getcwd()).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        config_path = log_dir / "single-node-disagg.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model": self.model_path,
                    "hostname": "localhost",
                    "backend": "pytorch",
                    "context_servers": ctx,
                    "generation_servers": gen,
                }
            )
        )
        env = self.server_env.copy()
        env.pop("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", None)
        if self.model_name == "deepseek_v41_flash_nvfp4_dspark":
            from ..deepseek_v41_serving import baseline_env

            env = baseline_env(env) | {
                "TRTLLM_NIXL_KVCACHE_BACKEND": "UCX",
                "TRTLLM_NIXL_NUM_THREADS": "1",
            }
        _, ctx_workers, gen_workers, router, port, _ = setup_disagg_cluster(
            str(config_path),
            env=env,
            cwd=str(log_dir),
            server_start_timeout=5400,
            save_log=True,
            log_output_dir=str(log_dir),
        )
        self._workers = ctx_workers + gen_workers
        self._router = router
        self._host, self._port = "localhost", port

    def stop_server(self) -> None:
        if self._router is not None:
            from ..disaggregated.test_disaggregated import terminate

            terminate(*self._workers, self._router)
            self._router = None

    def get_server_log_content(self) -> str:
        return "\n".join(
            Path(worker.log_path).read_text(errors="replace")
            for worker in self._workers
            if worker.log_path
        )

    def print_server_log_tail(self) -> None:
        print("\n".join(self.get_server_log_content().splitlines()[-200:]))

    def get_cmd_str(self, cmd_idx: int) -> str:
        if cmd_idx == len(self.data_cmds):
            return f"single-node NIXL context + generation: {self.model_path}"
        return super().get_cmd_str(cmd_idx)


class SingleNodeDisaggPerfTest(MultiMetricPerfTest):
    """Keep core performance result storage and regression checks."""

    def get_commands(self) -> SingleNodeDisaggCommands:
        required_gpus = self._config.num_gpus
        if get_device_count() < required_gpus:
            pytest.skip(f"Single-node disaggregation requires {required_gpus} local GPUs")
        commands = super().get_commands()
        return SingleNodeDisaggCommands(
            commands, self._config.model_name, self.get_trtllm_bench_model()
        )


@pytest.mark.parametrize("perf_case", CASES, ids=CASES)
def test_perf(
    perf_case,
    request,
    trt_performance_cache_fpath,
    trt_gpu_clock_lock,
    llm_session_data_writer,
    output_dir,
    llm_venv,
    llm_root,
):
    """Measure one context and one generation worker on disjoint local GPUs."""
    runner = SingleNodeDisaggPerfTest(request.node.nodeid)
    runner.set_runtime_configs(
        llm_root,
        llm_venv.get_working_directory(),
        output_dir,
        trt_performance_cache_fpath,
        trt_gpu_clock_lock,
    )
    runner.run_metrics(llm_venv, trt_gpu_clock_lock, llm_session_data_writer, output_dir)
