# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-model gate for the MiniMax-M3.1-Flash modeling_v2 target minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.

The target is the context server of a disaggregated deployment, so the case serves one over two GB300 trays: this
target on the first tray (attention DP over 4 ranks, EP4 MegaMoE experts) and the minimax_m3_1_flash_nvfp4__sm_103__tp4
target as the generation server on the second (TP4 attention and experts, the standalone DSpark drafter), both under
``modeling_v2="require"``. That is the only generation target on one GB300 tray that reads the NVFP4 index-K cache this
context server writes. GSM8K runs under the InferenceX protocol through the disaggregated server and is scored against
``references/gsm8k_inferencex.yaml`` (see ``../_m3_1_common.py``); the generation server's per-request metrics then
show that every request received its KV cache from the context server.
"""

import json
import os
import socket
import time
from pathlib import Path

import openai
import pytest
import test_common.magic_import  # noqa: F401
from mpi4py import MPI
from test_common import cluster_env
from test_common.http_utils import wait_for_endpoint_down, wait_for_endpoint_ready

from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionClient

__extra_import_path__ = ["~/tests/unittest/llmapi/apps"]
from openai_server import RemoteDisaggOpenAIServer, RemoteOpenAIServer

from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_free_port, get_sm_version
from tensorrt_llm.executor.mpi_session import get_mpi_world_size, split_mpi_env
from tensorrt_llm.executor.utils import LlmLauncherEnvs, create_mpi_comm_session
from tensorrt_llm.llmapi import (
    CompletionOutput,
    DSparkDecodingConfig,
    RequestOutput,
    SamplingParams,
)
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.llmapi.llm_args import LlmArgs
from tensorrt_llm.llmapi.tokenizer import load_hf_tokenizer
from tensorrt_llm.quantization import QuantAlgo

from ....accuracy_core import GSM8KInferenceX
from ....test_disaggregated_serving import DuckLLM, MyThreadPoolExecutor, Result
from .._m3_1_common import _MiniMaxM31Target, skip_not_sm103

# Ranks of the 8-rank world: the first tray's leader serves the context server, the second tray's the generation
# server. Each leader starts its own 4-rank trtllm-serve.
_WORLD = 8
_CONTEXT_RANK = 0
_GENERATION_RANK = 4
_DSPARK_DRAFT_LEN = 7
# The prompt plus the protocol's generation budget.
_MAX_SEQ_LEN = 16384


def _server_configs(dspark_path: str) -> dict[ServerRole, dict]:
    """The context and generation servers' engine arguments, as the routes of their targets admit them."""
    common = dict(
        tensor_parallel_size=4,
        trust_remote_code=True,
        modeling_v2="require",
        env_overrides={MODELING_V2_VALIDATE_ENV: "1"},
        max_seq_len=_MAX_SEQ_LEN,
        kv_cache_config=dict(dtype="nvfp4", enable_block_reuse=False, free_gpu_memory_fraction=0.6),
        sparse_attention_config=dict(
            algorithm="minimax_m3",
            implementation="msa",
            indexer_kv_dtype="nvfp4",
            fuse_qkv_index_projection=True,
            sparse_disable_index_value=True,
        ),
        cache_transceiver_config=dict(backend="NIXL", transceiver_runtime="PYTHON"),
        return_perf_metrics=True,
    )
    context = dict(
        common,
        moe_expert_parallel_size=4,
        enable_attention_dp=True,
        moe_config=dict(backend="MEGAMOE_CUTEDSL"),
        max_batch_size=16,
        # The ModelCore's largest prefill step.
        max_num_tokens=16384,
        cuda_graph_config=None,
    )
    # The tp4 target runs at most two requests per step, on decode CUDA graphs, with the DSpark drafter.
    generation = dict(
        common,
        moe_expert_parallel_size=1,
        enable_attention_dp=False,
        moe_config=dict(backend="TRTLLM"),
        max_batch_size=2,
        cuda_graph_config=dict(enable_padding=True, max_batch_size=2),
        speculative_config=dict(
            decoding_type="DSpark",
            max_draft_len=_DSPARK_DRAFT_LEN,
            speculative_model=dspark_path,
        ),
    )
    return {ServerRole.CONTEXT: context, ServerRole.GENERATION: generation}


def _worker_info() -> tuple[int, str, int]:
    MPI.COMM_WORLD.Barrier()
    return MPI.COMM_WORLD.rank, socket.gethostname(), get_free_port()


def _serve_worker(
    workers: list[tuple[int, str, int]],
    model: str,
    configs: dict[ServerRole, dict],
    output: Path,
    url: str,
    expected_requests: int,
) -> dict:
    """Serve one tray's server from its leader rank until the disaggregated server stops."""
    rank = MPI.COMM_WORLD.rank
    result = {"rank": rank}
    if rank not in (_CONTEXT_RANK, _GENERATION_RANK):
        return result
    role = ServerRole.CONTEXT if rank == _CONTEXT_RANK else ServerRole.GENERATION
    metrics_dir = output / f"rank{rank}" / "metrics"
    # Keep node-local MPI instances separate from the outer CI worker pool.
    env, _ = split_mpi_env(
        [
            *LlmLauncherEnvs,
            "tllm_mpi_size",
            "MASTER_ADDR",
            "MASTER_PORT",
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
        ]
    )
    cluster_env.apply_ucx_env(env, cluster_name=os.environ.get("SLURM_CLUSTER_NAME"))
    with RemoteOpenAIServer(
        model,
        host=workers[rank][1],
        port=workers[rank][2],
        rank=0,
        role=role,
        extra_config={**configs[role], "perf_metrics_output_dir": str(metrics_dir)},
        env=env,
        wait=False,
    ) as server:
        wait_for_endpoint_ready(f"{url}/health", timeout=1800, server_proc=server.proc)
        wait_for_endpoint_down(f"{url}/health", timeout=7200)
    if role is ServerRole.GENERATION:
        records = [
            json.loads(line)
            for path in metrics_dir.glob("perf_metrics-generation-*.jsonl")
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        assert len(records) == expected_requests, (len(records), expected_requests)
        assert all(record["status"] == "complete" for record in records)
        for record in records:
            timing = record["perf_metrics"]["timing_metrics"]
            assert timing["kv_cache_size"] > 0
            assert 0 < timing["kv_cache_transfer_start"] <= timing["kv_cache_transfer_end"]
        result["transfers"] = len(records)
    return result


def _duck_llm(
    url: str, model: str, dspark_path: str, pool: MyThreadPoolExecutor, client
) -> DuckLLM:
    """A client of the disaggregated server with the servers' quantization and speculation, for the reference."""

    def send_request(prompt: str, sampling_params: SamplingParams, streaming: bool):
        assert not streaming and not sampling_params.use_beam_search
        assert sampling_params.guided_decoding is None
        response = client.completions.create(
            model=model,
            prompt=prompt,
            stream=False,
            max_tokens=sampling_params.max_tokens,
            n=sampling_params.n,
            best_of=sampling_params.best_of,
            temperature=sampling_params.temperature if sampling_params.top_p is not None else 0,
            top_p=sampling_params.top_p,
            stop=sampling_params.stop,
            seed=sampling_params.seed,
        )
        result = Result(
            id=0,
            sampling_params=sampling_params,
            outputs=[
                CompletionOutput(text=choice.text, index=index)
                for index, choice in enumerate(response.choices)
            ],
        )
        request_output = RequestOutput._from_generation_result(result, prompt=prompt)
        setattr(request_output, "result", result.result)
        return request_output

    def generate_async(prompt: str, sampling_params: SamplingParams, streaming: bool = False):
        future = pool.submit(send_request, prompt, sampling_params, streaming)
        pool.futures.append(future)
        return future

    llm = DuckLLM(LlmArgs(model=model), load_hf_tokenizer(model), generate_async, url)
    llm.args.quant_config.quant_algo = QuantAlgo.MXFP8
    llm.args.quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
    llm.args.speculative_config = DSparkDecodingConfig(
        max_draft_len=_DSPARK_DRAFT_LEN, speculative_model=dspark_path
    )
    return llm


class TestModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx(_MiniMaxM31Target):
    """MiniMax-M3.1-Flash NVFP4 / sm_103 / dep4ctx: context server on one tray, the tp4 target on the other."""

    @skip_not_sm103
    @pytest.mark.skip_less_mpi_world_size(_WORLD)
    @pytest.mark.timeout(7200)
    def test_gsm8k(self, tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
        assert get_mpi_world_size() == _WORLD and MPI.COMM_WORLD.size == 1, (
            "Run under the CI trtllm-llmapi-launch with two nodes and four workers per node"
        )
        assert get_sm_version() == 103
        session = create_mpi_comm_session(_WORLD)
        assert isinstance(session, RemoteMpiCommSessionClient)
        workers = sorted(session.submit_sync(_worker_info))
        assert [rank for rank, _, _ in workers] == list(range(_WORLD)), workers
        hosts = [host for _, host, _ in workers]
        tray = _GENERATION_RANK
        assert len(set(hosts)) == 2 and len(set(hosts[:tray])) == len(set(hosts[tray:])) == 1, hosts
        output = Path(os.environ.get("TRTLLM_ACCURACY_OUTPUT_DIR", tmp_path))
        output.mkdir(parents=True, exist_ok=True)
        proxy_port = get_free_port()
        url = f"http://{hosts[_CONTEXT_RANK]}:{proxy_port}"
        expected_requests = (
            1 if os.environ.get("INTEGRATION_TEST", "0") == "1" else GSM8KInferenceX.NUM_SAMPLES
        )

        with (
            capfd.disabled(),
            RemoteDisaggOpenAIServer(
                ctx_servers=[f"{hosts[_CONTEXT_RANK]}:{workers[_CONTEXT_RANK][2]}"],
                gen_servers=[f"{hosts[_GENERATION_RANK]}:{workers[_GENERATION_RANK][2]}"],
                port=proxy_port,
                disagg_config={"hostname": hosts[_CONTEXT_RANK]},
                wait_ready=False,
                server_start_timeout=1800,
            ) as proxy,
        ):
            session.submit(
                _serve_worker,
                workers,
                self.MODEL_PATH,
                _server_configs(self.DSPARK_PATH),
                output,
                url,
                expected_requests,
                sync=True,
            )
            try:
                wait_for_endpoint_ready(f"{url}/health", timeout=1800, server_proc=proxy.proc)
                with (
                    openai.OpenAI(
                        api_key="1234567890", base_url=f"{url}/v1", timeout=1800, max_retries=0
                    ) as client,
                    MyThreadPoolExecutor(max_workers=16) as pool,
                ):
                    llm = _duck_llm(url, self.MODEL_PATH, self.DSPARK_PATH, pool, client)
                    GSM8KInferenceX(self.MODEL_NAME).evaluate(llm)
            finally:
                proxy.terminate()
                deadline = time.monotonic() + 180
                while not (results := session.poll()):
                    assert time.monotonic() < deadline, "CI MPI workers did not stop"
                    time.sleep(1)
                if isinstance(results, BaseException):
                    raise results
                assert len(results) == _WORLD, results
                (output / "handoff.json").write_text(json.dumps(results) + "\n")
        assert len(session.submit_sync(_worker_info)) == _WORLD
