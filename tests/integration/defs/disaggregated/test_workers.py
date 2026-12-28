# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
import contextlib
import copy
import json
import math
import os
import secrets
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from typing import List

import aiohttp
import pytest
import yaml
from defs.common import get_free_port_in_ci as get_free_port
from defs.conftest import llm_models_root, skip_no_hopper
from defs.local_venv import PythonVenvRunnerImpl
from disagg_test_utils import (HEARTBEAT_INTERVAL, INACTIVE_TIMEOUT,
                               get_registered_worker_urls,
                               resolve_server_start_timeout, run_ctx_worker,
                               run_disagg_server, run_gen_worker, terminate,
                               wait_for_disagg_server_ready)
from transformers import AutoTokenizer

from tensorrt_llm import logger
from tensorrt_llm.disaggregated_params import get_global_disagg_request_id
from tensorrt_llm.serve.disagg_auth import build_internal_disagg_auth_headers
from tensorrt_llm.serve.openai_client import OpenAIHttpClient
from tensorrt_llm.serve.openai_protocol import (CompletionRequest,
                                                ConversationParams,
                                                DisaggregatedParams)
from tensorrt_llm.serve.router import (ConversationRouter, KvCacheAwareRouter,
                                       KvCacheAwareServerState, ServerRole,
                                       block_key_hasher)


def build_worker_config(base_config, server_type_config, disagg_cluster):
    """Build worker configuration by merging base config with server-type specific config.

    Args:
        base_config: Full YAML config (top-level)
        server_type_config: context_servers or generation_servers section
        disagg_cluster: Service discovery config

    Returns:
        dict: Worker configuration for trtllm-serve
    """
    EXCLUDE_FROM_WORKER = {
        'hostname',
        'port',
        'num_instances',
        'urls',
        'router',
        'model',
        'context_servers',
        'generation_servers',
        'conditional_disagg_config',
    }

    worker_config = {
        k: v
        for k, v in base_config.items() if k not in EXCLUDE_FROM_WORKER
    }

    worker_config.update({
        k: v
        for k, v in server_type_config.items() if k not in EXCLUDE_FROM_WORKER
    })

    if 'free_gpu_memory_fraction' in worker_config:
        frac = worker_config.pop('free_gpu_memory_fraction')
        if 'kv_cache_config' not in worker_config:
            worker_config['kv_cache_config'] = {}
        worker_config['kv_cache_config'].setdefault('free_gpu_memory_fraction',
                                                    frac)

    worker_config['disagg_cluster'] = disagg_cluster

    return worker_config


DEFAULT_TIMEOUT_SERVER_START = 900
DEFAULT_TIMEOUT_REQUEST = 180
QWEN_TOKENS_PER_BLOCK = 32


async def wait_until_all_servers_ready(
    session: aiohttp.ClientSession,
    servers: List[str],
    server_start_timeout_secs: int = 180,
) -> None:

    async def check_all_servers_ready():
        elapsed_time = 0
        interval = 3
        while elapsed_time < server_start_timeout_secs:
            _, unready_servers = await OpenAIHttpClient.check_ready_for_servers(
                session, servers)
            if len(unready_servers) == 0:
                return
            await asyncio.sleep(interval)
            elapsed_time += interval
            logger.info(
                f"[{elapsed_time}] Waiting for servers, {unready_servers}...")

    try:
        await asyncio.wait_for(check_all_servers_ready(),
                               timeout=server_start_timeout_secs)
    except asyncio.TimeoutError:
        raise TimeoutError(
            f"Timeout waiting for all servers to be ready in {server_start_timeout_secs} seconds"
        )


class BasicWorkerTester:

    def __init__(self,
                 ctx_servers: List[str],
                 gen_servers: List[str],
                 req_timeout_secs: int = DEFAULT_TIMEOUT_REQUEST,
                 server_start_timeout_secs: int = DEFAULT_TIMEOUT_SERVER_START,
                 internal_request_auth_key: str | None = None):
        self.ctx_servers = ctx_servers
        self.gen_servers = gen_servers
        self.req_timeout_secs = req_timeout_secs
        self.server_start_timeout_secs = server_start_timeout_secs
        self.internal_request_auth_key = internal_request_auth_key

    async def new_session(self):
        session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(force_close=True),
            timeout=aiohttp.ClientTimeout(total=self.req_timeout_secs))
        await wait_until_all_servers_ready(session,
                                           self.ctx_servers + self.gen_servers,
                                           self.server_start_timeout_secs)
        return session

    async def send_request(self,
                           session: aiohttp.ClientSession,
                           url: str,
                           request: dict,
                           headers: dict | None = None) -> dict:
        # TODO: streaming support
        async with session.post(url + "/v1/completions",
                                json=request,
                                headers=headers) as response:
            content_type = response.headers.get("Content-Type", "")
            if "text/event-stream" in content_type:
                raise ValueError(
                    "Received an event-stream although request stream was False"
                )

            response_dict = await response.json()
            if not response.ok:
                logger.error(f"Received failed response {response_dict}")
                response.raise_for_status()
            return response_dict

    async def send_disagg_request(self, session: aiohttp.ClientSession,
                                  ctx_url: str, gen_url: str,
                                  request: dict) -> dict:
        ctx_request = copy.deepcopy(request)
        gen_request = copy.deepcopy(request)

        # Context workers have independent local request ID sequences.
        ctx_request["disaggregated_params"] = {
            "request_type": "context_only",
            "disagg_request_id": get_global_disagg_request_id(node_id=0),
        }
        ctx_response = await self.send_request(session, ctx_url, ctx_request)
        assert len(ctx_response["choices"]) == 1

        gen_request["disaggregated_params"] = ctx_response["choices"][0][
            "disaggregated_params"]
        gen_request["disaggregated_params"]["request_type"] = "generation_only"
        headers = build_internal_disagg_auth_headers(
            self.internal_request_auth_key,
            CompletionRequest.model_validate(gen_request))
        gen_response = await self.send_request(session, gen_url, gen_request,
                                               headers)
        return gen_response

    async def query_kv_cache_events(self, session: aiohttp.ClientSession,
                                    url: str):
        async with session.post(url + "/kv_cache_events") as response:
            events_raw = await response.json()

        events = []
        for event_raw in events_raw:
            event = {"id": event_raw["event_id"]} | event_raw["data"]
            if event["type"] == "stored":
                for block in event["blocks"]:
                    block["token_id"] = [
                        token["token_id"] for token in block["tokens"]
                    ]
                    block["token_extra_id"] = [
                        token["token_extra_id"] for token in block["tokens"]
                    ]
                    # TODO: check by BlockKey::usesExtraIds
                    if not any(block["token_extra_id"]):
                        del block["token_extra_id"]
                    del block["tokens"]
            events.append(event)
        return events


class ConditionalWorkerTester(BasicWorkerTester):

    def __init__(self,
                 ctx_servers: List[str],
                 gen_servers: List[str],
                 req_timeout_secs: int = DEFAULT_TIMEOUT_REQUEST,
                 server_start_timeout_secs: int = DEFAULT_TIMEOUT_SERVER_START,
                 model_name: str = "Qwen3/Qwen3-0.6B",
                 internal_request_auth_key: str | None = None):
        super().__init__(ctx_servers, gen_servers, req_timeout_secs,
                         server_start_timeout_secs, internal_request_auth_key)
        self.model_name = model_name

    async def multi_round_request(self, session: aiohttp.ClientSession,
                                  init_prompt: str, max_rounds: int,
                                  threshold: float) -> list[str]:
        request = {
            "model": self.model_name,
            "prompt": init_prompt,
            "max_tokens": 10,
            "ignore_eos": True,
            "temperature": 0.0,
        }
        prev_prompt_len = 0
        curr_prompt_len = 1
        branches = []
        for i in range(max_rounds):
            # conditional disaggregation by kv cache (estimated by prompt length)
            if prev_prompt_len > curr_prompt_len * threshold:
                logger.info(f"Sending normal request at iter {i}")
                response = await self.send_request(session, self.gen_servers[0],
                                                   request)
                branches.append("normal")
            else:
                logger.info(f"Sending disaggregated request at iter {i}")
                response = await self.send_disagg_request(
                    session, self.ctx_servers[0], self.gen_servers[0], request)
                branches.append("disagg")
            logger.info(
                f"Received response {i}: {repr(response['choices'][0]['text'])}"
            )
            prev_prompt_len = response["usage"]["prompt_tokens"]
            curr_prompt_len = response["usage"]["total_tokens"]
            request["prompt"] += response["choices"][0]["text"]
        return branches

    async def test_multi_round_request(
            self,
            init_prompts: List[str],
            max_rounds: int = 8,
            threshold: float = 0.75) -> list[list[str]]:
        async with await self.new_session() as session:
            chat_threads = [
                self.multi_round_request(session, prompt, max_rounds, threshold)
                for prompt in init_prompts
            ]
            return await asyncio.gather(*chat_threads)


class KvCacheEventWorkerTester(BasicWorkerTester):

    def __init__(self,
                 ctx_servers: List[str],
                 gen_servers: List[str],
                 req_timeout_secs: int = DEFAULT_TIMEOUT_REQUEST,
                 server_start_timeout_secs: int = DEFAULT_TIMEOUT_SERVER_START,
                 model_name: str = "Qwen3/Qwen3-0.6B",
                 tokens_per_block: int = QWEN_TOKENS_PER_BLOCK,
                 internal_request_auth_key: str | None = None):
        super().__init__(ctx_servers, gen_servers, req_timeout_secs,
                         server_start_timeout_secs, internal_request_auth_key)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model_name = model_name
        self.tokens_per_block = tokens_per_block
        self.kv_cache_block_maps: dict[str, KvCacheAwareServerState] = {}
        self.kv_cache_event_maps: dict[str, list[dict]] = {}
        self.gen_cache_created: dict | None = None
        for server in dict.fromkeys(ctx_servers + gen_servers):
            self.kv_cache_block_maps[server] = KvCacheAwareServerState(
                server, tokens_per_block=tokens_per_block)
            self.kv_cache_event_maps[server] = []

    async def send_request(self,
                           session: aiohttp.ClientSession,
                           url: str,
                           request: dict,
                           headers: dict | None = None) -> dict:
        response = await super().send_request(session, url, request, headers)
        events = await self.query_kv_cache_events(session, url)
        if url in self.gen_servers:
            for event in events:
                if event["type"] == "created":
                    self.gen_cache_created = event
        async with self.kv_cache_block_maps[url]._lock:
            self.kv_cache_block_maps[url].update_with_events(events)
            self.kv_cache_event_maps[url].extend(events)
        return response

    async def multi_round_request(self,
                                  session: aiohttp.ClientSession,
                                  init_prompt: str,
                                  max_rounds: int,
                                  check_match_count: bool = True) -> str:
        tokens_per_block = self.tokens_per_block
        request = {
            "model": self.model_name,
            "prompt": init_prompt,
            "max_tokens": tokens_per_block,
            "ignore_eos": True,
            "temperature": 0.0,
        }
        prev_ctx_match_count = 0
        prev_gen_match_count = 0
        ctx_match_count = 0
        gen_match_count = 0
        gen_evicted = False
        assert len(self.ctx_servers) == 1 and len(self.gen_servers) == 1, \
            "This test assumes 1P1D"
        ctx_server = self.ctx_servers[0]
        gen_server = self.gen_servers[0]
        ctx_blocks = self.kv_cache_block_maps[ctx_server]
        gen_blocks = self.kv_cache_block_maps[gen_server]
        ctx_events = self.kv_cache_event_maps[ctx_server]
        gen_events = self.kv_cache_event_maps[gen_server]
        for i in range(max_rounds):
            # split tokens into blocks and check block match count by hash
            tokens = self.tokenizer(request["prompt"])["input_ids"]
            block_hashes = []
            for t in range(0, len(tokens) - 1, tokens_per_block):
                t_end = min(t + tokens_per_block, len(tokens) - 1)
                if t_end - t < tokens_per_block:
                    # partial block
                    break
                block_hashes.append(
                    block_key_hasher(tokens[t:t_end],
                                     None if t == 0 else block_hashes[-1]))
            ctx_match_count = await ctx_blocks.matched_tokens([block_hashes])
            gen_match_count = await gen_blocks.matched_tokens([block_hashes])
            ctx_evicted = False
            gen_evicted = False
            for event in ctx_events:
                if event["type"] == "removed":
                    ctx_evicted = True
                    break
            for event in gen_events:
                if event["type"] == "removed":
                    gen_evicted = True
                    break
            assert ctx_evicted or ctx_match_count >= prev_ctx_match_count
            assert gen_evicted or gen_match_count >= prev_gen_match_count
            ctx_events.clear()
            gen_events.clear()

            response = await self.send_disagg_request(session, ctx_server,
                                                      gen_server, request)
            logger.info(
                f"Received response {i}: {repr(response['choices'][0]['text'])}"
            )
            prev_ctx_match_count = ctx_match_count
            prev_gen_match_count = gen_match_count
            request["prompt"] += response["choices"][0]["text"]

        if check_match_count:
            assert ctx_match_count > 0
            assert gen_match_count > 0
            assert gen_match_count >= ctx_match_count or gen_evicted
        return request["prompt"]

    async def test_multi_round_request(self,
                                       init_prompts: List[str],
                                       max_rounds: int = 8):
        async with await self.new_session() as session:
            chat_threads = [
                self.multi_round_request(session, prompt, max_rounds, False)
                for prompt in init_prompts
            ]
            prompts = await asyncio.gather(*chat_threads)
            # send a request to flush events
            await self.multi_round_request(session, init_prompts[0], 1, False)
            await asyncio.gather(*[
                self.multi_round_request(session, prompt, 1, True)
                for prompt in prompts
            ])


class KvCacheAwareRouterTester(BasicWorkerTester):

    def __init__(self,
                 ctx_servers: List[str],
                 gen_servers: List[str],
                 req_timeout_secs: int = DEFAULT_TIMEOUT_REQUEST,
                 server_start_timeout_secs: int = DEFAULT_TIMEOUT_SERVER_START,
                 model_name: str = "Qwen3/Qwen3-0.6B",
                 tokens_per_block: int = QWEN_TOKENS_PER_BLOCK,
                 internal_request_auth_key: str | None = None):
        super().__init__(ctx_servers, gen_servers, req_timeout_secs,
                         server_start_timeout_secs, internal_request_auth_key)
        self.ctx_router = KvCacheAwareRouter(server_role=ServerRole.CONTEXT,
                                             servers=ctx_servers,
                                             tokens_per_block=tokens_per_block)
        self.gen_router = KvCacheAwareRouter(server_role=ServerRole.GENERATION,
                                             servers=gen_servers,
                                             tokens_per_block=tokens_per_block)
        self.model_name = model_name
        self.tokens_per_block = tokens_per_block
        self.ctx_servers_seen: set[str] = set()
        self.gen_servers_seen: set[str] = set()

    async def multi_round_request(self,
                                  session: aiohttp.ClientSession,
                                  init_prompt: str,
                                  max_rounds: int = 8,
                                  check_server_match: bool = True) -> str:
        request = {
            "model": self.model_name,
            "prompt": init_prompt,
            "max_tokens": self.tokens_per_block,
            "ignore_eos": True,
            "temperature": 0.0,
        }
        ctx_server_prev = None
        gen_server_prev = None
        ctx_match = 0
        gen_match = 0
        for i in range(max_rounds):
            openai_request = CompletionRequest(
                model=self.model_name,
                prompt=request["prompt"],
                disaggregated_params=DisaggregatedParams(
                    request_type="context_only"))
            ctx_server, _ = await self.ctx_router.get_next_server(openai_request
                                                                  )
            prompt_str = request["prompt"]
            request["prompt"] = openai_request.prompt
            openai_request.disaggregated_params.request_type = "generation_only"
            gen_server, _ = await self.gen_router.get_next_server(openai_request
                                                                  )
            if check_server_match and ctx_server_prev is not None:
                ctx_match += int(ctx_server == ctx_server_prev)
                gen_match += int(gen_server == gen_server_prev)
            ctx_server_prev = ctx_server
            gen_server_prev = gen_server
            response = await self.send_disagg_request(session, ctx_server,
                                                      gen_server, request)
            self.ctx_servers_seen.add(ctx_server)
            self.gen_servers_seen.add(gen_server)
            await asyncio.gather(self.ctx_router.finish_request(openai_request),
                                 self.gen_router.finish_request(openai_request))
            # Let the router process generated blocks before routing the next
            # turn. A second poll would compete for the same event queue.
            gen_state = self.gen_router._server_state[gen_server]
            assert isinstance(gen_state, KvCacheAwareServerState)
            if gen_state._poll_task is not None:
                await gen_state._poll_task
            logger.info(
                f"Received response {i}: {repr(response['choices'][0]['text'])}"
            )
            request["prompt"] = prompt_str + response["choices"][0]["text"]

        if check_server_match:
            assert ctx_match > max_rounds // 2
            assert gen_match > max_rounds // 2
        return request["prompt"]

    async def test_multi_round_request(self,
                                       init_prompts: List[str],
                                       max_rounds: int = 8,
                                       warm_up_rounds: int = 4):
        try:
            async with await self.new_session() as session:
                chat_threads = [
                    self.multi_round_request(session, prompt, warm_up_rounds,
                                             False) for prompt in init_prompts
                ]
                prompts = await asyncio.gather(*chat_threads)
                logger.info("Warm up done")
                chat_threads = [
                    self.multi_round_request(session, prompt, max_rounds, True)
                    for prompt in prompts
                ]
                await asyncio.gather(*chat_threads)
                assert self.ctx_servers_seen == set(self.ctx_servers)
                assert self.gen_servers_seen == set(self.gen_servers)
        finally:
            await self.ctx_router.close()
            await self.gen_router.close()

    async def test_eviction(self,
                            gen_cache_created: dict | None = None) -> None:
        try:
            async with await self.new_session() as session:
                # send a dummy request for initialization
                dummy_request = {
                    "model": self.model_name,
                    "prompt": [3] * 2000,
                    "max_tokens": 1,
                    "ignore_eos": True,
                    "temperature": 0.0,
                }
                assert len(self.gen_servers) == 1
                server = self.gen_servers[0]  # only test on this server
                server_state = self.gen_router._server_state[server]
                assert isinstance(server_state, KvCacheAwareServerState)
                await self.send_request(session, server, dummy_request)
                # get total block pool size across all cache tiers (GPU + Host)
                events = await self.query_kv_cache_events(session, server)
                # The events endpoint consumes the one-time creation record.
                if gen_cache_created is not None:
                    events.insert(0, gen_cache_created)
                server_state.update_with_events(events)
                num_blocks_per_level = None
                for event in events:
                    if event["type"] == "created":
                        num_blocks_per_level = event[
                            "num_blocks_per_cache_level"]
                        break
                assert num_blocks_per_level is not None
                assert len(num_blocks_per_level) >= 2 and all(
                    n > 0 for n in num_blocks_per_level[:2]
                ), f"Expected GPU and host cache blocks, got {num_blocks_per_level}"
                total_block_pool_size = sum(num_blocks_per_level)
                logger.info(f"Block pool size: {total_block_pool_size} "
                            f"(per level: {num_blocks_per_level})")

                # the dummy request can be reused
                openai_request = CompletionRequest(
                    model=self.model_name, prompt=dummy_request["prompt"])
                server, info = await self.gen_router.get_next_server(
                    openai_request)
                first_match = info["matches"][0]
                block_hashes = info["block_hashes"]
                hash_algo = info["hash_algo"]
                logger.info(f"Matched blocks: {first_match}")
                assert first_match > 0

                # flood requests until eviction from the last cache tier.
                # Probe server_state.matched_tokens directly instead of calling
                # finish_request() during flooding so no background poller races
                # with our manual query_kv_cache_events() calls.
                batch_size = 16
                blocks_per_request = 32
                full_blocks_per_request = blocks_per_request - 1
                max_flood_requests = math.ceil(total_block_pool_size * 2 /
                                               full_blocks_per_request)
                has_evicted = False
                for i in range(0, max_flood_requests, batch_size):
                    end = min(i + batch_size, max_flood_requests)
                    logger.info(f"Flooding request {i} ~ {end - 1}")
                    prompt_len = self.tokens_per_block * blocks_per_request - 10
                    await asyncio.gather(*[
                        self.send_request(
                            session, server,
                            dict(dummy_request, prompt=[10 + j] * prompt_len))
                        for j in range(i, end)
                    ])
                    events = await self.query_kv_cache_events(session, server)
                    server_state.update_with_events(events)
                    for event in events:
                        if event["type"] == "removed":
                            has_evicted = True
                    if has_evicted:
                        matched_after_eviction = await server_state.matched_tokens(
                            block_hashes, hash_algo=hash_algo)
                        if matched_after_eviction < first_match:
                            break
                assert has_evicted

                # the dummy request's reusable length decreases after eviction
                _, info = await self.gen_router.get_next_server(openai_request)
                routed_match = info["matches"][0]
                logger.info(f"Matched blocks: {first_match} -> {routed_match}")
                assert routed_match < first_match
        finally:
            await self.ctx_router.close()
            await self.gen_router.close()


def prepare_qwen_model(qwen_model_root: str, llm_venv):
    src_dst_dict = {
        qwen_model_root: f"{llm_venv.get_working_directory()}/Qwen3/Qwen3-0.6B",
    }
    for src, dst in src_dst_dict.items():
        if not os.path.islink(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst, target_is_directory=True)


def load_default_prompts(disaggregated_example_root: str):
    prompts_file = os.path.join(disaggregated_example_root,
                                'clients/prompts.json')
    with open(prompts_file, 'r') as f:
        return json.load(f)


@contextlib.contextmanager
def background_workers(
    llm_venv: PythonVenvRunnerImpl,
    config_file: str,
    *,
    kv_cache_overrides: dict[str, int] | None = None,
    num_hidden_layers: int | None = None,
) -> Iterator[tuple[list[str], list[str], int, str]]:
    cwd = llm_venv.get_working_directory()
    os.chdir(cwd)
    env = llm_venv._new_env.copy()

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    model = config.get("model")
    ctx_server_cfg = config.get("context_servers", {})
    gen_server_cfg = config.get("generation_servers", {})
    num_ctx = ctx_server_cfg.get("num_instances", 1)
    num_gen = gen_server_cfg.get("num_instances", 1)

    disagg_port = get_free_port()
    work_dir = tempfile.mkdtemp()
    disagg_cluster = {
        "cluster_uri": f"http://localhost:{disagg_port}",
        "cluster_name": "test_cluster",
        "heartbeat_interval_sec": HEARTBEAT_INTERVAL,
        "inactive_timeout_sec": INACTIVE_TIMEOUT,
        "minimal_instances": {
            "context_servers": num_ctx,
            "generation_servers": num_gen,
        },
    }

    ctx_worker_config = build_worker_config(config, ctx_server_cfg,
                                            disagg_cluster)
    gen_worker_config = build_worker_config(config, gen_server_cfg,
                                            disagg_cluster)
    for worker_config in (ctx_worker_config, gen_worker_config):
        if kv_cache_overrides is not None:
            cache_config = worker_config.setdefault("kv_cache_config", {})
            cache_config.update(kv_cache_overrides)
        if num_hidden_layers is not None:
            worker_config.setdefault(
                "model_kwargs", {})["num_hidden_layers"] = num_hidden_layers
    internal_request_auth_key = secrets.token_hex(32)
    ctx_worker_config["internal_request_auth_key"] = internal_request_auth_key
    gen_worker_config["internal_request_auth_key"] = internal_request_auth_key

    gpus_per_ctx = (ctx_server_cfg.get("tensor_parallel_size", 1) *
                    ctx_server_cfg.get("pipeline_parallel_size", 1))
    gpus_per_gen = (gen_server_cfg.get("tensor_parallel_size", 1) *
                    gen_server_cfg.get("pipeline_parallel_size", 1))

    ctx_workers = []
    gen_workers = []
    next_device = 0

    import torch
    num_gpus = torch.cuda.device_count()

    # port=0 lets each worker bind an OS-assigned port in its own process and
    # register it with the cluster, instead of pre-picking a port here and
    # racing whoever takes it before the worker rebinds it. The real URLs are
    # read back from the cluster registry once the server reports ready.
    for i in range(num_ctx):
        ctx_workers.append(
            run_ctx_worker(model,
                           ctx_worker_config,
                           work_dir,
                           port=0,
                           device=next_device % num_gpus,
                           env=env,
                           worker_index=i))
        next_device += gpus_per_ctx

    for i in range(num_gen):
        gen_workers.append(
            run_gen_worker(model,
                           gen_worker_config,
                           work_dir,
                           port=0,
                           device=next_device % num_gpus,
                           env=env,
                           worker_index=i))
        next_device += gpus_per_gen

    server_config = {
        "hostname": "localhost",
        "port": disagg_port,
        "disagg_cluster": disagg_cluster,
        "context_servers": {
            "router": ctx_server_cfg.get("router", {})
        },
        "generation_servers": {
            "router": gen_server_cfg.get("router", {})
        },
        "internal_request_auth_key": internal_request_auth_key,
    }
    disagg_server = run_disagg_server(server_config,
                                      work_dir,
                                      disagg_port,
                                      env=env)

    try:
        asyncio.run(
            wait_for_disagg_server_ready(
                disagg_port,
                timeout=resolve_server_start_timeout(config, None),
                processes=[*ctx_workers, *gen_workers, disagg_server]))
        ctx_urls, gen_urls = get_registered_worker_urls(disagg_port)
        assert len(ctx_urls) == num_ctx and len(gen_urls) == num_gen, (
            f"Expected {num_ctx} ctx and {num_gen} gen workers registered, "
            f"got {ctx_urls} and {gen_urls}")
        yield ctx_urls, gen_urls, disagg_port, internal_request_auth_key
    except Exception:
        logger.error("-------- Service discovery workers error --------")
        raise
    finally:
        terminate(*ctx_workers, *gen_workers, disagg_server)


@dataclass(repr=False)
class _Qwen1P1D:
    ctx_servers: list[str]
    gen_servers: list[str]
    auth_key: str
    prompts: list[str]

    def check_cache_events(self) -> dict | None:
        tester = KvCacheEventWorkerTester(
            self.ctx_servers,
            self.gen_servers,
            internal_request_auth_key=self.auth_key)
        asyncio.run(
            tester.test_multi_round_request(self.prompts[:2], max_rounds=3))
        return tester.gen_cache_created

    def check_mixed_worker_requests(self) -> None:
        """Switch from disaggregated requests to direct generation."""
        tester = ConditionalWorkerTester(
            self.ctx_servers,
            self.gen_servers,
            internal_request_auth_key=self.auth_key)
        # Start on either side of the 30-token threshold for direct generation.
        medium_prompt = (
            "Explain why the sky looks blue during the day and why it turns "
            "orange or red when the sun goes down.")
        long_prompt = (
            "Describe how the seasons change over the course of a year. "
            "Explain why the days are longer in summer than in winter and "
            "how this differs between the northern and southern hemispheres.")
        branches = asyncio.run(
            tester.test_multi_round_request([long_prompt, medium_prompt],
                                            max_rounds=3))
        assert len(branches) == 2
        for history in branches:
            assert set(history) == {"disagg", "normal"}, history

    def check_eviction(self, gen_cache_created: dict | None = None) -> None:
        tester = KvCacheAwareRouterTester(
            self.ctx_servers,
            self.gen_servers,
            internal_request_auth_key=self.auth_key)
        asyncio.run(tester.test_eviction(gen_cache_created))


@pytest.fixture
def qwen_1p1d(disaggregated_test_root: str, disaggregated_example_root: str,
              llm_venv: PythonVenvRunnerImpl) -> Iterator[_Qwen1P1D]:
    config_file = os.path.join(disaggregated_test_root,
                               'test_configs/disagg_config_cache_reuse.yaml')
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    prepare_qwen_model(qwen_model_root, llm_venv)
    prompts = load_default_prompts(disaggregated_example_root)
    # Eviction needs a host tier even when automatic sizing is constrained.
    kv_cache_overrides = {
        "max_tokens": 4096,
        "tokens_per_block": QWEN_TOKENS_PER_BLOCK,
        "host_cache_size": 64 << 20,
    }
    with background_workers(llm_venv,
                            config_file,
                            kv_cache_overrides=kv_cache_overrides) as workers:
        ctx_servers, gen_servers, _, auth_key = workers
        yield _Qwen1P1D(ctx_servers, gen_servers, auth_key, prompts)


def test_workers_qwen_1p1d(qwen_1p1d: _Qwen1P1D) -> None:
    """Run all three scenarios in one CI shard with one worker launch."""
    # Check events on a fresh cache and flood it only after the routing checks.
    created = qwen_1p1d.check_cache_events()
    qwen_1p1d.check_mixed_worker_requests()
    qwen_1p1d.check_eviction(created)


def test_workers_conditional_disaggregation(qwen_1p1d: _Qwen1P1D) -> None:
    """The client chooses when to send requests directly to generation."""
    qwen_1p1d.check_mixed_worker_requests()


def test_workers_kv_cache_events(qwen_1p1d: _Qwen1P1D) -> None:
    qwen_1p1d.check_cache_events()


def test_workers_kv_cache_aware_router_eviction(qwen_1p1d: _Qwen1P1D) -> None:
    qwen_1p1d.check_eviction()


# NOTE: this test does not test what its name claims, so it was removed from the test
# lists. It never sets conditional_disagg_config, and ConditionalWorkerTester picks the
# ctx or gen server itself, so the server's conditional disaggregation never runs.
# Before restoring it, rename it or set conditional_disagg_config in its config.
# Server-side conditional disagg is tested by
# test_disaggregated_deepseek_v3_lite_bf16_conditional_v2.
@pytest.mark.skip_less_device(2)
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-bf16'],
                         indirect=True)
def test_workers_conditional_disaggregation_deepseek_v3_lite_bf16(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    config_file = os.path.join(
        disaggregated_test_root,
        'test_configs/disagg_config_cache_reuse_deepseek_v3.yaml')
    model_root = f"{llm_venv.get_working_directory()}/DeepSeek-V3-Lite/bf16"
    src_dst_dict = {
        deepseek_v3_model_root: model_root,
    }
    for src, dst in src_dst_dict.items():
        if not os.path.islink(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst, target_is_directory=True)

    with background_workers(llm_venv,
                            config_file) as (ctx_servers, gen_servers, _,
                                             internal_request_auth_key):
        tester = ConditionalWorkerTester(
            ctx_servers,
            gen_servers,
            internal_request_auth_key=internal_request_auth_key)
        prompts = load_default_prompts(disaggregated_example_root)
        asyncio.run(tester.test_multi_round_request(prompts))


def test_workers_kv_cache_aware_router(disaggregated_test_root,
                                       disaggregated_example_root, llm_venv):
    config_file = os.path.join(
        disaggregated_test_root,
        'test_configs/disagg_config_cache_aware_balance.yaml')
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    prepare_qwen_model(qwen_model_root, llm_venv)

    with background_workers(llm_venv,
                            config_file,
                            kv_cache_overrides={"max_tokens": 8192}) as workers:
        ctx_servers, gen_servers, _, internal_request_auth_key = workers
        tester = KvCacheAwareRouterTester(
            ctx_servers,
            gen_servers,
            internal_request_auth_key=internal_request_auth_key)
        prompts = load_default_prompts(disaggregated_example_root)
        asyncio.run(
            tester.test_multi_round_request(prompts[:3],
                                            max_rounds=6,
                                            warm_up_rounds=2))


@pytest.mark.skip_less_device(4)
@skip_no_hopper
@pytest.mark.parametrize("deepseek_v3_model_root", ['DeepSeek-V3-Lite-bf16'],
                         indirect=True)
def test_workers_kv_cache_aware_router_deepseek_v3_lite_bf16(
        disaggregated_test_root, disaggregated_example_root, llm_venv,
        deepseek_v3_model_root):
    config_file = os.path.join(
        disaggregated_test_root,
        'test_configs/disagg_config_cache_aware_balance_deepseek_v3.yaml')
    model_root = f"{llm_venv.get_working_directory()}/DeepSeek-V3-Lite/bf16"
    src_dst_dict = {
        deepseek_v3_model_root: model_root,
    }
    for src, dst in src_dst_dict.items():
        if not os.path.islink(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst, target_is_directory=True)

    with background_workers(llm_venv,
                            config_file,
                            kv_cache_overrides={"max_tokens": 8192},
                            num_hidden_layers=4) as workers:
        ctx_servers, gen_servers, _, internal_request_auth_key = workers
        tester = KvCacheAwareRouterTester(
            ctx_servers,
            gen_servers,
            model_name="DeepSeek-V3-Lite/bf16",
            tokens_per_block=64,
            internal_request_auth_key=internal_request_auth_key)
        prompts = load_default_prompts(disaggregated_example_root)
        asyncio.run(
            tester.test_multi_round_request(prompts[:3],
                                            max_rounds=6,
                                            warm_up_rounds=2))


class ConversationRouterTester(BasicWorkerTester):
    """Tests conversation router routing via local router + worker servers."""

    def __init__(self,
                 disagg_url: str,
                 ctx_servers: List[str],
                 gen_servers: List[str],
                 req_timeout_secs: int = DEFAULT_TIMEOUT_REQUEST,
                 server_start_timeout_secs: int = DEFAULT_TIMEOUT_SERVER_START,
                 model_name: str = "Qwen3/Qwen3-0.6B",
                 internal_request_auth_key: str | None = None):
        super().__init__(ctx_servers, gen_servers, req_timeout_secs,
                         server_start_timeout_secs, internal_request_auth_key)
        self.disagg_url = disagg_url
        self.model_name = model_name
        self.ctx_router = ConversationRouter(server_role=ServerRole.CONTEXT,
                                             servers=ctx_servers,
                                             match_threshold=0.5,
                                             tokens_per_block=2,
                                             hash_skip_count=8,
                                             use_token_ids=True)

    async def _send_via_disagg(self,
                               session: aiohttp.ClientSession,
                               request: dict,
                               headers: dict = None) -> dict:
        async with session.post(f"{self.disagg_url}/v1/completions",
                                json=request,
                                headers=headers) as response:
            response_dict = await response.json()
            if not response.ok:
                logger.error(f"Received failed response {response_dict}")
                response.raise_for_status()
            return response_dict

    @staticmethod
    def _apply_conversation_id_transport(request: dict, conv_id: str,
                                         use_body_params: bool) -> dict | None:
        if use_body_params:
            request["conversation_params"] = {"conversation_id": conv_id}
            return None
        return {"X-Correlation-ID": conv_id}

    async def test_explicit_conversation_id(self):
        """Same conversation_id sticky-routes; different ids load-balance."""
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(
                    total=self.req_timeout_secs)) as session:
                for transport_name, use_body_params in [
                    ("header", False),
                    ("body", True),
                ]:
                    # 1. Same conversation_id always routes to the same server
                    conv_id = f"test-explicit-conv-id-{transport_name}"
                    prompt = ("Hello, this is a test prompt for "
                              "conversation routing with explicit id")
                    first_server = None
                    for i in range(4):
                        req = CompletionRequest(
                            model=self.model_name,
                            prompt=prompt,
                            conversation_params=ConversationParams(
                                conversation_id=conv_id),
                            disaggregated_params=DisaggregatedParams(
                                request_type="context_only"))
                        server, _ = await self.ctx_router.get_next_server(req)
                        if first_server is None:
                            first_server = server
                        else:
                            assert server == first_server, (
                                f"{transport_name} round {i}: expected "
                                f"{first_server}, got {server}")
                        request = {
                            "model": self.model_name,
                            "prompt": prompt,
                            "max_tokens": 8,
                            "ignore_eos": True,
                            "temperature": 0.0,
                        }
                        headers = self._apply_conversation_id_transport(
                            request, conv_id, use_body_params)
                        response = await self._send_via_disagg(
                            session, request, headers)
                        assert len(response["choices"]) > 0
                        await self.ctx_router.finish_request(req)
                        prompt = prompt + response["choices"][0]["text"]
                    logger.info(f"{transport_name} sticky routing passed: "
                                f"all 4 rounds -> {first_server}")

                    # 2. Different conversation_ids are load-balanced across
                    #    servers (not all pinned to a single one).
                    servers_seen = set()
                    for i in range(len(self.ctx_servers) * 2):
                        cid = f"test-diff-conv-{transport_name}-{i}"
                        req = CompletionRequest(
                            model=self.model_name,
                            prompt=
                            f"Unique prompt number {i} for load balancing",
                            conversation_params=ConversationParams(
                                conversation_id=cid),
                            disaggregated_params=DisaggregatedParams(
                                request_type="context_only"))
                        server, _ = await self.ctx_router.get_next_server(req)
                        servers_seen.add(server)
                        request = {
                            "model": self.model_name,
                            "prompt": f"Unique prompt number {i}",
                            "max_tokens": 1,
                            "temperature": 0.0,
                        }
                        headers = self._apply_conversation_id_transport(
                            request, cid, use_body_params)
                        response = await self._send_via_disagg(
                            session, request, headers)
                        assert len(response["choices"]) > 0
                        await self.ctx_router.finish_request(req)
                    assert len(servers_seen) > 1, (
                        f"{transport_name} different conv_ids all routed to "
                        f"same server: {servers_seen}")
                    logger.info(f"{transport_name} load balancing passed: "
                                f"{len(servers_seen)} servers used")
        finally:
            await self.ctx_router.close()

    async def test_implicit_conversation_matching(self):
        """Requests sharing a common prefix implicitly route to same server."""
        try:
            async with await self.new_session() as session:
                # The two context workers are on different GPUs. Exercise both
                # paths to the single generation worker regardless of URL order.
                for i, ctx_server in enumerate(self.ctx_servers):
                    response = await self.send_disagg_request(
                        session, ctx_server, self.gen_servers[0], {
                            "model": self.model_name,
                            "prompt": [100 + i] * 64,
                            "max_tokens": 2,
                            "ignore_eos": True,
                            "temperature": 0.0,
                        })
                    assert response["usage"]["completion_tokens"] == 2

                system_prompt = ("You are a helpful assistant. "
                                 "Please answer the following question. ")
                prompt = system_prompt + "What is the capital of France?"
                req = CompletionRequest(
                    model=self.model_name,
                    prompt=prompt,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only"))
                first_server, _ = await self.ctx_router.get_next_server(req)
                response = await self.send_request(
                    session, first_server, {
                        "model": self.model_name,
                        "prompt": prompt,
                        "max_tokens": 16,
                        "ignore_eos": True,
                        "temperature": 0.0,
                        "disaggregated_params": {
                            "request_type": "context_only"
                        },
                    })
                await self.ctx_router.finish_request(req)
                prompt = prompt + response["choices"][0]["text"]

                match_count = 0
                rounds = 5
                for i in range(rounds):
                    prompt = prompt + " Tell me more."
                    req = CompletionRequest(
                        model=self.model_name,
                        prompt=prompt,
                        disaggregated_params=DisaggregatedParams(
                            request_type="context_only"))
                    server, _ = await self.ctx_router.get_next_server(req)
                    match_count += int(server == first_server)
                    response = await self.send_request(
                        session, server, {
                            "model": self.model_name,
                            "prompt": prompt,
                            "max_tokens": 16,
                            "ignore_eos": True,
                            "temperature": 0.0,
                            "disaggregated_params": {
                                "request_type": "context_only"
                            },
                        })
                    await self.ctx_router.finish_request(req)
                    prompt = prompt + response["choices"][0]["text"]

                assert match_count > rounds // 2, (
                    f"Implicit match failed: only {match_count}/{rounds} "
                    f"rounds matched server {first_server}")
                logger.info(f"Implicit conversation matching test passed: "
                            f"{match_count}/{rounds} matched")
        finally:
            await self.ctx_router.close()


@skip_no_hopper
@pytest.mark.skip_less_device(2)
def test_workers_conversation_router(disaggregated_test_root,
                                     disaggregated_example_root, llm_venv):
    config_file = os.path.join(
        disaggregated_test_root,
        'test_configs/disagg_config_conversation_workers.yaml')
    qwen_model_root = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    assert os.path.exists(
        qwen_model_root
    ), f"{qwen_model_root} does not exist under NFS LLM_MODELS_ROOT dir"
    prepare_qwen_model(qwen_model_root, llm_venv)

    with background_workers(llm_venv,
                            config_file) as (ctx_servers, gen_servers,
                                             disagg_port,
                                             internal_request_auth_key):
        disagg_url = f"http://localhost:{disagg_port}"
        tester = ConversationRouterTester(
            disagg_url,
            ctx_servers,
            gen_servers,
            internal_request_auth_key=internal_request_auth_key)
        asyncio.run(tester.test_explicit_conversation_id())
        tester = ConversationRouterTester(
            disagg_url,
            ctx_servers,
            gen_servers,
            internal_request_auth_key=internal_request_auth_key)
        asyncio.run(tester.test_implicit_conversation_matching())
