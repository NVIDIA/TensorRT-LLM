# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of adaptive EPLB's time model calibration at start-up: DeepSeek-V4-Pro NVFP4 on MegaMoE
CuTe DSL, DEP4 on one node. The first start calibrates in the CUDA graph warmup and caches the
calibration; the second start of the same run takes it from the cache and calibrates nothing. Every
rank logs at info, so the run's log holds each decode bucket's tile rows and tactic source, the
cache's hit or miss and any reason adaptive EPLB stays off."""

import json

import pytest
import torch

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MoeConfig
from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig
from tensorrt_llm.logger import logger


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="DEP4 on four GPUs")
def test_the_first_start_calibrates_and_the_second_reuses_the_cache(tmp_path):
    from utils.llm_data import llm_models_root

    root = llm_models_root()
    if root is None or not (root / "DeepSeek-V4-Pro-nvfp4").exists():
        pytest.skip("no DeepSeek-V4-Pro NVFP4 checkpoint")
    model = root / "DeepSeek-V4-Pro-nvfp4"
    experts = json.loads((model / "config.json").read_text())["n_routed_experts"]
    cache = tmp_path / "calibration"  # a new empty cache
    balancer = MoeAdaptiveLoadBalancerConfig(
        num_slots=experts + 4 * 4, calibration_cache_dir=str(cache)
    )
    logger.set_level("info")  # the leader worker's level; the others read TLLM_LOG_LEVEL
    cached = []
    for start_index in range(2):
        graph = CudaGraphConfig(max_batch_size=16)
        expected = {str(size) for size in graph.batch_sizes}
        with LLM(
            str(model),
            tensor_parallel_size=4,
            moe_expert_parallel_size=4,
            enable_attention_dp=True,
            moe_config=MoeConfig(backend="MEGAMOE_CUTEDSL", load_balancer=balancer),
            max_batch_size=16,
            cuda_graph_config=graph,
            max_seq_len=1024,
            max_num_tokens=1024,
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.5),
            custom_tokenizer="deepseek_v4",
            enable_iter_perf_stats=True,
            max_stats_len=-1,
            env_overrides={"TLLM_LOG_LEVEL": "INFO"},
        ) as llm:
            out = llm.generate(["The capital of France is"] * 16, SamplingParams(max_tokens=32))
            stats = llm.get_stats(timeout=2)
        files = sorted(p.name for p in cache.iterdir())
        assert len(out) == 16
        assert all(o.outputs[0].text for o in out)
        # The runtime runs (it reports its counters), on a time model of the cache.
        assert any("moeLoadBalancerStats" in s for s in stats), (start_index, files, stats[-1:])
        (path,) = (p for p in cache.glob("*.json") if not p.name.endswith(".times.json"))
        cached.append((path.stat().st_mtime_ns, path.read_text()))
        identity = json.loads(cached[-1][1])["identity"]
        # One token per request; every configured graph size fits this run's launch cap.
        tiles = identity["tile_rows"]
        assert expected and tiles.keys() == identity["launch_buckets"].keys() == expected
        assert all(rows is not None and rows > 0 for rows in tiles.values()), tiles
    assert cached[0] == cached[1]  # the second start only read it
