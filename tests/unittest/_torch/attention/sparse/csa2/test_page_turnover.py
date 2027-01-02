# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache v2 page turnover on the DeepSeek-V4.1 CSA2 layout.

Admits and retires generation requests in shuffled order, with and without a live CTX
publisher for prefix reuse, and checks that every live request keeps exactly the pages it was
given and that the pool and host memory return to their baseline.
"""

import ctypes
import random

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, LlmRequestType
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX, GPU_LEVEL

skip_pre_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="This test requires Blackwell or newer",
)

TOKENS_PER_BLOCK = 128
PREFIX_BLOCKS = 8


class _MallInfo2(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_size_t)
        for name in (
            "arena",
            "ordblks",
            "smblks",
            "hblks",
            "hblkhd",
            "usmblks",
            "fsmblks",
            "uordblks",
            "fordblks",
            "keepcost",
        )
    ]


def _heap_in_use() -> int:
    mallinfo2 = ctypes.CDLL(None).mallinfo2
    mallinfo2.restype = _MallInfo2
    info = mallinfo2()
    return info.uordblks + info.hblkhd


def _manager(block_reuse: bool) -> CSA2CacheManager:
    # The DeepSeek-V4.1 attention layout.
    layout = CSA2Layout(
        (0, 0) + (2,) * 18 + (1,) * 20,
        (2, 8, 14, 20),
        (2, 8, 14, 20, 24, 28, 32, 36),
        candidate_source_layer_id=20,
    )
    return CSA2CacheManager(
        KvCacheConfig(
            max_gpu_total_bytes=6 << 30,
            host_cache_size=0,
            enable_block_reuse=block_reuse,
            block_reuse_config=BlockReuseConfig(policy="all_reusable"),
            dtype="fp8",
        ),
        CacheType.SELFKONLY,
        num_layers=40,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=64 * 1024,
        max_batch_size=8,
        max_num_tokens=1024,
        mapping=Mapping(),
        dtype=DataType.BF16,
        vocab_size=129280,
        layout=layout,
        is_disagg=True,
    )


def _admit(
    manager: CSA2CacheManager, request_id: int, tokens: list[int], *, context: bool = False
) -> LlmRequest:
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=64,
        input_tokens=tokens,
        sampling_config=SamplingConfig(),
        is_streaming=False,
        llm_request_type=(
            LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
            if context
            else LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
        ),
    )
    if context:
        assert manager.prepare_context(request)
        # This allocation-only test models completed prefill before publishing its pages.
        assert manager.kv_cache_map[request_id].resize(len(tokens), len(tokens))
    else:
        request.state = LlmRequestState.DISAGG_GENERATION_INIT
        assert manager.prepare_disagg_gen_init(request)
    return request


def _publish_prompt(manager: CSA2CacheManager, request: LlmRequest) -> None:
    """Publish a locally computed prompt; received Encoder pages must not be republished."""
    assert request.is_context_only_request
    request.context_current_position = request.prompt_len
    manager.try_commit_blocks(request)
    assert manager.kv_cache_map[request.py_request_id].num_committed_tokens > 0


def _tables(manager: CSA2CacheManager, request_id: int) -> list[list[int]]:
    cache = manager.kv_cache_map[request_id]
    tables = []
    for group in range(len(manager.impl.layer_grouping)):
        table = list(cache.get_base_page_indices(group)[: cache.num_blocks])
        # The published table names the pages the request actually holds.
        pages = list(cache.get_aggregated_page_indices(group))
        assert all(index in (BAD_PAGE_INDEX, page) for index, page in zip(table, pages))
        tables.append(table)
    return tables


def _check_live(manager: CSA2CacheManager, live: dict[int, list[list[int]]], shared_blocks: int):
    """Live requests read the pages they were given; only a reused prefix is shared."""
    owners = {}
    for request_id, tables in live.items():
        assert _tables(manager, request_id) == tables
        for group, pages in enumerate(tables):
            for ordinal, page in enumerate(pages):
                if page == BAD_PAGE_INDEX:
                    continue
                owner = owners.setdefault((group, page), (request_id, ordinal))
                assert owner == (request_id, ordinal) or (
                    ordinal == owner[1] and ordinal < shared_blocks
                )


def _free(manager: CSA2CacheManager) -> list[int]:
    return [stats.free for stats in manager.impl.get_storage_statistics(GPU_LEVEL)]


@skip_pre_blackwell
@pytest.mark.parametrize("block_reuse", [False, True], ids=["gen", "prefix_reuse"])
def test_shuffled_turnover_keeps_pages_and_returns_to_baseline(
    monkeypatch, request: pytest.FixtureRequest, block_reuse: bool
) -> None:
    monkeypatch.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", "1")
    monkeypatch.setenv("TRTLLM_V41_ENCODER_REPLAY", "1")
    upload_plugin = request.config.pluginmanager.getplugin("upload_log_plugin")
    if upload_plugin is not None and hasattr(upload_plugin, "drain_uploads"):
        upload_plugin.drain_uploads()
    rng = random.Random(7)
    manager = _manager(block_reuse)
    assert manager._encoder_replay_enabled
    shared_prefix = list(range(1000, 1000 + PREFIX_BLOCKS * TOKENS_PER_BLOCK))
    shared_blocks = PREFIX_BLOCKS if block_reuse else 0
    live: dict[int, list[list[int]]] = {}
    requests: dict[int, LlmRequest] = {}
    heap_after_round = []
    try:
        torch.cuda.synchronize()
        free_before = _free(manager)
        slab_before = manager.host_slab_bytes()
        next_id = 0
        for round_index in range(4):
            for _ in range(8):
                length = rng.randint(64, 400) * TOKENS_PER_BLOCK + rng.randint(0, TOKENS_PER_BLOCK)
                tail = [rng.randint(2, 120000) for _ in range(length)]
                tokens = shared_prefix + tail if block_reuse else tail
                requests[next_id] = _admit(
                    manager, next_id, tokens, context=block_reuse and not live
                )
                live[next_id] = _tables(manager, next_id)
                next_id += 1
            if block_reuse:
                receiver = requests[max(live)]
                cache = manager.kv_cache_map[receiver.py_request_id]
                committed = cache.num_committed_tokens
                receiver.context_current_position = receiver.prompt_len
                manager.try_commit_blocks(receiver)
                manager.try_commit_generation_blocks(receiver)
                assert cache.num_committed_tokens == committed
                del receiver, cache
                # A later request reuses the prefix a live one published; the shuffled release
                # below frees the publisher before or after it.
                _publish_prompt(manager, requests[min(live)])
                tail = [rng.randint(2, 120000) for _ in range(300)]
                requests[next_id] = _admit(manager, next_id, shared_prefix + tail)
                assert manager.kv_cache_map[next_id].num_committed_tokens > 0
                live[next_id] = _tables(manager, next_id)
                next_id += 1
            _check_live(manager, live, shared_blocks)

            order = list(live)
            rng.shuffle(order)
            for position, request_id in enumerate(order):
                manager.free_resources(requests.pop(request_id))
                del live[request_id]
                if position == len(order) // 2:
                    _check_live(manager, live, shared_blocks)
            del tail, tokens
            torch.cuda.synchronize()
            if block_reuse:
                manager.reset_reuse_state()
            assert _free(manager) == free_before, f"round {round_index}"
            assert manager.host_slab_bytes() == slab_before, f"round {round_index}"
            heap_after_round.append(_heap_in_use())
        # Retired requests' page objects are freed with them.
        assert heap_after_round[-1] - heap_after_round[0] < 1 << 20, heap_after_round
    finally:
        for pending in requests.values():
            manager.free_resources(pending)
        manager.shutdown()
