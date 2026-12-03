# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request does with a manager whose cache levels are gpu.hi, gpu.lo, host.hi and host.lo.

The first N / last N policy keeps the first and the last blocks of a prompt in gpu.hi and moves the
middle ones to gpu.lo, each converted once and read there. Each test drives a real manager class through
one mechanism of KV cache manager V2 with known bytes in every level-0 page.
"""

import cache_levels_compat_helpers as C
import pytest
import torch
from cache_levels_compat_helpers import (  # noqa: F401  (clean_switch: autouse)
    clean_switch,
    needs_gpu,
)

from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

LOW = 4  # middle blocks of the test prompt that the policy moves to gpu.lo
# A small GPU budget (tokens) for the memory-pressure scenarios, and a host for what leaves the GPU.
SMALL = {
    "glm52": dict(max_tokens=1536, host_cache_size=96 << 20),
    "dsv4": dict(max_tokens=4096, host_cache_size=3 << 30),
    "dense": dict(max_tokens=1536, host_cache_size=96 << 20),
    "k3": dict(max_tokens=1536, host_cache_size=12 << 30),
}


def _blocks(family):
    """Blocks of the test prompt: 8 of 32 tokens, or 6 of 128 (DeepSeek-V4) or of 64 (Kimi K3)."""
    return 8 if C.FAMILIES[family].block == 32 else 6


def _moved(manager, cache):
    """The policy's shape in the layer group with most blocks on the GPU: H...LLLL...H."""
    by_group = C.block_levels(manager, cache).values()
    where = max(by_group, key=lambda levels: sum(level != "-" for level in levels))
    return where.count("gpu.lo") == LOW and where[0] == "gpu.hi" and "-" not in where


def _not_decoded(manager, found):
    """Blocks were converted to gpu.lo, some are read there, and no low page was decoded."""
    ops = C.conversions(manager)
    return found["low"] > 0 and ops.get("ENCODE_LOW", 0) > 0 and ops.get("DECODE_LOW", 0) == 0


def _manager(family, pressure=False, **kv):
    if not pressure:
        return C.build(family, "first_last_n", kv=kv)
    layout = C.FAMILIES[family].pressure_cache_levels("first_last_n")
    return C.build(family, "first_last_n", kv=dict(SMALL[family], **kv), cache_levels=layout)


def _reuse(manager, family, partial):
    """Commit and end a prompt; a second request reuses all of it or a prefix ending inside a block.

    Returns the reused tokens, the byte check of the reused blocks and the full-history groups.
    """
    fam, blocks = C.FAMILIES[family], _blocks(family)
    pages, tokens = C.Pages(manager), C.prompt(family, blocks)
    first = C.request(1, tokens)
    cache = C.run_prompt(manager, first, pages)
    assert _moved(manager, cache)
    groups = C.history_groups(manager, cache)
    C.end(manager, first)
    cut = (blocks // 2) * fam.block + fam.block // 2  # half a block into a gpu.lo block
    tail = [900000 + token for token in range(fam.block)]
    second = C.request(2, tokens[:cut] + tail if partial else tokens + [7, 8, 9])
    reused = int(C.prefill(manager, second).num_committed_tokens)
    assert int(second.context_current_position) == reused
    pages.fill(2, share_from=1)
    found = pages.check(2, blocks=reused // fam.block)
    C.finish_context(manager, [second])
    C.end(manager, second)
    return reused, found, groups


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
@pytest.mark.parametrize("partial", [False, True], ids=["whole_prompt", "prefix_ends_in_a_block"])
def test_block_reuse(family, partial):
    """A second request reuses a committed prompt with its gpu.lo blocks in place and every byte.

    A prefix ending inside a gpu.lo block is reused up to that block's start: no low page is decoded.
    """
    manager = _manager(family)
    try:
        reused, found, _ = _reuse(manager, family, partial)
        ops = C.conversions(manager)
        assert found["changed"] == 0 and ops.get("DECODE_LOW", 0) == 0, (found, ops)
        block = C.FAMILIES[family].block
        if partial:
            assert reused == (0 if family == "k3" else _blocks(family) // 2 * block)
        else:
            assert reused == _blocks(family) * block
            assert found["low"] == ops["ENCODE_LOW"] == LOW, (found, ops)
    finally:
        manager.shutdown()


def _window_layers(policy):
    """Layer 0 keeps a 64-token window with 32 sink tokens under ``policy``; layer 1 the history."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as manager_module
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy

    spec = manager_module.KVCacheLayerSpec
    roles = (manager_module.Role.KEY, manager_module.Role.VALUE)
    common = dict(owner=manager_module.KVCacheLayerOwner.TARGET, dtype=DataType.FP8)
    common.update(num_kv_heads=2, head_dim=64, buffer_roles=roles)
    window = dict(
        sliding_window_size=64, num_sink_tokens=32, reuse_policy=getattr(ReusePolicy, policy)
    )
    return spec(global_layer_id=0, **window, **common), spec(global_layer_id=1, **common)


# window layout -> pages of the window layer that a second request does not share under its policy
WINDOWS = {"max_attention_window": 0, "REQUIRED": 0, "OPTIONAL": 3, "PRIVATE": 3}
WINDOWS["SINK_REQUIRED_ONLY"] = 2


@needs_gpu
@pytest.mark.parametrize("window", list(WINDOWS))
def test_window_layer_reuse(window):
    """Block reuse on the plain manager with a window layer (its reuse policy) and a full history."""
    if window == "max_attention_window":
        manager = C.build("dense", "first_last_n", kv=dict(max_attention_window=[64, 2048]))
    else:
        manager = C.build("dense", "first_last_n", layer_specs=_window_layers(window))
    try:
        reused, found, groups = _reuse(manager, "dense", partial=False)
        history = sum(found["changed_by_group"].get(group, 0) for group in groups)
        assert reused == 256 and history == 0 and found["changed"] == WINDOWS[window], found
        assert found["low"] == C.conversions(manager)["ENCODE_LOW"] == LOW
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
@pytest.mark.parametrize("policy", ["all_reusable", "per_request", "per_conversation"])
def test_reuse_policy(family, policy):
    """A second turn reuses the first turn's prompt, and its answer under ``all_reusable``."""
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig

    fam = C.FAMILIES[family]
    manager = _manager(family, block_reuse_config=BlockReuseConfig(policy=policy))
    try:
        pages, tokens = C.Pages(manager), C.prompt(family, _blocks(family) - 2)
        one = C.request(1, tokens)
        C.run_prompt(manager, one, pages)
        C.start_generation(one, token=7)
        C.generate(manager, one, 39, token=11)
        committed = int(manager.kv_cache_map[1].num_committed_tokens)
        C.end(manager, one)
        tail = [900000 + token for token in range(fam.block)]
        two = C.request(2, tokens + [7] + [11] * 39 + tail)
        reused = int(C.prefill(manager, two).num_committed_tokens)
        pages.fill(2, share_from=1)
        found = pages.check(2, blocks=min(reused // fam.block, _blocks(family) - 2))
        C.finish_context(manager, [two])
        C.end(manager, two)
        answer = 39 if policy == "all_reusable" and family != "k3" else 0
        assert committed == reused == len(tokens) + answer
        assert found["changed"] == 0 and _not_decoded(manager, found), found
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
def test_chunked_prefill(family):
    """A prompt prefilled in chunks of two blocks ends as the same prompt prefilled in one step."""
    fam, blocks = C.FAMILIES[family], _blocks(family)
    manager = _manager(family)
    try:
        pages, chunked, chunks = C.Pages(manager), C.request(1, C.prompt(family, blocks)), 0
        while chunked.context_remaining_length > 0:
            C.prefill(manager, chunked, chunk=2 * fam.block)
            pages.fill(1)
            C.finish_context(manager, [chunked])
            chunks += 1
        found, cache = pages.check(1), manager.kv_cache_map[1]
        whole = C.request(2, C.prompt(family, blocks, seed=500000))
        whole_cache = C.run_prompt(manager, whole, pages)
        assert chunks == blocks // 2 and int(cache.num_committed_tokens) == blocks * fam.block
        assert C.block_levels(manager, cache) == C.block_levels(manager, whole_cache)
        assert _moved(manager, cache) and found["changed"] == 0 and found["low"] == LOW, found
        ops = C.conversions(manager)
        assert ops["ENCODE_LOW"] == 2 * LOW and ops.get("DECODE_LOW", 0) == 0, ops
        C.end(manager, chunked)
        C.end(manager, whole)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", ["glm52", "dsv4", "dense"])
def test_draft_tokens_and_rewind(family):
    """MTP draft tokens: each step allocates 1 + 3 tokens and gives back what was not accepted."""
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    fam, draft_len = C.FAMILIES[family], 3
    manager = C.build(
        family, "first_last_n", spec_config=MTPDecodingConfig(max_draft_len=draft_len)
    )
    try:
        assert int(manager.max_draft_len) == draft_len
        pages = C.Pages(manager)
        prompt = C.prompt(family, _blocks(family) - 2, extra=fam.block - 2)
        one = C.request(1, prompt, max_new_tokens=200)
        cache = C.run_prompt(manager, one, pages)
        C.start_generation(one)
        accepted_per_step = [0, 3, 1, 0, 2, 3, 0, 0, 1, 2] * 4
        for accepted in accepted_per_step:
            one.py_draft_tokens = [0] * draft_len
            assert manager.try_allocate_generation(one)
            pages.fill(1)
            for _ in range(1 + accepted):
                one.add_new_token(5, 0)
            one.py_num_accepted_draft_tokens, one.py_rewind_len = accepted, draft_len - accepted
            manager.update_resources(C.generation_batch([one]))
            pages.forget(1, first_block=-(-int(cache.capacity) // fam.block))
        found = pages.check(1)
        generated = len(accepted_per_step) + sum(accepted_per_step)
        assert int(cache.num_committed_tokens) == len(prompt) + generated
        assert found["changed"] == 0 and _not_decoded(manager, found), found
        C.end(manager, one)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
@pytest.mark.parametrize("comes_back", ["reused", "resumed"])
def test_pages_come_back_from_below_the_gpu(family, comes_back):
    """Fillers push a request out of both GPU levels; reused or resumed, it returns with every byte.

    The moved blocks come back to gpu.lo as they are; none is decoded.
    """
    fam, blocks = C.FAMILIES[family], _blocks(family)
    manager = _manager(family, pressure=True)
    try:
        pages, reused = C.Pages(manager), comes_back == "reused"
        if reused:
            tokens = C.prompt(family, blocks)
        else:
            tokens = C.prompt(family, blocks - 1, extra=fam.block // 2)
        one = C.request(1, tokens)
        cache = C.run_prompt(manager, one, pages)
        groups = C.history_groups(manager, cache)
        if reused:
            C.end(manager, one)
        else:
            C.start_generation(one)
            C.generate(manager, one, 3)
            pages.fill(1)
            committed = int(cache.num_committed_tokens)
            manager.suspend_request(one)
        levels = dict(through_levels=C.gpu_levels(manager), extra=blocks, groups=groups)
        assert C.push_out(manager, family, blocks_each=blocks, **levels) < C.MAX_FILLERS
        if reused:
            two = C.request(2, tokens + [7, 8, 9])
            cache = C.prefill(manager, two)
            assert int(cache.num_committed_tokens) == blocks * fam.block
            assert sum(list(cache.cached_tokens_by_level)[C.gpu_levels(manager) :]) > 0
            pages.fill(2, share_from=1)
            found = pages.check(2, blocks=blocks)
            C.finish_context(manager, [two])
            C.end(manager, two)
        else:
            assert manager.resume_request(one)
            torch.cuda.synchronize()
            found = pages.check(1)
            C.generate(manager, one, 2)
            # A recurrent-state manager commits at its snapshot points only: the prompt.
            assert int(cache.num_committed_tokens) == committed + (0 if family == "k3" else 2)
            C.end(manager, one)
        assert found["changed"] == 0 and _not_decoded(manager, found), found
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
def test_offload_priority_floor_and_retention(family):
    """Pages below ``cold_tier_offload_min_priority`` are dropped, never offloaded; retained ones stay.

    A prompt retained with priority 80 is pushed out only by fillers of its priority, then reused.
    """
    from tensorrt_llm.bindings.executor import KvCacheRetentionConfig

    def retained():
        ranges = [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, 80)]
        config = KvCacheRetentionConfig(ranges, decode_retention_priority=80)
        return dict(kv_cache_retention_config=config)

    blocks = _blocks(family)
    manager = _manager(family, pressure=True, cold_tier_offload_min_priority=50)
    try:
        names, gpu = C.levels(manager), C.gpu_levels(manager)
        low, high = C.prompt(family, blocks), C.prompt(family, blocks, seed=300000)
        default, kept = C.request(1, low), C.request(2, high, **retained())
        C.run_prompt(manager, default)
        cache = C.run_prompt(manager, kept)
        groups = C.history_groups(manager, cache)
        assert {int(p) for group in groups for p in cache.get_page_priorities(group)} == {80}
        C.end(manager, default)
        C.end(manager, kept)
        for index in range(3000, 3060):  # default-priority fillers: several times level 0
            filler = C.request(index, C.prompt(family, blocks, seed=100000 * index))
            C.run_prompt(manager, filler)
            C.end(manager, filler)
        stats = [manager.impl.get_storage_statistics(CacheLevel(i)) for i in range(len(names))]
        assert sum(int(s.priority_dropped_blocks) for level in stats for s in level) > 0
        assert sum(sum(C.in_use(manager, level)) for level in range(gpu, len(names))) == 0
        again = C.request(11, low + [7])
        assert int(C.prefill(manager, again).num_committed_tokens) == 0
        C.finish_context(manager, [again])
        C.end(manager, again)
        levels = dict(through_levels=gpu, extra=blocks, groups=groups, request_fields=retained)
        fillers = C.push_out(manager, family, first_id=4000, blocks_each=blocks, **levels)
        again = C.request(12, high + [7], **retained())
        cache = C.prefill(manager, again)
        assert fillers < C.MAX_FILLERS and int(cache.num_committed_tokens) > 0
        assert sum(list(cache.cached_tokens_by_level)[gpu:]) > 0
        C.finish_context(manager, [again])
        C.end(manager, again)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
def test_warm_up_dummy_requests(family):
    """The warm-up (CUDA graph capture included) adds dummy requests and frees them: levels as before."""
    block = C.FAMILIES[family].block
    manager = _manager(family)
    try:

        def used():
            return [sum(C.in_use(manager, level)) for level in range(len(C.levels(manager)))]

        before = used()
        context = manager.add_dummy_requests([901, 902], token_nums=[3 * block, block + 5])
        generation = manager.add_dummy_requests([903], token_nums=[2 * block + 1], is_gen=True)
        assert len(context) == 2 and len(generation) == 1 and used()[0] > before[0]
        for one in context + generation:
            manager.free_resources(one)
        assert used() == before and not manager.kv_cache_map
    finally:
        manager.shutdown()
