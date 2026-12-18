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

import numpy as np
import pytest
import torch
from cache_levels_helpers import (
    FAMILIES,
    MIB,
    block_levels,
    build,
    built,
    device_bytes,
    encode_records,
    finish,
    kv_config,
    level_bytes,
    levels,
    lo_share,
    moved,
    needs_sm100,
    prefill,
    prefill_in_chunks,
    prompt,
    random_fp8,
    read_group,
    request,
)

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
    first_read_in_place_level,
    has_explicit_levels,
    holds_layer_group,
    native_levels,
    read_in_place_layer_groups,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.llmapi import KvCacheLevelsConfig
from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, _introspection

pytestmark = needs_sm100

N = 64  # mixed_precision_first_n = mixed_precision_last_n: two blocks of 32 tokens
FORBIDDEN, ALGORITHM = "forbidden", "algorithm"
PRESSURE, BOTH, RETURN, PAGE_PRESSURE = "pressure", "both", "return", "page_pressure"
HOST = {"dsa": 64 * MIB, "dense": 64 * MIB, "dsv4": 256 * MIB}


def _mixed(family, **fields):
    return kv_config(
        family,
        dtype="mixed_nvfp4_fp8",
        mixed_precision_first_n=N,
        mixed_precision_last_n=N,
        **fields,
    )


def _kind(manager, src, dst):
    lvls = native_levels(manager.impl)
    if not lvls or src == dst:
        return FORBIDDEN
    tier = lvls[src]
    if dst in tier.restore:
        return RETURN
    in_evict, in_transfer = dst in tier.evict, dst in tier.transfer
    if in_evict and in_transfer:
        return BOTH
    if in_evict:
        return PRESSURE if tier.evict and tier.evict[0] == dst else PAGE_PRESSURE
    if in_transfer:
        return ALGORITHM
    return FORBIDDEN


def _evict_successor(manager, level):
    lvls = native_levels(manager.impl)
    if not lvls:
        return level + 1 if level + 1 < len(manager.impl.cache_tier_list) else None
    return int(lvls[level].evict[0]) if lvls[level].evict else None


def _no_return_into_gpu_hi_from_a_low_level(manager):
    names = levels(manager)
    return all(
        _kind(manager, src, 0) == FORBIDDEN
        for src, name in enumerate(names)
        if name.endswith(".lo")
    )


@pytest.mark.parametrize("family", ["dsa", "dense"])
def test_nothing_configured_is_mains_manager(family):
    with built(family, kv_config(family, host_cache_size=HOST[family])) as b:
        manager, native = b.manager, b.manager.impl
        assert levels(manager) == ("gpu.hi", "host.hi") and has_explicit_levels(native) is False
        assert (
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
            not in b.resource_manager.resource_managers
        )
        assert first_read_in_place_level(native) is None and manager.low_level_format is None
        assert getattr(manager, "cache_levels_reader", None) is None
        one = request(1, prompt(family, 3))
        prefill(b, one)
        lv0 = np.array([list(manager.kv_cache_map[1].get_base_page_indices(0))[:4]], dtype=np.int32)
        lv1 = np.full_like(lv0, -1)
        assert (lv0[0, :3] >= 0).all() and (lv1 == -1).all()
        assert moved(manager) == {}
        finish(b, one)


@pytest.mark.parametrize("family", ["dsa", "dsv4", "dense"])
def test_the_mixed_dtype_builds_a_low_gpu_level_read_in_place(family):
    with built(family, _mixed(family)) as b:
        manager, native = b.manager, b.manager.impl
        assert levels(manager) == ("gpu.hi", "gpu.lo")
        assert _kind(manager, 0, 1) == ALGORITHM and _kind(manager, 1, 0) == FORBIDDEN
        assert first_read_in_place_level(native) == 1 and (
            read_group(manager) in read_in_place_layer_groups(native)
        )
        assert manager.low_level_format is not None
        # The default split gives gpu.lo at least 0.1, less where the layer groups never read there keep main's
        # level-0 slots first (DeepSeek-V4 at this small budget).
        assert (0.0 if family == "dsv4" else 0.1) <= lo_share(manager, 0, 1) < 1
        assert lo_share(manager, 0, 1) > 0


@pytest.mark.parametrize("family", ["dsa", "dense"])
def test_without_chunked_prefill_the_longest_request_fits_gpu_hi_by_itself(family):
    with built(family, _mixed(family)) as b:
        manager = b.manager
        assert manager.max_seq_len <= manager.impl.clamp_max_seq_len_for_mem(1, 1 << 20)
        longest = int(b.family.shape["max_seq_len"]) // b.family.block - 1
        one = request(1, prompt(family, longest))
        prefill(b, one)
        levels_of_blocks = block_levels(manager, 1)
        assert levels_of_blocks[:2] == [0, 0] and set(levels_of_blocks[2 : longest - 2]) == {1}
        finish(b, one)


@pytest.mark.parametrize("family", ["dsa", "dense"])
def test_with_chunked_prefill_only_the_window_and_the_current_chunk_fit_gpu_hi(family):
    chunk = 8 * FAMILIES[family].block
    budget = {"dsa": 65536, "dense": 131072}[family]
    shape = dict(max_seq_len=32768, max_num_tokens=chunk)
    with built(family, _mixed(family, max_tokens=budget), chunked_prefill=True, shape=shape) as b:
        manager, block = b.manager, b.family.block
        assert lo_share(manager, 0, 1) > 0.75
        held = manager.impl.clamp_max_seq_len_for_mem(1, shape["max_seq_len"])  # gpu.hi by itself
        blocks = held // block + 4
        assert blocks * block < manager.max_seq_len
        one = request(1, prompt(family, blocks))
        prefill_in_chunks(b, one, chunk)
        levels_of_blocks = block_levels(manager, 1)
        assert levels_of_blocks[:2] == [0, 0] and set(levels_of_blocks[2 : blocks - 2]) == {1}
        finish(b, one)


@pytest.mark.parametrize("share", [0.25, 0.5])
def test_the_users_gpu_share_pins_the_split_of_the_gpu_budget(share):
    with built(
        "dsa", _mixed("dsa", cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=share))
    ) as b:
        assert lo_share(b.manager, 0, 1) == pytest.approx(share, abs=0.02)


def test_the_mixed_dtype_with_a_host_cache_keeps_each_precision_on_its_own_chain():
    with built("dsa", _mixed("dsa", host_cache_size=HOST["dsa"])) as b:
        manager = b.manager
        assert levels(manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        assert _kind(manager, 0, 2) in (PRESSURE, BOTH) and _kind(manager, 1, 3) in (PRESSURE, BOTH)
        assert _kind(manager, 0, 3) not in (PRESSURE, BOTH) and _kind(manager, 1, 2) == FORBIDDEN
        assert _kind(manager, 2, 0) == RETURN and _no_return_into_gpu_hi_from_a_low_level(manager)
        # The host is split like the GPU by default.
        assert lo_share(manager, 2, 3) == pytest.approx(lo_share(manager, 0, 1), abs=0.05)
    # A host that holds low precision only: what memory pressure takes out of gpu.hi is quantized into gpu.lo.
    shares = KvCacheLevelsConfig(gpu_low_precision_fraction=0.5, host_low_precision_fraction=1.0)
    with built("dsa", _mixed("dsa", host_cache_size=HOST["dsa"], cache_levels=shares)) as b:
        assert levels(b.manager) == ("gpu.hi", "gpu.lo", "host.lo")
        assert _evict_successor(b.manager, 0) == 1


def test_the_mixed_dtype_with_a_disk_has_six_levels(tmp_path):
    kv = _mixed(
        "dsa",
        host_cache_size=HOST["dsa"],
        disk_cache_size=128 * MIB,
        disk_cache_path=str(tmp_path),
        cache_levels=KvCacheLevelsConfig(
            host_low_precision_fraction=0.5, disk_low_precision_fraction=0.5
        ),
    )
    with built("dsa", kv) as b:
        manager = b.manager
        assert levels(manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo")
        successors = [_evict_successor(manager, level) for level in range(6)]
        assert successors == [2, 3, 4, 5, None, None]
        assert lo_share(manager, 4, 5) == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("family", ["dsa", "dense"])
def test_the_window_keeps_the_first_and_last_n_in_gpu_hi_and_moves_the_rest_to_gpu_lo(family):
    with built(family, _mixed(family)) as b:
        manager = b.manager
        one = request(1, prompt(family, 12))
        prefill(b, one)
        cache = manager.kv_cache_map[1]
        group = read_group(manager)
        info = cache.get_page_info(group)
        blocks = len(info["level"])
        assert info["level"].tolist() == [0, 0] + [1] * 8 + [0] * (blocks - 10)
        lv0, lv1 = manager.cache_levels_reader.page_tables([1], blocks, group)
        assert ((lv0[0] >= 0) != (lv1[0] >= 0)).all()
        assert (lv1[0, 2:10] >= 0).all() and (lv0[0, :2] >= 0).all()
        assert moved(manager) == {(0, 1, "ALGORITHM"): 8}
        assert _introspection.get_device_level_moves(manager.impl) == (8, 0)
        finish(b, one)
        # A second request with the same prompt reuses the blocks where they are: nothing is decoded.
        two = request(2, prompt(family, 12))
        prefill(b, two)
        assert (
            manager.kv_cache_map[2].get_page_info(group)["level"].tolist()[:10] == [0, 0] + [1] * 8
        )
        assert all(dst != 0 for (_src, dst, _cause) in moved(manager))
        finish(b, two)


@pytest.mark.parametrize("family", ["dsa", "dense"])
@pytest.mark.parametrize("quant", ["nvfp4", "turboquant"])
def test_cold_page_builds_its_low_level_below_the_gpu(family, quant):
    compression = ColdPageQuantizationCompressionConfig(quant=quant)
    with built(family, kv_config(family, host_cache_size=HOST[family]), compression) as b:
        manager = b.manager
        assert levels(manager) == ("gpu.hi", "host.lo")
        assert _kind(manager, 0, 1) in (PRESSURE, BOTH) and _kind(manager, 1, 0) == RETURN
        assert first_read_in_place_level(manager.impl) is None


def test_the_cold_page_window_keeps_its_pages_in_high_precision_below_the_gpu():
    compression = ColdPageQuantizationCompressionConfig(
        mixed_precision_first_n=N, mixed_precision_last_n=N
    )
    with built("dsa", kv_config("dsa", host_cache_size=HOST["dsa"]), compression) as b:
        manager = b.manager
        assert levels(manager) == ("gpu.hi", "host.hi", "host.lo")
        assert _kind(manager, 0, 1) == PAGE_PRESSURE
        assert _kind(manager, 0, 2) == PRESSURE and _evict_successor(manager, 0) == 2
        assert _kind(manager, 1, 0) == RETURN and _kind(manager, 2, 0) == RETURN


@pytest.mark.parametrize("family", ["dsa", "dsv4"])
def test_cold_page_v2_quantizes_into_gpu_lo_and_never_back_into_gpu_hi(family):
    shares = KvCacheLevelsConfig(gpu_low_precision_fraction=0.3)
    host = 3 << 30 if family == "dsv4" else HOST[family]
    sizes = (
        dict(max_tokens=4096) if family == "dsv4" else {}
    )  # small quotas round to allocation units
    kv = kv_config(family, host_cache_size=host, cache_levels=shares, **sizes)
    with built(family, kv, ColdPageQuantizationCompressionConfig(cold_page_v2=True)) as b:
        manager, native = b.manager, b.manager.impl
        expected = (
            ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
            if family == "dsv4"
            else ("gpu.hi", "gpu.lo", "host.lo")
        )
        assert levels(manager) == expected
        assert _kind(manager, 0, 1) in (PRESSURE, BOTH) and first_read_in_place_level(native) == 1
        assert _no_return_into_gpu_hi_from_a_low_level(manager)
        assert 1 in native_levels(native)[len(expected) - 1].restore  # host.lo restores to gpu.lo
        if family == "dsv4":
            groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
            unread = [g for g in groups if int(g) not in read_in_place_layer_groups(native)]
            assert unread and all(holds_layer_group(native, 2, g) for g in unread)
            assert not any(holds_layer_group(native, 1, g) for g in unread)
        else:
            assert lo_share(manager, 0, 1) == pytest.approx(0.3, abs=0.02)


def test_cold_page_v2_gives_gpu_lo_a_tenth_of_the_gpu_budget_by_default():
    kv = kv_config("dsa", host_cache_size=HOST["dsa"], max_tokens=65536)
    with built("dsa", kv, ColdPageQuantizationCompressionConfig(cold_page_v2=True)) as b:
        assert lo_share(b.manager, 0, 1) == pytest.approx(0.1, abs=0.03)


def test_shares_that_no_level_takes_are_refused_at_start_up():
    kv = kv_config(
        "dsa",
        host_cache_size=HOST["dsa"],
        cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.3),
    )
    with pytest.raises(ValueError, match="gpu_low_precision_fraction"):
        build("dsa", kv, ColdPageQuantizationCompressionConfig())


def test_the_gpu_levels_take_the_gpu_budget_of_main():
    with built("dsa", kv_config("dsa")) as b:
        mains = level_bytes(b.manager, 0)
    with built(
        "dsa", _mixed("dsa", cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.5))
    ) as b:
        split = level_bytes(b.manager, 0) + level_bytes(b.manager, 1)
    assert split == pytest.approx(mains, rel=0.05)
    torch.cuda.synchronize()


def test_a_reused_history_read_in_gpu_lo_is_cut_to_what_gpu_lo_holds():
    from types import SimpleNamespace

    import numpy as np

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.reuse import reuse_cut
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        BufferConfig,
        CacheTier,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        KVCacheManagerConfig,
    )

    init_cfg = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[
            GpuCacheTierConfig(quota=8 << 20, evict=[1], transfer=[1]),
            GpuCacheTierConfig(quota=8 << 20, codec_index=0, evict=[2]),
            HostCacheTierConfig(quota=16 << 20, codec_index=0, restore=[1]),
        ],
        layers=[AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=1024)])],
    )
    native = SimpleNamespace(
        init_config=init_cfg,
        cache_tier_list=[CacheTier.GPU_MEM, CacheTier.GPU_MEM, CacheTier.HOST_MEM],
        get_life_cycle_pool_group_indices=lambda level: [0],
        get_storage_statistics=lambda level: [SimpleNamespace(total=20)],
    )
    manager = SimpleNamespace(impl=native, tokens_per_block=32, _encoded_gpu_level=1)

    def cache(blocks):
        return SimpleNamespace(
            num_committed_tokens=blocks * 32,
            get_page_info=lambda group: {
                "level": np.full(blocks, 2, dtype=np.int8),
                "restore_level": np.full(blocks, 1, dtype=np.int8),
            },
        )

    assert reuse_cut(manager, cache(40)) == 18 * 32
    assert reuse_cut(manager, cache(10)) is None


@pytest.mark.parametrize(
    "feature, max_tokens", [("mixed", 4096), ("mixed", 65536), ("cold_page_v2", 4096)]
)
def test_dsv4_groups_never_read_in_gpu_lo_keep_mains_level0_slots(feature, max_tokens):
    def slots(manager):
        native, hot = manager.impl, CacheLevel(0)
        pools = native.get_life_cycle_pool_group_indices(hot)
        stats = native.get_storage_statistics(hot)
        return [int(stats[int(pools[group])].total) for group in range(len(pools))]

    sizes = dict(max_tokens=max_tokens)  # small quotas round to allocation units
    if feature == "mixed":
        kv, compression = _mixed("dsv4", **sizes), None
    else:
        shares = KvCacheLevelsConfig(gpu_low_precision_fraction=0.3)
        kv = kv_config("dsv4", host_cache_size=3 << 30, cache_levels=shares, **sizes)
        compression = ColdPageQuantizationCompressionConfig(cold_page_v2=True)
    references = [kv_config("dsv4", **sizes)]
    if feature == "mixed":
        references.append(_mixed("dsv4", mixed_precision_reuse="recompute", **sizes))
    mains = []
    for reference in references:
        with built("dsv4", reference) as b:
            assert not has_explicit_levels(b.manager.impl)  # main's own code
            mains.append((slots(b.manager), int(b.manager.impl.get_quota(CacheLevel(0)))))
    with built("dsv4", kv, compression) as b:
        native = b.manager.impl
        ours = slots(b.manager)
        unread = [g for g in range(len(ours)) if int(g) not in read_in_place_layer_groups(native)]
        gpu_bytes = sum(int(native.get_quota(CacheLevel(level))) for level in (0, 1))
        assert levels(b.manager)[:2] == ("gpu.hi", "gpu.lo")
    assert unread
    for main_slots, main_bytes in mains:
        assert all(ours[g] >= main_slots[g] for g in unread), (main_slots, ours, unread)
        assert gpu_bytes <= main_bytes + MIB * 2, (gpu_bytes, main_bytes)


@pytest.mark.parametrize("family", ["dsa", "dsv4", "dense"])
def test_every_block_is_in_one_of_the_two_page_tables(family):
    with built(family, _mixed(family)) as b:
        manager, native = b.manager, b.manager.impl
        one = request(1, prompt(family, 12 if family != "dsv4" else 6))
        prefill(b, one)
        group = read_group(manager)
        cache = manager.kv_cache_map[1]
        num_blocks = len(cache.get_page_info(group)["level"])
        level0, level1 = manager.cache_levels_reader.page_tables([1, 999], num_blocks + 2, group)
        assert level0.shape == level1.shape == (2, num_blocks + 2) and level0.dtype == np.int32
        assert (level0[1] == -1).all() and (level1[1] == -1).all()
        assert (level0[0, num_blocks:] == -1).all() and (level1[0, num_blocks:] == -1).all()
        assert list(level0[0, :num_blocks]) == list(cache.get_base_page_indices(group))[:num_blocks]
        assert (
            list(level1[0, :num_blocks])
            == list(cache.get_level_page_indices(1, group))[:num_blocks]
        )
        assert ((level0[0, :num_blocks] >= 0) != (level1[0, :num_blocks] >= 0)).all()
        pages = manager.cache_levels_reader.layout.groups[group]
        pool_base, page_bytes = native.get_level_pool(1, group)
        assert int(pages.pool_base) == int(pool_base) and int(pages.page_bytes) == int(page_bytes)
        assert int(pages.num_slots) > int(level1[0].max())
        finish(b, one)


def test_a_gpu_lo_page_of_the_dsa_family_holds_the_records_and_the_indexer_keys_of_its_block():
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import RECORD_BYTES

    latent_dim, index_bytes, num_layers = 576, 132, 2
    with built("dsa", _mixed("dsa")) as b:
        manager = b.manager
        generator, written = torch.Generator().manual_seed(20261204), {}

        def write_level0(req):
            block = int(manager.tokens_per_block)
            pool = manager.get_unique_primary_pool().view(torch.uint8)
            keys = [manager.get_indexer_k_cache_buffers(layer) for layer in range(num_layers)]
            scale = int(manager.indexer_k_cache_page_scale)
            cache = manager.kv_cache_map[req.py_request_id]
            slots = list(cache.get_base_page_indices(read_group(manager)))[
                : -(-int(cache.capacity) // block)
            ]
            for idx, slot in enumerate(slots):
                for layer in range(num_layers):
                    latent = random_fp8((block, latent_dim), generator)
                    key = random_fp8((block, index_bytes), generator)
                    pool[slot, layer, 0].view(block, latent_dim).copy_(latent)
                    keys[layer][slot * scale].view(block, index_bytes).copy_(key)
                    written[idx, layer] = (latent, key)

        one = request(1, prompt("dsa", 12))
        prefill(b, one, write_level0)
        group, tokens = read_group(manager), int(manager.tokens_per_block)
        pages = manager.cache_levels_reader.layout.groups[group]
        records_bytes = num_layers * tokens * RECORD_BYTES
        assert int(pages.page_bytes) == records_bytes + num_layers * tokens * index_bytes
        level0, level1 = manager.cache_levels_reader.page_tables([1], 12, group)
        moved_blocks = np.flatnonzero(level1[0] >= 0)
        assert list(moved_blocks) == list(range(2, 10))
        for idx in moved_blocks:
            page = device_bytes(
                int(pages.pool_base) + int(level1[0, idx]) * int(pages.page_bytes),
                int(pages.page_bytes),
            )
            for layer in range(num_layers):
                latent, key = written[idx, layer]
                rec_slice = page[
                    layer * tokens * RECORD_BYTES : (layer + 1) * tokens * RECORD_BYTES
                ]
                assert torch.equal(rec_slice.view(tokens, RECORD_BYTES), encode_records(latent))
                key_start = records_bytes + layer * tokens * index_bytes
                assert torch.equal(
                    page[key_start : key_start + tokens * index_bytes].view(tokens, index_bytes),
                    key,
                )
        pool = manager.get_unique_primary_pool().view(torch.uint8)
        for idx in (0, 1, 10, 11):
            for layer in range(num_layers):
                assert torch.equal(
                    pool[int(level0[0, idx]), layer, 0].view(tokens, latent_dim),
                    written[idx, layer][0],
                )
        finish(b, one)


def test_shared_prefix_precision_convergence_active_reuse_first_and_strict():
    # Eop's exact First-2 / Last-2 scenario:
    # Request A (10 blocks): H H L L L L L L H H
    # Request B (5 blocks, sharing blocks 0..4): H H L H H
    shared_prefix = prompt("dsa", 5, seed=7000)
    prompt_a = shared_prefix + prompt("dsa", 5, seed=8000)

    # 1. Active sharing: while B is active and keeps blocks 3, 4 in its Last-2 window, A's window demotion
    #    must NOT demote blocks 3, 4 to gpu.lo (highest precision wins; A reads hi).
    with built("dsa", _mixed("dsa")) as b:
        manager = b.manager
        req_b = request(1, shared_prefix)
        prefill(b, req_b)
        assert block_levels(manager, 1)[:5] == [0, 0, 1, 0, 0]
        req_a = request(2, prompt_a)
        prefill(b, req_a)
        # Blocks 3, 4 are shared with active B (which needs them in hi) -> must stay at level 0!
        # Blocks 2, 5, 6, 7 are outside B's hi window -> demoted to gpu.lo (level 1).
        assert block_levels(manager, 1)[:5] == [0, 0, 1, 0, 0]
        assert block_levels(manager, 2)[:10] == [0, 0, 1, 0, 0, 1, 1, 1, 0, 0]
        finish(b, req_b)
        finish(b, req_a)

    # 2. Reuse-first (default): A finishes and leaves blocks 2..7 in gpu.lo; B (sharing blocks 0..4 plus
    #    1 query token so all 5 blocks are eligible for reuse) reuses blocks 0..4 directly including lo.
    prompt_b = shared_prefix + [99999]
    with built("dsa", _mixed("dsa", mixed_precision_reuse="default")) as b:
        manager = b.manager
        req_a = request(1, prompt_a)
        prefill(b, req_a)
        assert block_levels(manager, 1)[:10] == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
        finish(b, req_a)
        req_b = request(2, prompt_b)
        prefill(b, req_b)
        assert block_levels(manager, 2)[:5] == [0, 0, 1, 1, 1]
        finish(b, req_b)

    # 3. Strict reuse: A leaves blocks 2..7 in gpu.lo; B truncates before block 3, reuses block 2 in gpu.lo,
    #    recomputes blocks 3, 4 in native gpu.hi, and commits -> upgrades tree so future Request C sees gpu.hi!
    with built("dsa", _mixed("dsa", mixed_precision_reuse="strict")) as b:
        manager = b.manager
        req_a = request(1, prompt_a)
        prefill(b, req_a)
        assert block_levels(manager, 1)[:10] == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
        finish(b, req_a)
        req_b = request(2, prompt_b)
        prefill(b, req_b)
        assert block_levels(manager, 2)[:5] == [0, 0, 1, 0, 0]
        finish(b, req_b)
        req_c = request(3, prompt_b)
        prefill(b, req_c)
        assert block_levels(manager, 3)[:5] == [0, 0, 1, 0, 0]
        finish(b, req_c)

    # 4. T5 + T7: Suspended strict sharer B still protects its hi blocks (3, 4) while suspended, and once B
    #    is forgotten/freed, A's retry backoff wakes up immediately on the very next step and demotes 3, 4!
    with built("dsa", _mixed("dsa", mixed_precision_reuse="strict")) as b:
        manager = b.manager
        req_b = request(1, shared_prefix)
        prefill(b, req_b)
        req_a = request(2, prompt_a)
        prefill(b, req_a)
        # Suspend B; under strict mode A must STILL not demote blocks 3, 4.
        manager.kv_cache_map[1].suspend()
        runtime = manager._cache_levels_runtime
        # Advance several steps to verify B stays protected even during backoff, then resume B.
        for _ in range(4):
            runtime.after_step([req_a])
        assert block_levels(manager, 1)[:5] == [0, 0, 1, 0, 0]
        assert block_levels(manager, 2)[:10] == [0, 0, 1, 0, 0, 1, 1, 1, 0, 0]
        assert manager.kv_cache_map[1].resume(manager._cache_stream(1))
        assert block_levels(manager, 1)[:5] == [0, 0, 1, 0, 0]
        # Free B -> A's retry deadline is immediately woken to current window_steps and demotes 3, 4 on next step!
        finish(b, req_b)
        runtime.after_step([req_a])
        assert block_levels(manager, 2)[:10] == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
        finish(b, req_a)
