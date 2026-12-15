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
"""Main's configurations build the cache levels of the KV cache manager: the levels, their quotas and the
transition matrix of the built manager, and the single copy of main's mixed-precision dtype (the first N / last N
tokens of a sequence in gpu.hi, the blocks between them in gpu.lo, read in place).

Each manager is built the way the executor builds it (``cache_levels_helpers.build``) on a tiny shape."""

import numpy as np
import pytest
import torch
from cache_levels_helpers import (
    FAMILIES,
    MIB,
    block_levels,
    build,
    built,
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
    """Without chunked prefill a request's whole prompt is written into gpu.hi in one pass before the window moves its
    middle to gpu.lo: the default split leaves gpu.hi room for the longest request the configuration allows, and no
    request is longer than gpu.hi holds of one request."""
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
    """With chunked prefill the blocks that left a request's window move to gpu.lo after each chunk: the default split
    gives gpu.hi the windows of the running requests and the new tokens of an iteration, and a request longer than
    gpu.hi holds is served by the two GPU levels together."""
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
    """One pass prefills twelve blocks: the first two and the last two committed blocks (and the block being
    written) stay in gpu.hi, the eight between them move to gpu.lo, each block in exactly one level."""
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
    """Main's cold page (NVFP4 or TurboQuant): what memory pressure takes out of the GPU is quantized by main's codec
    into host.lo and decoded when it returns; the GPU has one level."""
    compression = ColdPageQuantizationCompressionConfig(quant=quant)
    with built(family, kv_config(family, host_cache_size=HOST[family]), compression) as b:
        manager = b.manager
        assert levels(manager) == ("gpu.hi", "host.lo")
        assert _kind(manager, 0, 1) in (PRESSURE, BOTH) and _kind(manager, 1, 0) == RETURN
        assert first_read_in_place_level(manager.impl) is None


def test_the_cold_page_window_keeps_its_pages_in_high_precision_below_the_gpu():
    """Main's cold-page first N / last N window: the window's pages leave the GPU as they are, into host.hi (a
    pressure entry a page takes when it names it); every other page is quantized into host.lo."""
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
    """``cold_page_v2``: memory pressure quantizes a page into gpu.lo, where attention reads it; it moves below the
    GPU by plain copies. DeepSeek-V4's layer groups that are never read in gpu.lo (windows, compressor state) leave
    the GPU as they are, into host.hi."""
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
    """Main's cold page builds no low-precision GPU level: a GPU share is refused, not ignored."""
    kv = kv_config(
        "dsa",
        host_cache_size=HOST["dsa"],
        cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.3),
    )
    with pytest.raises(ValueError, match="gpu_low_precision_fraction"):
        build("dsa", kv, ColdPageQuantizationCompressionConfig())


def test_the_gpu_levels_take_the_gpu_budget_of_main():
    """gpu.hi and gpu.lo split the bytes main's manager gives its one GPU level."""
    with built("dsa", kv_config("dsa")) as b:
        mains = level_bytes(b.manager, 0)
    with built(
        "dsa", _mixed("dsa", cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.5))
    ) as b:
        split = level_bytes(b.manager, 0) + level_bytes(b.manager, 1)
    assert split == pytest.approx(mains, rel=0.05)
    torch.cuda.synchronize()


def test_a_reused_history_read_in_gpu_lo_is_cut_to_what_gpu_lo_holds():
    """cold_page_v2: a reused history comes back into gpu.lo, where it is read. A reuse longer than gpu.lo holds is
    cut to the blocks that fit (a tenth of gpu.lo stays for the other requests; the rest is computed again) instead
    of a request that is never admitted."""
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
    """DeepSeek-V4: the layer groups never read in gpu.lo (windows, compressor state) keep at least the level-0 slots
    main gives them at the same budget: with nothing configured, and under the mixed dtype those of main's own mixed
    dtype too (built where the levels refuse it). gpu.hi and gpu.lo together take no more GPU memory than main, but for
    the 2 MiB allocation unit the second GPU level rounds up to."""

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
        references.append(_mixed("dsv4", mixed_precision_reuse="strict", **sizes))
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
