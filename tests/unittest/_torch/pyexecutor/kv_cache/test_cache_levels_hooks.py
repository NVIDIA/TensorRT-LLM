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
"""The extension point of the cache levels: main's two hooks of ``KVCacheCompressionManager``.

A level method of a future algorithm defines a cell of the transition matrix with ``level_transition_cells`` and
the split of each hardware between its two levels with ``level_shares``, and moves pages along its cell with the
native transfer of the KV cache manager."""

from typing import Literal

import pytest
from cache_levels_helpers import (
    MIB,
    build_with_method,
    finish,
    kv_config,
    level_method_bases,
    levels,
    lo_share,
    moved,
    needs_sm100,
    prefill,
    prompt,
    read_group,
    request,
)
from pydantic import Field

from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
from tensorrt_llm.llmapi import KvCacheLevelsConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, TransferResult, TransitionKind

Base, ConfigBase = level_method_bases()
MOVED, ALREADY_THERE = TransferResult.MOVED, TransferResult.ALREADY_THERE
NOT_ALLOWED, NO_PAGE = TransferResult.NOT_ALLOWED, TransferResult.NO_PAGE
GPU_HI, GPU_LO = CacheLevel(0), CacheLevel(1)


class _Config(ConfigBase):
    algorithm: Literal["test_level_hooks"] = Field(default="test_level_hooks")


class CellAndShares(Base):
    """A level method in a few lines: it answers main's two hooks and decides nothing by itself."""

    def __init__(self, shares=None):
        super().__init__(_Config())
        self.shares = shares
        self.asked = 0

    @property
    def level_transition_cells(self):
        return {("gpu.hi", "gpu.lo"): "algorithm"}

    def level_shares(self, manager):
        self.asked += 1
        return self.shares


def test_mains_compression_managers_define_no_cell_and_no_share():
    assert issubclass(Base, KVCacheCompressionManager)
    assert KVCacheCompressionManager.level_transition_cells.fget(None) is None
    assert KVCacheCompressionManager.level_shares(None, None) is None


@needs_sm100
def test_a_cell_the_method_defines_is_the_one_its_transfer_may_take():
    method = CellAndShares()
    kv = kv_config("dsa", cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.5))
    b = build_with_method("dsa", method, kv)
    try:
        manager, native = b.manager, b.manager.impl
        assert levels(manager) == ("gpu.hi", "gpu.lo")
        assert native.transition(GPU_HI, GPU_LO)[0] == TransitionKind.ALGORITHM
        assert native.transition(GPU_LO, GPU_HI)[0] == TransitionKind.FORBIDDEN
        one = request(1, prompt("dsa", 6, extra=5))
        prefill(b, one)  # the method decides nothing: every block stays in gpu.hi
        group = read_group(manager)
        cache = manager.kv_cache_map[1]

        def transfer(blocks, level):
            return native.transfer_blocks([cache], [blocks], level, layer_group_ids=[group])[0]

        blocks = len(cache.get_page_info(group)["level"])
        assert cache.get_page_info(group)["level"].tolist() == [0] * blocks
        # The partial last block cannot move; block 9 does not exist.
        assert blocks == 7
        assert transfer([1, 3, 6, 9], GPU_LO) == [MOVED, MOVED, NOT_ALLOWED, NO_PAGE]
        assert transfer([1, 2], GPU_LO) == [ALREADY_THERE, MOVED]
        # A cell nobody defined: a low page is not moved up again.
        assert transfer([1], GPU_HI) == [NOT_ALLOWED]
        assert cache.get_page_info(group)["level"].tolist()[:5] == [0, 1, 1, 1, 0]
        assert moved(manager) == {(0, 1, "ALGORITHM"): 3}
        lv0, lv1 = manager.get_level_page_tables([1], blocks, group)
        assert (lv1[0, 1:4] >= 0).all() and (lv0[0, 1:4] == -1).all()
        finish(b, one)
    finally:
        b.close()


@needs_sm100
def test_the_method_splits_each_hardware_with_level_shares():
    host = 64 * MIB
    method = CellAndShares({"gpu": 0.25, "host": 0.75})
    b = build_with_method("dsa", method, kv_config("dsa", max_tokens=4096, host_cache_size=host))
    try:
        assert method.asked >= 1
        assert levels(b.manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        assert lo_share(b.manager, 0, 1) == pytest.approx(0.25, abs=0.02)
        assert lo_share(b.manager, 2, 3) == pytest.approx(0.75, abs=0.02)
    finally:
        b.close()
    # A share the user writes in kv_cache_config.cache_levels wins over the method's.
    kv = kv_config(
        "dsa",
        max_tokens=4096,
        host_cache_size=host,
        cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.5),
    )
    b = build_with_method("dsa", CellAndShares({"gpu": 0.25, "host": 0.75}), kv)
    try:
        assert lo_share(b.manager, 0, 1) == pytest.approx(0.5, abs=0.02)
        assert lo_share(b.manager, 2, 3) == pytest.approx(0.75, abs=0.02)
    finally:
        b.close()
    # A share out of range is refused as the configuration refuses it.
    with pytest.raises(ValueError, match="out of range"):
        build_with_method("dsa", CellAndShares({"gpu": 1.0}), kv_config("dsa", max_tokens=4096))
    with pytest.raises(ValueError):  # the keys are "gpu", "host" and "disk"
        build_with_method("dsa", CellAndShares({"remote": 0.5}), kv_config("dsa", max_tokens=4096))
