# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression tests for https://nvbugs/6962922: a failed pool shrink must not leave the allocator mid-shrink.

``StorageManager::shrinkPoolGroup`` calls ``SlotAllocator::prepareForShrink(target)`` before it evicts and
frees slots. Under pressure the eviction throws ``OutOfPagesError`` ("Too many held pages falling to
last-level cache": the suspended requests hold more pages than the shrunk GPU group and the host tier
can take), which the executor only logs. Nothing rolled the allocator back, so it kept handing out only
ids below the failed target while the group still reported its old size, and the next shrink of that
group to a higher target failed ``finishShrink()`` with "cannot finish shrink yet", which killed the
executor loop. The failed shrink is now rolled back (``SlotAllocator::abortShrink``).

The tests use a GPU tier plus a small host tier, so the shrink fails in eviction after
``prepareForShrink``. With the GPU as the only tier the same pressure fails earlier, at the debug-only
persistent-page precondition when TLLM_DEBUG_MODE=1, and never reaches the allocator.

Run (the repo root must be first on PYTHONPATH, or a stale installed wheel is imported):
    PYTHONPATH=$REPO_ROOT python test_nvbug_6962922.py -v
"""

import importlib
import unittest

import torch

from tensorrt_llm.runtime import kv_cache_manager_v2 as kvm

intro = importlib.import_module(kvm.__name__ + "._introspection")

TPB = 32
KV_BYTES = 64 << 10  # per block per K or V per layer
NUM_LAYERS = 6  # layer 5 full attention, layers 0-4 sliding window (Gemma-3 pattern)
FULL_LAYER, SWA_LAYER = 5, 0
WINDOW = 1024
GPU_QUOTA = 256 << 20
HOST_QUOTA = 8 << 20  # far too small for the held pages a GPU shrink to FAILED_FRACTION evicts
BLOCKS_PER_CACHE = 64
HELD_FRACTION = 0.8  # of the full-attention group, held by suspended caches
FAILED_FRACTION = 0.6  # below what is held: the shrink fails after prepareForShrink


class _Manager:
    def __init__(self) -> None:
        torch.zeros(1, device="cuda")  # the manager needs a current CUDA context
        layers = [
            kvm.AttentionLayerConfig(
                layer_id=i,
                buffers=[kvm.BufferConfig(role=r, size=KV_BYTES) for r in ("key", "value")],
                sliding_window_size=None if i == FULL_LAYER else WINDOW,
            )
            for i in range(NUM_LAYERS)
        ]
        config = kvm.KVCacheManagerConfig(
            tokens_per_block=TPB,
            cache_tiers=[
                kvm.GpuCacheTierConfig(quota=GPU_QUOTA),
                kvm.HostCacheTierConfig(quota=HOST_QUOTA),
            ],
            layers=layers,
            max_util_for_resume=0.95,
            constraints=[kvm.BatchDesc([kvm.KVCacheDesc(capacity=2048, history_length=0)])],
            pool_rebalance=kvm.PoolRebalanceConfig(),
        )
        self.mgr = kvm.KVCacheManager(config)
        pg_of_lc = list(self.mgr.get_life_cycle_pool_group_indices())
        self.full_pg = pg_of_lc[self.mgr.get_layer_group_id(FULL_LAYER)]
        self.swa_pg = pg_of_lc[self.mgr.get_layer_group_id(SWA_LAYER)]
        assert self.full_pg != self.swa_pg
        self.caches: list = []

    def slots(self) -> dict[int, int]:
        return {d.pool_group_index: d.num_slots for d in self.mgr.pool_group_descs}

    def full_slots(self) -> int:
        return self.slots()[self.full_pg]

    def try_hold(self) -> bool:
        """Add a suspended cache holding BLOCKS_PER_CACHE full-attention blocks; False if it does not fit."""
        stream = torch.cuda.current_stream().cuda_stream
        cache = self.mgr.create_kv_cache()
        if not cache.resume(stream) or not cache.resize(BLOCKS_PER_CACHE * TPB):
            cache.close()
            torch.cuda.synchronize()
            return False
        cache.suspend()
        torch.cuda.synchronize()
        self.caches.append(cache)
        return True

    def hold(self, num_blocks: int) -> None:
        while len(self.caches) * BLOCKS_PER_CACHE < num_blocks:
            assert self.try_hold(), "the pools should fit these caches"

    def fill(self) -> int:
        """Hold caches until the next one does not fit; return how many fit."""
        while self.try_hold():
            pass
        return len(self.caches)

    def close_all(self) -> None:
        for cache in self.caches:
            cache.close()
        self.caches.clear()
        torch.cuda.synchronize()

    def adjust_full_to(self, num_slots: int) -> None:
        """Rebalance the GPU tier so that the full-attention group gets about `num_slots` slots."""
        slots = self.slots()
        slot_bytes = {
            d.pool_group_index: sum(d.slot_desc.slot_size_list) for d in self.mgr.pool_group_descs
        }
        total = sum(slots[pg] * slot_bytes[pg] for pg in slots)
        full_share = num_slots * slot_bytes[self.full_pg] / total
        target = [(1.0 - full_share) / (len(slots) - 1)] * len(slots)
        target[self.full_pg] = full_share
        intro.set_num_sampled_kv_caches(self.mgr, 1 << 20)
        intro.set_last_adjustment_time(self.mgr, 0.0)
        intro.set_target_ratio_list_gpu(self.mgr, target)
        self.mgr.adjust()
        torch.cuda.synchronize()


class TestNvBug6962922(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _Manager()

    def tearDown(self) -> None:
        self.m.close_all()
        del self.m

    def _fail_a_shrink(self) -> int:
        """Shrink the full-attention group below what suspended caches hold, then release them.

        Returns the group's size, which the failed shrink must leave unchanged.
        """
        capacity = self.m.full_slots()
        self.m.hold(int(capacity * HELD_FRACTION))
        before = self.m.slots()
        with self.assertRaises(kvm.OutOfPagesError):
            self.m.adjust_full_to(int(capacity * FAILED_FRACTION))
        self.assertEqual(self.m.slots(), before, "a failed shrink must not resize anything")
        self.m.close_all()
        return capacity

    def test_failed_shrink_keeps_the_whole_group_usable(self) -> None:
        """After a failed shrink the group holds as many caches as before it.

        Mid-shrink, the allocator issued only ids below the failed target while still reporting the old
        size, so resumes were refused for slots the group claimed to have.
        """
        fit_before = self.m.fill()
        self.m.close_all()
        capacity = self._fail_a_shrink()
        self.assertEqual(self.m.full_slots(), capacity)
        self.assertEqual(self.m.fill(), fit_before)

    def test_higher_shrink_after_a_failed_shrink_finishes(self) -> None:
        capacity = self._fail_a_shrink()
        self.m.adjust_full_to(int(capacity * 0.7))
        self.assertLess(self.m.full_slots(), capacity)

    def test_grow_then_shrink_after_a_failed_shrink_finishes(self) -> None:
        """The order of the crash in the bug: a failed shrink, a grow, then a shrink above the failed target."""
        capacity = self._fail_a_shrink()
        self.m.adjust_full_to(int(capacity * 1.3))
        grown = self.m.full_slots()
        self.assertGreater(grown, capacity)
        self.m.adjust_full_to(int(capacity * 0.9))
        self.assertLess(self.m.full_slots(), grown)


if __name__ == "__main__":
    unittest.main()
