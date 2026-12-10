# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the KV keep-cache scope a forward hot reload uses with
TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE=1.

The scope is executed from its source with stand-ins for the native KV cache
manager, so no TensorRT-LLM build or GPU is needed.
"""

import unittest
from collections import defaultdict
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

from test_forward_hot_reload_control import production_method

try:
    import pytest

    pytestmark = pytest.mark.cpu_only
except ImportError:
    pass

try:
    import torch
except ImportError:
    torch = None

MANAGER_V2 = "tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py"
BAD_PAGE_INDEX = -1


class FakeManager:
    """Pool group 0 holds two life cycles (layer groups 0 and 1); pool group 1 holds one."""

    tokens_per_block = 4
    _kv_alloc_extra_tokens = 0

    def __init__(self, free, evictable):
        self.free, self.evictable = list(free), evictable

        def slots(*groups):
            return SimpleNamespace(variants=[SimpleNamespace(layer_group_id=g) for g in groups])

        self.impl = SimpleNamespace(
            get_life_cycle_pool_group_indices=lambda level: [0, 0, 1],
            cache_tier_list=[object(), object()],
            buffer_grouping=[
                [SimpleNamespace(layer_id=0, role=0), SimpleNamespace(layer_id=0, role=1)],
                [SimpleNamespace(layer_id=1, role=0)],
                [SimpleNamespace(layer_id=2, role=0)],
            ],
            pool_group_descs=[
                SimpleNamespace(num_slots=6, slot_desc=slots(0, 1)),
                SimpleNamespace(num_slots=6, slot_desc=slots(2)),
            ],
            get_aggregated_pages=lambda ids: [
                # Layer group 0 has two buffers (e.g. KV and an index cache) in one region.
                SimpleNamespace(layer_group_id=0, base=100, size=2, stride=4),
                SimpleNamespace(layer_group_id=0, base=102, size=2, stride=4),
                SimpleNamespace(layer_group_id=1, base=200, size=3, stride=3),
                SimpleNamespace(layer_group_id=2, base=300, size=1, stride=2),
            ],
        )

    def _get_storage_statistics(self, level):
        free = self.free if level == 0 else [0] * len(self.evictable[level])
        return [SimpleNamespace(free=f, evictable=e) for f, e in zip(free, self.evictable[level])]


@unittest.skipIf(torch is None, "torch is required")
class KeepCacheScopeTests(unittest.TestCase):
    def setUp(self):
        self.buffers = {
            base: torch.full((6 * stride,), 7, dtype=torch.uint8)
            for base, stride in ((100, 4), (102, 4), (200, 3), (300, 2))
        }
        self.Scope = production_method(
            MANAGER_V2,
            "_ForwardHotReloadKeepCacheScope",
            torch=SimpleNamespace(
                uint8=torch.uint8,
                long=torch.long,
                as_tensor=torch.as_tensor,
                cuda=SimpleNamespace(synchronize=lambda: None),
            ),
            defaultdict=defaultdict,
            Callable=Callable,
            Dict=Dict,
            List=List,
            Optional=Optional,
            LlmRequest=object,
            GPU_LEVEL=0,
            CacheLevel=int,
            BeamIndex=int,
            BAD_PAGE_INDEX=BAD_PAGE_INDEX,
            ceil_div=lambda a, b: -(-a // b),
            TensorWrapper=lambda base, dtype, shape: (base, shape),
            convert_to_torch_tensor=lambda wrapper: self.buffers[wrapper[0]][: wrapper[1][0]],
        )
        self.manager = FakeManager([10, 4], [[5, 2], [9, 9]])

    def test_budget_splits_free_tokens_from_bounded_reclaimable_slots_over_ranks(self):
        # GPU level: rank 0 free=[10, 4], evictable=[5, 2] -> reclaimable=[15, 6].
        # Rank 1 free=[0, 2], reclaimable=[6, 8] -> free_budget=[0, 2], reclaimable=[6, 6].
        scope = self.Scope(self.manager)
        self.assertTrue(scope.admit([100], 1, False, 0, 0, 1))  # not armed: never refuses
        scope.arm(lambda local: [local, ([0, 2], [6, 8], 0)])
        self.assertEqual(scope.free_budget, [0, 2])
        self.assertEqual(scope.budget, [6, 6])
        self.assertEqual(scope.available_free_blocks(), 0)
        # Pool group 0: 6 slots shared by two life cycles -> 3 blocks; group 1: 6.
        self.assertEqual(scope.available_blocks(), 3)
        # 4 tokens -> 1 block + 1 slack block; two such requests need 4.
        self.assertTrue(scope.admit([4], 1, False, 0, 0, 1))
        self.assertFalse(scope.admit([4, 4], 2, False, 0, 0, 1))
        # A generation dummy also reserves draft tokens: 4 + 8 -> 3 + 1 blocks.
        self.assertFalse(scope.admit([4], 1, True, 0, 8, 1))
        self.manager.free = [8, 4]  # a dummy took 2 slots of pool group 0
        self.assertEqual(scope.available_blocks(), 2)
        with self.assertRaisesRegex(RuntimeError, "differ across ranks"):
            self.Scope(self.manager).arm(lambda local: [local, ([1], [1], 0)])

    def test_full_prefix_cache_clamps_long_warmup_and_bounds_cold_eviction(self):
        # free=0 (100% prefix-cached), evictable=[100, 50]: with min_blocks=3,
        # free_budget is [0, 0] (clamping get_num_available_tokens so add_longest_dummy_requests
        # cannot sweep the cache), while budget caps eviction to 3 blocks ([6, 3] slots).
        full_manager = FakeManager([0, 0], [[100, 50], [9, 9]])
        scope = self.Scope(full_manager)
        scope.arm(min_blocks=3)
        self.assertEqual(scope.free_budget, [0, 0])
        self.assertEqual(scope.budget, [6, 3])
        self.assertEqual(scope.available_free_blocks(), 0)
        self.assertEqual(scope.available_blocks(), 3)
        self.assertTrue(scope.admit([4], 1, False, 0, 0, 1))
        # A huge longest-dummy request exceeding the 3-block cap is refused.
        self.assertFalse(scope.admit([40], 1, False, 0, 0, 1))
        # Evicting 2 slots from pool group 0 drops remaining budget by 1 block and is reported.
        full_manager.evictable[0] = [98, 50]
        self.assertEqual(scope.available_blocks(), 2)
        report = scope.finish()
        self.assertEqual(report["budget_free_slots"], [0, 0])
        self.assertEqual(report["budget_reclaimable_slots"], [6, 3])
        self.assertEqual(report["gpu_cached_pages_lost"], 2)

    def test_arm_error_still_joins_the_rank_agreement(self):
        gathered = []
        self.manager._get_storage_statistics = lambda level: 1 / 0
        with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
            self.Scope(self.manager).arm(lambda local: gathered.append(local) or [local, [6, 8]])
        self.assertEqual(len(gathered), 1)

    def test_finish_zeroes_exactly_the_recorded_slots_of_every_region(self):
        scope = self.Scope(self.manager)
        scope.arm()
        pages = {0: [1, 4, BAD_PAGE_INDEX], 1: [2], 2: [5, 9]}
        scope.record_kv_cache(
            SimpleNamespace(
                num_blocks=2,
                beam_width=1,
                get_aggregated_page_indices=lambda group, beam, valid_only: pages[group],
            )
        )

        def zeroed(base, size, stride):
            buffer = self.buffers[base]
            rows = [buffer[i * stride : i * stride + size] for i in range(6)]
            return [i for i, row in enumerate(rows) if not row.any()]

        report = scope.finish()
        self.assertEqual(zeroed(100, 2, 4), [1, 4])
        self.assertEqual(zeroed(102, 2, 4), [1, 4])
        self.assertEqual(zeroed(200, 3, 3), [2])
        self.assertEqual(zeroed(300, 1, 2), [5])  # slot 9 is past the pool: ignored
        # Bytes between a slot's size and the stride are not part of the page.
        self.assertEqual(int((self.buffers[100] == 0).sum()), 2 * 2)
        self.assertEqual(report["zeroed_pages"], 4)

    def test_split_layer_roles_across_groups_use_buffer_grouping(self):
        # Layer 0 has role 0 in group 0 and role 1 in group 1; layer_grouping raises.
        class SplitImpl:
            get_life_cycle_pool_group_indices = staticmethod(lambda level: [0, 1])
            cache_tier_list = [object()]
            buffer_grouping = [
                [SimpleNamespace(layer_id=0, role=0)],
                [SimpleNamespace(layer_id=0, role=1)],
            ]
            pool_group_descs = [
                SimpleNamespace(
                    num_slots=6,
                    slot_desc=SimpleNamespace(variants=[SimpleNamespace(layer_group_id=0)]),
                ),
                SimpleNamespace(
                    num_slots=6,
                    slot_desc=SimpleNamespace(variants=[SimpleNamespace(layer_group_id=1)]),
                ),
            ]

            @property
            def layer_grouping(self):
                raise RuntimeError("split layer cannot use layer_grouping")

            @staticmethod
            def get_aggregated_pages(ids):
                by_role = {
                    0: SimpleNamespace(layer_group_id=0, base=100, size=2, stride=4),
                    1: SimpleNamespace(layer_group_id=1, base=200, size=3, stride=3),
                }
                return [by_role[b.role] for b in ids]

        self.manager.impl = SplitImpl()
        self.manager.free = [4, 4]
        self.manager.evictable = [[2, 2]]
        scope = self.Scope(self.manager)
        scope.arm()
        pages = {0: [2], 1: [3]}
        scope.record_kv_cache(
            SimpleNamespace(
                num_blocks=1,
                beam_width=1,
                get_aggregated_page_indices=lambda group, beam, valid_only: pages[group],
            )
        )
        report = scope.finish()
        self.assertEqual(report["zeroed_pages"], 2)
        self.assertEqual(int((self.buffers[100][2 * 4 : 2 * 4 + 2] == 0).sum()), 2)
        self.assertEqual(int((self.buffers[200][3 * 3 : 3 * 3 + 3] == 0).sum()), 3)

    def test_kv_compatible_warmed_prefix_matches_cold_prefill_after_install_and_restore(self):
        import hashlib
        import importlib.util
        import pathlib
        import sys

        rt_path = (
            pathlib.Path(__file__).resolve().parents[3]
            / "tensorrt_llm/_torch/_experimental/forward_hot_reload.py"
        )
        spec = importlib.util.spec_from_file_location("hot_reload_rt_kv_test", rt_path)
        runtime = importlib.util.module_from_spec(spec)
        sys.modules["hot_reload_rt_kv_test"] = runtime
        self.addCleanup(sys.modules.pop, "hot_reload_rt_kv_test", None)
        spec.loader.exec_module(runtime)

        class PrefixCore:
            def __init__(self):
                self.kv_cache = {}

            def forward(self, prefix, suffix, use_cache=True):
                kv = self.kv_cache.get(prefix) if use_cache else None
                if kv is None:
                    kv = tuple(x * 2 + 1 for x in prefix)
                    if use_cache:
                        self.kv_cache[prefix] = kv
                return sum(kv) + sum(suffix)

        class KeepAdapter:
            def __init__(self, core):
                self._core = core
                self.seen_kv_compatible = []
                self._keep = False

            @property
            def core(self):
                return self._core

            def check_supported(self):
                pass

            def begin_install(self, *, kv_compatible):
                self.seen_kv_compatible.append(kv_compatible)
                self._keep = bool(kv_compatible)

            def retire_graphs(self):
                pass

            def reset_state(self):
                if not self._keep:
                    self._core.kv_cache.clear()

            def warmup_and_capture(self):
                pass

            def reset_captured_state(self):
                pass

            def close(self):
                pass

        core = PrefixCore()
        adapter = KeepAdapter(core)
        session = runtime.ForwardHotReload(adapter)
        source = (
            b"FORWARD_HOT_RELOAD_KV_COMPATIBLE = True\n"
            b"def forward(core, prefix, suffix, use_cache=True):\n"
            b"    kv = core.kv_cache.get(prefix) if use_cache else None\n"
            b"    if kv is None:\n"
            b"        kv = tuple((x << 1) + 1 for x in prefix)\n"
            b"        if use_cache:\n"
            b"            core.kv_cache[prefix] = kv\n"
            b"    return sum(kv) + sum(suffix)\n"
        )
        # Warm prefix under baseline, install KV-compatible candidate, compare warmed vs cold.
        warmed_before = core.forward((1, 2, 3), (4,))
        session.prepare(source, hashlib.sha256(source).hexdigest())
        session.install()
        session.publish_ready()
        self.assertEqual(adapter.seen_kv_compatible, [True])
        self.assertIn((1, 2, 3), core.kv_cache)
        self.assertEqual(core.forward((1, 2, 3), (4,), use_cache=True), warmed_before)
        self.assertEqual(
            core.forward((1, 2, 3), (4,), use_cache=True),
            core.forward((1, 2, 3), (4,), use_cache=False),
        )
        # Warm a second prefix under candidate, restore baseline, compare warmed vs cold.
        core.forward((5, 6), (7,), use_cache=True)
        session.prepare_restore()
        session.install()
        session.publish_ready()
        self.assertEqual(adapter.seen_kv_compatible, [True, True])
        self.assertIn((5, 6), core.kv_cache)
        self.assertEqual(
            core.forward((5, 6), (7,), use_cache=True),
            core.forward((5, 6), (7,), use_cache=False),
        )
        # Installing an undeclared candidate clears the prefix cache.
        incompat = b"def forward(core, prefix, suffix, use_cache=True): return 0\n"
        session.prepare(incompat, hashlib.sha256(incompat).hexdigest())
        session.install()
        session.publish_ready()
        self.assertEqual(adapter.seen_kv_compatible, [True, True, False])
        self.assertEqual(core.kv_cache, {})


class KeepCacheSupportTests(unittest.TestCase):
    def test_recurrent_pools_cannot_keep_the_prefix_cache(self):
        support = production_method(
            MANAGER_V2,
            "KVCacheManagerV2",
            "forward_hot_reload_keep_cache_support",
            Optional=Optional,
        )

        class Manager:
            is_draft = False
            num_locality_domains = 1
            mixed_precision_high_layers = {}
            enable_swa_scratch_reuse = False
            _sparse_kv_offload = None
            _sharing = None
            keeps_recurrent_state = False
            _fhr_keep_cache_scope = None

        manager = Manager()
        self.assertIsNone(support(manager))
        manager.keeps_recurrent_state = True
        self.assertIn("recurrent", support(manager))


if __name__ == "__main__":
    unittest.main()
