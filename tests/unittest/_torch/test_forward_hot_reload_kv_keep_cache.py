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
        # Exact block cost (tokens_per_block=4, beam_width=1, extra=0):
        # 4 tokens -> 1 block; three 4-token requests -> 3 blocks; four -> 4 blocks (refused).
        self.assertTrue(scope.admit([4], 1, False, 0, 0, 1))
        self.assertTrue(scope.admit([4, 4, 4], 3, False, 0, 0, 1))
        self.assertFalse(scope.admit([4, 4, 4, 4], 4, False, 0, 0, 1))
        # A generation dummy also reserves draft tokens: 4 + 8 -> 3 blocks (ok), 4 + 12 -> 4 (refused).
        self.assertTrue(scope.admit([4], 1, True, 0, 8, 1))
        self.assertFalse(scope.admit([4], 1, True, 0, 12, 1))
        self.manager.free = [8, 4]  # a dummy took 2 slots of pool group 0
        self.assertEqual(scope.available_blocks(), 2)
        with self.assertRaisesRegex(RuntimeError, "differ across ranks"):
            self.Scope(self.manager).arm(lambda local: [local, ([1], [1], 0)])

    def test_tight_pool_preserves_same_capture_sizes_before_and_after_reload(self):
        # With 500 available blocks, beam_width=1, and no draft/extra tokens, each 1-token
        # filler takes 1 block: batch size 256 (1 + 255 fillers) passes at startup and reload.
        tight = FakeManager([1000, 500], [[0, 0], [0, 0]])
        tight.tokens_per_block = 128
        scope = self.Scope(tight)
        scope.arm()
        self.assertEqual(scope.available_blocks(), 500)
        capture_sizes = (1, 8, 64, 256)
        startup_captured = [bs for bs in capture_sizes if bs <= 500]
        reload_captured = [
            bs
            for bs in capture_sizes
            if scope.admit([1] * (bs - 1), bs - 1, True, 0, 0, 1)
            and scope.admit([1] * bs, bs, True, 0, 0, 1)
        ]
        self.assertEqual(reload_captured, startup_captured)
        # Exceeding the 500-block pool is still refused.
        self.assertFalse(scope.admit([1] * 501, 501, True, 0, 0, 1))
        # Generation beam expansion shares complete prompt blocks and duplicates only the tail:
        # 255-token gen dummy, tpb=32, beam_width=2 -> 7 shared + 1*2 tail = 9 blocks (fits in 10).
        beam_mgr = FakeManager([20, 10], [[0, 0], [0, 0]])
        beam_mgr.tokens_per_block = 32
        beam_scope = self.Scope(beam_mgr)
        beam_scope.arm()
        self.assertEqual(beam_scope.available_blocks(), 10)
        self.assertTrue(beam_scope.admit([255], 1, True, 0, 0, 2))
        self.assertFalse(beam_scope.admit([255, 32], 2, True, 0, 0, 2))

    def test_get_num_available_tokens_accounts_for_open_fillers_and_beam_floor(self):
        get_tokens = production_method(
            MANAGER_V2,
            "KVCacheManagerV2",
            "get_num_available_tokens",
            _ForwardHotReloadKeepCacheScope=self.Scope,
            _RESERVED_REQUEST_IDS={-1},
            Optional=Optional,
        )
        # 500 free blocks, tpb=64, bs=256: after 255 1-token fillers are open in kv_cache_map,
        # 245 blocks remain for the 1 remaining long row (not 245 // 256 -> 1 token!).
        tight = FakeManager([1000, 500], [[0, 0], [0, 0]])
        tight.tokens_per_block = 64
        tight._gpu_max_tokens = None
        tight.max_beam_width = 1
        tight.impl.clamp_max_seq_len_for_mem = lambda bs, bound: bound
        scope = self.Scope(tight)
        scope.arm()
        tight._fhr_keep_cache_scope = scope
        tight.free = [1000 - 255 * 2, 500 - 255]
        tight.kv_cache_map = {i: object() for i in range(255)}
        self.assertEqual(get_tokens(tight, token_num_upper_bound=8192, batch_size=256), 8192)
        # On a 100%-full pool (free=0) with beam_width=2, floor is >= 2 so max_batch_size >= 1.
        full = FakeManager([0, 0], [[20, 10], [0, 0]])
        full.tokens_per_block = 64
        full._gpu_max_tokens = None
        full.max_beam_width = 2
        full.kv_cache_map = {}
        full.impl.clamp_max_seq_len_for_mem = lambda bs, bound: bound
        full_scope = self.Scope(full)
        full_scope.arm()
        full._fhr_keep_cache_scope = full_scope
        self.assertGreaterEqual(get_tokens(full, token_num_upper_bound=8192, batch_size=1), 2)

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
        # Exercise the real _ForwardHotReloadKeepCacheScope selective scrubber alongside
        # ForwardHotReload install & restore: warmup dummies write garbage to dummy slots,
        # finish() selectively zeroes only dummy slots while leaving committed prefix pages
        # byte-for-byte intact, and an incompatible candidate clears the prefix pages.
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

        mgr = self.manager
        pool = self.buffers[100]
        # Buffer 100 has slot size 2, stride 4: slot 0 holds prefix A (11,11), slot 2 holds B (22,22).
        for i in range(2):
            pool[i] = 11
            pool[8 + i] = 22

        class PoolPrefixCore:
            def forward(self, prefix_slot, suffix, use_cache=True):
                if use_cache:
                    cached = sum(int(pool[prefix_slot * 4 + i]) for i in range(2))
                else:
                    cached = 22 if prefix_slot == 0 else 44
                return cached + suffix

        class RealScopeKeepAdapter:
            def __init__(self, core, manager, scope_cls):
                self._core = core
                self._mgr = manager
                self._scope_cls = scope_cls
                self._scope = None
                self.seen_kv_compatible = []

            @property
            def core(self):
                return self._core

            def check_supported(self):
                pass

            def begin_install(self, *, kv_compatible):
                self.seen_kv_compatible.append(bool(kv_compatible))
                self._scope = self._scope_cls(self._mgr) if kv_compatible else None

            def retire_graphs(self):
                pass

            def reset_state(self):
                if self._scope is None:
                    for i in range(len(pool)):
                        pool[i] = 0

            def warmup_and_capture(self):
                if self._scope is not None:
                    self._scope.arm()
                    # Real warmup dummy writes garbage to dummy slot 1 and records it in scope.
                    for i in range(4, 6):
                        pool[i] = 99
                    self._scope.record_kv_cache(
                        SimpleNamespace(
                            num_blocks=1,
                            beam_width=1,
                            get_aggregated_page_indices=lambda group, beam, valid_only: (
                                [1] if group == 0 else []
                            ),
                        )
                    )
                    self._scope.finish()

            def reset_captured_state(self):
                pass

            def close(self):
                pass

        core = PoolPrefixCore()
        adapter = RealScopeKeepAdapter(core, mgr, self.Scope)
        session = runtime.ForwardHotReload(adapter)
        source = (
            b"FORWARD_HOT_RELOAD_KV_COMPATIBLE = True\n"
            b"def forward(core, prefix_slot, suffix, use_cache=True):\n"
            b"    return type(core).forward(core, prefix_slot, suffix, use_cache=use_cache)\n"
        )
        warmed_a = core.forward(0, 5, use_cache=True)
        session.prepare(source, hashlib.sha256(source).hexdigest())
        session.install()
        session.publish_ready()
        self.assertEqual(adapter.seen_kv_compatible, [True])
        # Dummy slot 1 (bytes 4:6) was scrubbed to 0 while committed prefix slot 0 stayed intact.
        self.assertEqual(int(pool[4:6].sum()), 0)
        self.assertEqual(core.forward(0, 5, use_cache=True), warmed_a)
        self.assertEqual(core.forward(0, 5, use_cache=True), core.forward(0, 5, use_cache=False))
        # Restore baseline keeps prefix slot 2 intact and scrubs dummy slot 1 again.
        session.prepare_restore()
        session.install()
        session.publish_ready()
        self.assertEqual(adapter.seen_kv_compatible, [True, True])
        self.assertEqual(int(pool[4:6].sum()), 0)
        self.assertEqual(core.forward(2, 7, use_cache=True), core.forward(2, 7, use_cache=False))
        # Undeclared candidate clears all prefix pages.
        incompat = b"def forward(core, prefix_slot, suffix, use_cache=True): return 0\n"
        session.prepare(incompat, hashlib.sha256(incompat).hexdigest())
        session.install()
        session.publish_ready()
        self.assertEqual(adapter.seen_kv_compatible, [True, True, False])
        self.assertEqual(int(pool[0:2].sum()), 0)

    def test_full_prefix_cache_identity_reload_preserves_short_and_long_cuda_graph_keys(self):
        # Reproduce BS=8, tokens_per_block=64, short_long_seq_len_threshold=128 with a
        # 100%-full prefix cache: verify identity keep-cache reload captures BOTH the long
        # (short_seq_len_mode=False) and short (short_seq_len_mode=True) CUDA graph keys
        # with zero dummy refusals and bounded cold-LRU eviction (never sweeping the cache).
        get_avail = production_method(
            MANAGER_V2,
            "KVCacheManagerV2",
            "get_num_available_tokens",
            _ForwardHotReloadKeepCacheScope=self.Scope,
            _RESERVED_REQUEST_IDS=frozenset(),
        )

        class SplitGraphManager:
            tokens_per_block = 64
            _kv_alloc_extra_tokens = 0
            _gpu_max_tokens = None
            max_beam_width = 1
            max_seq_len = 2048

            def __init__(self, total_blocks, cached_blocks):
                self.total = total_blocks
                self.cached = cached_blocks
                self.free = total_blocks - cached_blocks
                self.kv_cache_map = {}
                self._fhr_keep_cache_scope = None
                self.impl = SimpleNamespace(
                    get_life_cycle_pool_group_indices=lambda level: [0],
                    cache_tier_list=[object()],
                    buffer_grouping=[[SimpleNamespace(layer_id=0, role=0)]],
                    pool_group_descs=[
                        SimpleNamespace(
                            num_slots=total_blocks,
                            slot_desc=SimpleNamespace(variants=[SimpleNamespace(layer_group_id=0)]),
                        )
                    ],
                    get_aggregated_pages=lambda ids: [],
                    clamp_max_seq_len_for_mem=lambda bs, ub: min(
                        ub, total_blocks * 64 // max(bs, 1)
                    ),
                )

            def _get_storage_statistics(self, level):
                return [SimpleNamespace(free=self.free, evictable=self.cached)]

            def alloc_blocks(self, req_id, blocks):
                if blocks <= self.free:
                    self.free -= blocks
                else:
                    need_evict = blocks - self.free
                    self.free = 0
                    self.cached -= need_evict
                self.kv_cache_map[req_id] = blocks

            def free_all_dummies(self):
                for blocks in self.kv_cache_map.values():
                    self.free += blocks
                self.kv_cache_map.clear()

        def capture_graph_keys(mgr, bs=8, threshold=128, max_seq_len=2048):
            """Mirror DecoderCudaGraphs long/short capture passes + CUDAGraphRunner key selection."""
            keys = set()
            refused = 0
            for pass_upper in (max_seq_len, threshold - 1):
                scope = mgr._fhr_keep_cache_scope
                # 1. Allocate bs - 1 one-token padding fillers (1 block each).
                for i in range(bs - 1):
                    if scope is not None and not scope.admit([1], 1, True, 0, 0, 1):
                        refused += 1
                        break
                    mgr.alloc_blocks(100 + i, 1)
                else:
                    # 2. Size and allocate the single longest dummy row.
                    avail = get_avail(
                        mgr, token_num_upper_bound=pass_upper, batch_size=bs, max_num_draft_tokens=0
                    )
                    tok = max(1, min(avail, pass_upper - 1))
                    if scope is not None and not scope.admit([tok], 1, True, 0, 0, 1):
                        refused += 1
                    else:
                        blocks = (tok + mgr.tokens_per_block - 1) // mgr.tokens_per_block
                        mgr.alloc_blocks(200, blocks)
                        short_mode = tok <= threshold
                        keys.add((bs, short_mode))
                mgr.free_all_dummies()
            return keys, refused

        # Baseline cold capture (empty cache, 64 blocks) captures BOTH long and short keys.
        cold_mgr = SplitGraphManager(total_blocks=64, cached_blocks=0)
        keys_before, refused_before = capture_graph_keys(cold_mgr)
        self.assertEqual(keys_before, {(8, False), (8, True)})
        self.assertEqual(refused_before, 0)

        # Full prefix cache (0 free, 64 cached): compute (min_blocks, long_seq_min_tokens)
        # via real DecoderAdapter._keep_cache_min_blocks_and_long_floor.
        from test_forward_hot_reload_control import control

        adapter_stub = SimpleNamespace(
            engine=SimpleNamespace(
                cuda_graph_runner=SimpleNamespace(enabled=True, short_long_seq_len_threshold=128),
                cuda_graph_batch_sizes=[8],
                spec_config=None,
            ),
            executor=SimpleNamespace(_enable_remote_tail_adp=False, max_beam_width=1),
        )
        full_mgr = SplitGraphManager(total_blocks=64, cached_blocks=64)
        min_blocks, long_floor = control.DecoderAdapter._keep_cache_min_blocks_and_long_floor(
            adapter_stub, full_mgr
        )
        self.assertEqual((min_blocks, long_floor), (10, 129))
        scope = self.Scope(full_mgr)
        full_mgr._fhr_keep_cache_scope = scope
        scope.arm(min_blocks=min_blocks, long_seq_min_tokens=long_floor)
        keys_after, refused_after = capture_graph_keys(full_mgr)
        report = scope.finish()
        self.assertEqual(keys_after, keys_before)
        self.assertEqual(refused_after, 0)
        self.assertFalse(report["skipped_long_graph_family"])
        # Bounded cold eviction: at most 10 blocks reclaimed out of 64 (54 prefix blocks kept).
        self.assertEqual(report["gpu_cached_pages_lost"], 10)
        self.assertEqual(full_mgr.cached, 54)

        # Tiny pool that cannot fit the 10-block long row reports skipped_long_graph_family=True.
        tiny_mgr = SplitGraphManager(total_blocks=9, cached_blocks=9)
        tiny_scope = self.Scope(tiny_mgr)
        tiny_mgr._fhr_keep_cache_scope = tiny_scope
        tiny_scope.arm(min_blocks=min_blocks, long_seq_min_tokens=long_floor)
        tiny_keys, _ = capture_graph_keys(tiny_mgr)
        tiny_report = tiny_scope.finish()
        self.assertEqual(tiny_keys, {(8, True)})
        self.assertTrue(tiny_report["skipped_long_graph_family"])

        # Beam width 3 with 26 free blocks and 7 open 3-block fillers leaves 5 blocks:
        # get_num_available_tokens must pick 129 tokens (2 prompt + 3 tail = 5 blocks), admitted!
        beam_mgr = SplitGraphManager(total_blocks=26, cached_blocks=0)
        beam_mgr.max_beam_width = 3
        beam_scope = self.Scope(beam_mgr)
        beam_mgr._fhr_keep_cache_scope = beam_scope
        beam_scope.arm(min_blocks=26, long_seq_min_tokens=129)
        for i in range(7):
            self.assertTrue(beam_scope.admit([1], 1, True, 0, 0, 3))
            beam_mgr.alloc_blocks(300 + i, 3)
        beam_tok = get_avail(beam_mgr, token_num_upper_bound=2048, batch_size=8)
        self.assertEqual(beam_tok, 129)
        self.assertTrue(beam_scope.admit([beam_tok], 1, True, 0, 0, 3))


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
