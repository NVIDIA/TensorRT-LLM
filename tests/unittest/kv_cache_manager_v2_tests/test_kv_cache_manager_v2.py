# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import array
import contextlib
import ctypes
import functools
import gc
import hashlib
import itertools
import math
import os
import random
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from importlib.util import find_spec
from random import randbytes
from statistics import median
from typing import TYPE_CHECKING, Any, Iterator, NamedTuple, Sequence, cast

import pytest

if not TYPE_CHECKING and find_spec("kv_cache_manager_v2") is not None:
    from kv_cache_manager_v2 import (
        BAD_PAGE_INDEX,
        DEFAULT_BEAM_INDEX,
        DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY,
        GPU_LEVEL,
        AttentionLayerConfig,
        Batch,
        BatchDesc,
        BufferConfig,
        BufferId,
        CacheLevel,
        CacheTier,
        CorruptedError,
        CudaStream,
        DataRole,
        DiskCacheTierConfig,
        DiskIoError,
        DiskIoStats,
        DiskReadStatus,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        IndexTableSpec,
        KVCacheDesc,
        KVCacheEventManager,
        KVCacheManager,
        KVCacheManagerConfig,
        KVCacheUpdatedData,
        LayerGroupId,
        LayerId,
        MemAddress,
        OutOfPagesError,
        PageIndexMode,
        PlannedDropHandle,
        PoolRebalanceConfig,
        RemoteCacheTierConfig,  # noqa: F401 - for test_remote_level
        RemoteMemError,  # noqa: F401 - for test_remote_level
        RemoteTransferConfig,  # noqa: F401 - for test_remote_level
        RemoteTransport,  # noqa: F401 - for test_remote_level
        ReuseScope,
        SlidingWindowSize,
        SparseCacheConfig,
        SsmLayerConfig,
        SwaScratchReuseConfig,
        TokenId,
        TokenIdExt,
        _introspection,
        _KVCache,
        gen_multimodal_cache_key_tokens,
        num_live_managers,
        poison_reason,
        sequence_to_blockchain_keys,
        sparse_resolve_max_cache_entries,
        take_poison,
    )

    # Must follow kv_cache_manager_v2: fast mode puts only tensorrt_llm/runtime on
    # PYTHONPATH, so `bindings` becomes importable only once _load_cpp_module() has
    # walked up to the tensorrt_llm root. isort would otherwise sort it above.
    from bindings.internal.batch_manager.kv_cache_manager_v2_utils import (  # isort: skip
        MemToMemTask,
        copy_device_to_device,
    )
    from bindings.executor import KvCacheRetentionConfig, KvCacheTransferMode  # isort: skip
else:
    from tensorrt_llm.bindings.executor import KvCacheRetentionConfig, KvCacheTransferMode
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
        MemToMemTask,
        copy_device_to_device,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        BAD_PAGE_INDEX,
        DEFAULT_BEAM_INDEX,
        DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY,
        GPU_LEVEL,
        AttentionLayerConfig,
        Batch,
        BatchDesc,
        BufferConfig,
        BufferId,
        CacheLevel,
        CacheTier,
        CorruptedError,
        CudaStream,
        DataRole,
        DiskCacheTierConfig,
        DiskIoError,
        DiskIoStats,
        DiskReadStatus,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        IndexTableSpec,
        KVCacheDesc,
        KVCacheEventManager,
        KVCacheManager,
        KVCacheManagerConfig,
        KVCacheUpdatedData,
        LayerGroupId,
        LayerId,
        MemAddress,
        OutOfPagesError,
        PageIndexMode,
        PlannedDropHandle,
        PoolRebalanceConfig,
        RemoteCacheTierConfig,  # noqa: F401 - for test_remote_level
        RemoteMemError,  # noqa: F401 - for test_remote_level
        RemoteTransferConfig,  # noqa: F401 - for test_remote_level
        RemoteTransport,  # noqa: F401 - for test_remote_level
        ReuseScope,
        SlidingWindowSize,
        SparseCacheConfig,
        SsmLayerConfig,
        SwaScratchReuseConfig,
        TokenId,
        TokenIdExt,
        _introspection,
        _KVCache,
        gen_multimodal_cache_key_tokens,
        num_live_managers,
        poison_reason,
        sequence_to_blockchain_keys,
        sparse_resolve_max_cache_entries,
        take_poison,
    )

from copy import deepcopy

from parameterized import parameterized

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
# cuda_test_utils supplies temporary_sys_path, so its own path entry is added and
# removed by hand here; every later sibling import goes through that helper.
_ADDED_TEST_DIR = _TEST_DIR not in sys.path
if _ADDED_TEST_DIR:
    sys.path.insert(0, _TEST_DIR)
try:
    from cuda_test_utils import (  # noqa: E402
        CachedCudaStream,
        HalfOpenRange,
        TemporaryCudaStream,
        div_up,
        exact_div,
        init_cuda_once,
        intersect,
        remove_if,
        round_up,
        temporary_sys_path,
        typed_range,
    )
finally:
    if _ADDED_TEST_DIR:
        sys.path.remove(_TEST_DIR)

if TYPE_CHECKING:
    from kv_cache_manager_v2_tests._kvcm2_test_kernels import (
        HostGate,
        Value,
        ValueBatch,
        debug_dump_tokens,
        enable_kernel_delay,
    )
    from kv_cache_manager_v2_tests.fake_engine import FakeEngine, Role, Step
else:
    with temporary_sys_path(_TEST_DIR):
        from _kvcm2_test_kernels import (
            HostGate,
            Value,
            ValueBatch,
            debug_dump_tokens,
            enable_kernel_delay,
        )
        from fake_engine import FakeEngine, Role, Step


# A Batch that is only inspected, never published, still has to name a stream. The null
# stream is the honest answer for those: nothing is ever enqueued on it.
NULL_STREAM = cast(CudaStream, 0)


class _ScratchDesc(NamedTuple):
    """A life cycle's scratch range and the slot ids serving it."""

    range: HalfOpenRange
    slot_ids: list[int]


def _scratch_desc(kv_cache, lg_id):
    """The scratch range and the slots serving it, or None when none of the blocks do."""
    scratch_range = kv_cache.get_swa_scratch_range(lg_id)
    if not scratch_range:
        return None
    return _ScratchDesc(scratch_range, kv_cache.get_scratch_slots(lg_id))


def get_cached_cuda_event_type():
    try:
        from bindings.internal.batch_manager.kv_cache_manager_v2 import _introspection

        return _introspection.CachedCudaEvent
    except ImportError:
        from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2 import _introspection

        return _introspection.CachedCudaEvent


seed = int.from_bytes(os.urandom(8), "little")
print(f"seed: {seed}")
random.seed(seed)
DBG_PRINT = int(os.environ.get("DBG_PRINT", "0")) != 0
PRINT_TIME = int(os.environ.get("PRINT_TIME", "0")) != 0


@pytest.fixture(scope="module", autouse=True)
def _freeze_imported_gc_objects() -> Iterator[None]:
    """Exclude pre-test imported module graphs from per-test cyclic GC scans.

    Objects allocated during each test remain tracked by the cyclic GC so
    ``ref_cycle_check_context`` and explicit ``gc.collect()`` checks behave
    identically without re-scanning ~1M immortal imported objects on every call.
    """
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


@contextmanager
def ref_cycle_check_context():
    """Context manager for reference cycle check."""
    import gc

    gc.collect()
    gc.garbage.clear()
    gc.set_debug(gc.DEBUG_SAVEALL | gc.DEBUG_COLLECTABLE)

    def on_gc_event(phase, info):
        # phase is "start" or "stop"
        # info contains keys like: "generation", "collected", "uncollectable", "duration"
        if phase == "stop":
            collected = info.get("collected", 0)
            uncollectable = info.get("uncollectable", 0)
            if collected != 0 or uncollectable != 0:
                import pdb

                pdb.set_trace()
            assert collected == 0 and uncollectable == 0

    gc.callbacks.append(on_gc_event)
    try:
        yield
    finally:
        gc.collect()
        gc.callbacks.pop()
        gc.set_debug(0)


def assert_no_ref_cycle(func):
    """Decorator to wrap test methods with GC debugging context."""

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        with ref_cycle_check_context():
            result = func(self, *args, **kwargs)
        return result

    return wrapper


class TestCacheLevelStorage(unittest.TestCase):
    def test_grains_to_slots_rejects_zero_divisors(self) -> None:
        invalid_inputs = [
            (1, [0], 16 << 20),
            (1, [16 << 20], 0),
        ]

        for grains, slot_sizes, granularity in invalid_inputs:
            with self.subTest(slot_sizes=slot_sizes, granularity=granularity):
                with self.assertRaisesRegex((ValueError, RuntimeError), "must be positive"):
                    _introspection.grains_to_slots(grains, slot_sizes, granularity)

    def test_grains_to_slots_refines_proportional_lower_bound(self) -> None:
        granularity = 16 << 20
        slot_size_list = [16_252_928, 4_063_232]
        min_slots = 157

        grains = _introspection.grains_for_slots(min_slots, slot_size_list, granularity)
        slots, used = _introspection.grains_to_slots(grains, slot_size_list, granularity)

        self.assertGreaterEqual(slots, min_slots)
        self.assertLessEqual(used, grains)

    # One mebibyte per slot against a one-mebibyte grain, so a slot is a grain and the
    # arithmetic a reader has to follow is the sharing rather than the rounding.
    GRAIN = 1 << 20
    TWO_MEDIA = [1 << 20, 1 << 20]
    ONE_MEDIUM = [1 << 20]
    HOST = [1]

    def _split(self, quota, host_quota, min_slots, ratio, groups=2, device_only=()):
        """Slot counts for `groups` groups of one device pool and, usually, one host pool.

        A group named in `device_only` holds a device pool alone, which is how a group that
        costs the host budget nothing is really shaped -- the quota pays for every pool the
        host budget does not name, so there is no way to leave one unpaid.
        """
        return _introspection.ratio_to_slot_count_list(
            quota,
            [self.ONE_MEDIUM if g in device_only else self.TWO_MEDIA for g in range(groups)],
            ratio,
            self.GRAIN,
            min_slots,
            second_quota=host_quota,
            second_granularity=self.GRAIN,
            second_pools=[[] if g in device_only else self.HOST for g in range(groups)],
        )

    def test_a_second_budget_nobody_exceeds_changes_nothing(self) -> None:
        generous = self._split(
            quota=60 << 20, host_quota=1000 << 20, min_slots=[1, 1], ratio=[0.5, 0.5]
        )
        # Without a second budget the quota pays for both pools, so the comparison is
        # against a one-pool group of the same device cost per slot.
        unbounded = _introspection.ratio_to_slot_count_list(
            60 << 20, [self.ONE_MEDIUM] * 2, [0.5, 0.5], self.GRAIN, [1, 1]
        )
        self.assertEqual(generous, unbounded)

    def test_a_host_bound_group_releases_its_device_budget(self) -> None:
        """The reason this is one pass and not a quota followed by a clamp.

        Group 0 has no host pool and group 1 does. Starve the host budget and group 1 is
        held down -- the device grains it then cannot use must reach group 0 rather than
        going unspent, which is precisely what clamping afterwards failed to do.
        """
        held = self._split(
            quota=200 << 20,
            host_quota=4 << 20,
            min_slots=[1, 1],
            ratio=[0.5, 0.5],
            device_only=(0,),
        )
        free = self._split(
            quota=200 << 20,
            host_quota=1000 << 20,
            min_slots=[1, 1],
            ratio=[0.5, 0.5],
            device_only=(0,),
        )
        self.assertLessEqual(held[1], 4, "the host budget bound group 1")
        self.assertGreater(
            held[0], free[0], "and group 0 grew into the device budget group 1 gave up"
        )

    def test_both_budgets_are_kept_and_the_ratio_gives_way(self) -> None:
        """Both bounds hold exactly; only the ratio is negotiable."""
        for ratio in ([0.5, 0.5], [0.9, 0.1], [0.01, 0.99]):
            with self.subTest(ratio=ratio):
                slots = self._split(
                    quota=120 << 20, host_quota=60 << 20, min_slots=[5, 5], ratio=ratio
                )
                self.assertLessEqual(sum(slots), 60, "the host budget was never exceeded")
                self.assertLessEqual(sum(slots), 120, "nor the device quota")
                self.assertGreaterEqual(slots[0], 5)
                self.assertGreaterEqual(slots[1], 5)

    def test_a_second_budget_too_small_for_the_constraints_is_rejected(self) -> None:
        """Both budgets are hard, so their only true conflict is a configuration error.

        It names neither the ratio nor the device quota, which is what makes it a
        construction-time property: a rebalance changes those and cannot start failing.
        """
        with self.assertRaisesRegex((ValueError, RuntimeError), "cannot hold"):
            self._split(quota=200 << 20, host_quota=40 << 20, min_slots=[50, 50], ratio=[0.5, 0.5])

    def test_an_empty_pool_selector_is_refused_rather_than_hung(self) -> None:
        """grains_to_slots searches for a slot count; with no pool there is none to find.

        It used to run past SlotCount's range looking for one, which is a hang rather than
        an answer -- the kind of failure that is only ever seen as a stuck process.
        """
        with self.assertRaisesRegex((ValueError, RuntimeError), "at least one pool"):
            _introspection.grains_to_slots(16, [1 << 20], 1 << 20, pools=[])

    def test_slot_counts_are_maximal_for_the_grains_they_cost(self) -> None:
        """Grains -> slots -> grains has to be a fixed point, or sizing disagrees with itself.

        grains_to_slots can return fewer slots than the grains it consumed would buy, when
        those grains divide badly across a group's pools. A count left that way is short of
        what it already paid for, and is not the count a re-derivation from the same bytes
        returns -- which is what the bump at the end of the allocator exists to prevent.
        A second budget must not cost the primary one that property.
        """
        # Sizes that do not divide the grain evenly are where the under-count shows up.
        uneven = [[3 << 20, 5 << 20], [7 << 20, 1 << 20]]
        # The quota pays for whatever `second` does not name, so each case says only which
        # pools the second budget takes.
        cases = {
            "one budget": dict(second=None, second_quota=None),
            "two budgets, ample second": dict(second=[[1], [1]], second_quota=256 << 20),
            "one group outside the second budget": dict(second=[[1], []], second_quota=256 << 20),
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                slots = _introspection.ratio_to_slot_count_list(
                    512 << 20,
                    uneven,
                    [0.5, 0.5],
                    self.GRAIN,
                    [1, 1],
                    second_quota=case["second_quota"],
                    second_granularity=self.GRAIN if case["second"] else None,
                    second_pools=case["second"],
                )
                for group, count in enumerate(slots):
                    taken = set(case["second"][group]) if case["second"] else set()
                    primary = [p for p in range(len(uneven[group])) if p not in taken]
                    cost = _introspection.grains_for_slots(
                        count, uneven[group], self.GRAIN, pools=primary
                    )
                    recovered, _ = _introspection.grains_to_slots(
                        cost, uneven[group], self.GRAIN, pools=primary
                    )
                    self.assertEqual(
                        recovered,
                        count,
                        f"{name}: group {group} holds {count} slots but its own grains buy "
                        f"{recovered}, so re-deriving from the same bytes would disagree",
                    )
                if case["second"]:
                    spent = sum(
                        _introspection.grains_for_slots(
                            slots[g], uneven[g], self.GRAIN, pools=case["second"][g]
                        )
                        for g in range(len(slots))
                    )
                    self.assertLessEqual(
                        spent * self.GRAIN,
                        case["second_quota"],
                        f"{name}: the bump spent past the second budget",
                    )

    def test_the_division_settles_promptly_on_mismatched_grains(self) -> None:
        """A dead loop is not the only way the greedy finish can go wrong.

        A dense pool far smaller than the device grain beside an unbudgeted host pool is the
        shape where one device-grain step spans thousands of host-grain steps, and a step that
        costs the quota nothing cannot be refused on budget grounds. Such a loop still
        terminates, so only a clock catches it -- an assertion on the slot counts never will.
        """
        sizes = [[256, 1024], [4096]]
        start = time.monotonic()
        slots = _introspection.ratio_to_slot_count_list(
            1 << 30,
            sizes,
            [0.5, 0.5],
            32 << 20,
            [1, 1],
            second_quota=None,
            second_granularity=4096,
            second_pools=[[1], []],
        )
        elapsed = time.monotonic() - start
        self.assertLess(
            elapsed,
            2.0,
            f"the division took {elapsed:.1f}s, so it is stepping rather than jumping",
        )
        self.assertGreater(slots[0], 0)
        self.assertGreater(slots[1], 0)

    def _all_bytes(self, slots, sizes, second_pools=None, second_granularity=None):
        """What a slot count costs, each pool in the grain of the medium backing it.

        The measure CacheLevelStorage::allBytes() reports, rebuilt from the two selectors
        the allocator is given.
        """
        taken = set(second_pools or ())
        primary = [p for p in range(len(sizes)) if p not in taken]
        total = (
            _introspection.grains_for_slots(slots, sizes, self.GRAIN, pools=primary) * self.GRAIN
        )
        if taken:
            total += (
                _introspection.grains_for_slots(
                    slots, sizes, second_granularity, pools=sorted(taken)
                )
                * second_granularity
            )
        return total

    def test_feeding_back_the_layouts_own_ratio_changes_nothing(self) -> None:
        """The allocator must be a fixed point of its own output, or rebalancing never stops.

        _needAdjustment compares the ratio a rebalance would target against the ratio the
        current layout reports, and fires when they differ. Both are all-bytes measures, so
        if the slot counts this returns imply a ratio that it would answer differently, the
        manager re-adjusts to the same layout forever on an unchanged profile.
        """
        cases = {
            "single budget, uneven sizes": dict(
                sizes=[[3 << 20, 5 << 20], [7 << 20, 1 << 20], [2 << 20]],
                ratio=[0.2, 0.5, 0.3],
                min_slots=[1, 1, 1],
                quota=512 << 20,
                second_quota=None,
                second_pools=None,
            ),
            # The case the device-only ratio got wrong: a host-backed pool is most of the
            # group's bytes and none of its quota, so the two measures diverge sharply.
            "host-backed pool dominates the bytes": dict(
                sizes=[[1 << 20, 64 << 20], [1 << 20]],
                ratio=[0.5, 0.5],
                min_slots=[1, 1],
                quota=200 << 20,
                second_quota=4096 << 20,
                second_pools=[[1], []],
            ),
            "second budget binds": dict(
                sizes=[[1 << 20, 8 << 20], [1 << 20, 1 << 20]],
                ratio=[0.7, 0.3],
                min_slots=[2, 2],
                quota=400 << 20,
                second_quota=64 << 20,
                second_pools=[[1], [1]],
            ),
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                second_granularity = self.GRAIN if case["second_pools"] else None

                def solve(ratio, case=case, second_granularity=second_granularity):
                    return _introspection.ratio_to_slot_count_list(
                        case["quota"],
                        case["sizes"],
                        ratio,
                        self.GRAIN,
                        case["min_slots"],
                        second_quota=case["second_quota"],
                        second_granularity=second_granularity,
                        second_pools=case["second_pools"],
                    )

                first = solve(case["ratio"])
                achieved = [
                    self._all_bytes(
                        first[g],
                        case["sizes"][g],
                        case["second_pools"][g] if case["second_pools"] else None,
                        second_granularity,
                    )
                    for g in range(len(first))
                ]
                total = sum(achieved)
                again = solve([b / total for b in achieved])
                self.assertEqual(
                    again,
                    first,
                    f"{name}: {first} reports ratio {[b / total for b in achieved]}, which "
                    f"the allocator answers with {again} -- a rebalance that never settles",
                )

    def test_ratio_to_slot_count_list_preserves_min_slots(self) -> None:
        granularity = 16 << 20
        slot_size_lists = [
            [16_252_928, 4_063_232],
            [491_520, 126_720, 15_872],
            [31_457_280, 7_864_320],
        ]
        min_slots = [157, 3907, 157]
        total_min_grains = sum(
            _introspection.grains_for_slots(slots, sizes, granularity)
            for slots, sizes in zip(min_slots, slot_size_lists)
        )

        slot_counts = _introspection.ratio_to_slot_count_list(
            total_min_grains * granularity,
            slot_size_lists,
            [0.2, 0.5, 0.3],
            granularity,
            min_slots,
        )

        for slot_count, min_slot in zip(slot_counts, min_slots):
            self.assertGreaterEqual(slot_count, min_slot)


def create_config(
    tokens_per_block: int,
    gpu_quota: int,
    host_quota: int,
    disk_quota: int,
    num_layers: int,
    window_size: SlidingWindowSize,
    sink_tokens: int,
    kv_buf_size: int = 8192,
    block_quant_buf_size: int | None = None,
    disk_tier_options: dict | None = None,
) -> KVCacheManagerConfig:
    layer_buffers = [
        BufferConfig(role=Role.KEY, size=kv_buf_size),
        BufferConfig(role=Role.VALUE, size=kv_buf_size),
    ]
    if block_quant_buf_size is not None:
        layer_buffers.extend(
            [
                BufferConfig(role=Role.KEY_BLOCK_QUANT, size=block_quant_buf_size),
                BufferConfig(role=Role.VALUE_BLOCK_QUANT, size=block_quant_buf_size),
            ]
        )
    disk_path_candidates = ["/workspace/", "/tmp/nvidia-mps/", "/tmp"]
    disk_path = next(p for p in disk_path_candidates if os.path.exists(p))
    assert gpu_quota > 0
    cache_tiers = [
        GpuCacheTierConfig(quota=gpu_quota),
        HostCacheTierConfig(quota=host_quota),
        DiskCacheTierConfig(quota=disk_quota, path=disk_path, **(disk_tier_options or {})),
    ]
    cache_tiers = [t for t in cache_tiers if t.quota > 0]
    return KVCacheManagerConfig(
        tokens_per_block=tokens_per_block,
        cache_tiers=[t for t in cache_tiers if t.quota > 0],
        layers=[
            AttentionLayerConfig(
                layer_id=layer_id,
                buffers=deepcopy(layer_buffers),
                sliding_window_size=window_size if layer_id % 2 == 0 else None,
                num_sink_tokens=sink_tokens if layer_id % 2 == 0 else None,
            )
            for layer_id in typed_range(LayerId(num_layers))
        ],
    )


class TestSparseBufferConfig(unittest.TestCase):
    def test_each_arena_pool_has_a_zeroed_tile_tail(self):
        import ctypes

        import cuda.bindings.runtime as cudart

        def aligned(size: int) -> int:
            return (size + 255) // 256 * 256

        init_cuda_once()
        # Exercise single-layer/single-lease (32 rows/page, non-256B-aligned key_scale)
        # and multi-layer/multi-lease (256 rows/page). The guard is always 128 rows per pool.
        for tokens_per_block, unit_tokens, num_layers, max_leases in (
            (128, 4, 1, 1),
            (256, 1, 2, 3),
        ):
            with self.subTest(
                tokens_per_block=tokens_per_block,
                unit_tokens=unit_tokens,
                num_layers=num_layers,
                max_leases=max_leases,
            ):
                units_per_page = tokens_per_block // unit_tokens
                units_per_buffer = 3 * units_per_page
                row_bytes = {"key": 576, "key_scale": 36}
                manager = KVCacheManager(
                    KVCacheManagerConfig(
                        tokens_per_block=tokens_per_block,
                        cache_tiers=[GpuCacheTierConfig(64 << 20)],
                        # Bound the sparse host pool to avoid pinning the ~1 GiB default per manager.
                        host_sparse_pool_quota=16 << 20,
                        constraints=[
                            BatchDesc(
                                kv_caches=[KVCacheDesc(capacity=1024, history_length=0)]
                                * max_leases
                            )
                        ],
                        layers=[
                            AttentionLayerConfig(
                                layer,
                                [
                                    BufferConfig(role, units_per_page * size, is_sparse=True)
                                    for role, size in row_bytes.items()
                                ]
                                + [BufferConfig("index", 256)],
                                sparse_cache=SparseCacheConfig(
                                    num_selected_blocks=2,
                                    max_cached_units=units_per_buffer,
                                    unit_tokens=unit_tokens,
                                ),
                            )
                            for layer in range(num_layers)
                        ],
                    )
                )
                try:
                    with TemporaryCudaStream([]) as stream:
                        batch = Batch(
                            manager,
                            cast(CudaStream, stream.handle),
                            max_batch_size=max_leases,
                            max_blocks_per_seq=8,
                            index_tables=manager.sparse_index_table_specs(),
                        )
                        usable_rows = max_leases * num_layers * units_per_buffer
                        regions = sorted(
                            (
                                int(batch.get_sparse_cache_base_address(LayerId(0), role)),
                                usable_rows * size,
                                128 * size,
                            )
                            for role, size in row_bytes.items()
                        )
                        # Each region pads its payload and tail to 256 bytes, which the
                        # one-lease key_scale region needs. No guard is allocated for the
                        # dense indexer's empty arena region.
                        first_base, first_payload, first_tail = regions[0]
                        self.assertEqual(
                            regions[1][0] - first_base, aligned(first_payload + first_tail)
                        )
                        # A lease's metadata is its 4-byte entry words, then one validity byte
                        # per entry.
                        entries = num_layers * units_per_buffer
                        metadata_bytes = aligned(entries * 4) + aligned(entries)
                        layout_bytes = (
                            sum(aligned(payload + tail) for _, payload, tail in regions)
                            + 3 * 256
                            + max_leases * metadata_bytes
                        )
                        chunk = _introspection.tier_allocation_granularity(
                            CacheTier.GPU_MEM, layout_bytes
                        )
                        self.assertEqual(
                            batch.sparse_arena_bytes, -(-layout_bytes // chunk) * chunk
                        )
                        self.assertEqual(manager.get_sparse_cache_max_units(0), units_per_buffer)
                        for base, payload, tail in regions:
                            sink = (ctypes.c_ubyte * tail)()
                            (err,) = cudart.cudaMemcpy(
                                ctypes.addressof(sink),
                                base + payload,
                                tail,
                                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                            )
                            self.assertEqual(int(err), 0)
                            self.assertEqual(bytes(sink), bytes(tail))
                finally:
                    manager.shutdown()

    def test_sparse_sizing_defaults_and_roundtrip(self):
        plain = BufferConfig("key", 4096)
        self.assertFalse(plain.is_sparse)
        self.assertEqual(plain.sparse_unit_chunks, 1)
        self.assertEqual(plain.sparse_write_back_granularity, 0)

        buffer = BufferConfig(
            "key", 4096, 2, is_sparse=True, sparse_unit_chunks=4, sparse_write_back_granularity=4
        )
        copied = deepcopy(buffer)
        buffer.is_sparse = False
        buffer.sparse_unit_chunks = 1
        self.assertEqual(copied.tokens_per_block_override, 2)
        self.assertEqual(copied.sparse_unit_chunks, 4)
        self.assertTrue(copied.is_sparse)
        self.assertEqual(copied.sparse_write_back_granularity, 4)

        cache = SparseCacheConfig(num_selected_blocks=16, max_cached_units=64, unit_tokens=4)
        copied_cache = deepcopy(cache)
        cache.max_cached_units = 0
        self.assertEqual(copied_cache.max_cached_units, 64)
        self.assertEqual(copied_cache.num_selected_blocks, 16)
        self.assertEqual(copied_cache.unit_tokens, 4)

    def test_rejects_unit_chunks_on_a_dense_buffer(self):
        layer = AttentionLayerConfig(0, [BufferConfig("key", 4096, sparse_unit_chunks=2)])
        with self.assertRaisesRegex(RuntimeError, "sparseUnitChunks set on a non-sparse buffer"):
            self._make_config(layer)

    def test_rejects_a_cache_on_a_layer_with_no_sparse_buffer(self):
        """sparse_cache configures a fetch path, so there must be something to fetch for."""
        layer = AttentionLayerConfig(
            0,
            [BufferConfig("key", 4096)],
            sparse_cache=SparseCacheConfig(
                num_selected_blocks=2, max_cached_units=4, unit_tokens=128
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "no sparse buffer to serve"):
            self._make_config(layer)

    def test_rejects_a_page_its_units_do_not_divide(self):
        layer = AttentionLayerConfig(
            0,
            [
                BufferConfig(
                    "key",
                    4096,
                    is_sparse=True,
                    # 3 chunks do not divide 4096, so a unit has no whole-byte size.
                    sparse_unit_chunks=3,
                ),
                # A pool group sizes its slots from its device-backed pools, so a sparse
                # layer carries one -- which is also the shape a model uses.
                BufferConfig("index", 256),
            ],
            sparse_cache=SparseCacheConfig(
                num_selected_blocks=16, max_cached_units=64, unit_tokens=4
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "divide evenly"):
            self._make_config(layer)

    def test_rejects_both_unit_knobs_on_one_buffer(self):
        layer = AttentionLayerConfig(
            0,
            [
                BufferConfig(
                    "key",
                    4096,
                    tokens_per_block_override=4,
                    is_sparse=True,
                ),
                # A pool group sizes its slots from its device-backed pools, so a sparse
                # layer carries one -- which is also the shape a model uses.
                BufferConfig("index", 256),
            ],
            sparse_cache=SparseCacheConfig(
                num_selected_blocks=16, max_cached_units=64, unit_tokens=4
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "tokensPerBlockOverride is not supported"):
            self._make_config(layer)

    @staticmethod
    def _make_config(layer: "AttentionLayerConfig") -> "KVCacheManagerConfig":
        return KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[GpuCacheTierConfig(4 << 20), HostCacheTierConfig(4 << 20)],
            layers=[layer],
        )

    def test_rejects_a_layer_whose_buffers_are_all_sparse(self):
        """A slot is one row across a group's pools, priced in the device bytes it costs.

        Sparse pools are host memory and cost none, so a group holding only those has no
        slot count to derive. Raised when storage is built rather than by config
        validation: a pool group forms across layers, so no single layer can be judged.
        """
        layer = AttentionLayerConfig(
            0,
            [BufferConfig("key", 4096, is_sparse=True)],
            sparse_cache=SparseCacheConfig(
                num_selected_blocks=2, max_cached_units=4, unit_tokens=4
            ),
        )
        with self.assertRaisesRegex((ValueError, RuntimeError), "wholly sparse"):
            KVCacheManager(self._make_config(layer))


class TestSparseTierFlexibility(unittest.TestCase):
    """What a sparse deployment requires of its cold tiers: nothing.

    History lives on a host-backed pool group at the *hot* level, so level 1 is an ordinary
    codec target. It may be host, disk, or absent. An earlier revision required level 1 to
    be HOST_MEM, because that was where sparse history resided.
    """

    def setUp(self) -> None:
        init_cuda_once()

    @staticmethod
    def _manager(tiers) -> KVCacheManager:
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=128,
                cache_tiers=tiers,
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=1024, history_length=0)] * 2)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig(
                                "key",
                                4096,
                                is_sparse=True,
                            ),
                            # A pool group is sized from its device-backed pools, so a sparse layer
                            # carries one. This is also the shape a model uses: an indexer and the
                            # data it selects over are one attention computation.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=2, max_cached_units=4, unit_tokens=128
                        ),
                    )
                ],
            )
        )

    def test_any_cold_tier_arrangement_is_accepted(self) -> None:
        for name, tiers in (
            ("gpu only", [GpuCacheTierConfig(64 << 20)]),
            ("gpu + disk", [GpuCacheTierConfig(64 << 20), DiskCacheTierConfig(64 << 20, "/tmp")]),
            ("gpu + host", [GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)]),
        ):
            with self.subTest(tiers=name):
                manager = self._manager(tiers)
                try:
                    self.assertGreater(manager.get_sparse_cache_max_units(0), 0)
                finally:
                    manager.shutdown()

    @staticmethod
    def _manager_with_host_quota(tiers, host_quota) -> KVCacheManager:
        config = KVCacheManagerConfig(
            tokens_per_block=128,
            cache_tiers=tiers,
            constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=1024, history_length=0)] * 2)],
            layers=[
                AttentionLayerConfig(
                    0,
                    [
                        BufferConfig("key", 4096, is_sparse=True),
                        BufferConfig("index", 256),
                    ],
                    sparse_cache=SparseCacheConfig(
                        num_selected_blocks=2, max_cached_units=4, unit_tokens=128
                    ),
                )
            ],
            host_sparse_pool_quota=host_quota,
        )
        return KVCacheManager(config)

    @staticmethod
    def _sparse_pinned_bytes(manager: KVCacheManager) -> int:
        """Bytes the hot level holds in the medium backing its sparse buffers."""
        return manager.get_num_bytes(0, manager.sparse_backing_medium())

    def test_the_host_quota_bounds_what_the_sparse_pools_pin(self):
        """The host-backed pools have no budget of their own; this is the one that bounds them.

        Their row count follows from the device-backed pools the GPU quota sizes, so without
        this a deployment can only reach them by shrinking the device cache it does want.
        """
        tiers = [GpuCacheTierConfig(64 << 20)]
        unbounded = self._manager_with_host_quota(tiers, None)
        try:
            pinned = self._sparse_pinned_bytes(unbounded)
        finally:
            unbounded.shutdown()
        self.assertGreater(pinned, 0)

        capped = self._manager_with_host_quota(tiers, pinned // 2)
        try:
            self.assertLessEqual(self._sparse_pinned_bytes(capped), pinned // 2)
            self.assertLess(self._sparse_pinned_bytes(capped), pinned)
        finally:
            capped.shutdown()

        generous = self._manager_with_host_quota(tiers, pinned * 4)
        try:
            self.assertEqual(self._sparse_pinned_bytes(generous), pinned)
        finally:
            generous.shutdown()

    def test_a_zero_host_quota_is_refused(self):
        """Zero asks for host-backed pools with no room for a slot, which is a mistake.

        Whether a pool is host-backed is declared per buffer, so this is not the way to
        turn them off.
        """
        with self.assertRaisesRegex(Exception, "must be positive"):
            self._manager_with_host_quota([GpuCacheTierConfig(64 << 20)], 0)

    def test_a_sparse_pool_names_the_host_memory_it_actually_is(self):
        """A GPU-tier group is not uniform, so the medium has to be read per pool.

        The sparse pool's pages are host memory while the dense pool beside it is device
        memory, and the group reports one tier for both. A consumer that has to name the
        medium of an address -- registering it for a disaggregated transfer, say -- gets
        it wrong for exactly one pool if it asks the group.
        """
        manager = self._manager([GpuCacheTierConfig(64 << 20)])
        try:
            media = [
                pool.storage_medium for group in manager.pool_group_descs for pool in group.pools
            ]
            self.assertEqual(
                media.count(CacheTier.HOST_MEM), 1, "the one sparse buffer is the host-backed pool"
            )
            self.assertEqual(
                media.count(CacheTier.GPU_MEM),
                len(media) - 1,
                "every other pool of a GPU tier is device memory",
            )
        finally:
            manager.shutdown()


def _shared_memory_per_block_optin() -> int:
    """Bytes of shared memory one block may opt in to on the current device."""
    import cuda.bindings.runtime as cudart

    err, device = cudart.cudaGetDevice()
    assert int(err) == 0, err
    err, value = cudart.cudaDeviceGetAttribute(
        cudart.cudaDeviceAttr.cudaDevAttrMaxSharedMemoryPerBlockOptin, device
    )
    assert int(err) == 0, err
    return value


class TestSparseCacheReservation(unittest.TestCase):
    """GPU pages a request reserves to back its sparse history cache."""

    def setUp(self) -> None:
        init_cuda_once()

    @staticmethod
    def _manager(
        max_cached_units: int,
        *,
        num_selected_blocks: int = 2,
        unit_tokens: int = 128,
        sparse_max_in_flight_tokens: int = 1,
        sparse_queries_per_request: int = 1,
        wide_probe: bool = False,
    ) -> KVCacheManager:
        # sparse_cache is absent when the fetch path is unconfigured: the buffer still gets
        # sparse storage and locking, it simply has no GPU cache to read through.
        # The cache must hold a full selection beside the units sparse_max_in_flight_tokens
        # can span, since an in-flight unit's cell is pinned.
        sparse_cache = (
            SparseCacheConfig(
                num_selected_blocks=num_selected_blocks,
                max_cached_units=max_cached_units,
                unit_tokens=unit_tokens,
                wide_probe=wide_probe,
            )
            if max_cached_units > 0
            else None
        )
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=128,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                # Bound the sparse host pool to avoid pinning the ~1 GiB default per manager.
                host_sparse_pool_quota=16 << 20,
                # The cache arena is reserved up front, so a sparse deployment must say
                # how many requests run together.
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 4)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig(
                                "key",
                                4096,
                                is_sparse=True,
                                # One contiguous run per unit; a cached buffer must say how
                                # to find a unit inside itself.
                            ),
                            # A pool group is sized from its device-backed pools, so a sparse layer
                            # carries one. This is also the shape a model uses: an indexer and the
                            # data it selects over are one attention computation.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=sparse_cache,
                    )
                ],
                sparse_max_in_flight_tokens=sparse_max_in_flight_tokens,
                sparse_queries_per_request=sparse_queries_per_request,
            )
        )

    @staticmethod
    def _free(manager: KVCacheManager) -> int:
        return sum(stats.free for stats in manager.get_storage_statistics())

    def test_manager_rejects_resolve_shared_memory_overflow(self) -> None:
        # Token-sized units keep the arena small. The widest cache the probe index can name,
        # 16256 units at 128 per page, needs about 80 KiB for its residency metadata, so the
        # selection's probe table and miss lists are what exceed a device's per-block limit.
        # The manager refuses the shape itself, before any Batch or request exists.
        with self.assertRaisesRegex(RuntimeError, "above this device's limit"):
            self._manager(16256, num_selected_blocks=16255, unit_tokens=1)

    def test_manager_rejects_a_row_too_wide_for_resolve_shared_memory(self) -> None:
        # Even a one-query cache must probe a fully disjoint row without running out
        # of hash slots. Fifteen queries need a 128 KiB table and a 60 KiB miss list.
        # The widest encodable cache adds another 80 KiB to the same block.
        with self.assertRaisesRegex(RuntimeError, "above this device's limit"):
            self._manager(
                16256, num_selected_blocks=2048, unit_tokens=1, sparse_queries_per_request=15
            )
        # Sixteen selections plus the in-flight unit exceed the probe table's row limit.
        with self.assertRaisesRegex(RuntimeError, "probe table can index"):
            self._manager(
                2049, num_selected_blocks=2048, unit_tokens=1, sparse_queries_per_request=16
            )

    def test_a_four_query_row_fits_the_widest_cache_it_needs(self) -> None:
        # GLM-5.2 MTP3: four selections of 2048 token units beside 10 in flight, in the
        # widest cache the probe can name. The resolve holds a 32768-word probe index,
        # 16256 entries and 16-bit miss positions, which fit one block on SM100.
        if _shared_memory_per_block_optin() < 227 << 10:
            self.skipTest("sized for the 227 KiB of shared memory a block gets on SM90 and SM100")
        manager = self._manager(
            16256,
            num_selected_blocks=2048,
            unit_tokens=1,
            sparse_queries_per_request=4,
            sparse_max_in_flight_tokens=10,
        )
        manager.shutdown()

    def test_manager_rejects_invalid_query_counts(self) -> None:
        selected, floor = 2, 3
        # A request feeds a step at least one query token.
        with self.assertRaisesRegex(AssertionError, "sparse_queries_per_request"):
            self._manager(floor, num_selected_blocks=selected, sparse_queries_per_request=0)

    def test_a_cache_wider_than_the_probe_index_fails_with_the_config(self) -> None:
        # The probe index names at most 16382 entries, which round down to 16256 token-sized
        # units at 128 per page. A wider cache fails when the config is built, before a
        # Batch sizes any resolve.
        for max_cached_units in (16257, 1 << 20):
            with self.subTest(max_cached_units=max_cached_units):
                with self.assertRaisesRegex(
                    RuntimeError, "exceeds the supported capacity of 16256 units"
                ):
                    self._manager(max_cached_units, unit_tokens=1)

    def test_the_widest_resolvable_cache_keeps_the_half_load_table(self) -> None:
        # GLM-5.2 MTP4: five selections of 2048 token units beside 13 in flight. On SM100 the
        # widest cache the probe can name overflows the resolve's shared memory beside the
        # half-load table, and the query reports the widest cache that table leaves room for.
        if _shared_memory_per_block_optin() < 227 << 10:
            self.skipTest("sized for the 227 KiB of shared memory a block gets on SM90 and SM100")
        width, in_flight = 5 * 2048, 13
        entries = sparse_resolve_max_cache_entries(width, in_flight, False)
        self.assertGreaterEqual(entries, width + in_flight)
        self.assertLess(entries, 16256)
        config = dict(
            num_selected_blocks=2048,
            unit_tokens=1,
            sparse_queries_per_request=5,
            sparse_max_in_flight_tokens=in_flight,
        )
        widest = entries // 128 * 128
        self._manager(widest, **config).shutdown()
        # A wider cache still starts: its resolve falls back to the smaller probe table.
        self._manager(widest + 128, **config).shutdown()
        # Eight GLM queries cross the power-of-two boundary for the full-width table.
        # A cache budgeted for overlap can still resolve that row on this device.
        wide = sparse_resolve_max_cache_entries(8 * 2048, 22, False) // 128 * 128
        self.assertGreaterEqual(wide, 6 * 2048 + 22)
        self._manager(
            wide,
            num_selected_blocks=2048,
            unit_tokens=1,
            sparse_queries_per_request=8,
            sparse_max_in_flight_tokens=22,
        ).shutdown()
        self.assertLess(sparse_resolve_max_cache_entries(6 * 2048, in_flight, False), entries)

    def test_the_resolvable_cache_follows_the_probe_width(self) -> None:
        # The wide probe word doubles the table. Eight GLM queries leave no room for a cache
        # beside either of its tables, while four (GLM-5.2 MTP3 at 1M tokens) still hold the
        # row beside the fallback table.
        if _shared_memory_per_block_optin() < 227 << 10:
            self.skipTest("sized for the 227 KiB of shared memory a block gets on SM90 and SM100")
        self.assertGreater(sparse_resolve_max_cache_entries(8 * 2048, 22, False), 0)
        self.assertEqual(sparse_resolve_max_cache_entries(8 * 2048, 22, True), 0)
        width, in_flight = 4 * 2048, 10
        entries = sparse_resolve_max_cache_entries(width, in_flight, True)
        self.assertGreaterEqual(entries, width + in_flight)
        self._manager(
            entries // 128 * 128,
            num_selected_blocks=2048,
            unit_tokens=1,
            sparse_queries_per_request=4,
            sparse_max_in_flight_tokens=in_flight,
            wide_probe=True,
        ).shutdown()

    def test_a_row_too_wide_to_index_fits_no_cache(self) -> None:
        """Rows past the 16-bit miss positions are refused before any arithmetic overflows."""
        for width, in_flight in (
            (1 << 15, 1),
            ((1 << 29) + 1, 0),
            (1 << 30, 0),
            (2**31 - 1, 2**31 - 1),
        ):
            with self.subTest(width=width, in_flight=in_flight):
                for wide_probe in (False, True):
                    self.assertEqual(
                        sparse_resolve_max_cache_entries(width, in_flight, wide_probe), 0
                    )

    def test_batch_accepts_resolve_shared_memory_that_fits(self) -> None:
        # Three token-sized units round up to a full 128-unit cell.
        manager = self._manager(max_cached_units=3, unit_tokens=1)
        batch = None
        try:
            batch = Batch(
                manager,
                NULL_STREAM,
                max_batch_size=1,
                max_blocks_per_seq=4,
                index_tables=manager.sparse_index_table_specs(),
            )
            self.assertEqual(batch.max_batch_size, 1)
        finally:
            del batch
            manager.shutdown()

    def test_a_layer_without_a_fetch_path_reports_no_peak_use(self) -> None:
        manager = self._manager(max_cached_units=0)
        batch = None
        try:
            batch = Batch(
                manager,
                NULL_STREAM,
                max_batch_size=1,
                max_blocks_per_seq=4,
                index_tables=manager.sparse_index_table_specs(),
            )
            self.assertEqual(batch.peek_sparse_cache_peak_use(LayerId(0)), (0, 0))
        finally:
            del batch
            manager.shutdown()

    def _free_delta_across_resume(self, max_cached_units: int) -> int:
        """GPU slots a single resume consumes, for the given cache width."""
        manager = self._manager(max_cached_units)
        try:
            before = self._free(manager)
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                self.assertTrue(cache.resume(cast(CudaStream, stream.handle)))
                used = before - self._free(manager)
                cache.close()
            self.assertEqual(self._free(manager), before)
            return used
        finally:
            manager.shutdown()

    def test_the_in_flight_bound_is_the_configured_one(self) -> None:
        """sparse_max_in_flight_tokens is the gap resize() allows and the span a cache must hold.

        Both watermarks round down to units, so that many tokens span their count over
        unit_tokens, rounded up. Each manager is built on the narrowest cache the config
        accepts, a full selection beside those units, so the bound is read where the
        reservation has no spare width it could be derived from.
        """
        selected = 2
        for unit_tokens, in_flight_tokens in ((128, 1), (1, 6), (4, 10)):
            with self.subTest(unit_tokens=unit_tokens, in_flight_tokens=in_flight_tokens):
                in_flight_units = div_up(in_flight_tokens, unit_tokens)
                floor = selected + in_flight_units
                config = dict(
                    num_selected_blocks=selected,
                    unit_tokens=unit_tokens,
                    sparse_max_in_flight_tokens=in_flight_tokens,
                )
                manager = self._manager(floor, **config)
                try:
                    self.assertEqual(
                        manager.get_sparse_cache_max_in_flight_units(LayerId(0)), in_flight_units
                    )
                    cache = manager.create_kv_cache()
                    try:
                        self.assertEqual(cache.max_input_length, in_flight_tokens)
                        with TemporaryCudaStream([]) as stream:
                            self.assertTrue(cache.resume(cast(CudaStream, stream.handle)))
                            self.assertTrue(cache.resize(in_flight_tokens, 0))
                            with self.assertRaisesRegex(RuntimeError, "can hold in flight"):
                                cache.resize(in_flight_tokens + 1, 0)
                    finally:
                        cache.close()
                finally:
                    manager.shutdown()

        # A bound below one token would admit no step at all.
        with self.assertRaisesRegex(AssertionError, "sparse_max_in_flight_tokens"):
            self._manager(max_cached_units=4, sparse_max_in_flight_tokens=0)

        # Without a fetch path nothing is held in flight, so there is no bound to report.
        dense = self._manager(max_cached_units=0)
        try:
            self.assertEqual(dense.get_sparse_cache_max_in_flight_units(LayerId(0)), 0)
            cache = dense.create_kv_cache()
            try:
                self.assertIsNone(cache.max_input_length)
            finally:
                cache.close()
        finally:
            dense.shutdown()

    def test_the_cache_does_not_draw_on_the_storage_pool(self):
        """Cells come from the life cycle's own arena, so a resume costs the pool nothing.

        This is what lets the hot pool group become host memory without the cache following
        it there -- the two are no longer the same allocation.
        """
        baseline = self._free_delta_across_resume(0)
        self.assertEqual(
            self._free_delta_across_resume(4),
            baseline,
            "a wider cache must not consume more storage slots",
        )

    def test_unconfigured_fetch_path(self) -> None:
        manager = self._manager(max_cached_units=0)
        try:
            self.assertTrue(manager.is_sparse(0, "key"))
            self.assertFalse(manager.is_sparse(0, "index"))
            self.assertEqual(manager.get_sparse_cache_max_units(0), 0)
            lc_id = manager.get_layer_group_id(0)
            cache = manager.create_kv_cache()
            try:
                self.assertIsNone(cache.max_input_length)
                with TemporaryCudaStream([]) as stream:
                    handle = cast(CudaStream, stream.handle)
                    batch = Batch(
                        manager,
                        handle,
                        max_batch_size=1,
                        max_blocks_per_seq=1,
                        index_tables=manager.sparse_index_table_specs(),
                    )
                    with self.assertRaises(RuntimeError):
                        batch.get_sparse_cache_base_address(LayerId(0), "key")
                    self.assertTrue(cache.resume(handle))
                    self.assertEqual(
                        _introspection.sparse_cache_resident_ordinals(cache, lc_id), []
                    )
            finally:
                cache.close()
        finally:
            manager.shutdown()

    def test_a_bulk_history_jump_writes_nothing_back(self):
        """How a resumed request arrives: its whole prompt becomes history in one step.

        Nothing is written back, because nothing was ever in flight -- those units reached
        their host pages directly rather than through a cell. The write-back must therefore
        be bounded by the capacity the resize started from, not by how far history moved,
        which is a span no reservation could cover.
        """
        manager = self._manager(max_cached_units=4)
        cache = None
        try:
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                self.assertTrue(cache.resume(cast(CudaStream, stream.handle)))
                # Far more blocks than the cache could hold in flight, and no Batch at all.
                # Both are the point: nothing was ever in flight, so no write-back is owed,
                # and resize() may take the move without one. That is what lets a resumed
                # request be seeded before it joins a Batch -- which it must be, since a
                # Batch will not accept a history beyond the capacity its row already had.
                self.assertTrue(cache.resize(4096, 4096))
                self.assertEqual(cache.history_length, 4096)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_cache_state_and_lease_lifecycle(self) -> None:
        manager = self._manager(max_cached_units=4)
        try:
            lc_id = manager.get_layer_group_id(0)
            buffers = manager.get_sparse_cache_buffer_count(0)
            entries = manager.get_sparse_cache_max_units(0)
            self.assertEqual(buffers, 1)
            self.assertEqual(entries, 4)
            self.assertEqual(manager.get_sparse_cache_units_per_page(0), 1)

            cache = manager.create_kv_cache()
            try:
                with TemporaryCudaStream([]) as stream:
                    handle = cast(CudaStream, stream.handle)
                    batch = Batch(
                        manager,
                        handle,
                        max_batch_size=1,
                        max_blocks_per_seq=4,
                        index_tables=manager.sparse_index_table_specs(),
                    )
                    self.assertTrue(cache.resume(handle))
                    # Resuming alone takes no lease; membership acquires it.
                    self.assertIsNone(_introspection.sparse_cache_base_cell(cache, lc_id))
                    batch.add_kv_cache(cache)
                    self.assertIsNotNone(_introspection.sparse_cache_base_cell(cache, lc_id))
                    ordinals = _introspection.sparse_cache_resident_ordinals(cache, lc_id)
                    self.assertEqual(len(ordinals), buffers * entries)
                    self.assertTrue(all(o == BAD_PAGE_INDEX for o in ordinals), ordinals)

                    batch.remove_kv_cache(cache)
                    self.assertIsNone(_introspection.sparse_cache_base_cell(cache, lc_id))
                    self.assertEqual(
                        _introspection.sparse_cache_resident_ordinals(cache, lc_id), []
                    )

                    # Returned rather than leaked: the same cells are available again.
                    batch.add_kv_cache(cache)
                    self.assertIsNotNone(_introspection.sparse_cache_base_cell(cache, lc_id))
                    self.assertNotEqual(
                        _introspection.sparse_cache_resident_ordinals(cache, lc_id), []
                    )
                    batch.remove_kv_cache(cache)
            finally:
                cache.close()
        finally:
            manager.shutdown()

    def test_move_keeps_the_lease_that_leaving_would_drop(self):
        """The whole reason move() exists rather than remove_row() + add_kv_cache().

        That pair hands the arena lease back, and a lease comes back with every entry free,
        so it discards residency the member is still entitled to -- which is exactly what
        the test above pins. A move is not a departure, so the cells, and the base they
        start at, are the same ones afterwards.
        """
        manager = self._manager(max_cached_units=4)
        try:
            lc_id = manager.get_layer_group_id(0)
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=3,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                self.assertTrue(cache.resume(handle))
                self.assertEqual(batch.add_kv_cache(cache, 2), 2)
                before = _introspection.sparse_cache_resident_ordinals(cache, lc_id)
                base = _introspection.sparse_cache_base_cell(cache, lc_id)
                self.assertNotEqual(before, [])

                batch.move(0, 2)

                self.assertEqual(batch.row_of(cache), 0)
                self.assertEqual(
                    _introspection.sparse_cache_resident_ordinals(cache, lc_id),
                    before,
                    "a move is not a departure, so the cache state stays",
                )
                self.assertEqual(
                    _introspection.sparse_cache_base_cell(cache, lc_id),
                    base,
                    "and it is the same lease, not a fresh one taken from the arena",
                )
                self.assertEqual(batch.num_kv_caches, 1, "one lease held throughout")
                batch.remove_kv_cache(cache)
                cache.close()
        finally:
            manager.shutdown()

    @staticmethod
    def _hot_slots(manager: KVCacheManager) -> int:
        return sum(s.total for s in manager.get_storage_statistics(CacheLevel(0)))

    @classmethod
    def _sized_manager(cls, gpu_mb: int, capacity: int, sparse_bytes: int = 4096) -> KVCacheManager:
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=128,
                cache_tiers=[GpuCacheTierConfig(gpu_mb << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=capacity, history_length=0)] * 4)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig(
                                "key",
                                sparse_bytes,
                                is_sparse=True,
                            ),
                            # A pool group is sized from its device-backed pools, so a sparse layer
                            # carries one. This is also the shape a model uses: an indexer and the
                            # data it selects over are one attention computation.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=2, max_cached_units=4, unit_tokens=128
                        ),
                    )
                ],
            )
        )

    def test_a_sparse_pool_does_not_consume_the_gpu_quota(self):
        """A level's quota measures one medium, and these pages are not made of it.

        A slot spans every pool of its group, so the row count comes from the pools the
        quota does measure. Widening the sparse pool therefore buys more host bytes per
        row without costing a device byte, which is the point of putting history on the
        host at all.
        """
        narrow = self._sized_manager(gpu_mb=64, capacity=8192, sparse_bytes=4096)
        try:
            wide = self._sized_manager(gpu_mb=64, capacity=8192, sparse_bytes=65536)
            try:
                self.assertEqual(
                    self._hot_slots(narrow),
                    self._hot_slots(wide),
                    "a sparse pool's bytes must not be charged to the GPU quota",
                )
            finally:
                wide.shutdown()
        finally:
            narrow.shutdown()

    def test_the_slot_count_still_meets_the_declared_floor(self):
        """The constraints' floor is a minimum the quota is raised to meet."""
        manager = self._sized_manager(gpu_mb=1, capacity=8192)
        try:
            self.assertGreaterEqual(self._hot_slots(manager), 8192 // 128)
        finally:
            manager.shutdown()

    def test_leases_are_distinct_and_within_the_arena(self):
        """Two live requests must not be handed the same cells."""
        manager = self._manager(max_cached_units=4)
        caches = []
        try:
            lc_id = manager.get_layer_group_id(0)
            pages = manager.get_mem_pool_base_address(LayerId(0), "key")
            cells_per_lease = manager.get_sparse_cache_buffer_count(0) * (
                manager.get_sparse_cache_max_units(0) // manager.get_sparse_cache_units_per_page(0)
            )
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                arena = batch.get_sparse_cache_base_address(LayerId(0), "key")
                self.assertNotEqual(int(pages), int(arena))
                self.assertNotEqual(int(arena), 0)
                for _ in range(2):
                    cache = manager.create_kv_cache()
                    caches.append(cache)
                    self.assertTrue(cache.resume(handle))
                    batch.add_kv_cache(cache)
                bases = [_introspection.sparse_cache_base_cell(c, lc_id) for c in caches]
                self.assertTrue(all(b >= 0 for b in bases), bases)
                self.assertEqual(len(set(bases)), len(bases), "leases must not overlap")
                for base in bases:
                    self.assertEqual(
                        base % cells_per_lease, 0, "a lease starts on a block boundary"
                    )
                for cache in caches:
                    batch.remove_kv_cache(cache)
        finally:
            for cache in caches:
                cache.close()
            manager.shutdown()

    def test_one_flush_covers_every_row_that_moved(self):
        """The write-back is the step's, not a request's: one call serves the batch.

        Rows move independently, and a row standing still must not be given a stale range
        from whichever row did move.
        """
        manager = self._manager(max_cached_units=4)
        caches = []
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=3,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                lc_id = manager.get_layer_group_id(0)
                for _ in range(2):
                    cache = manager.create_kv_cache()
                    caches.append(cache)
                    self.assertTrue(cache.resume(handle))
                    self.assertTrue(cache.resize(128, 127))
                    batch.add_kv_cache(cache)
                batch.publish()

                # Row 0 crosses unit 0; row 1 stays put; row 2 is free.
                batch.flush_sparse_units([128, 127, 0])
                self.assertEqual(
                    _introspection.sparse_flush_counts(caches[0], lc_id),
                    [0],
                    "the row that moved was scanned",
                )
                self.assertEqual(
                    _introspection.sparse_flush_counts(caches[1], lc_id),
                    [0],
                    "a row that did not move reports none rather than keeping a stale count",
                )

                # Only the row the flush covered may advance.
                self.assertEqual(list(batch.resize([129, 128, None], [128, 127, None])), [1, 1, 0])
                with self.assertRaisesRegex(Exception, "written back"):
                    caches[1].resize(129, 128)
        finally:
            for cache in caches:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_a_move_inside_one_unit_still_takes_the_shortcut(self):
        manager = self._manager(max_cached_units=4)
        cache = None
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                lc_id = manager.get_layer_group_id(0)
                self.assertTrue(cache.resize(64, 63))
                batch.add_kv_cache(cache)
                batch.publish()

                batch.flush_sparse_units([64])
                self.assertEqual(list(batch.resize([64], [64])), [1])
                self.assertEqual(cache.history_length, 64)
                # Still -1: no unit boundary was crossed, so there was nothing to write back
                # and the shortcut was free to take the move.
                self.assertEqual(_introspection.sparse_flush_counts(cache, lc_id), [-1])
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()


class TestSparseResolve(unittest.TestCase):
    """The sparse resolve kernel: probe index, victim choice and the ages it leaves."""

    def setUp(self) -> None:
        init_cuda_once()

    @staticmethod
    def _free(count: int) -> list[int]:
        return [BAD_PAGE_INDEX] * count

    def _resolve(
        self,
        resident: list[int],
        selected: list[int],
        *,
        num_layers: int = 1,
        ages: list[int] | None = None,
        history_units: int = 1 << 20,
        capacity_units: int | None = None,
        max_in_flight_units: int = 0,
        num_rows: int = 1,
        inactive_rows: list[int] | None = None,
        wide_probe: bool = False,
    ):
        entries = len(resident) // (num_layers * num_rows)
        width = len(selected) // (num_layers * num_rows)
        history = [history_units] * num_rows
        capacity = [history_units if capacity_units is None else capacity_units] * num_rows
        return _introspection.sparse_resolve(
            resident,
            ages or [],
            num_layers,
            entries,
            selected,
            width,
            history,
            capacity,
            max_in_flight_units,
            inactive_rows,
            wide_probe=wide_probe,
        )

    def test_an_empty_cache_misses_everything(self):
        result = self._resolve(self._free(8), [5, 3, 7])
        self.assertEqual(result.miss_count, [3])
        # Every selection got a distinct entry, and the entries now hold those units.
        self.assertEqual(len(set(result.out_slot)), 3)
        for ordinal, slot in zip([5, 3, 7], result.out_slot):
            self.assertEqual(result.resident_ordinal[slot], ordinal)

    def test_resident_units_hit(self):
        resident = [10, 11, 12] + self._free(5)
        result = self._resolve(resident, [11, 10])
        self.assertEqual(result.miss_count, [0])
        self.assertEqual(result.out_slot, [1, 0])
        # A hit leaves the resident set untouched.
        self.assertEqual(result.resident_ordinal, resident)

    def test_a_unit_named_twice_gets_one_entry_and_one_copy(self) -> None:
        """Positions of one selection may name the same unit.

        The selections of several query tokens do, when they are resolved together.
        """
        # Unit 11 is resident; units 5 and 7 are not. Every unit is named twice.
        resident = [11] + self._free(3)
        selected = [5, 11, 7, 5, 7, 11]
        result = self._resolve(resident, selected)
        self.assertEqual(result.miss_count, [2], "each missing unit is copied once")
        self.assertEqual(result.miss_total, [2])
        for position, ordinal in enumerate(selected):
            self.assertEqual(result.resident_ordinal[result.out_slot[position]], ordinal)
        # Three units in a four-entry cache. An entry per position would need five.
        self.assertEqual(sorted(result.resident_ordinal), sorted([5, 7, 11, BAD_PAGE_INDEX]))

    def test_victims_are_the_stalest_entries(self):
        # A full cache, with entry 2 the oldest so it is the victim.
        resident = [10, 11, 12, 13]
        result = self._resolve(resident, [99], ages=[1, 1, 9, 1])
        self.assertEqual(result.miss_count, [1])
        self.assertEqual(result.out_slot, [2])
        self.assertEqual(result.resident_ordinal[2], 99)
        # The units that were not selected keep their data, and age by nothing: the step
        # clock only advances between resolves.
        self.assertEqual([result.resident_ordinal[i] for i in (0, 1, 3)], [10, 11, 13])
        self.assertEqual([result.entry_age[i] for i in (0, 1, 3)], [1, 1, 1])

    def test_in_flight_entries_are_never_evicted(self):
        # Unit 12 is at or above the watermark, so it holds the only copy of its data.
        resident = [10, 11, 12, 13]
        ages = [1, 1, 9, 1]  # entry 2 (unit 12) is the oldest
        result = self._resolve(resident, [99], ages=ages, history_units=12)
        self.assertEqual(result.resident_ordinal[2], 12, "an in-flight unit must survive")
        self.assertEqual(result.resident_ordinal[result.out_slot[0]], 99)

    def test_in_flight_units_become_resident_without_a_fetch(self):
        # Units 10 and 11 are in flight: the model is about to write them, so they need
        # entries but their host pages hold nothing to copy.
        result = self._resolve(
            self._free(4),
            [-1],
            history_units=10,
            capacity_units=12,
            max_in_flight_units=2,
        )
        self.assertEqual(result.miss_count, [0], "an in-flight unit is never fetched")
        slots = result.in_flight_slot
        self.assertEqual(len(set(slots)), 2, "each in-flight unit got its own entry")
        self.assertEqual(result.resident_ordinal[slots[0]], 10)
        self.assertEqual(result.resident_ordinal[slots[1]], 11)

    def test_in_flight_units_are_resolved_before_the_selection(self):
        # Two entries, one in-flight unit and one selected history unit: both fit, and the
        # in-flight unit must not be the one that loses.
        result = self._resolve(
            self._free(2),
            [5],
            history_units=10,
            capacity_units=11,
            max_in_flight_units=1,
        )
        in_flight = result.in_flight_slot[0]
        selected = result.out_slot[0]
        self.assertNotEqual(in_flight, selected)
        self.assertEqual(result.resident_ordinal[in_flight], 10)
        self.assertEqual(result.resident_ordinal[selected], 5)
        self.assertEqual(result.miss_count, [1], "only the history unit is fetched")

    def test_misses_compact_across_rows(self):
        """Every row's misses land in one dense list, each entry naming its own row."""
        # Three rows of two entries each; rows 0 and 2 miss, row 1 hits what it selects.
        # Row 0 selects the same ordinal (4) as row 1 to verify rows resolve independently.
        resident = (
            [BAD_PAGE_INDEX, BAD_PAGE_INDEX]
            + [4, BAD_PAGE_INDEX]
            + [BAD_PAGE_INDEX, BAD_PAGE_INDEX]
        )
        result = self._resolve(resident, [4, 4, 5], num_rows=3, history_units=8)
        self.assertEqual(result.miss_count, [1, 0, 1], "row 1 hits its selection")
        self.assertEqual(result.out_slot[1], 0, "row 1 reuses its own entry")
        self.assertEqual(result.resident_ordinal[2:4], [4, BAD_PAGE_INDEX])
        self.assertEqual(
            result.miss_total, [2], "the list holds exactly the misses, not a slot per row"
        )

        # Position says nothing about which row an entry came from, and the CTAs race, so
        # the list is only defined as a set.
        entries = {
            (result.miss_row[i], result.miss_ordinal[i]) for i in range(result.miss_total[0])
        }
        self.assertEqual(entries, {(0, 4), (2, 5)})
        for i in range(result.miss_total[0]):
            row = result.miss_row[i]
            slot = result.miss_slot[i]
            self.assertEqual(
                result.resident_ordinal[row * 2 + slot],
                result.miss_ordinal[i],
                "the entry names the cell the unit was given",
            )

    def test_a_row_holding_no_reservation_is_skipped(self):
        """A free row, or one that has suspended, stages a default view the kernel skips."""
        resident = [BAD_PAGE_INDEX] * 4
        result = self._resolve(resident, [5, 5], num_rows=2, inactive_rows=[1])
        # Row 0 resolved; row 1 was left exactly as the caller initialised it.
        self.assertEqual(result.miss_count[0], 1)
        self.assertEqual(result.miss_count[1], 0, "an inactive row does no work")
        self.assertEqual(result.resident_ordinal[2:], [BAD_PAGE_INDEX] * 2)

    def test_layers_resolve_independently(self):
        # Layer 0 hits, layer 1 misses.
        resident = [7, BAD_PAGE_INDEX] + self._free(2)
        selected = [7, -1, 42, -1]
        result = self._resolve(resident, selected, num_layers=2)
        self.assertEqual(result.miss_count, [0, 1])
        self.assertEqual(result.out_slot[0], 0)
        self.assertEqual(result.resident_ordinal[2 + result.out_slot[2]], 42)

    def test_large_caches_evict_the_free_entries_then_the_stalest(self):
        """Free entries go first, then the oldest, and every other entry is left alone."""
        for entries in (31, 32, 33, 255, 256, 257, 2048, 8192):
            with self.subTest(entries=entries):
                rng = random.Random(entries)
                history = 100000
                in_flight = 4
                count = min(entries // 4, 512)
                num_free = min(entries // 8, count // 2)
                resident = list(range(entries - in_flight)) + list(
                    range(history, history + in_flight)
                )
                resident[:num_free] = self._free(num_free)
                rng.shuffle(resident)
                hits = rng.sample(
                    [ordinal for ordinal in resident if 0 <= ordinal < history], count
                )
                misses = list(range(50000, 50000 + count))
                selected = hits + misses + [-1] * 7
                rng.shuffle(selected)
                hit_slots = {
                    slot
                    for slot, ordinal in enumerate(resident)
                    if ordinal in hits or history <= ordinal < history + in_flight
                }
                free_slots = {slot for slot, ordinal in enumerate(resident) if ordinal < 0}
                # Two ages, far enough apart that the cache has to take the older group
                # whole before it reaches anything else.
                eligible = [
                    slot
                    for slot in range(entries)
                    if slot not in hit_slots and slot not in free_slots
                ]
                stale = set(rng.sample(eligible, count - num_free))
                ages = [9 if slot in stale else 1 for slot in range(entries)]
                victims = free_slots | stale
                try:
                    result = self._resolve(
                        resident,
                        selected,
                        ages=ages,
                        history_units=history,
                        capacity_units=history + in_flight,
                        max_in_flight_units=in_flight,
                    )
                except ValueError as error:
                    if "above this device's limit" in str(error):
                        raise unittest.SkipTest(str(error)) from error
                    raise
                self.assertEqual(result.miss_count, [count])
                fetched_slots = set()
                for ordinal, slot in zip(selected, result.out_slot):
                    if ordinal < 0:
                        self.assertEqual(slot, -1)
                    else:
                        self.assertEqual(result.resident_ordinal[slot], ordinal)
                        if ordinal in misses:
                            fetched_slots.add(slot)
                self.assertEqual(fetched_slots, victims)
                for slot, ordinal in enumerate(resident):
                    if slot not in victims:
                        self.assertEqual(result.resident_ordinal[slot], ordinal)
                # Every entry the step used is now the youngest there is, and the flag
                # separates the ones that were already holding their unit.
                for slot in range(entries):
                    if slot in victims:
                        self.assertEqual((result.entry_age[slot], result.entry_hit[slot]), (0, 0))
                    elif slot in hit_slots - free_slots:
                        self.assertEqual((result.entry_age[slot], result.entry_hit[slot]), (0, 1))
                    else:
                        self.assertEqual(result.entry_age[slot], ages[slot])
                self.assertEqual(
                    result.in_flight_slot,
                    [resident.index(history + i) for i in range(in_flight)],
                )

    def test_long_ordinals_preserve_hits_misses_and_the_next_write(self) -> None:
        limit = 1 << 20
        # These two history units have identical low 18 bits and hash to the same position.
        low, high = 7, (1 << 18) + 7
        result = self._resolve(
            [low, high, limit, -1, -1, -1],
            [high, low, limit - 1, -1],
            history_units=limit,
            capacity_units=limit + 1,
            max_in_flight_units=1,
            wide_probe=True,
        )
        self.assertEqual(result.out_slot[:2], [1, 0])
        self.assertEqual(result.out_slot[3], -1)
        self.assertEqual(result.in_flight_slot, [2])
        self.assertEqual(result.miss_count, [1])
        self.assertEqual(result.miss_ordinal[0], limit - 1)
        self.assertEqual(result.resident_ordinal[result.out_slot[2]], limit - 1)

        prepared = self._resolve(
            self._free(4),
            [],
            history_units=limit,
            capacity_units=limit + 1,
            max_in_flight_units=1,
            wide_probe=True,
        )
        self.assertEqual(prepared.resident_ordinal[prepared.in_flight_slot[0]], limit)

    def test_wide_resolve_with_a_smaller_probe_table(self) -> None:
        import cuda.bindings.runtime as cudart

        status, device = cudart.cudaGetDevice()
        self.assertEqual(status, cudart.cudaError_t.cudaSuccess)
        status, props = cudart.cudaGetDeviceProperties(device)
        self.assertEqual(status, cudart.cudaError_t.cudaSuccess)
        if props.sharedMemPerBlockOptin < 192 * 1024:
            self.skipTest("This resolve shape needs at least 192 KiB of shared memory per block")
        if props.sharedMemPerBlockOptin >= 255_072:
            self.skipTest("The preferred layout can fit, so this shape may bypass the fallback")

        # With 4,097 keys the preferred wide table takes 128 KiB. The whole layout
        # exceeds the 227 KiB block budget on Hopper and Blackwell; the 64 KiB table fits.
        width, entries = 4096, 8192
        history = (1 << 20) - 1
        selected = list(range(history - width, history))
        resident = selected[::2] + [history] + self._free(entries - width // 2 - 1)
        result = self._resolve(
            resident,
            selected,
            history_units=history,
            capacity_units=history + 1,
            max_in_flight_units=1,
            wide_probe=True,
        )
        self.assertEqual(result.miss_count, [width // 2])
        self.assertEqual([result.resident_ordinal[slot] for slot in result.out_slot], selected)
        self.assertEqual(result.in_flight_slot, [width // 2])

    def test_hits_outrank_units_fetched_this_step(self) -> None:
        """Both entries are used this step, and the history flag is what separates them."""
        # Entry 0 holds unit 10 and is selected; unit 99 is new.
        resident = [10] + self._free(7)
        result = self._resolve(resident, [10, 99])
        fetched = result.out_slot[1]
        self.assertEqual(result.entry_age[0], 0)
        self.assertEqual(result.entry_hit[0], 1, "the entry already held its unit")
        self.assertEqual(result.entry_age[fetched], 0)
        self.assertEqual(result.entry_hit[fetched], 0, "the unit was fetched into the entry")

    def test_colliding_selections_preserve_slots_and_eviction(self) -> None:
        """Sparse ordinals and padding preserve the same eviction contract."""
        for entries in (63, 257, 2080):
            with self.subTest(entries=entries):
                history = 200000
                resident = [i * 64 for i in range(entries - 2)] + [history, history + 1]
                count = min(entries // 4, 32)
                hits = resident[:count]
                misses = [(entries + i) * 64 for i in range(count)]
                selected = [-1, *misses, -1, *reversed(hits), -1]
                hit_slots = set(range(count)) | {entries - 2, entries - 1}
                eligible = [slot for slot in range(entries) if slot not in hit_slots]
                victims = set(random.Random(entries).sample(eligible, count))
                ages = [9 if slot in victims else 1 for slot in range(entries)]
                result = self._resolve(
                    resident,
                    selected,
                    ages=ages,
                    history_units=history,
                    capacity_units=history + 2,
                    max_in_flight_units=4,
                )
                self.assertEqual(result.miss_count, [count])
                self.assertEqual(result.miss_total, [count])
                self.assertEqual(result.in_flight_slot, [entries - 2, entries - 1, -1, -1])
                for ordinal, slot in zip(selected, result.out_slot):
                    if ordinal < 0:
                        self.assertEqual(slot, -1)
                    else:
                        self.assertEqual(result.resident_ordinal[slot], ordinal)
                        if ordinal in hits:
                            self.assertEqual(slot, resident.index(ordinal))
                for slot in set(range(entries)) - victims:
                    self.assertEqual(result.resident_ordinal[slot], resident[slot])


class TestSparseChunkResolve(unittest.TestCase):
    """Per-chunk residency: a cell is resident with only the chunks (KV heads) fetched into it."""

    CHUNKS = 4
    FULL = 0b1111

    def setUp(self) -> None:
        init_cuda_once()

    @staticmethod
    def _free(count: int) -> list[int]:
        return [BAD_PAGE_INDEX] * count

    def _resolve(
        self,
        resident: list[int],
        selected: list[int],
        masks: list[int] | None,
        *,
        valid: list[int] | None = None,
        chunks: int = CHUNKS,
        ages: list[int] | None = None,
        history_units: int = 1 << 20,
        capacity_units: int | None = None,
        max_in_flight_units: int = 0,
    ):
        return _introspection.sparse_resolve_chunks(
            resident,
            ages or [],
            1,
            len(resident),
            selected,
            len(selected),
            [history_units],
            [history_units if capacity_units is None else capacity_units],
            max_in_flight_units,
            [],
            unit_chunks=chunks,
            resident_valid=valid,
            unit_mask=masks,
        )

    @staticmethod
    def _listed(result) -> dict[int, tuple[int, int]]:
        """The copy list as {ordinal: (entry, chunks)}."""
        return {
            result.miss_ordinal[i]: (result.miss_slot[i], result.miss_mask[i])
            for i in range(result.miss_total[0])
        }

    def test_a_miss_copies_only_the_chunks_that_read_it(self):
        result = self._resolve(self._free(8), [5, 3], [0b0001, 0b0110])
        listed = self._listed(result)
        self.assertEqual({o: m for o, (_, m) in listed.items()}, {5: 0b0001, 3: 0b0110})
        self.assertEqual(result.copied_slices, 3)
        # The entries now hold exactly the chunks their copy brings.
        for ordinal, (slot, mask) in listed.items():
            self.assertEqual(result.resident_ordinal[slot], ordinal)
            self.assertEqual(result.valid_chunks[slot], mask)

    def test_several_chunks_reading_one_miss_make_one_entry(self):
        result = self._resolve(self._free(8), [5], [0b1011])
        self.assertEqual(result.miss_total, [1])
        self.assertEqual(self._listed(result)[5][1], 0b1011)
        self.assertEqual(result.copied_slices, 3)

    def test_an_unmasked_selection_reads_every_chunk(self):
        result = self._resolve(self._free(8), [5, 3], None)
        self.assertEqual(
            {o: m for o, (_, m) in self._listed(result).items()}, {5: 0b1111, 3: 0b1111}
        )
        self.assertEqual(result.copied_slices, 8)

    def test_a_resident_unit_missing_a_chunk_is_listed_for_that_chunk_alone(self):
        resident = [10, 11] + self._free(6)
        result = self._resolve(
            resident, [10, 11], [0b0011, 0b0100], valid=[0b0001, 0b0100] + [0] * 6
        )
        # Unit 11 holds everything it is read through: a hit. Unit 10 lacks chunk 1.
        self.assertEqual(self._listed(result), {10: (0, 0b0010)})
        self.assertEqual(result.copied_slices, 1)
        self.assertEqual(result.resident_ordinal[:2], [10, 11], "a partial hit keeps its entry")
        self.assertEqual(result.out_slot, [0, 1])
        self.assertEqual(result.valid_chunks[:2], [0b0011, 0b0100])

    def test_a_resident_unit_two_positions_read_is_listed_once(self):
        """Without masks both positions read the whole unit, so one copy serves them."""
        result = self._resolve([10] + self._free(7), [10, 10], None, valid=[0b0001] + [0] * 7)
        self.assertEqual(result.out_slot, [0, 0])
        self.assertEqual(result.miss_total, [1])
        self.assertEqual(result.copied_slices, 3)
        self.assertEqual(result.valid_chunks[0], self.FULL)

    def test_a_complete_resident_unit_hits(self):
        resident = [10] + self._free(7)
        result = self._resolve(resident, [10], [0b0101], valid=[0b0111] + [0] * 7)
        self.assertEqual(result.miss_total, [0])
        self.assertEqual(result.copied_slices, 0)
        self.assertEqual(result.valid_chunks[0], 0b0111, "a hit adds nothing and loses nothing")

    def test_a_chunk_nobody_reads_stays_unfilled(self):
        """Chunk 3 of a unit nobody selected through it is never marked valid."""
        resident = [10] + self._free(7)
        first = self._resolve(resident, [10], [0b0001], valid=[0b0001] + [0] * 7)
        self.assertEqual(first.valid_chunks[0] & 0b1000, 0)

    def test_a_reassigned_entry_forgets_the_chunks_of_its_old_unit(self):
        # One entry, holding a complete unit; another unit takes it for one chunk.
        result = self._resolve([9], [4], [0b0100], valid=[self.FULL])
        self.assertEqual(result.resident_ordinal, [4])
        self.assertEqual(result.valid_chunks, [0b0100])
        self.assertEqual(self._listed(result), {4: (0, 0b0100)})

    def test_a_victim_is_chosen_without_regard_to_its_chunks(self):
        # The stale unit is a victim whether it holds one chunk or all of them.
        for held in (0b0001, self.FULL):
            with self.subTest(held=held):
                result = self._resolve(
                    [20, 21], [30], [0b0010], valid=[held, self.FULL], ages=[5, 0]
                )
                self.assertEqual(result.resident_ordinal, [30, 21])
                self.assertEqual(result.valid_chunks, [0b0010, self.FULL])

    def test_in_flight_units_are_whole(self):
        # The model writes the in-flight unit through every chunk, so its entry holds them all,
        # whatever the selection's masks say.
        result = self._resolve(
            self._free(4),
            [5],
            [0b0001],
            history_units=10,
            capacity_units=11,
            max_in_flight_units=1,
        )
        slots = {
            ordinal: slot for slot, ordinal in enumerate(result.resident_ordinal) if ordinal >= 0
        }
        self.assertEqual(result.valid_chunks[slots[10]], self.FULL)
        self.assertEqual(result.valid_chunks[slots[5]], 0b0001)
        self.assertEqual(result.copied_slices, 1, "only the history unit's chunk is copied")

    def test_one_chunk_per_unit_is_unchanged(self):
        result = self._resolve(self._free(8), [5, 3], None, chunks=1)
        self.assertEqual({o: m for o, (_, m) in self._listed(result).items()}, {5: 1, 3: 1})
        self.assertEqual(result.copied_slices, 2)
        resident = [10] + self._free(7)
        hit = self._resolve(resident, [10], None, chunks=1, valid=[1] + [0] * 7)
        self.assertEqual(hit.miss_total, [0])

    def test_masks_beyond_the_unit_are_ignored(self):
        result = self._resolve(self._free(8), [5], [0b1111_0001], chunks=2)
        self.assertEqual(self._listed(result)[5][1], 0b01)


class TestSparseUnitCopy(unittest.TestCase):
    """Moving a unit between its cold page and its cache cell, in both directions."""

    def setUp(self) -> None:
        init_cuda_once()

    @staticmethod
    def _pattern(size: int) -> list[int]:
        return [(i * 7 + 13) % 251 for i in range(size)]

    def test_a_contiguous_unit_lands_at_its_entry(self):
        # One layer, token-major: a unit is one contiguous run of bytes.
        unit, units_per_page, pages = 32, 2, 3
        page_stride = unit * units_per_page
        host = self._pattern(page_stride * pages)
        # Block 2 lives in host page 0, and its unit 1 is selected.
        page_table = [9, 9, 0]
        ordinal = 2 * units_per_page + 1
        result = _introspection.sparse_unit_copy(
            host_pool=host,
            host_page_stride=page_stride,
            page_table=page_table,
            device_arena=[0] * (page_stride * 2),
            # A non-zero lease base: entry 0 belongs to the second cell of the arena, which
            # is what every request past the first gets.
            base_cell=1,
            num_blocks=len(page_table),
            cells_per_buffer=1,
            buffer_bytes=page_stride,
            num_chunks=1,
            chunk_bytes=unit,
            chunk_stride=0,
            unit_stride=unit,
            expansion=units_per_page,
            miss_ordinal=[ordinal],
            miss_slot=[0],
            miss_count=[1],
            selection_width=1,
            buffer_layer=list(range(1)),
        )
        # Entry 0 of a lease based at cell 1 is the arena's cell 1, unit 0.
        expected = host[unit : unit * 2]
        self.assertEqual(result[page_stride : page_stride + unit], expected)
        # Nothing else was written.
        self.assertEqual(result[:page_stride], [0] * page_stride)

    def test_chunked_layout_follows_the_strides(self):
        # Two heads: a unit is two runs, chunk_stride apart on both sides.
        chunks, units = 2, 2
        for chunk in (16, 16384):
            with self.subTest(chunk_bytes=chunk):
                chunk_stride = chunk * units
                page_stride = chunk_stride * chunks
                host = self._pattern(page_stride)
                result = _introspection.sparse_unit_copy(
                    host_pool=host,
                    host_page_stride=page_stride,
                    page_table=[0],
                    device_arena=[0] * (page_stride),
                    base_cell=0,
                    num_blocks=1,
                    cells_per_buffer=1,
                    buffer_bytes=page_stride,
                    num_chunks=chunks,
                    chunk_bytes=chunk,
                    chunk_stride=chunk_stride,
                    unit_stride=chunk,
                    expansion=units,
                    miss_ordinal=[1],
                    miss_slot=[1],
                    miss_count=[1],
                    selection_width=1,
                    buffer_layer=list(range(1)),
                )
                # Unit 1 of each chunk moves to unit 1 of the same chunk, verbatim.
                for c in range(chunks):
                    base = c * chunk_stride + chunk
                    self.assertEqual(result[base : base + chunk], host[base : base + chunk])
                # Unit 0 of each chunk was not selected.
                for c in range(chunks):
                    base = c * chunk_stride
                    self.assertEqual(result[base : base + chunk], [0] * chunk)

    def test_a_chunk_mask_moves_only_the_named_chunks(self):
        # Four heads: a unit is four runs. Only heads 1 and 3 are named, so only they move,
        # in both directions.
        chunks, units, chunk = 4, 2, 16
        chunk_stride = chunk * units
        page_stride = chunk_stride * chunks
        host = self._pattern(page_stride)
        for write_back in (False, True):
            with self.subTest(write_back=write_back):
                source = [0] * page_stride if write_back else host
                result = _introspection.sparse_unit_copy(
                    host_pool=source,
                    host_page_stride=page_stride,
                    page_table=[0],
                    device_arena=host if write_back else [0] * page_stride,
                    base_cell=0,
                    num_blocks=1,
                    cells_per_buffer=1,
                    buffer_bytes=page_stride,
                    num_chunks=chunks,
                    chunk_bytes=chunk,
                    chunk_stride=chunk_stride,
                    unit_stride=chunk,
                    expansion=units,
                    miss_ordinal=[1],
                    miss_slot=[1],
                    miss_count=[1],
                    selection_width=1,
                    buffer_layer=list(range(1)),
                    write_back=write_back,
                    miss_mask=[0b1010],
                )
                for c in range(chunks):
                    base = c * chunk_stride + chunk
                    expected = host[base : base + chunk] if c in (1, 3) else [0] * chunk
                    self.assertEqual(result[base : base + chunk], expected, f"chunk {c}")
                for c in range(chunks):
                    base = c * chunk_stride
                    self.assertEqual(result[base : base + chunk], [0] * chunk, "unit 0 untouched")

    def test_layers_land_in_their_own_sub_slot(self):
        # A cold page concatenates two layers' buffers; the cache cell is derived.
        unit, layers, cells = 16, 2, 2
        host = self._pattern(unit * layers)
        result = _introspection.sparse_unit_copy(
            host_pool=host,
            # One buffer, not the coalesced page: a converted index counts whole buffers.
            host_page_stride=unit,
            # Deliberately crossed, which is now the table's doing rather than a separate
            # offset array: slot 0 of a pool coalescing two buffers converts to index 0 or
            # 1, and layer 0 is given the second.
            page_table=[1, 0],
            device_arena=[0] * (unit * layers * cells),
            base_cell=0,
            num_blocks=1,
            cells_per_buffer=cells,
            buffer_bytes=unit,
            num_chunks=1,
            chunk_bytes=unit,
            chunk_stride=0,
            unit_stride=unit,
            expansion=1,
            miss_ordinal=[0, 0],
            # Each layer reads its own work list, so the layers name different entries.
            miss_slot=[0, 1],
            miss_count=[1, 1],
            selection_width=1,
            buffer_layer=list(range(layers)),
        )
        # The cold page comes from the entry and the hot cell is arithmetic on the sub-slot,
        # so layer 0 reads the second cold buffer into its first cell, and layer 1 the first
        # cold buffer into its second.
        self.assertEqual(result[:unit], host[unit:])
        self.assertEqual(result[unit : 3 * unit], [0] * (2 * unit))
        self.assertEqual(result[3 * unit :], host[:unit])

    def test_a_layer_without_misses_copies_nothing(self):
        unit = 16
        host = self._pattern(unit)
        result = _introspection.sparse_unit_copy(
            host_pool=host,
            host_page_stride=unit,
            page_table=[0],
            device_arena=[0] * (unit),
            base_cell=0,
            num_blocks=1,
            cells_per_buffer=1,
            buffer_bytes=unit,
            num_chunks=1,
            chunk_bytes=unit,
            chunk_stride=0,
            unit_stride=unit,
            expansion=1,
            miss_ordinal=[0],
            miss_slot=[0],
            miss_count=[0],
            selection_width=1,
            buffer_layer=list(range(1)),
        )
        self.assertEqual(result, [0] * unit)

    def test_an_unaligned_unit_still_copies(self):
        # 20 bytes is not a multiple of 16, so the wide path must not be taken.
        unit = 20
        host = self._pattern(unit * 2)
        result = _introspection.sparse_unit_copy(
            host_pool=host,
            host_page_stride=unit * 2,
            page_table=[0],
            device_arena=[0] * (unit * 2),
            base_cell=0,
            num_blocks=1,
            cells_per_buffer=1,
            buffer_bytes=unit * 2,
            num_chunks=1,
            chunk_bytes=unit,
            chunk_stride=0,
            unit_stride=unit,
            expansion=2,
            miss_ordinal=[1],
            miss_slot=[1],
            miss_count=[1],
            selection_width=1,
            buffer_layer=list(range(1)),
        )
        self.assertEqual(result[unit:], host[unit:])

    def test_the_work_splits_across_the_grid(self):
        """Giving the copy more CTAs only divides the work list, never changes the result."""
        units_per_page, misses = 8, 5
        # A 16-byte unit takes a warp and a 16 KiB one a whole CTA, so on the CTA path these
        # grids run from CTAs taking several units each to more CTAs than units. The surplus
        # warps or CTAs must find nothing to do.
        for unit in (16, 16384):
            page_stride = unit * units_per_page
            host = self._pattern(page_stride)
            for grid_ctas in (1, 2, 4, 8):
                with self.subTest(unit=unit, grid_ctas=grid_ctas):
                    result = _introspection.sparse_unit_copy(
                        host_pool=host,
                        host_page_stride=page_stride,
                        page_table=[0],
                        device_arena=[0] * page_stride,
                        base_cell=0,
                        num_blocks=1,
                        cells_per_buffer=1,
                        buffer_bytes=page_stride,
                        num_chunks=1,
                        chunk_bytes=unit,
                        chunk_stride=0,
                        unit_stride=unit,
                        expansion=units_per_page,
                        miss_ordinal=list(range(misses)),
                        miss_slot=list(range(misses)),
                        miss_count=[misses],
                        selection_width=misses,
                        buffer_layer=list(range(1)),
                        grid_ctas=grid_ctas,
                    )
                    self.assertEqual(result[: unit * misses], host[: unit * misses])
                    self.assertEqual(result[unit * misses :], [0] * (page_stride - unit * misses))


class TestSparseFetch(unittest.TestCase):
    """KVCacheManager.fetch_sparse_pages: one layer's selections, resolved for a batch."""

    TOKENS_PER_BLOCK = 128
    SELECTED = 2
    CACHED_UNITS = 4
    # A bound of two whole units, which beside a full selection fill CACHED_UNITS exactly.
    IN_FLIGHT_TOKENS = 2 * TOKENS_PER_BLOCK

    def setUp(self) -> None:
        init_cuda_once()

    # Bytes per sparse buffer. A pool holds buffers of one size, so giving two roles a
    # different size is how a test puts them in a pool of their own.
    SPARSE_BYTES = 4096

    @classmethod
    def _manager(
        cls,
        roles: tuple[str, ...] = ("key", "value"),
        sizes: dict[str, int] | None = None,
        sparse_max_in_flight_tokens: int = 1,
    ) -> KVCacheManager:
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=cls.TOKENS_PER_BLOCK,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                # Bound the sparse host pool to avoid pinning the ~1 GiB default per manager.
                host_sparse_pool_quota=16 << 20,
                # The cache arena is reserved up front, so a sparse deployment must say
                # how many requests run together.
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 4)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig(
                                role,
                                (sizes or {}).get(role, cls.SPARSE_BYTES),
                                is_sparse=True,
                            )
                            for role in roles
                        ]
                        + [
                            # A pool group sizes its slots from its device-backed pools, so a
                            # sparse layer carries one -- the shape a model uses anyway.
                            BufferConfig("index", 256)
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=cls.SELECTED,
                            max_cached_units=cls.CACHED_UNITS,
                            unit_tokens=cls.TOKENS_PER_BLOCK,
                        ),
                    )
                ],
                sparse_max_in_flight_tokens=sparse_max_in_flight_tokens,
            )
        )

    @staticmethod
    def _buffers(roles: tuple[str, ...]) -> list[BufferId]:
        return [BufferId(0, role) for role in roles]

    def _torch(self):
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")
        return torch

    @contextlib.contextmanager
    def _fixture(
        self,
        roles: tuple[str, ...] = ("key", "value"),
        rows: int = 2,
        blocks: int = 4,
        sizes: dict[str, int] | None = None,
        history_blocks: int = 2,
        sparse_max_in_flight_tokens: int = 1,
    ):
        """A resumed member in row 0 of a two-row batch, with history to select from."""
        torch = self._torch()
        manager = self._manager(roles, sizes, sparse_max_in_flight_tokens)
        cache = None
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=rows,
                    max_blocks_per_seq=blocks,
                    index_tables=manager.sparse_index_table_specs(),
                )
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                # Whole blocks of history, so the ordinals below history_blocks are eligible.
                tokens = history_blocks * self.TOKENS_PER_BLOCK
                # Seeded before joining: a Batch only accepts a history its row already had
                # the capacity for, and this one is jumping straight past both.
                self.assertTrue(cache.resize(tokens, tokens))
                batch.add_kv_cache(cache)
                # resize() publishes, so the batch is already current here.
                self.assertEqual(batch.resize([tokens, None], [tokens, None]), [True, False])
                yield torch, manager, batch, cache, handle
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def _out(self, torch, rows: int, num_buffers: int, width: int | None = None):
        """Out is compact: one index per selection slot, not per unit ordinal."""
        return torch.full(
            (rows, num_buffers, self.SELECTED if width is None else width),
            12345,
            dtype=torch.int32,
            device="cuda",
        )

    def test_every_selection_slot_is_written(self):
        """A stale index must never survive, so padded slots and free rows take the sentinel."""
        roles = ("key", "value")
        with self._fixture(roles) as (torch, manager, batch, _cache, handle):
            selected = torch.tensor([[0, -1], [0, 1]], dtype=torch.int32, device="cuda")
            out = self._out(torch, 2, len(roles))
            batch.fetch_sparse_pages(self._buffers(roles), selected, out, handle)
            torch.cuda.synchronize()

            # Slot 0 carried a selection and resolved for both buffers of the member's row.
            self.assertTrue(bool((out[0, :, 0] != BAD_PAGE_INDEX).all()))
            # Slot 1 was padded, so it reads as absent rather than as the fill we started from.
            self.assertTrue(bool((out[0, :, 1] == BAD_PAGE_INDEX).all()))
            # Row 1 holds no reservation and reads as absent regardless of its selection.
            self.assertTrue(
                bool((out[1] == BAD_PAGE_INDEX).all()),
                "a free row selects nothing, however the caller filled its selection",
            )

    def test_mirrored_pools_resolve_a_selection_to_one_index(self):
        """Mirrored pools give a selection one index, so one slice of ``out`` serves both.

        K and V share a pool; their block scales share another. The two pools hold the same
        number of buffers, so a lease spans the same cells in each and a selection resolves
        to the same index in both. ``sparse_out_slots`` reports that as a shared slot, and
        the fetch then resolves it once.

        Checked on the *second* member, whose lease is not zero: ``cellsPerLease`` is the
        only term that differs between pools of unequal width, so at lease zero a wrongly
        shared slot would look identical to a right one.
        """
        roles = ("key", "value", "key_scale", "value_scale")
        sizes = {"key_scale": 512, "value_scale": 512}
        with self._fixture(roles, sizes=sizes) as (torch, manager, batch, _cache, handle):
            second = manager.create_kv_cache()
            try:
                self.assertTrue(second.resume(handle))
                tokens = 2 * self.TOKENS_PER_BLOCK
                self.assertTrue(second.resize(tokens, tokens))
                batch.add_kv_cache(second)
                self.assertEqual(batch.row_of(second), 1, "the second member takes row 1")
                self.assertEqual(batch.resize([tokens, tokens], [tokens, tokens]), [True, True])

                buffers = self._buffers(roles)
                self.assertEqual(batch.sparse_out_slots(buffers), [0, 1, 0, 1])

                selected = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device="cuda")
                out = self._out(torch, 2, len(roles))
                batch.fetch_sparse_pages(buffers, selected, out, handle)
                torch.cuda.synchronize()

                for row in (0, 1):
                    key, value = out[row, 0, :], out[row, 1, :]
                    self.assertTrue(
                        bool((key != BAD_PAGE_INDEX).all()), f"row {row} should resolve"
                    )
                    # The two buffers of a pool sit at consecutive slots, so they differ by
                    # a constant. Stated as a difference because the stride is the arena's
                    # business, not this test's.
                    deltas = (value - key).tolist()
                    self.assertEqual(len(set(deltas)), 1, f"row {row}: one stride, {deltas}")
                    self.assertNotEqual(deltas[0], 0, f"row {row}: key and value share a cell")

                # Different leases, or the geometry term the sharing turns on is multiplied
                # away and this proves nothing.
                self.assertNotEqual(out[0, 0, :].tolist(), out[1, 0, :].tolist())
                # Unmapped shared slices must not be rewritten by the scatter.
                self.assertTrue(
                    bool((out[:, 2:, :] == 12345).all()), "a shared slice was rewritten"
                )
            finally:
                if batch.row_of(second) is not None:
                    batch.remove_kv_cache(second)
                second.close()

    def test_a_scale_shared_by_two_buffers_keeps_its_own_slice(self):
        """Coinciding is the test, not pooling: an unmirrored pool gets a slice of its own.

        One scale serving both key and value is a pool of one buffer, so its entries do not
        line up with the key-and-value pool's and nothing may be shared with it.
        """
        roles = ("key", "value", "kv_scale")
        sizes = {"kv_scale": 512}
        with self._fixture(roles, sizes=sizes) as (torch, manager, batch, _cache, handle):
            buffers = self._buffers(roles)
            self.assertEqual(batch.sparse_out_slots(buffers), [0, 1, 2])

            selected = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32, device="cuda")
            out = self._out(torch, 2, len(roles))
            batch.fetch_sparse_pages(buffers, selected, out, handle)
            torch.cuda.synchronize()
            # Nothing is shared, so every entry is a slot some buffer maps to.
            self.assertTrue(bool((out[0, :, :] != BAD_PAGE_INDEX).all()))

    def test_the_hit_rate_counts_selected_units_and_nothing_else(self):
        """Hits and misses are selection entries naming real history, and only those.

        A padded entry is neither, which is why the pair cannot be derived on the host from
        the selection's width -- the padding is the model's and lives on the device.
        """
        roles = ("key",)
        with self._fixture(roles) as (torch, manager, batch, _cache, handle):
            self.assertEqual(batch.peek_hit_miss_counter(), (0, 0))
            buffers = self._buffers(roles)
            out = self._out(torch, 2, len(roles))

            # Row 0 selects two real units; row 1 holds no reservation and resolves nothing.
            both = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32, device="cuda")
            batch.fetch_sparse_pages(buffers, both, out, handle)
            torch.cuda.synchronize()
            self.assertEqual(batch.peek_hit_miss_counter(), (0, 2), "a cold cache misses both")

            # The same units are resident now, so the second fetch copies nothing.
            batch.fetch_sparse_pages(buffers, both, out, handle)
            torch.cuda.synchronize()
            self.assertEqual(batch.peek_hit_miss_counter(), (2, 2))

            # One real selection and one padded: the padding moves neither figure.
            padded = torch.tensor([[0, -1], [-1, -1]], dtype=torch.int32, device="cuda")
            batch.fetch_sparse_pages(buffers, padded, out, handle)
            torch.cuda.synchronize()
            self.assertEqual(batch.peek_hit_miss_counter(), (3, 2))

            batch.reset_hit_miss_counter()
            torch.cuda.synchronize()
            self.assertEqual(batch.peek_hit_miss_counter(), (0, 0))

    def test_a_write_back_leaves_the_hit_rate_alone(self):
        """The flush shares the copy kernel; its units moved are not cache misses."""
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")

        roles = ("key",)
        manager = self._manager(roles)
        cache = None
        batch = None
        try:
            lg_id = manager.get_layer_group_id(0)
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                # Unit 0 is eligible for a counted fetch. Unit 1 is still in flight.
                boundary = 2 * self.TOKENS_PER_BLOCK
                self.assertTrue(cache.resize(boundary, boundary - 1))
                batch.add_kv_cache(cache)
                batch.publish()

                buffers = self._buffers(roles)
                out = self._out(torch, 2, len(roles))
                selected = torch.tensor([[0, -1], [-1, -1]], dtype=torch.int32, device="cuda")
                batch.fetch_sparse_pages(buffers, selected, out, handle)
                torch.cuda.synchronize()
                self.assertIn(1, _introspection.sparse_cache_resident_ordinals(cache, lg_id))
                before = batch.peek_hit_miss_counter()
                self.assertEqual(before, (0, 1))

                batch.flush_sparse_units([boundary, 0])
                torch.cuda.synchronize()
                self.assertEqual(_introspection.sparse_flush_counts(cache, lg_id), [1])
                self.assertEqual(batch.peek_hit_miss_counter(), before)
                self.assertEqual(
                    list(batch.resize([boundary + 1, None], [boundary, None])),
                    [1, 0],
                )
        finally:
            try:
                if cache is not None:
                    if batch is not None and batch.row_of(cache) is not None:
                        batch.remove_kv_cache(cache)
                    cache.close()
            finally:
                manager.shutdown()

    def test_the_output_follows_the_selection_order(self):
        """Slot k of out and slot k of the selection describe the same unit, and hits reuse slots."""
        roles = ("key",)
        with self._fixture(roles) as (torch, manager, batch, cache, handle):
            lg_id = manager.get_layer_group_id(0)
            before = _introspection.sparse_cache_resident_ordinals(cache, lg_id)
            self.assertNotIn(0, before, "nothing is cached before the first fetch")
            self.assertNotIn(1, before)

            forward = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32, device="cuda")
            first = self._out(torch, 2, len(roles))
            batch.fetch_sparse_pages(self._buffers(roles), forward, first, handle)

            # The same two units, named in the other order: the indices must follow.
            reverse = torch.tensor([[1, 0], [-1, -1]], dtype=torch.int32, device="cuda")
            second = self._out(torch, 2, len(roles))
            batch.fetch_sparse_pages(self._buffers(roles), reverse, second, handle)
            torch.cuda.synchronize()

            idx0, idx1 = int(first[0, 0, 0]), int(first[0, 0, 1])
            self.assertNotIn(BAD_PAGE_INDEX, (idx0, idx1))
            self.assertNotIn(12345, (idx0, idx1))
            self.assertNotEqual(idx0, idx1)
            after = _introspection.sparse_cache_resident_ordinals(cache, lg_id)
            self.assertIn(0, after, "the selected units are resident afterwards")
            self.assertIn(1, after)
            base_cell = _introspection.sparse_cache_base_cell(cache, lg_id)
            self.assertEqual(idx0, base_cell + after.index(0))
            self.assertEqual(idx1, base_cell + after.index(1))
            self.assertEqual(idx0, int(second[0, 0, 1]))
            self.assertEqual(idx1, int(second[0, 0, 0]))

    def test_a_full_selection_at_the_cache_floor_leaves_the_in_flight_cells_alone(self) -> None:
        """A cache of exactly a selection beside the in-flight units serves both in full.

        Every in-flight unit holds a cell, which leaves a full-width selection only the
        other entries to resolve into. The second selection shares no unit with the first
        and comes a step later, so it replaces every history entry the first admitted; even
        then no index it reports may be a cell the model is writing.
        """
        roles = ("key", "value")
        units = list(range(2 * self.SELECTED))
        with self._fixture(
            roles,
            blocks=8,
            history_blocks=len(units),
            sparse_max_in_flight_tokens=self.IN_FLIGHT_TOKENS,
        ) as (torch, manager, batch, _cache, handle):
            buffers = self._buffers(roles)
            in_flight_units = manager.get_sparse_cache_max_in_flight_units(LayerId(0))
            self.assertEqual(
                self.CACHED_UNITS, self.SELECTED + in_flight_units, "the cache is not at its floor"
            )

            # Capacity the whole bound ahead of history, so every in-flight unit is present.
            history = len(units) * self.TOKENS_PER_BLOCK
            self.assertEqual(
                batch.resize([history + self.IN_FLIGHT_TOKENS, None], [history, None]),
                [True, False],
            )
            write_shape = (2, len(roles), in_flight_units)
            write = torch.full(write_shape, 12345, dtype=torch.int32, device="cuda")
            # The fill runs on torch's stream, which the Batch's stream does not follow.
            torch.cuda.synchronize()
            batch.prepare_sparse_write_indices(buffers, write, handle)
            torch.cuda.synchronize()
            held = write[0].tolist()
            for cells in held:
                # Cells of their own, and written, so the checks below cannot pass on the fill.
                self.assertNotIn(BAD_PAGE_INDEX, cells, f"a unit in flight has no cell: {held}")
                self.assertNotIn(12345, cells, f"a unit in flight was not reported: {held}")
                self.assertEqual(
                    len(set(cells)), in_flight_units, f"units in flight share a cell: {held}"
                )

            for selection in (units[: self.SELECTED], units[self.SELECTED :]):
                # The list of units to copy is reset by publish, so a selection that misses
                # in full takes a step of its own.
                batch.wait_published()
                batch.publish()
                selected = torch.tensor(
                    [selection, [-1] * self.SELECTED], dtype=torch.int32, device="cuda"
                )
                out = self._out(torch, 2, len(roles))
                again = torch.full(write_shape, 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.fetch_sparse_pages(buffers, selected, out, handle)
                batch.prepare_sparse_write_indices(buffers, again, handle)
                torch.cuda.synchronize()

                for cells, fetched in zip(held, out[0].tolist()):
                    self.assertNotIn(BAD_PAGE_INDEX, fetched, f"{selection} did not resolve")
                    self.assertEqual(
                        len(set(fetched)), self.SELECTED, f"{selection} shares a cell: {fetched}"
                    )
                    self.assertTrue(
                        set(fetched).isdisjoint(cells),
                        f"{selection} resolved onto an in-flight cell: {fetched} against {cells}",
                    )
                self.assertEqual(
                    again[0].tolist(), held, f"fetching {selection} moved an in-flight cell"
                )

    def test_buffers_must_be_one_whole_layer(self) -> None:
        roles = ("key", "value")
        with self._fixture(roles) as (torch, manager, batch, _cache, handle):
            selected = torch.tensor([[0, -1], [-1, -1]], dtype=torch.int32, device="cuda")
            # A subset would leave the buffers it omits stale while the metadata, which the
            # resolve updates for the whole layer, claimed they were resident.
            with self.assertRaises(RuntimeError):
                batch.fetch_sparse_pages(
                    [BufferId(0, "key")], selected, self._out(torch, 2, 1), handle
                )

    def test_fetch_argument_validation(self) -> None:
        """Reject mismatched output-buffer counts and selection rows independently."""
        roles = ("key", "value")
        with self._fixture(roles, rows=2) as (torch, manager, batch, _cache, handle):
            selected = torch.tensor([[0, -1], [-1, -1]], dtype=torch.int32, device="cuda")
            with self.subTest("buffer count"), self.assertRaises(ValueError):
                batch.fetch_sparse_pages(
                    self._buffers(roles), selected, self._out(torch, 2, 1), handle
                )
            with self.subTest("selection rows"), self.assertRaises(ValueError):
                too_many_rows = torch.full((4, self.SELECTED), -1, dtype=torch.int32, device="cuda")
                batch.fetch_sparse_pages(
                    self._buffers(roles), too_many_rows, self._out(torch, 4, len(roles)), handle
                )


class TestIndexTables(unittest.TestCase):
    """Which converted index tables a Batch builds, and which specs share one.

    A spec states what a kernel must address together. Two specs share a table when
    their converted entries coincide, which needs the same life cycle, the same page index
    scale, and the same offsets -- the condition a quantised layer's data and block scales
    satisfy because their pool group mirrors their slots.
    """

    def setUp(self) -> None:
        init_cuda_once()

    @staticmethod
    def _manager(*, roles: tuple[str, ...], layers: int = 2) -> KVCacheManager:
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=32,
                cache_tiers=[GpuCacheTierConfig(quota=8 << 20)],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(layer),
                        buffers=[BufferConfig(role=role, size=1024) for role in roles],
                    )
                    for layer in range(layers)
                ],
                constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=32, history_length=0)])],
            )
        )

    @staticmethod
    def _batch(manager, specs, max_batch_size=1):
        return Batch(
            manager,
            NULL_STREAM,
            max_batch_size=max_batch_size,
            max_blocks_per_seq=4,
            index_tables=specs,
        )

    def test_a_rows_entries_sit_together(self):
        """A row holds its entries side by side, rather than one plane per entry.

        The shape an attention kernel takes a key and value page list in: XQA's
        kvCachePageList is [batchSize][beamWidth][2][maxNbPagesPerSeq]. A single-row
        batch cannot tell the two layouts apart, so this one has several.
        """
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to read the view")
        manager = self._manager(roles=("key", "value"))
        try:
            self.assertEqual(self._batch(manager, []).num_index_tables, 0)
            spec = IndexTableSpec([BufferId(0, "key"), BufferId(0, "value")])
            batch = self._batch(manager, [spec], max_batch_size=3)
            self.assertEqual(batch.num_index_tables, 1)
            view = torch.from_dlpack(batch.converted_index_table(0))
            self.assertEqual(tuple(view.shape), (3, 2, 4))
            # One row spans every entry; one entry spans one row of blocks.
            self.assertEqual(view.stride(), (2 * 4, 4, 1))
            self.assertEqual(view.dtype, torch.int32)
            self.assertTrue(view.is_cuda)
            self.assertEqual(_introspection.batch_index_table_slot(batch, 0, "key"), (0, 0))
            self.assertEqual(_introspection.batch_index_table_slot(batch, 0, "value"), (0, 1))
            self.assertEqual(
                _introspection.batch_index_table_base(batch, 0, "key"),
                _introspection.batch_index_table_base(batch, 0, "value"),
            )
            with self.assertRaises(Exception):
                batch.converted_index_table(batch.num_index_tables)
        finally:
            manager.shutdown()

    def test_layers_of_one_life_cycle_share_a_table_under_shared(self):
        """SHARED is exactly this: entries that every layer of the group can read."""
        manager = self._manager(roles=("key",), layers=2)
        try:
            lg = manager.get_layer_group_id(0)
            specs = [IndexTableSpec([BufferId(layer, "key")]) for layer in range(2)]
            batch = self._batch(manager, specs)
            self.assertEqual(batch.index_mode(lg), PageIndexMode.SHARED)
            self.assertEqual(batch.num_index_tables, 1)
            self.assertEqual(
                _introspection.batch_index_table_slot(batch, 0, "key")[0],
                _introspection.batch_index_table_slot(batch, 1, "key")[0],
            )
            # Two specs merged onto it, one per layer.
            self.assertEqual(len(batch.index_table(0)), 2)
        finally:
            manager.shutdown()

    def test_per_layer_keeps_the_layers_apart(self):
        """However alike the entries look, a PER_LAYER table serves one layer."""
        manager = self._manager(roles=("key",), layers=2)
        try:
            specs = [IndexTableSpec([BufferId(layer, "key")]) for layer in range(2)]
            batch = Batch(
                manager,
                NULL_STREAM,
                max_batch_size=1,
                max_blocks_per_seq=4,
                mode=PageIndexMode.PER_LAYER,
                index_tables=specs,
            )
            self.assertEqual(batch.num_index_tables, 2)
            self.assertNotEqual(
                _introspection.batch_index_table_slot(batch, 0, "key")[0],
                _introspection.batch_index_table_slot(batch, 1, "key")[0],
            )
        finally:
            manager.shutdown()

    @staticmethod
    def _quantised_manager(*, paired_scales: bool) -> KVCacheManager:
        """One layer whose data and block-scale buffers land in separate pools.

        Pools group buffers of equal size, and a pool's scale is how many buffers it
        coalesces. So two same-size scale buffers give scale 2 like the data pair, while a
        lone one gives scale 1.
        """
        scale_roles = ["k_scale", "v_scale"] if paired_scales else ["k_scale"]
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=32,
                cache_tiers=[GpuCacheTierConfig(quota=8 << 20)],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(0),
                        buffers=[BufferConfig(role=role, size=1024) for role in ("key", "value")]
                        + [BufferConfig(role=role, size=256) for role in scale_roles],
                    )
                ],
                constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=32, history_length=0)])],
            )
        )

    def test_data_and_block_scales_share_a_table_when_their_scales_match(self):
        """The quantised case the merge rule exists for.

        Both pools coalesce two buffers and the pool group mirrors their slots, so the
        converted entries coincide and one table serves both -- through different bases.
        """
        manager = self._quantised_manager(paired_scales=True)
        try:
            self.assertEqual(
                manager.get_page_index_scale(0, "key"), manager.get_page_index_scale(0, "k_scale")
            )
            data = IndexTableSpec([BufferId(0, "key"), BufferId(0, "value")])
            scales = IndexTableSpec([BufferId(0, "k_scale"), BufferId(0, "v_scale")])
            batch = self._batch(manager, [data, scales])

            self.assertEqual(batch.num_index_tables, 1)
            self.assertEqual(len(batch.index_table(0)), 2)
            table = batch.index_table_id(data)
            self.assertEqual(table, batch.index_table_id(scales), "mirrored specs are one table")
            for entry, role in enumerate(("key", "value")):
                self.assertEqual(
                    _introspection.batch_index_table_slot(batch, 0, role), (table, entry)
                )
            for entry, role in enumerate(("k_scale", "v_scale")):
                self.assertEqual(
                    _introspection.batch_index_table_slot(batch, 0, role), (table, entry)
                )

            data_base, data_stride = batch.pool_spec_for(data)
            scale_base, scale_stride = batch.pool_spec_for(scales)
            self.assertNotEqual(data_base, scale_base, "one base would read one pool twice")
            self.assertNotEqual(data_stride, scale_stride)
            for spec, base in ((data, data_base), (scales, scale_base)):
                for buffer in spec.buffers:
                    self.assertEqual(
                        _introspection.batch_index_table_base(batch, buffer.layer_id, buffer.role),
                        base,
                        "every buffer of a spec is reached through the spec's own base",
                    )

            unknown = IndexTableSpec([BufferId(0, "key")])
            with self.assertRaises(IndexError):
                batch.pool_spec_for(unknown)
            with self.assertRaises(IndexError):
                batch.index_table_id(unknown)
        finally:
            manager.shutdown()

    def test_a_buffer_and_its_spec_reach_the_same_table_memory(self):
        """The two queries differ only in whether the caller still has to slice.

        A buffer's table is the one its spec names, so the pointer is the same and the
        entry is the whole of the difference -- which is what lets a caller hold specs and
        never ask about a buffer.
        """
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to read the view")
        # Unpaired, so the scale keeps a table of its own: with one table every buffer
        # would reach the right memory by having nowhere else to go.
        manager = self._quantised_manager(paired_scales=False)
        try:
            data = IndexTableSpec([BufferId(0, "key"), BufferId(0, "value")])
            scale = IndexTableSpec([BufferId(0, "k_scale")])
            batch = self._batch(manager, [data, scale])
            self.assertEqual(batch.num_index_tables, 2, "the two specs must not have merged")

            for spec, roles in ((data, ("key", "value")), (scale, ("k_scale",))):
                owned = torch.from_dlpack(batch.converted_index_table(batch.index_table_id(spec)))
                other = next(s for s in (data, scale) if s is not spec)
                disowned = torch.from_dlpack(
                    batch.converted_index_table(batch.index_table_id(other))
                )
                self.assertNotEqual(owned.data_ptr(), disowned.data_ptr())
                for entry, role in enumerate(roles):
                    table, slot = _introspection.batch_index_table_slot(batch, 0, role)
                    from_buffer = torch.from_dlpack(batch.converted_index_table(table))
                    self.assertEqual(from_buffer.data_ptr(), owned.data_ptr(), role)
                    self.assertEqual(slot, entry, role)
                    self.assertEqual(
                        from_buffer[:, slot, :].data_ptr(),
                        owned.data_ptr() + slot * owned.stride(1) * owned.element_size(),
                        role,
                    )
        finally:
            manager.shutdown()

    def test_an_unrequested_buffer_has_no_slot(self) -> None:
        manager = self._manager(roles=("key", "value"))
        try:
            batch = self._batch(manager, [IndexTableSpec([BufferId(0, "key")])])
            with self.assertRaisesRegex(RuntimeError, "no index table spec"):
                _introspection.batch_index_table_slot(batch, 0, "value")
        finally:
            manager.shutdown()

    def test_specs_may_not_overlap(self):
        """A buffer belongs to one spec; a subset is read by slicing, not by declaring it.

        Both orders are refused, so this is a property of the pair rather than of
        whichever spec happened to be built first.
        """
        manager = self._quantised_manager(paired_scales=True)
        try:
            both = IndexTableSpec([BufferId(0, "key"), BufferId(0, "value")])
            lone = IndexTableSpec([BufferId(0, "key")])
            for order in ([both, lone], [lone, both]):
                with self.assertRaises(RuntimeError) as caught:
                    self._batch(manager, order)
                self.assertIn("may not overlap", str(caught.exception))
        finally:
            manager.shutdown()

    def test_a_spec_spanning_scales_is_refused(self):
        """A spec whose buffers disagree on scale cannot be served by one table.

        Scale sets the entry stride, so buffers with different scales have different
        converted indices for the same slot.
        """
        manager = self._quantised_manager(paired_scales=False)
        try:
            data_scale = manager.get_page_index_scale(0, "key")
            lone_scale = manager.get_page_index_scale(0, "k_scale")
            self.assertNotEqual(data_scale, lone_scale, "config does not produce differing scales")
            with self.assertRaises(Exception) as caught:
                self._batch(manager, [IndexTableSpec([BufferId(0, "key"), BufferId(0, "k_scale")])])
            self.assertIn("scales", str(caught.exception))
        finally:
            manager.shutdown()

    def test_a_spec_spanning_life_cycles_is_refused(self):
        """Different life cycles number their slots separately, so the entries cannot agree."""
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=32,
                cache_tiers=[GpuCacheTierConfig(quota=8 << 20)],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(0),
                        buffers=[BufferConfig(role="key", size=1024)],
                        sliding_window_size=32,
                        num_sink_tokens=0,
                    ),
                    AttentionLayerConfig(
                        layer_id=LayerId(1),
                        buffers=[BufferConfig(role="key", size=1024)],
                        sliding_window_size=None,
                    ),
                ],
                constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=32, history_length=0)])],
            )
        )
        try:
            self.assertNotEqual(manager.get_layer_group_id(0), manager.get_layer_group_id(1))
            with self.assertRaises(Exception) as caught:
                self._batch(manager, [IndexTableSpec([BufferId(0, "key"), BufferId(1, "key")])])
            self.assertIn("life cycles", str(caught.exception))
        finally:
            manager.shutdown()

    def _assert_converted_matches_reference(
        self, manager, batch, cache, roles, mode, scratch=None, layer=0
    ):
        """Rebuild the concat table from PageIndexConverter and compare entry for entry.

        The reference gives each buffer its own table and puts the per-role offset in that
        table's base. A concat spec shares one base across its buffers, so it must carry
        the offset in the entry instead:

            expected[i] = reference[i] + (role_base[i] - spec_base) / stride

        Under SHARED that difference is the K-to-V gap; under PER_LAYER both bases are the
        pool group's, so it is zero and the reference's own layer_offset already separates
        the roles. Either way the reference supplies the arithmetic, so this tests the
        conversion rather than restating it.
        """
        lg = manager.get_layer_group_id(0)
        raw = [int(x) for x in cache.get_base_page_indices(lg)]
        self.assertTrue(any(x != BAD_PAGE_INDEX for x in raw), "no blocks to convert")

        converted = _introspection.batch_index_table(batch, 0)
        rows, blocks = batch.max_batch_size, batch.max_blocks_per_seq
        self.assertEqual(len(converted), len(roles) * rows * blocks)

        for entry, role in enumerate(roles):
            stride = manager.get_page_stride(layer, role)
            shift = (
                manager.get_mem_pool_base_address(layer, role, mode)
                - _introspection.batch_index_table_base(batch, layer, role)
            ) // stride
            reference = list(
                manager.get_page_index_converter(layer, role)(
                    raw[:blocks],
                    mode,
                    scratch.range if scratch else None,
                    scratch.slot_ids if scratch else [],
                )
            )
            want = [x if x == BAD_PAGE_INDEX else x + shift for x in reference]
            # Row-major in the entries: a row carries every entry before the next row
            # starts, which is what puts a spec's key and value planes side by side.
            base = (0 * len(roles) + entry) * blocks
            got = converted[base : base + blocks]
            self.assertEqual(got, want, f"entry {entry} ({role})")

    @contextlib.contextmanager
    def _published(self, manager, mode):
        """A one-member batch whose {key, value} spec has been converted once."""
        spec = IndexTableSpec([BufferId(0, "key"), BufferId(0, "value")])
        cache = None
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=4,
                    mode=mode,
                    index_tables=[spec],
                )
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                tokens = 2 * 32
                # Seeded before joining: the Batch only accepts a history its row already
                # had the capacity for.
                self.assertTrue(cache.resize(tokens, tokens))
                batch.add_kv_cache(cache)
                batch.resize([tokens], [tokens])
                yield batch, cache
        finally:
            if cache is not None:
                if batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()

    def test_shared_entries_match_the_reference_converter(self):
        manager = self._manager(roles=("key", "value"), layers=1)
        try:
            with self._published(manager, PageIndexMode.SHARED) as (batch, cache):
                self._assert_converted_matches_reference(
                    manager, batch, cache, ("key", "value"), PageIndexMode.SHARED
                )
        finally:
            manager.shutdown()

    def test_per_layer_entries_match_the_reference_converter(self):
        """A separate case because the base differs between the modes.

        The pool group's base here, carrying no per-layer offset, against the spec's
        first buffer under SHARED, which carries one. Same formula, different entries.
        """
        manager = self._manager(roles=("key", "value"), layers=1)
        try:
            with self._published(manager, PageIndexMode.PER_LAYER) as (batch, cache):
                self._assert_converted_matches_reference(
                    manager, batch, cache, ("key", "value"), PageIndexMode.PER_LAYER
                )
        finally:
            manager.shutdown()

    def test_scratch_staging_covers_the_layer_taking_the_most_sub_pages(self):
        """A life cycle whose layers put unequal buffer counts in one pool.

        The slots a request takes come from the life cycle's widest sub-pages-per-slot
        ratio, so the staging has to be sized by that same ratio. Sizing it from whichever
        buffer an index table happens to name first under-counts whenever that buffer's
        layer is not the widest, and the request then holds more slots than its row has.
        """
        window, tpb, prompt_len = 128, 32, 1024
        # Layer 0 puts four buffers in the pool, layers 1-3 put two. Same size, so one
        # pool; same window, so one life cycle.
        layers = [
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[
                    BufferConfig(role=DataRole(role), size=8192)
                    for role in ("key", "value", "key2", "value2")
                ],
                sliding_window_size=window,
                num_sink_tokens=0,
            )
        ] + [
            AttentionLayerConfig(
                layer_id=LayerId(i),
                buffers=[
                    BufferConfig(role=DataRole("key"), size=8192),
                    BufferConfig(role=DataRole("value"), size=8192),
                ],
                sliding_window_size=window,
                num_sink_tokens=0,
            )
            for i in range(1, 4)
        ]
        cfg = KVCacheManagerConfig(
            tokens_per_block=tpb,
            cache_tiers=[GpuCacheTierConfig(quota=64 << 20)],
            layers=layers,
            swa_scratch_reuse=SwaScratchReuseConfig(max_rewind_len=0),
        )
        manager = KVCacheManager(cfg)
        cache = None
        batch = None
        try:
            lg = manager.get_layer_group_id(0)
            max_blocks = div_up(prompt_len, tpb)

            # The premise: the widest layer takes strictly more sub-pages per slot than a
            # two-buffer one, so the two sizings genuinely differ.
            widest = manager.get_page_index_converter(0, "key")
            narrow = manager.get_page_index_converter(1, "key")
            self.assertEqual(widest.scale, narrow.scale, "expected one pool for the group")
            self.assertGreater(
                widest.scratch_pages_per_block,
                narrow.scratch_pages_per_block,
                "config is uniform, so it cannot distinguish the two sizings",
            )

            # A table naming only a narrow layer's buffers must still stage the widest
            # layer's slots, because the request takes them for the whole life cycle.
            spec = IndexTableSpec([BufferId(1, "key"), BufferId(1, "value")])
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    index_tables=[spec],
                    max_batch_size=1,
                    max_blocks_per_seq=max_blocks,
                    mode=PageIndexMode.PER_LAYER,
                )
                cache = manager.create_kv_cache(None, [TokenId(i) for i in range(prompt_len)])
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                # Taking the slots is what overruns a row sized from the narrow buffer.
                self.assertTrue(cache.resize(prompt_len))
                self.assertTrue(cache.has_scratch_slots, "config produced no scratch")

                slots = cache.get_scratch_slots(lg)
                self.assertLessEqual(
                    len(slots),
                    manager.max_scratch_slots(max_blocks),
                    "the request holds more scratch slots than the manager sizes for",
                )
                batch.wait_published()
                batch.publish()
                batch.wait_published()
        finally:
            if batch is not None and cache is not None and batch.row_of(cache) is not None:
                batch.remove_kv_cache(cache)
            if cache is not None:
                cache.close()
            manager.shutdown()

    @parameterized.expand([(0,), (32,)])
    def test_scratch_blocks_match_the_reference_converter(self, reserve: int):
        """The substituting path, against PageIndexConverter given the same scratch range.

        A scratch block's slot comes from the spec rather than the page table, and the
        layer's offset wraps inside the shared slot instead of being added to it. Both are
        easy to transcribe wrongly, and neither shows up on a config without scratch, so
        this drives a real scratch range and defers the arithmetic to the reference. A
        ``reserve`` first gives blocks regular pages that the chunk's scratch range then covers.
        """
        num_layers, window, tpb, prompt_len = 4, 128, 32, 1024
        cfg = KVCacheManagerConfig(
            tokens_per_block=tpb,
            cache_tiers=[GpuCacheTierConfig(quota=64 << 20)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(i),
                    buffers=[
                        BufferConfig(role=DataRole("key"), size=8192),
                        BufferConfig(role=DataRole("value"), size=8192),
                    ],
                    sliding_window_size=window,
                    num_sink_tokens=0,
                )
                for i in range(num_layers)
            ],
            swa_scratch_reuse=SwaScratchReuseConfig(max_rewind_len=reserve),
        )
        manager = KVCacheManager(cfg)
        cache = None
        batch = None
        try:
            lg = manager.get_layer_group_id(0)
            # Scratch makes the layers stop sharing one table, so PER_LAYER is required.
            self.assertIsNone(manager.supports_index_mode(PageIndexMode.SHARED, lg))

            # The last layer, because its sub-page offsets are the largest: the wrap only
            # bites when total % scale + offset reaches scale, which layer zero's offsets
            # of {0, 1} never do.
            layer = num_layers - 1
            converter = manager.get_page_index_converter(layer, "value")
            scale, spb = converter.scale, converter.scratch_pages_per_block
            self.assertTrue(
                any((block * spb) % scale + converter.layer_offset >= scale for block in range(32)),
                "config never wraps the layer offset, so the scratch path is only half tested",
            )

            spec = IndexTableSpec([BufferId(layer, "key"), BufferId(layer, "value")])
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=div_up(prompt_len, tpb),
                    mode=PageIndexMode.PER_LAYER,
                    index_tables=[spec],
                )
                cache = manager.create_kv_cache(None, [TokenId(i) for i in range(prompt_len)])
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                if reserve:
                    self.assertTrue(cache.resize(reserve))
                self.assertTrue(cache.resize(prompt_len))
                self.assertTrue(cache.has_scratch_slots, "config produced no scratch")

                scratch = _scratch_desc(cache, lg)
                self.assertIsNotNone(scratch)
                self.assertGreater(scratch.range.end - scratch.range.beg, 0)
                if reserve:
                    raw = [int(x) for x in cache.get_base_page_indices(lg)]
                    self.assertTrue(
                        any(
                            raw[block] != BAD_PAGE_INDEX
                            for block in range(scratch.range.beg, scratch.range.end)
                        ),
                        "the reservation left no regular page inside the scratch range",
                    )

                batch.wait_published()
                batch.publish()
                self._assert_converted_matches_reference(
                    manager,
                    batch,
                    cache,
                    ("key", "value"),
                    PageIndexMode.PER_LAYER,
                    scratch=scratch,
                    layer=layer,
                )
        finally:
            if cache is not None:
                if batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_a_named_shared_serves_a_member_that_keeps_the_claim(self):
        """The case the escape hatch exists for: manager undecided, member clear.

        The manager answers for every request this sliding life cycle could carry, so it
        will not promise SHARED. A member whose capacity never reaches the window holds
        nothing stale, so it takes no scratch and says so itself -- and the batch that
        named SHARED publishes it against one table for all four layers.
        """
        num_layers, window, tpb = 4, 128, 32
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=tpb,
                cache_tiers=[GpuCacheTierConfig(quota=64 << 20)],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(i),
                        buffers=[BufferConfig(role=DataRole("key"), size=8192)],
                        sliding_window_size=window,
                        num_sink_tokens=0,
                    )
                    for i in range(num_layers)
                ],
                swa_scratch_reuse=SwaScratchReuseConfig(max_rewind_len=0),
            )
        )
        cache = None
        batch = None
        try:
            lg = manager.get_layer_group_id(0)
            # The manager will not promise it...
            self.assertIsNone(manager.supports_index_mode(PageIndexMode.SHARED, lg))
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=4,
                    mode=PageIndexMode.SHARED,
                    index_tables=[IndexTableSpec([BufferId(0, "key")])],
                )
                # One table for the life cycle, not one per layer: the saving being claimed.
                self.assertEqual(batch.num_index_tables, 1)

                tokens = tpb  # One block, far short of the window, so nothing goes stale.
                cache = manager.create_kv_cache(None, [TokenId(i) for i in range(tokens)])
                self.assertTrue(cache.resume(handle))
                self.assertTrue(cache.resize(tokens))
                # ...but the member itself does, which is what makes the claim true.
                self.assertFalse(cache.has_scratch_slots)
                self.assertTrue(cache.supports_index_mode(PageIndexMode.SHARED, lg))

                batch.add_kv_cache(cache)
                batch.publish()
                batch.wait_published()
                # Published, and every layer still reads the one table.
                self.assertEqual(batch.index_mode(lg), PageIndexMode.SHARED)
                self.assertEqual(batch.num_index_tables, 1)
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_a_named_shared_is_held_to_its_claim_at_publish(self):
        """Naming SHARED asserts no member holds scratch; publish is what enforces it.

        Construction lets the claim stand because configuration cannot settle it -- the
        manager answers for every request the life cycle could carry. So the batch admits
        a member that does hold scratch, and the publish that would hand its layers one
        table for indices that differ between them refuses instead.
        """
        num_layers, window, tpb, prompt_len = 4, 128, 32, 1024
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=tpb,
                cache_tiers=[GpuCacheTierConfig(quota=64 << 20)],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(i),
                        buffers=[BufferConfig(role=DataRole("key"), size=8192)],
                        sliding_window_size=window,
                        num_sink_tokens=0,
                    )
                    for i in range(num_layers)
                ],
                swa_scratch_reuse=SwaScratchReuseConfig(max_rewind_len=0),
            )
        )
        cache = None
        batch = None
        try:
            lg = manager.get_layer_group_id(0)
            self.assertIsNone(manager.supports_index_mode(PageIndexMode.SHARED, lg))
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                # Named, so construction allows what the manager would not derive.
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=div_up(prompt_len, tpb),
                    mode=PageIndexMode.SHARED,
                    index_tables=[IndexTableSpec([BufferId(0, "key")])],
                )
                self.assertEqual(batch.index_mode(lg), PageIndexMode.SHARED)

                # A prefill-sized grow is what takes scratch slots, so this member breaks
                # the claim the batch was built on.
                cache = manager.create_kv_cache(None, [TokenId(i) for i in range(prompt_len)])
                self.assertTrue(cache.resume(handle))
                self.assertTrue(cache.resize(prompt_len))
                self.assertTrue(cache.has_scratch_slots, "config produced no scratch")

                # Seating is outside the assertion: the claim is that the batch takes the
                # member and publish() is what refuses it, which a block covering both
                # would not tell apart.
                batch.add_kv_cache(cache)
                with self.assertRaises(RuntimeError) as caught:
                    batch.publish()
                self.assertIn("SHARED life cycle", str(caught.exception))
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()


class TestIndexMode(unittest.TestCase):
    """Which page index mode a life cycle gets, and why it is a per-life-cycle question.

    Only scratch-slot substitution can make one layer's converted indices differ from
    another's in the same life cycle. A life cycle with no sliding window yields an empty
    scratch range whatever the watermarks, so no request can hold scratch slots there and
    SHARED is always available -- even with scratch reuse enabled for the manager.
    """

    #: Layer 0 slides and so may hold scratch; layer 1 does not and so never can.
    WINDOWED_LAYER = 0
    PLAIN_LAYER = 1

    def setUp(self) -> None:
        init_cuda_once()

    @staticmethod
    def _manager(*, scratch_reuse: bool) -> KVCacheManager:
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=32,
                cache_tiers=[GpuCacheTierConfig(quota=4 << 20)],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(0),
                        buffers=[BufferConfig(role=Role.KEY, size=1024)],
                        sliding_window_size=32,
                        num_sink_tokens=0,
                    ),
                    AttentionLayerConfig(
                        layer_id=LayerId(1),
                        buffers=[BufferConfig(role=Role.KEY, size=1024)],
                        sliding_window_size=None,
                    ),
                ],
                constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=32, history_length=0)])],
                swa_scratch_reuse=(SwaScratchReuseConfig() if scratch_reuse else None),
            )
        )

    def test_a_life_cycle_without_a_window_keeps_shared_under_scratch_reuse(self):
        """Per life cycle: only the sliding group pays for PER_LAYER under scratch reuse."""
        manager = self._manager(scratch_reuse=True)
        try:
            windowed = manager.get_layer_group_id(self.WINDOWED_LAYER)
            plain = manager.get_layer_group_id(self.PLAIN_LAYER)
            self.assertNotEqual(windowed, plain)

            self.assertIsNone(manager.supports_index_mode(PageIndexMode.SHARED, windowed))
            self.assertTrue(manager.supports_index_mode(PageIndexMode.SHARED, plain))
            self.assertTrue(manager.supports_index_mode(PageIndexMode.PER_LAYER, windowed))

            batch = Batch(
                manager,
                NULL_STREAM,
                index_tables=[IndexTableSpec([BufferId(self.WINDOWED_LAYER, Role.KEY)])],
                max_batch_size=1,
                max_blocks_per_seq=4,
            )
            self.assertEqual(batch.index_mode(windowed), PageIndexMode.PER_LAYER)
            self.assertEqual(batch.index_mode(plain), PageIndexMode.SHARED)
        finally:
            manager.shutdown()

    def test_an_explicit_mode_overrides_every_life_cycle(self):
        manager = self._manager(scratch_reuse=False)
        try:
            batch = Batch(
                manager,
                NULL_STREAM,
                index_tables=[],
                max_batch_size=1,
                max_blocks_per_seq=4,
                mode=PageIndexMode.PER_LAYER,
            )
            for layer in (self.WINDOWED_LAYER, self.PLAIN_LAYER):
                lg = manager.get_layer_group_id(layer)
                # SHARED was available and still not taken.
                self.assertTrue(manager.supports_index_mode(PageIndexMode.SHARED, lg))
                self.assertEqual(batch.index_mode(lg), PageIndexMode.PER_LAYER)
        finally:
            manager.shutdown()


class TestBatchPageTable(unittest.TestCase):
    """The Batch's own host page-index staging: who writes it, and what publish does with it.

    A member writes its indices into the Batch's row and nowhere else, which is what keeps
    one buffer with one writer and a binding that survives the whole decode. A consumer
    needing the same numbers reads coalesced_page_table() rather than keeping a buffer of its
    own.
    """

    ROWS = 2
    BLOCKS = 4
    GROUPS = 1

    def setUp(self) -> None:
        init_cuda_once()

    def _torch(self):
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to read the staging as an array")
        return torch

    @contextlib.contextmanager
    def _fixture(self):
        """A manager and a Batch staging its own page indices."""
        torch = self._torch()
        manager = TestSparseFetch._manager(("key",))
        try:
            # The stream belongs to the fixture because the Batch takes it at construction:
            # a member joins the stream it was built for, so one cannot outlive the other.
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=self.ROWS,
                    max_blocks_per_seq=self.BLOCKS,
                    index_tables=manager.sparse_index_table_specs(),
                )
                yield torch, manager, batch, handle
        finally:
            manager.shutdown()

    def _row(self, torch, batch, manager, row: int, group: int = 0):
        lg = manager.get_layer_group_id(group)
        host = torch.from_dlpack(batch.coalesced_page_table(lg))
        return host[row].tolist()

    @contextlib.contextmanager
    def _member(self, manager, batch, row: int, handle):
        """A resumed cache seated in `row`, with two whole blocks of history."""
        cache = manager.create_kv_cache()
        try:
            self.assertTrue(cache.resume(handle))
            tokens = 2 * TestSparseFetch.TOKENS_PER_BLOCK
            # Seeded before joining: the Batch only accepts a history its row already had
            # the capacity for.
            self.assertTrue(cache.resize(tokens, tokens))
            batch.add_kv_cache(cache, row)
            sizes = [None] * self.ROWS
            sizes[row] = tokens
            batch.resize(list(sizes), list(sizes))
            yield cache
        finally:
            if batch.row_of(cache) is not None:
                batch.remove_kv_cache(cache)
            cache.close()

    def test_the_host_view_is_what_publish_uploads(self):
        """A member writes into its own host row, and publish uploads that snapshot to device."""
        with self._fixture() as (torch, manager, batch, handle):
            lg = manager.get_layer_group_id(0)
            with self._member(manager, batch, 1, handle) as cache:
                expected = [int(x) for x in cache.get_base_page_indices(lg)][: self.BLOCKS]
                self.assertEqual(self._row(torch, batch, manager, 1), expected)
                self.assertNotEqual(expected[0], BAD_PAGE_INDEX)
                self.assertEqual(
                    self._row(torch, batch, manager, 0), [BAD_PAGE_INDEX] * self.BLOCKS
                )

                # _member's resize() already published; republishing needs the wait.
                batch.wait_published()
                batch.publish()
                torch.cuda.synchronize()
                table = _introspection.batch_page_table(batch, lg)
                self.assertEqual(len(table), self.ROWS * self.BLOCKS)
                self.assertEqual(table[self.BLOCKS : 2 * self.BLOCKS], expected)
                self.assertEqual(table[: self.BLOCKS], [BAD_PAGE_INDEX] * self.BLOCKS)

    def test_publishing_over_a_publish_in_flight_is_refused(self):
        """A wait here would be too late, so it is the caller's to make.

        Everything that writes the staged rows has to be separated from the copy reading
        them: the members' own mutations, and the watermarks and views publish() stages
        itself. Waiting inside publish() would cover only the second, and would do it while
        hiding that a member mutated before the call had already raced.

        The refusal comes before publish() stages anything, the eviction clock included: the
        copy in flight may still be reading the staged clock, and a refused step must not
        count, so the next accepted publish advances the clock by exactly one.
        """
        with self._fixture() as (torch, manager, batch, handle):
            with self._member(manager, batch, 0, handle):
                step_age, staged = _introspection.batch_sparse_clock(batch)
                # _member's resize() published and nobody has waited on it.
                with self.assertRaises(Exception) as caught:
                    batch.publish()
                self.assertIn("still reading the staged rows", str(caught.exception))
                self.assertEqual(_introspection.batch_sparse_clock(batch), (step_age, staged))

                batch.wait_published()
                batch.publish()
                self.assertEqual(
                    _introspection.batch_sparse_clock(batch), (step_age + 1, staged + 1)
                )

    def test_a_member_refuses_a_second_page_index_buffer(self):
        """Its indices live in the Batch's row, so a second buffer is refused.

        That buffer would take the writes with it and strand the row at whatever it held
        when the cache joined -- silently, which is the one outcome worth a hard failure.
        """
        with self._fixture() as (torch, manager, batch, handle):
            lg = manager.get_layer_group_id(0)
            with self._member(manager, batch, 0, handle) as cache:
                self.assertEqual(cache.batch_row, 0)
                spare = array.array("i", [BAD_PAGE_INDEX] * self.BLOCKS)
                with self.assertRaises(Exception) as caught:
                    cache.set_base_page_index_buf(DEFAULT_BEAM_INDEX, lg, memoryview(spare))
                self.assertIn("Batch member", str(caught.exception))

    def test_a_seated_member_cannot_suspend(self):
        """Unlocking pages writes through the binding, which is the Batch's row.

        Doing that while seated would write a row a publish may still be reading, so the
        member leaves first and the row is cleared by the removal.
        """
        with self._fixture() as (torch, manager, batch, handle):
            with self._member(manager, batch, 1, handle) as cache:
                with self.assertRaisesRegex(Exception, "remove it from the Batch first"):
                    cache.suspend()
                batch.remove_kv_cache(cache)
                self.assertEqual(cache.batch_row, None)
                self.assertEqual(
                    self._row(torch, batch, manager, 1), [BAD_PAGE_INDEX] * self.BLOCKS
                )
                cache.suspend()


class TestSelectionId(unittest.TestCase):
    """What a selection_id may name, which decides when two layers share a selection."""

    TOKENS_PER_BLOCK = 128

    @classmethod
    def _config(cls, ids: list[int | None], **overrides) -> KVCacheManagerConfig:
        """One sparse layer per entry of `ids`, each naming that selection or none."""

        def cache(layer: int, selection_id: int | None) -> SparseCacheConfig:
            return SparseCacheConfig(
                num_selected_blocks=overrides.get("num_selected_blocks", {}).get(layer, 2),
                max_cached_units=overrides.get("max_cached_units", {}).get(layer, 4),
                unit_tokens=overrides.get("unit_tokens", {}).get(layer, cls.TOKENS_PER_BLOCK),
                selection_id=selection_id,
                wide_probe=overrides.get("wide_probe", {}).get(layer, False),
            )

        return KVCacheManagerConfig(
            tokens_per_block=cls.TOKENS_PER_BLOCK,
            cache_tiers=[GpuCacheTierConfig(64 << 20)],
            constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 2)],
            layers=[
                AttentionLayerConfig(
                    LayerId(layer),
                    [
                        BufferConfig("key", 4096, is_sparse=True),
                        BufferConfig("index", 256),
                    ],
                    sparse_cache=cache(layer, selection_id),
                )
                for layer, selection_id in enumerate(ids)
            ],
        )

    def test_an_unset_id_defaults_to_the_layers_own(self):
        self.assertIsNone(
            SparseCacheConfig(
                num_selected_blocks=2, max_cached_units=4, unit_tokens=self.TOKENS_PER_BLOCK
            ).selection_id
        )
        named = SparseCacheConfig(
            num_selected_blocks=2,
            max_cached_units=4,
            unit_tokens=self.TOKENS_PER_BLOCK,
            selection_id=7,
        )
        self.assertEqual(named.selection_id, 7)
        self.assertEqual(deepcopy(named).selection_id, 7)

    def test_layers_may_share_one_selection(self):
        self._config([3, 3, None])

    def test_silence_is_never_shared(self):
        """Layer 1 names nothing, so it reads as selection 1; layer 0 may not take it."""
        with self.assertRaises(AssertionError) as caught:
            self._config([1, None])
        self.assertIn("names a layer that set none of its own", str(caught.exception))

    def test_sharers_must_agree_on_what_they_select(self):
        with self.assertRaisesRegex(AssertionError, "must agree on"):
            self._config([5, 5], max_cached_units={1: 8})
        with self.assertRaisesRegex(AssertionError, "must agree on"):
            self._config([5, 5], wide_probe={1: True})

    def test_a_layer_may_name_its_own_id(self):
        """Naming yourself is not sharing, so it collides with nothing."""
        self._config([0, None])


class TestSparseMultiQueryFetch(unittest.TestCase):
    """A request feeding a step several query tokens: one row, a selection per query.

    The cache sits at its floor throughout, one query's selection beside the units in
    flight, so every row here is wider than the cache has cells.
    """

    # Eight tokens to a page, so that eight cached units are whole pages at both unit sizes
    # used here and the arena holds exactly the cells the configuration names.
    TOKENS_PER_BLOCK = 8
    SELECTED = 6
    IN_FLIGHT_UNITS = 2
    CACHED_UNITS = SELECTED + IN_FLIGHT_UNITS
    HISTORY_BLOCKS = 6

    def setUp(self) -> None:
        init_cuda_once()

    @classmethod
    @contextlib.contextmanager
    def _fixture(cls, unit_tokens: int, queries: int):
        """A request in row 0 of a two-row Batch, with every in-flight unit present.

        Twelve units of history at the coarser unit size and more at the finer, so ordinals
        below twelve are selectable at both.
        """
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=cls.TOKENS_PER_BLOCK,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=256, history_length=0)] * 4)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [BufferConfig("key", 4096, is_sparse=True), BufferConfig("index", 256)],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=cls.SELECTED,
                            max_cached_units=cls.CACHED_UNITS,
                            unit_tokens=unit_tokens,
                        ),
                    )
                ],
                sparse_max_in_flight_tokens=cls.IN_FLIGHT_UNITS * unit_tokens,
                sparse_queries_per_request=queries,
            )
        )
        cache = None
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                cache = manager.create_kv_cache()
                assert cache.resume(handle)
                history = cls.HISTORY_BLOCKS * cls.TOKENS_PER_BLOCK
                assert cache.resize(history, history)
                batch.add_kv_cache(cache)
                assert batch.resize([history, None], [history, None]) == [True, False]
                # Capacity the whole bound ahead of history, so every in-flight unit holds
                # a cell and the selection has only the rest.
                capacity = history + cls.IN_FLIGHT_UNITS * unit_tokens
                assert batch.resize([capacity, None], [history, None]) == [True, False]
                yield torch, manager, batch, [BufferId(0, "key")], handle
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_overlapping_queries_resolve_in_a_cache_narrower_than_their_row(self):
        """Queries naming the same units share their cells, so the row fits the floor.

        Every position of the row is real, and the queries name one set of units between
        them, each starting at a different place. A cell per position would take the row's
        width; the cache has one query's selection beside the units in flight.

        The second row keeps four of the first row's units and names two new ones. Only the
        two units it dropped can give up a cell, so the new ones must land exactly there.
        """
        for unit_tokens, queries in itertools.product((1, 4), (2, 4)):
            with (
                self.subTest(unit_tokens=unit_tokens, queries=queries),
                self._fixture(unit_tokens, queries) as (torch, manager, batch, buffers, handle),
            ):
                width = queries * self.SELECTED
                self.assertEqual(
                    manager.get_sparse_cache_max_units(LayerId(0)),
                    self.CACHED_UNITS,
                    "the cache is not at its floor",
                )
                self.assertGreater(width, self.CACHED_UNITS, "the row fits a cell per position")

                write_shape = (2, len(buffers), self.IN_FLIGHT_UNITS)
                write = torch.full(write_shape, 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices(buffers, write, handle)
                torch.cuda.synchronize()
                held = write[0, 0].tolist()
                self.assertNotIn(
                    BAD_PAGE_INDEX, held, f"a unit in flight was given no cell: {held}"
                )

                cell_of: dict[int, int] = {}
                positions = missed = copies = 0
                for first in (0, 2):
                    # Query q names units first .. first + SELECTED - 1, starting q places in.
                    row = [
                        first + (q + i) % self.SELECTED
                        for q in range(queries)
                        for i in range(self.SELECTED)
                    ]
                    batch.wait_published()
                    batch.publish()
                    selected = torch.tensor([row, [-1] * width], dtype=torch.int32, device="cuda")
                    out = torch.full(
                        (2, len(buffers), width), 12345, dtype=torch.int32, device="cuda"
                    )
                    again = torch.full(write_shape, 12345, dtype=torch.int32, device="cuda")
                    torch.cuda.synchronize()
                    batch.fetch_sparse_pages(buffers, selected, out, handle)
                    batch.prepare_sparse_write_indices(buffers, again, handle)
                    torch.cuda.synchronize()

                    cells = out[0, 0].tolist()
                    self.assertNotIn(BAD_PAGE_INDEX, cells, f"{row} did not resolve: {cells}")
                    resolved = dict(zip(row, cells))
                    self.assertEqual(
                        [resolved[unit] for unit in row], cells, "a unit named twice read two cells"
                    )
                    self.assertEqual(
                        len(set(resolved.values())),
                        self.SELECTED,
                        f"two units share a cell: {resolved}",
                    )
                    self.assertTrue(
                        set(cells).isdisjoint(held), f"{row} resolved onto an in-flight cell"
                    )
                    self.assertEqual(
                        again[0, 0].tolist(), held, f"fetching {row} moved an in-flight cell"
                    )

                    kept = set(resolved) & set(cell_of)
                    self.assertEqual(
                        {unit: resolved[unit] for unit in kept},
                        {unit: cell_of[unit] for unit in kept},
                        "a unit the row still names moved",
                    )
                    if cell_of:
                        self.assertEqual(
                            {resolved[unit] for unit in set(resolved) - kept},
                            {cell_of[unit] for unit in set(cell_of) - kept},
                            "the new units did not take the cells of the dropped ones",
                        )

                    positions += width
                    # Every position naming a unit the cache did not hold is a miss, though the
                    # unit is copied once.
                    missed += sum(unit not in kept for unit in row)
                    copies += len(set(resolved) - kept)
                    cell_of = resolved
                    self.assertEqual(
                        batch.peek_hit_miss_counter(),
                        (positions - missed, missed),
                        "hits and misses count positions",
                    )
                    self.assertEqual(
                        batch.peek_copied_slices(),
                        copies,
                        "each distinct missing unit is copied once",
                    )

    def test_a_fetch_takes_the_configured_row_and_no_other_width(self):
        """The row is one selection for each configured query, whatever the caller holds."""
        for queries in (1, 2):
            with (
                self.subTest(queries=queries),
                self._fixture(1, queries) as (torch, _manager, batch, buffers, handle),
            ):
                for width in (self.SELECTED, 2 * self.SELECTED, 3 * self.SELECTED):
                    selected = torch.full((2, width), -1, dtype=torch.int32, device="cuda")
                    out = torch.full(
                        (2, len(buffers), width), 12345, dtype=torch.int32, device="cuda"
                    )
                    torch.cuda.synchronize()
                    if width == queries * self.SELECTED:
                        batch.fetch_sparse_pages(buffers, selected, out, handle)
                        continue
                    with self.assertRaisesRegex(
                        RuntimeError, "selectionWidth must be the configured row"
                    ):
                        batch.fetch_sparse_pages(buffers, selected, out, handle)
                torch.cuda.synchronize()

    def test_the_peak_use_is_a_rows_distinct_units_beside_the_units_in_flight(self):
        """A row has in use the units it names, once each, and the units in flight.

        Not its positions: every row here is twenty-four of them. The peak is what tells a
        cache narrower than the row how close the fetches so far have come to not fitting.
        """
        queries = 4
        width = queries * self.SELECTED
        layer = LayerId(0)
        with self._fixture(1, queries) as (torch, _manager, batch, buffers, handle):

            def fetch(*units: int) -> tuple[int, int]:
                """Fetch a row whose every query names `units`, and read the peak back."""
                row = [unit for _ in range(queries) for unit in units]
                row += [-1] * (width - len(row))
                batch.wait_published()
                batch.publish()
                selected = torch.tensor([row, [-1] * width], dtype=torch.int32, device="cuda")
                out = torch.full((2, len(buffers), width), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.fetch_sparse_pages(buffers, selected, out, handle)
                torch.cuda.synchronize()
                return batch.peek_sparse_cache_peak_use(layer)

            self.assertEqual(batch.peek_sparse_cache_peak_use(layer), (0, self.CACHED_UNITS))
            # Three units, each named by all four queries: twelve positions, three cells.
            in_use = 3 + self.IN_FLIGHT_UNITS
            self.assertEqual(fetch(0, 1, 2), (in_use, self.CACHED_UNITS))
            # The same units again, now resident: a hit takes no further cell.
            self.assertEqual(fetch(2, 1, 0), (in_use, self.CACHED_UNITS))
            # Six units fill the cache exactly: the widest row that fits.
            self.assertEqual(fetch(*range(self.SELECTED)), (self.CACHED_UNITS, self.CACHED_UNITS))

            batch.reset_sparse_cache_peak_use()
            torch.cuda.synchronize()
            self.assertEqual(batch.peek_sparse_cache_peak_use(layer), (0, self.CACHED_UNITS))
            # A peak is of the fetches since the reset, not of what the cache still holds:
            # the other five units stay resident, and this row names one.
            self.assertEqual(fetch(0), (1 + self.IN_FLIGHT_UNITS, self.CACHED_UNITS))

    def test_a_row_naming_more_units_than_the_cache_holds_stops_the_process(self):
        """Queries that share no unit need a cell per position, which the floor does not have.

        No assignment keeps every unit of such a row resident, so the resolve stops the
        device instead of returning an index nothing backs. That leaves the device unusable
        to the process, so the fetch runs in one of its own.
        """
        try:
            import torch  # noqa: F401
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import runpy, sys; runpy.run_path(sys.argv[1])['_fetch_a_row_that_does_not_fit']()",
                os.path.abspath(__file__),
            ],
            env=_env_outside_the_mpi_job(),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        output = result.stdout + result.stderr
        self.assertRegex(result.stdout, rf"(?s){_FETCH_STOPPED}: .*(?:{_DEVICE_STOP})", output)
        self.assertNotIn(_FETCH_RETURNED, result.stdout, output)
        self.assertIn("Increase gpu_cache_factor", output)


_FETCH_STOPPED = "SPARSE_FETCH_STOPPED"
_FETCH_RETURNED = "SPARSE_FETCH_RETURNED"
# What a kernel that stops the device leaves the process: the trap of a sparse precondition,
# or the device-side assert ahead of it where asserts are compiled in. An error the host
# raises names none of these, and neither does a CUDA error raised while submitting the
# work, such as running out of memory.
_DEVICE_STOP = "unspecified launch failure|device-side assert triggered|illegal instruction"


def _env_outside_the_mpi_job() -> dict[str, str]:
    """This process's environment without what would join a child to its MPI job.

    Importing the bindings through tensorrt_llm initialises MPI. Under a launcher that makes
    the child a member of the launcher's job, and a member that exits without finalising
    takes the job down with it. Without these variables the child initialises alone.
    """
    launcher = ("SLURM_", "PMIX_", "PMI_", "OMPI_", "UCX_", "I_MPI_", "HYDRA_", "MPI_")
    return {key: value for key, value in os.environ.items() if not key.startswith(launcher)}


def _fetch_a_row_that_does_not_fit() -> None:
    """Fetch two queries that share no unit against a cache at its floor, and say what happened.

    Twelve distinct units against the six cells the units in flight leave. The entry point of
    a process of its own: once the resolve stops the device nothing here can use it again, so
    the process leaves without running the destructors that would try.
    """
    init_cuda_once()
    cls = TestSparseMultiQueryFetch
    queries = 2
    width = queries * cls.SELECTED
    with cls._fixture(1, queries) as (torch, _manager, batch, buffers, handle):
        selected = torch.tensor(
            [list(range(width)), [-1] * width], dtype=torch.int32, device="cuda"
        )
        out = torch.full((2, len(buffers), width), 12345, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        batch.wait_published()
        batch.publish()
        try:
            batch.fetch_sparse_pages(buffers, selected, out, handle)
            torch.cuda.synchronize()
        except RuntimeError as error:
            print(f"{_FETCH_STOPPED}: {error}", flush=True)
        else:
            print(f"{_FETCH_RETURNED}: {out[0, 0].tolist()}", flush=True)
        os._exit(0)


class TestSparseSelectionSharing(unittest.TestCase):
    """What two layers given one selection resolve to.

    Which decides whether a shared selection may share one resident set.

    A layer's resolve maintains that layer's own residency and recency. When several
    layers of a life cycle are handed the same selection -- which is what a model with
    one indexer across several layers does -- the question is whether those per-layer
    answers differ. They do not, and this pins that: same starting state, same input,
    same evolution. It is the premise a shared selection group rests on, so it is
    checked here rather than assumed.
    """

    TOKENS_PER_BLOCK = 128
    SELECTED = 2
    CACHED_UNITS = 4
    SPARSE_BYTES = 4096
    LAYERS = 2

    def setUp(self) -> None:
        init_cuda_once()

    @classmethod
    def _manager(cls, selection_id: int | None = None) -> KVCacheManager:
        """Two sparse layers alike in every way, so one life cycle holds both.

        With `selection_id` they also name one selection, which is the whole
        difference between resolving twice and resolving once.
        """
        sparse_cache = SparseCacheConfig(
            num_selected_blocks=cls.SELECTED,
            max_cached_units=cls.CACHED_UNITS,
            unit_tokens=cls.TOKENS_PER_BLOCK,
            selection_id=selection_id,
        )
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=cls.TOKENS_PER_BLOCK,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 4)
                ],
                layers=[
                    AttentionLayerConfig(
                        LayerId(layer),
                        [
                            BufferConfig("key", cls.SPARSE_BYTES, is_sparse=True),
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=sparse_cache,
                    )
                    for layer in range(cls.LAYERS)
                ],
            )
        )

    def test_one_selection_resolves_alike_in_every_layer(self) -> None:
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")

        manager = self._manager()
        cache = None
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                lc_id = manager.get_layer_group_id(LayerId(0))
                self.assertEqual(lc_id, manager.get_layer_group_id(LayerId(1)))

                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                tokens = 2 * self.TOKENS_PER_BLOCK
                self.assertTrue(cache.resize(tokens, tokens))
                batch.add_kv_cache(cache)
                self.assertEqual(batch.resize([tokens, None], [tokens, None]), [True, False])

                selected = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32, device="cuda")
                for layer in range(self.LAYERS):
                    out = torch.full((2, 1, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
                    batch.fetch_sparse_pages([BufferId(layer, "key")], selected, out, handle)
                torch.cuda.synchronize()

                ordinals = _introspection.sparse_cache_resident_ordinals(cache, lc_id)
                entries = len(ordinals) // self.LAYERS
                self.assertEqual(len(ordinals), entries * self.LAYERS)
                first = ordinals[:entries]
                # Something was admitted, or the comparison below is vacuous.
                self.assertNotEqual(first, [BAD_PAGE_INDEX] * entries, "no unit became resident")
                for layer in range(1, self.LAYERS):
                    self.assertEqual(
                        ordinals[layer * entries : (layer + 1) * entries],
                        first,
                        f"layer {layer} resolved the same selection differently",
                    )
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            del batch
            manager.shutdown()

    def test_capture_clears_fetch_counters_once_per_life_cycle_and_again_for_a_repeat(self):
        try:
            import torch
            from cuda.bindings import runtime as rt
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch and the CUDA bindings are needed to inspect a graph")

        manager = self._manager()
        try:
            with TemporaryCudaStream([]) as stream:
                batch = Batch(
                    manager,
                    cast(CudaStream, stream.handle),
                    max_batch_size=1,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                selected = torch.full((1, self.SELECTED), -1, dtype=torch.int32, device="cuda")
                batch.publish()
                torch.cuda.synchronize()
                for _ in range(2):
                    graph = torch.cuda.CUDAGraph(keep_graph=True)
                    with torch.cuda.graph(graph):
                        handle = CudaStream(torch.cuda.current_stream().cuda_stream)
                        for layer in (1, 0, 1):
                            batch.resolve_sparse_selection(
                                [BufferId(layer, "key")], selected, handle
                            )
                    raw = rt.cudaGraph_t(init_value=graph.raw_cuda_graph())
                    err, _, count = rt.cudaGraphGetNodes(raw, 0)
                    self.assertEqual(int(err), 0)
                    err, nodes, count = rt.cudaGraphGetNodes(raw, count)
                    self.assertEqual(int(err), 0)
                    clears = []
                    for node in nodes[:count]:
                        err, kind = rt.cudaGraphNodeGetType(node)
                        self.assertEqual(int(err), 0)
                        if kind == rt.cudaGraphNodeType.cudaGraphNodeTypeMemset:
                            err, params = rt.cudaGraphMemsetNodeGetParams(node)
                            self.assertEqual(int(err), 0)
                            clears.append((int(params.dst), params.width * params.elementSize))
                    # The second selection is visited first: the bulk clear must still
                    # start at slot zero, and only slot one needs a second clear.
                    self.assertEqual(len(clears), 2)
                    (base, bulk_bytes), (repeated, repeat_bytes) = sorted(clears)
                    self.assertEqual((bulk_bytes, repeat_bytes, repeated - base), (8, 4, 4))
                    graph.replay()
                    torch.cuda.synchronize()
                    del graph
                del batch
        finally:
            manager.shutdown()

    def test_layers_naming_one_selection_keep_one_resident_set(self):
        """One resolve, one metadata row, and each layer's own mirror of its entries."""
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")

        manager = self._manager(selection_id=0)
        cache = None
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                lc_id = manager.get_layer_group_id(LayerId(0))

                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                tokens = 2 * self.TOKENS_PER_BLOCK
                self.assertTrue(cache.resize(tokens, tokens))
                batch.add_kv_cache(cache)
                self.assertEqual(batch.resize([tokens, None], [tokens, None]), [True, False])

                layers = [[BufferId(layer, "key")] for layer in range(self.LAYERS)]
                selected = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32, device="cuda")

                # The fused call cannot serve a shared selection, and says so rather
                # than resolving it a second time.
                with self.assertRaises(Exception) as caught:
                    out = torch.empty((2, 1, self.SELECTED), dtype=torch.int32, device="cuda")
                    batch.fetch_sparse_pages(layers[0], selected, out, handle)
                self.assertIn("shares its selection_id", str(caught.exception))

                # Resolved once for both layers, then copied a layer at a time.
                batch.resolve_sparse_selection(layers[0], selected, handle)
                outs = []
                for buffers in layers:
                    out = torch.full((2, 1, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
                    batch.fetch_resolved_pages(buffers, selected, out, handle)
                    outs.append(out)
                torch.cuda.synchronize()

                # One metadata row for the two layers, where selecting apart gave two.
                entries = _introspection.batch_sparse_entries_per_row(batch, lc_id)[0]
                ordinals = _introspection.sparse_cache_resident_ordinals(cache, lc_id)
                self.assertEqual(len(ordinals), entries)
                self.assertNotEqual(ordinals, [BAD_PAGE_INDEX] * entries, "no unit became resident")

                # The entry each unit got is the selection's, so the two layers differ
                # only by where their cells sit: one buffer's worth of them apart.
                cells_per_buffer = entries  # unit_tokens == tokens_per_block
                first = outs[0].tolist()
                for layer in range(1, self.LAYERS):
                    shifted = [
                        [
                            [
                                index - layer * cells_per_buffer
                                if index != BAD_PAGE_INDEX
                                else index
                                for index in slots
                            ]
                            for slots in row
                        ]
                        for row in outs[layer].tolist()
                    ]
                    self.assertEqual(shifted, first, f"layer {layer} landed on a different entry")
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            del batch
            manager.shutdown()


class TestSparseDataPath(unittest.TestCase):
    """The bytes themselves, end to end, against real hot pages.

    Every other sparse test asserts residency, index shape or counts. Those pass whatever
    base address the copy uses, so they cannot see a page side pointed at the wrong
    allocation -- which is exactly what moving history to the hot tier changed. These two
    read and write the actual memory on both sides of the copy.
    """

    TPB = 128
    BUF = 4096
    SELECTED = 2
    CELLS = 4

    def setUp(self) -> None:
        init_cuda_once()

    @classmethod
    def _manager(
        cls,
        *,
        include_partial_units: bool = False,
        chunks: int = 1,
        buffer_bytes: int | None = None,
        write_back_granularity: int = 1,
        max_cached_units: int | None = None,
        host_sparse_pool_quota: int | None = None,
    ) -> KVCacheManager:
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=cls.TPB,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 2)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig(
                                "key",
                                cls.BUF if buffer_bytes is None else buffer_bytes,
                                is_sparse=True,
                                sparse_unit_chunks=chunks,
                                sparse_write_back_granularity=write_back_granularity
                                if include_partial_units
                                else 0,
                            ),
                            # A pool group is sized from its device-backed pools, so a sparse layer
                            # carries one. This is also the shape a model uses: an indexer and the
                            # data it selects over are one attention computation.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=cls.SELECTED,
                            max_cached_units=cls.CELLS
                            if max_cached_units is None
                            else max_cached_units,
                            unit_tokens=cls.TPB,
                            include_partial_units=include_partial_units,
                        ),
                    )
                ],
                host_sparse_pool_quota=host_sparse_pool_quota,
            )
        )

    def _deps(self):
        try:
            import ctypes

            import cuda.bindings.runtime as cudart
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch and the CUDA bindings are needed to address raw memory")
        return ctypes, cudart, torch

    def test_partial_flush_preserves_unmodified_token_groups(self) -> None:
        """A flush copies only touched token groups within every head."""
        ctypes, cudart, torch = self._deps()
        for chunks, token_bytes, grain in itertools.product((1, 2, 4), (1, 2, 8, 16, 128), (1, 4)):
            size = chunks * self.TPB * token_bytes
            manager = self._manager(
                include_partial_units=True,
                chunks=chunks,
                buffer_bytes=size,
                write_back_granularity=grain,
                # Bound the sparse host pool to avoid pinning the ~1 GiB default per manager.
                host_sparse_pool_quota=16 << 20,
            )
            try:
                group = manager.get_layer_group_id(0)
                pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
                stride = manager.get_page_stride(LayerId(0), "key")
                for token_offset in (0, 37, self.TPB - 1):
                    with self.subTest(
                        chunks=chunks,
                        token_bytes=token_bytes,
                        token_offset=token_offset,
                        grain=grain,
                    ):
                        cache = None
                        batch = None
                        try:
                            cache = manager.create_kv_cache()
                            with TemporaryCudaStream([]) as stream:
                                handle = cast(CudaStream, stream.handle)
                                self.assertTrue(cache.resume(handle))
                                history = self.TPB + token_offset
                                self.assertTrue(cache.resize(history + 1, history))
                                pages = [int(x) for x in cache.get_base_page_indices(group)]
                                address = pool + pages[1] * stride
                                initial = self._pattern(size, 7)
                                replacement = self._pattern(size, 11)
                                ctypes.memmove(address, initial, size)
                                batch = Batch(
                                    manager,
                                    handle,
                                    max_batch_size=1,
                                    max_blocks_per_seq=8,
                                    index_tables=manager.sparse_index_table_specs(),
                                )
                                batch.add_kv_cache(cache)
                                batch.publish()
                                out = torch.full(
                                    (1, 1, 1), BAD_PAGE_INDEX, dtype=torch.int32, device="cuda"
                                )
                                batch.prepare_sparse_write_indices(
                                    [BufferId(0, "key")], out, handle
                                )
                                torch.cuda.synchronize()
                                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                                source = (ctypes.c_ubyte * size).from_buffer_copy(replacement)
                                (err,) = cudart.cudaMemcpy(
                                    arena + int(out[0, 0, 0]) * size,
                                    ctypes.addressof(source),
                                    size,
                                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                                )
                                self.assertEqual(int(err), 0)
                                batch.wait_published()
                                batch.flush_sparse_units([history + 1])
                                self.assertTrue(cache.resize(history + 1, history + 1))
                                torch.cuda.synchronize()
                                expected = bytearray(initial)
                                for chunk in range(chunks):
                                    start = (
                                        chunk * self.TPB + token_offset // grain * grain
                                    ) * token_bytes
                                    expected[start : start + token_bytes * grain] = replacement[
                                        start : start + token_bytes * grain
                                    ]
                                actual = ctypes.string_at(address, size)
                                self.assertEqual(actual, bytes(expected))
                        finally:
                            if cache is not None:
                                if batch is not None and batch.row_of(cache) is not None:
                                    batch.remove_kv_cache(cache)
                                cache.close()
                            del batch
            finally:
                manager.shutdown()

    def test_partial_unit_settings_are_rejected_where_they_cannot_apply(self) -> None:
        """Token-group write-back needs a growing unit, and its groups must tile the unit."""

        def layer(
            layer_id: int, *, grain: int, partial: bool, sparse: bool = True, wide: bool = False
        ) -> AttentionLayerConfig:
            return AttentionLayerConfig(
                layer_id,
                [
                    BufferConfig(
                        "key", self.BUF, is_sparse=sparse, sparse_write_back_granularity=grain
                    ),
                    BufferConfig("index", 256),
                ],
                sparse_cache=SparseCacheConfig(
                    num_selected_blocks=self.SELECTED,
                    max_cached_units=self.CELLS,
                    unit_tokens=self.TPB,
                    include_partial_units=partial,
                    wide_probe=wide,
                )
                if sparse
                else None,
            )

        def create(*layers: AttentionLayerConfig, sparse_max_in_flight_tokens: int = 1) -> None:
            manager = KVCacheManager(
                KVCacheManagerConfig(
                    tokens_per_block=self.TPB,
                    cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                    constraints=[
                        BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 2)
                    ],
                    layers=list(layers),
                    sparse_max_in_flight_tokens=sparse_max_in_flight_tokens,
                )
            )
            manager.shutdown()

        # Built inside the check: a binding may validate the buffer as it is constructed.
        cases = {
            "whole units are written back whole": (
                lambda: [layer(0, grain=1, partial=False)],
                "requires a sparse_cache with include_partial_units",
            ),
            "groups must tile the unit": (lambda: [layer(0, grain=3, partial=True)], "must divide"),
            "negative": (lambda: [layer(0, grain=-1, partial=True)], "must be nonnegative"),
            "dense buffer": (
                lambda: [layer(0, grain=1, partial=False, sparse=False)],
                "sparse buffer",
            ),
            "one arena, one setting": (
                lambda: [layer(0, grain=1, partial=True), layer(1, grain=0, partial=False)],
                "must declare the same sparse_cache",
            ),
            "one arena, one probe width": (
                lambda: [
                    layer(0, grain=1, partial=True),
                    layer(1, grain=1, partial=True, wide=True),
                ],
                "must declare the same sparse_cache",
            ),
        }
        for case, (layers, message) in cases.items():
            with self.subTest(case):
                with self.assertRaisesRegex(Exception, message):
                    create(*layers())
        create(layer(0, grain=4, partial=True))
        # A growing unit is in flight from its first token, so a two-token gap can span two
        # units where write preparation reserves one.
        with self.assertRaisesRegex(
            Exception, "include_partial_units supports sparse_max_in_flight_tokens=1"
        ):
            create(layer(0, grain=4, partial=True), sparse_max_in_flight_tokens=2)
        create(layer(0, grain=0, partial=False), sparse_max_in_flight_tokens=2)

    @staticmethod
    def _pattern(size: int, seed: int) -> bytes:
        return bytes((i * seed + 13) % 251 for i in range(size))

    @staticmethod
    def _read_cell(ctypes, cudart, address: int, size: int) -> bytes:
        got = bytearray(size)
        sink = (ctypes.c_ubyte * size).from_buffer(got)
        (err,) = cudart.cudaMemcpy(
            ctypes.addressof(sink), address, size, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        )
        assert int(err) == 0, err
        return bytes(got)

    @staticmethod
    def _write_cell(ctypes, cudart, address: int, data: bytes) -> None:
        source = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        (err,) = cudart.cudaMemcpy(
            address,
            ctypes.addressof(source),
            len(data),
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
        )
        assert int(err) == 0, err

    @contextlib.contextmanager
    def _painted_request(self, num_units: int, max_cached_units: int):
        """One request in a one-row Batch, its ``num_units`` history pages painted apart.

        Each fetch of a SELECTED-wide selection can miss as many units as the step's whole
        miss list holds, which is one row of that width.
        """
        ctypes, cudart, torch = self._deps()
        manager = self._manager(max_cached_units=max_cached_units, host_sparse_pool_quota=16 << 20)
        cache = None
        batch = None
        try:
            lg = manager.get_layer_group_id(0)
            pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
            stride = manager.get_page_stride(LayerId(0), "key")
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                self.assertTrue(cache.resize(num_units * self.TPB, num_units * self.TPB))
                pages = [int(x) for x in cache.get_base_page_indices(lg)]
                patterns = [self._pattern(self.BUF, 7 + 4 * unit) for unit in range(num_units)]
                for unit, pattern in enumerate(patterns):
                    ctypes.memmove(pool + pages[unit] * stride, pattern, self.BUF)
                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))

                def cell(index: int) -> bytes:
                    return self._read_cell(ctypes, cudart, arena + index * self.BUF, self.BUF)

                def mark(index: int, data: bytes) -> None:
                    self._write_cell(ctypes, cudart, arena + index * self.BUF, data)

                try:
                    yield torch, batch, handle, patterns, cell, mark
                finally:
                    # A seated member cannot be closed, and it leaves only once its history
                    # is recorded as written back; repeating the current one copies nothing.
                    batch.flush_sparse_units([cache.history_length])
                    batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_a_layer_fetched_again_in_a_step_copies_only_its_own_misses(self) -> None:
        """A layer that runs more than once in a step, as an MTP draft layer does.

        Each fetch of it within one publish starts the selection's miss list over: its copy
        writes only the units it missed, and it fills the list even after earlier fetches
        claimed from it.
        """
        with self._painted_request(num_units=4, max_cached_units=4) as (
            torch,
            batch,
            handle,
            patterns,
            cell,
            mark,
        ):
            batch.publish()
            out = torch.full((1, 1, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
            torch.cuda.synchronize()

            def fetch(*units: int) -> list[int]:
                row = list(units) + [-1] * (self.SELECTED - len(units))
                selected = torch.tensor([row], dtype=torch.int32, device="cuda")
                batch.fetch_sparse_pages([BufferId(0, "key")], selected, out, handle)
                torch.cuda.synchronize()
                return [int(index) for index in out[0][0][: len(units)]]

            (first,) = fetch(0)
            # Only a copy that lists unit 0 again can overwrite its cell.
            marker = self._pattern(self.BUF, 3)
            mark(first, marker)
            (second,) = fetch(1)
            self.assertEqual(cell(second), patterns[1])
            self.assertEqual(cell(first), marker, "the second fetch copied the first one's miss")
            # Two misses fill the list, which the fetches before already claimed from.
            third = fetch(2, 3)
            self.assertEqual([cell(index) for index in third], patterns[2:])

    def test_a_step_captured_fetching_a_layer_twice_replays_after_its_warmup(self) -> None:
        """A captured graph that fetches one layer twice, as a captured MTP draft loop does.

        Capture follows an eager warmup of the same fetches without a publish between them,
        and the first replay runs directly after capture. Each fetch misses both
        of its units, filling the miss list, so the second fits only if the capture recorded
        a fresh list for it.
        """
        with self._painted_request(num_units=8, max_cached_units=8) as (
            torch,
            batch,
            handle,
            patterns,
            cell,
            _,
        ):
            key = [BufferId(0, "key")]
            first = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
            second = torch.tensor([[2, 3]], dtype=torch.int32, device="cuda")
            first_out = torch.full((1, 1, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
            second_out = torch.full_like(first_out, 12345)
            capture_stream = torch.cuda.Stream()
            batch.publish()
            torch.cuda.synchronize()

            def fetch_both() -> None:
                current = CudaStream(torch.cuda.current_stream().cuda_stream)
                batch.fetch_sparse_pages(key, first, first_out, current)
                batch.fetch_sparse_pages(key, second, second_out, current)

            with torch.cuda.stream(capture_stream):
                fetch_both()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                fetch_both()
            try:
                first.copy_(torch.tensor([[4, 5]], dtype=torch.int32))
                second.copy_(torch.tensor([[6, 7]], dtype=torch.int32))
                torch.cuda.synchronize()
                graph.replay()
                torch.cuda.synchronize()
                fetched = [int(index) for index in first_out[0][0]] + [
                    int(index) for index in second_out[0][0]
                ]
                self.assertEqual([cell(index) for index in fetched], patterns[4:])
            finally:
                del graph

    @pytest.mark.no_xdist
    def test_leases_4_gib_apart_fetch_into_their_own_cells(self):
        """Two requests whose leases start 4 GiB apart in the cell arena.

        A lease here is 4096 cells of 1 MiB, so its byte stride is exactly 2**32: a 32-bit
        stride would put both leases' cells in one place. Each request's fetched cell must
        hold its own page, which also checks that the second fetch left the first intact.
        """
        ctypes, cudart, torch = self._deps()
        buffer_bytes = 1 << 20
        cells = 4096
        rows = 2
        arena_bytes = rows * cells * buffer_bytes
        if torch.cuda.mem_get_info()[0] < arena_bytes + (1 << 30):
            raise unittest.SkipTest(
                f"the cell arena needs {arena_bytes >> 30} GiB of free GPU memory"
            )
        # The hot pages are host memory, a row for each slot the GPU quota buys the 256-byte
        # index pool. Under the default host quota, 1 MiB pages would pin most of host memory,
        # and shutdown waits for that fill. 128 MiB still holds the 64 blocks of the constraint.
        manager = self._manager(
            buffer_bytes=buffer_bytes, max_cached_units=cells, host_sparse_pool_quota=128 << 20
        )
        caches = []
        try:
            lg = manager.get_layer_group_id(0)
            pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
            stride = manager.get_page_stride(LayerId(0), "key")
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=rows,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                # The arena holds one buffer, so its region is both leases' cells back to back.
                # Zeroed, a cell no fetch reached cannot hold a page's bytes by chance.
                (err,) = cudart.cudaMemset(arena, 0, arena_bytes)
                self.assertEqual(int(err), 0)
                torch.cuda.synchronize()

                ordinal = 1
                patterns = {}
                for seed in (7, 11):
                    cache = manager.create_kv_cache()
                    caches.append(cache)
                    self.assertTrue(cache.resume(handle))
                    row = batch.add_kv_cache(cache)
                    self.assertTrue(cache.resize(4 * self.TPB, 4 * self.TPB))
                    patterns[row] = self._pattern(buffer_bytes, seed)
                    pages = [int(x) for x in cache.get_base_page_indices(lg)]
                    ctypes.memmove(pool + pages[ordinal] * stride, patterns[row], buffer_bytes)
                self.assertEqual(sorted(patterns), list(range(rows)))

                batch.publish()
                selected = torch.tensor([[ordinal, -1]] * rows, dtype=torch.int32, device="cuda")
                out = torch.full((rows, 1, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.fetch_sparse_pages([BufferId(0, "key")], selected, out, handle)
                torch.cuda.synchronize()

                indices = {row: int(out[row][0][0]) for row in range(rows)}
                self.assertNotIn(BAD_PAGE_INDEX, indices.values())
                self.assertGreaterEqual(
                    max(indices.values()),
                    cells,
                    "the second lease's cell must lie at or past 4 GiB",
                )
                for row, index in indices.items():
                    got = bytearray(buffer_bytes)
                    sink = (ctypes.c_ubyte * buffer_bytes).from_buffer(got)
                    (err,) = cudart.cudaMemcpy(
                        ctypes.addressof(sink),
                        arena + index * buffer_bytes,
                        buffer_bytes,
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    )
                    self.assertEqual(int(err), 0)
                    self.assertEqual(
                        bytes(got),
                        patterns[row],
                        f"row {row}'s cell does not hold its page's bytes",
                    )
                batch.flush_sparse_units([4 * self.TPB] * rows)
                for cache in caches:
                    batch.remove_kv_cache(cache)
        finally:
            for cache in caches:
                cache.close()
            manager.shutdown()

    @parameterized.expand([(0,), (2,)])
    def test_a_flushed_cell_lands_in_its_hot_page(self, sleep_cycles):
        ctypes, cudart, torch = self._deps()
        manager = self._manager()
        cache = None
        try:
            lg = manager.get_layer_group_id(0)
            pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
            stride = manager.get_page_stride(LayerId(0), "key")
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                # Capacity one token past a watermark that has not reached unit 0, so unit 0
                # is in flight and the resolve pins a cell for it.
                self.assertTrue(cache.resize(self.TPB, self.TPB - 1))
                batch.publish()
                selected = torch.tensor([[-1, -1]], dtype=torch.int32, device="cuda")
                out = torch.full((1, 1, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
                batch.fetch_sparse_pages([BufferId(0, "key")], selected, out, handle)
                torch.cuda.synchronize()

                resident = _introspection.sparse_cache_resident_ordinals(cache, lg)
                self.assertIn(0, resident, "the in-flight unit must hold a cell")
                cell = _introspection.sparse_cache_base_cell(cache, lg) + resident.index(0)

                pattern = self._pattern(self.BUF, 11)
                source = (ctypes.c_ubyte * self.BUF).from_buffer(bytearray(pattern))
                (err,) = cudart.cudaMemcpy(
                    arena + cell * self.BUF,
                    ctypes.addressof(source),
                    self.BUF,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                )
                self.assertEqual(int(err), 0)

                # The arena holds the only current copy. Preserving sleep must keep its
                # bytes and lease metadata even though no write-back has happened yet.
                backing_bytes = batch.sparse_arena_bytes
                for _ in range(sleep_cycles):
                    manager.release_gpu_memory(discard=False)
                    self.assertEqual(batch.sparse_arena_bytes, backing_bytes)
                    self.assertEqual(batch.row_of(cache), 0)
                    with self.assertRaisesRegex(RuntimeError, "Batch memory is released"):
                        batch.publish()
                    manager.materialize_gpu_memory()
                    self.assertEqual(
                        int(batch.get_sparse_cache_base_address(LayerId(0), "key")), arena
                    )
                    self.assertEqual(
                        _introspection.sparse_cache_resident_ordinals(cache, lg), resident
                    )
                    self.assertTrue(cache.is_active)

                batch.wait_published()
                # The watermark crosses unit 0, so its cell is written back. The flush runs
                # before the move, since a block must reach its host page before it becomes
                # selectable.
                batch.flush_sparse_units([self.TPB])
                self.assertTrue(cache.resize(self.TPB + 1, self.TPB))
                torch.cuda.synchronize()

                pages = [int(x) for x in cache.get_base_page_indices(lg)]
                landed = ctypes.string_at(pool + pages[0] * stride, self.BUF)
                self.assertEqual(landed, pattern, "the write-back did not reach the hot page")
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()


class TestSparseWriteIndices(unittest.TestCase):
    """prepare_sparse_write_indices: the cells the model writes its in-flight units into.

    A unit between the two watermarks has no complete host page yet. With partial units its
    host prefix is restored once, when it is reserved; otherwise nothing is fetched for it.
    Either way the model needs where to put it. These cover that every such unit is given a
    cell, that the reported cell is the one the write-back later reads, that asking twice
    does not move it, and that a fetch running afterwards leaves it alone.
    """

    TPB = 128
    BUF = 4096
    SELECTED = 2
    CELLS = 4
    # The bound where a test holds several units in flight. Not a multiple of four, so with
    # four-token units it spans one unit more than a unit-aligned history can fill.
    IN_FLIGHT_TOKENS = 10

    def setUp(self) -> None:
        init_cuda_once()

    @classmethod
    def _manager(
        cls,
        unit_tokens: int = TPB,
        sparse_max_in_flight_tokens: int = 1,
        partial: bool = False,
    ) -> KVCacheManager:
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=cls.TPB,
                commit_min_snapshot=partial,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 2)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig(
                                "key",
                                cls.BUF,
                                is_sparse=True,
                            ),
                            # A pool group is sized from its device-backed pools, so a sparse layer
                            # carries one. This is also the shape a model uses: an indexer and the
                            # data it selects over are one attention computation.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=cls.SELECTED,
                            # CELLS whole cells per buffer, each a page's worth of units.
                            max_cached_units=cls.CELLS * (cls.TPB // unit_tokens),
                            unit_tokens=unit_tokens,
                            include_partial_units=partial,
                        ),
                    )
                ],
                sparse_max_in_flight_tokens=sparse_max_in_flight_tokens,
            )
        )

    def _deps(self):
        try:
            import ctypes

            import cuda.bindings.runtime as cudart
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch and the CUDA bindings are needed to address raw memory")
        return ctypes, cudart, torch

    @staticmethod
    def _pattern(size: int, seed: int) -> bytes:
        return bytes((i * seed + 13) % 251 for i in range(size))

    def test_the_prepared_cell_is_the_one_written_back(self):
        """The whole contract in one path: write where it says, and the page gets it."""
        ctypes, cudart, torch = self._deps()
        manager = self._manager()
        cache = None
        try:
            lg = manager.get_layer_group_id(0)
            pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
            stride = manager.get_page_stride(LayerId(0), "key")
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                # Capacity one token past a history that has not reached unit 0, so unit 0
                # is the unit in flight.
                self.assertTrue(cache.resize(self.TPB, self.TPB - 1))
                batch.publish()

                out = torch.full((1, 1, 1), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices([BufferId(0, "key")], out, handle)
                torch.cuda.synchronize()
                index = int(out[0][0][0])
                self.assertNotEqual(index, BAD_PAGE_INDEX, "a unit is in flight")
                self.assertNotEqual(index, 12345, "write preparation must produce an index")

                # Idempotent while watermarks hold: repeating the call returns the same cell.
                repeat = torch.full((1, 1, 1), 12345, dtype=torch.int32, device="cuda")
                batch.prepare_sparse_write_indices([BufferId(0, "key")], repeat, handle)
                torch.cuda.synchronize()
                self.assertEqual(int(repeat[0][0][0]), index, "the cell moved between calls")

                pattern = self._pattern(self.BUF, 41)
                source = (ctypes.c_ubyte * self.BUF).from_buffer(bytearray(pattern))
                (err,) = cudart.cudaMemcpy(
                    arena + index * self.BUF,
                    ctypes.addressof(source),
                    self.BUF,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                )
                self.assertEqual(int(err), 0)

                batch.wait_published()
                # The watermark crosses unit 0, so its cell is written back. The flush runs
                # before the move, since a block must reach its host page before it becomes
                # selectable.
                batch.flush_sparse_units([self.TPB])
                self.assertTrue(cache.resize(self.TPB + 1, self.TPB))
                torch.cuda.synchronize()

                pages = [int(x) for x in cache.get_base_page_indices(lg)]
                landed = ctypes.string_at(pool + pages[0] * stride, self.BUF)
                self.assertEqual(landed, pattern, "the prepared cell was not the one written back")
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_every_in_flight_unit_gets_a_cell_written_back_only_once_history_passes_it(self):
        """Several units in flight: a cell each, and a write-back that stops at the new history.

        The in-flight span starts four tokens short of a block boundary, so at either unit
        size it reaches into a second host page, and history then advances over only part of
        it. Every unit's host bytes start as a sentinel, so a write-back that ran to capacity
        instead of to the new history shows in the units still in flight.
        """
        ctypes, cudart, torch = self._deps()
        history = self.TPB - 4
        capacity = history + self.IN_FLIGHT_TOKENS
        advanced = self.TPB + 1
        for unit_tokens in (1, 4):
            with self.subTest(unit_tokens=unit_tokens):
                units_per_page = self.TPB // unit_tokens
                unit_bytes = self.BUF // units_per_page
                in_flight = range(history // unit_tokens, capacity // unit_tokens)
                passed = range(history // unit_tokens, advanced // unit_tokens)
                self.assertTrue(
                    0 < len(passed) < len(in_flight), "the advance must split the in-flight span"
                )
                manager = self._manager(
                    unit_tokens=unit_tokens, sparse_max_in_flight_tokens=self.IN_FLIGHT_TOKENS
                )
                cache = None
                batch = None
                try:
                    lg = manager.get_layer_group_id(0)
                    pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
                    stride = manager.get_page_stride(LayerId(0), "key")
                    width = manager.get_sparse_cache_max_in_flight_units(LayerId(0))
                    cache = manager.create_kv_cache()
                    with TemporaryCudaStream([]) as stream:
                        handle = cast(CudaStream, stream.handle)
                        batch = Batch(
                            manager,
                            handle,
                            max_batch_size=1,
                            max_blocks_per_seq=8,
                            index_tables=manager.sparse_index_table_specs(),
                        )
                        arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                        self.assertTrue(cache.resume(handle))
                        batch.add_kv_cache(cache)
                        self.assertTrue(cache.resize(capacity, history))
                        batch.publish()

                        out = torch.full((1, 1, width), 12345, dtype=torch.int32, device="cuda")
                        torch.cuda.synchronize()
                        batch.prepare_sparse_write_indices([BufferId(0, "key")], out, handle)
                        torch.cuda.synchronize()
                        cells = out[0][0].tolist()
                        live = cells[: len(in_flight)]
                        self.assertNotIn(
                            BAD_PAGE_INDEX, live, f"a unit in flight has no cell: {cells}"
                        )
                        self.assertEqual(len(set(live)), len(live), f"units share a cell: {cells}")
                        # The bytes below go to arena + cell * unit_bytes, so a cell must lie in
                        # the one row's arena: CELLS cells of a page's units each.
                        self.assertTrue(
                            all(0 <= cell < self.CELLS * units_per_page for cell in live),
                            f"a unit in flight names a cell outside the arena: {cells}",
                        )
                        # Entry i is unit history_units + i, so the entries past the span name
                        # units capacity does not reach.
                        self.assertEqual(
                            cells[len(in_flight) :],
                            [BAD_PAGE_INDEX] * (width - len(in_flight)),
                            f"an entry past the in-flight span names a cell: {cells}",
                        )

                        # Units are contiguous in a page and in a cell alike, so a unit is
                        # unit_bytes at its index in either.
                        pages = [int(x) for x in cache.get_base_page_indices(lg)]
                        sentinel = b"\xa5" * unit_bytes
                        host = {}
                        written = {}
                        for unit, cell in zip(in_flight, live):
                            page, unit_in_page = divmod(unit, units_per_page)
                            host[unit] = pool + pages[page] * stride + unit_in_page * unit_bytes
                            ctypes.memmove(host[unit], sentinel, unit_bytes)
                            written[unit] = self._pattern(unit_bytes, unit)
                            source = (ctypes.c_ubyte * unit_bytes).from_buffer(
                                bytearray(written[unit])
                            )
                            (err,) = cudart.cudaMemcpy(
                                arena + cell * unit_bytes,
                                ctypes.addressof(source),
                                unit_bytes,
                                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                            )
                            self.assertEqual(int(err), 0)

                        batch.wait_published()
                        # The flush is given the history about to be set, and covers the units
                        # below it. It runs before the move, since a unit must reach its host
                        # page before it becomes selectable.
                        batch.flush_sparse_units([advanced])
                        self.assertTrue(cache.resize(capacity, advanced))
                        torch.cuda.synchronize()

                        for unit in in_flight:
                            landed = ctypes.string_at(host[unit], unit_bytes)
                            if unit in passed:
                                self.assertEqual(
                                    landed, written[unit], f"unit {unit} was not written back"
                                )
                            else:
                                self.assertEqual(
                                    landed,
                                    sentinel,
                                    f"unit {unit} is in flight but was written back",
                                )
                        batch.remove_kv_cache(cache)
                finally:
                    if cache is not None:
                        if batch is not None and batch.row_of(cache) is not None:
                            # Leaving needs the history recorded as written back, and
                            # repeating the current one copies nothing.
                            batch.flush_sparse_units([cache.history_length])
                            batch.remove_kv_cache(cache)
                        cache.close()
                    manager.shutdown()

    def test_preparing_a_growing_block_restores_its_host_prefix(self) -> None:
        """Write preparation alone restores a newly reserved partial block's host bytes.

        Nothing is fetched first, so the restore comes from preparation's own fixed list, and
        it is not a selection miss.
        """
        ctypes, cudart, torch = self._deps()
        manager = self._manager(partial=True)
        cache = None
        try:
            group = manager.get_layer_group_id(0)
            pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
            stride = manager.get_page_stride(LayerId(0), "key")
            history = self.TPB + 9
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                self.assertTrue(cache.resume(handle))
                self.assertTrue(cache.resize(history + 1, history))
                pages = [int(x) for x in cache.get_base_page_indices(group)]
                patterns = [self._pattern(self.BUF, seed) for seed in (17, 29)]
                for page, pattern in zip(pages, patterns):
                    ctypes.memmove(pool + page * stride, pattern, self.BUF)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                batch.add_kv_cache(cache)
                batch.publish()
                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                out = torch.empty((2, 1, 1), dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices([BufferId(0, "key")], out, handle)
                torch.cuda.synchronize()
                index = int(out[0, 0, 0])
                self.assertNotEqual(index, BAD_PAGE_INDEX, "the growing block is in flight")
                self.assertEqual(int(out[1, 0, 0]), BAD_PAGE_INDEX)
                cell = (ctypes.c_ubyte * self.BUF)()
                (error,) = cudart.cudaMemcpy(
                    ctypes.addressof(cell),
                    arena + index * self.BUF,
                    self.BUF,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                )
                self.assertEqual(int(error), 0)
                self.assertEqual(bytes(cell), patterns[1], "the host prefix was not restored")
                self.assertEqual(batch.peek_hit_miss_counter(), (0, 0))
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_partial_restore_preserves_pending_fetch_and_committed_prefix(self) -> None:
        """Write preparation and the write itself may interleave with a fetch.

        The selection resolves first; write preparation then reserves the growing block, and
        the model appends to it before the fetch runs. The cell keeps both the transferred
        prefix and the appended token, and the partial commit publishes them.
        """
        ctypes, cudart, torch = self._deps()
        manager = self._manager(partial=True)
        cache = reused = None
        try:
            group = manager.get_layer_group_id(0)
            pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
            stride = manager.get_page_stride(LayerId(0), "key")
            buffers = [BufferId(0, "key")]
            history = self.TPB + 9
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                self.assertTrue(cache.resume(handle))
                self.assertTrue(cache.resize(history + 1, history))
                pages = [int(x) for x in cache.get_base_page_indices(group)]
                patterns = [self._pattern(self.BUF, seed) for seed in (17, 29)]
                for page, pattern in zip(pages, patterns):
                    ctypes.memmove(pool + page * stride, pattern, self.BUF)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                batch.add_kv_cache(cache)
                batch.publish()
                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                selected = torch.tensor([[0, -1], [-1, -1]], dtype=torch.int32, device="cuda")
                fetched = torch.empty((2, 1, self.SELECTED), dtype=torch.int32, device="cuda")
                out = torch.empty((2, 1, 1), dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.resolve_sparse_selection(buffers, selected, handle)
                batch.prepare_sparse_write_indices(buffers, out, handle)
                torch.cuda.synchronize()
                index = int(out[0, 0, 0])
                self.assertEqual(int(out[1, 0, 0]), BAD_PAGE_INDEX)

                def read_cell(index):
                    data = (ctypes.c_ubyte * self.BUF)()
                    (error,) = cudart.cudaMemcpy(
                        ctypes.addressof(data),
                        arena + index * self.BUF,
                        self.BUF,
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    )
                    self.assertEqual(int(error), 0)
                    return bytes(data)

                # The model appends token `history` as soon as its write index exists, before
                # the selection's fetch has run.
                token_bytes = self.BUF // self.TPB
                offset = (history % self.TPB) * token_bytes
                token = self._pattern(token_bytes, 53)
                source = (ctypes.c_ubyte * token_bytes).from_buffer_copy(token)
                (error,) = cudart.cudaMemcpy(
                    arena + index * self.BUF + offset,
                    ctypes.addressof(source),
                    token_bytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                )
                self.assertEqual(int(error), 0)
                batch.fetch_resolved_pages(buffers, selected, fetched, handle)
                torch.cuda.synchronize()

                self.assertEqual(batch.peek_hit_miss_counter(), (0, 1))
                self.assertEqual(read_cell(int(fetched[0, 0, 0])), patterns[0])
                written = patterns[1][:offset] + token + patterns[1][offset + token_bytes :]
                self.assertEqual(read_cell(index), written)
                for _ in range(2):
                    batch.prepare_sparse_write_indices(buffers, out, handle)
                torch.cuda.synchronize()
                self.assertEqual(read_cell(index), written)
                batch.flush_sparse_units([history + 1, 0])
                batch.wait_published()
                self.assertTrue(cache.resize(history + 1, history + 1))
                tokens = list(range(history + 1))
                cache.commit(tokens)
                reused = manager.create_kv_cache(None, tokens)
                self.assertEqual(reused.history_length, history + 1)
                self.assertTrue(reused.resume(handle))
                torch.cuda.synchronize()
                reused_page = int(reused.get_base_page_indices(group)[1])
                self.assertEqual(ctypes.string_at(pool + reused_page * stride, self.BUF), written)
                batch.remove_kv_cache(cache)
        finally:
            if reused is not None:
                reused.close()
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_a_row_with_nothing_in_flight_reports_bad_page_index(self):
        """Both watermarks on a unit boundary: there is no unit to write."""
        _, _, torch = self._deps()
        manager = self._manager()
        cache = None
        try:
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                self.assertTrue(cache.resize(self.TPB, self.TPB))
                batch.publish()

                out = torch.full((2, 1, 1), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices([BufferId(0, "key")], out, handle)
                torch.cuda.synchronize()
                self.assertEqual(
                    int(out[0][0][0]), BAD_PAGE_INDEX, "capacity holds no unit above history"
                )
                # Written in full: the unoccupied row must be overwritten, not left at 12345.
                self.assertEqual(
                    int(out[1][0][0]), BAD_PAGE_INDEX, "a free row carries no reservation"
                )
                # Removal returns the lease and discards the GPU cache, so the
                # write-back record has to match the history being given up.
                batch.flush_sparse_units([self.TPB, 0])
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_every_buffer_of_a_layer_gets_its_own_cell(self):
        """Two buffers and two units in flight: every unit has its own cell in each buffer.

        A layer's buffers share the entry a unit resolves to but not their cells, so ``out``
        keeps one row of in-flight units per buffer. Written with the wrong stride between
        those rows, one buffer's indices would land in the other's row, which this sees as a
        cell outside the run its buffer owns.
        """
        _, _, torch = self._deps()
        # A unit is a whole block here, so a bound of two blocks holds two units in flight.
        in_flight_tokens = 2 * self.TPB
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=self.TPB,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 2)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig(
                                role,
                                self.BUF,
                                is_sparse=True,
                            )
                            for role in ("key", "value")
                        ]
                        + [
                            # A pool group sizes its slots from its device-backed pools.
                            BufferConfig("index", 256)
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=self.SELECTED,
                            max_cached_units=self.CELLS,
                            unit_tokens=self.TPB,
                        ),
                    )
                ],
                sparse_max_in_flight_tokens=in_flight_tokens,
            )
        )
        cache = None
        try:
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                # Capacity the whole bound ahead of an empty history: units 0 and 1 in flight.
                self.assertTrue(cache.resize(in_flight_tokens, 0))
                batch.publish()

                in_flight_units = manager.get_sparse_cache_max_in_flight_units(LayerId(0))
                out = torch.full((1, 2, in_flight_units), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices(
                    [BufferId(0, "key"), BufferId(0, "value")], out, handle
                )
                torch.cuda.synchronize()
                for buffer, cells in enumerate(out[0].tolist()):
                    self.assertEqual(
                        len(set(cells)), in_flight_units, f"units must not share a cell: {cells}"
                    )
                    # The two buffers share a pool, where each owns an adjacent run of CELLS
                    # cells.
                    self.assertEqual(
                        [cell // self.CELLS for cell in cells],
                        [buffer] * in_flight_units,
                        f"buffer {buffer} reports cells outside its own run: {cells}",
                    )
                # Removal returns the lease and discards the GPU cache, so the
                # write-back record has to match the history being given up.
                batch.flush_sparse_units([0])
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_each_layer_reports_a_cell_of_its_own(self):
        """One unit ordinal, one index per layer -- never one answer for the step.

        A layer resolves against its own resident set and its own recency order, so the same
        ordinal lands on a different entry in each; and each layer's buffer owns its own run
        of cells, so even equal entries would not collide. Both are why the call takes one
        layer rather than a group.
        """
        _, _, torch = self._deps()
        layers = 3
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=self.TPB,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 2)
                ],
                layers=[
                    AttentionLayerConfig(
                        layer,
                        [
                            BufferConfig(
                                "key",
                                self.BUF,
                                is_sparse=True,
                            ),
                            # A pool group is sized from its device-backed pools, so a sparse layer
                            # carries one. This is also the shape a model uses: an indexer and the
                            # data it selects over are one attention computation.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=self.SELECTED,
                            max_cached_units=self.CELLS,
                            unit_tokens=self.TPB,
                        ),
                    )
                    for layer in range(layers)
                ],
            )
        )
        cache = None
        try:
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                self.assertTrue(cache.resize(self.TPB, self.TPB - 1))
                batch.publish()

                indices = []
                for layer in range(layers):
                    out = torch.full((1, 1, 1), 12345, dtype=torch.int32, device="cuda")
                    torch.cuda.synchronize()
                    batch.prepare_sparse_write_indices(
                        [BufferId(LayerId(layer), "key")], out, handle
                    )
                    torch.cuda.synchronize()
                    indices.append(int(out[0][0][0]))

                self.assertNotIn(BAD_PAGE_INDEX, indices, "every layer has the same unit in flight")
                self.assertEqual(
                    len(set(indices)), layers, f"layers must not share a cell: {indices}"
                )
                # Each layer's buffer owns an adjacent run of cells_per_buffer cells, so the
                # runs the three indices fall in are consecutive.
                runs = sorted(index // self.CELLS for index in indices)
                self.assertEqual(
                    runs,
                    list(range(runs[0], runs[0] + layers)),
                    f"cell runs are not per buffer: {indices}",
                )
                # Removal returns the lease and discards the GPU cache, so the
                # write-back record has to match the history being given up.
                batch.flush_sparse_units([self.TPB - 1])
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_a_fetch_neither_moves_nor_overwrites_the_prepared_cell(self):
        """A fetch runs its own resolve; the prepared cell must come through unchanged.

        It covers the copy list: an in-flight unit's host page holds nothing yet, so a fetch
        that treated its entry as an ordinary miss would copy stale bytes over what the model
        wrote. Removing that guard fails this.

        It does not cover the held-entry term in the victim test. The unit here stays between
        the watermarks, so it is probed in the resolve's required prefix and its entry is
        classified as matched, which the victim test already excludes. The held term is what
        keeps an entry whose unit capacity no longer covers, and that unit is not probed.
        """
        ctypes, cudart, torch = self._deps()
        manager = self._manager()
        cache = None
        try:
            lg = manager.get_layer_group_id(0)
            pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
            stride = manager.get_page_stride(LayerId(0), "key")
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                # This manager bounds capacity - history to one token, so a unit is in flight
                # only once capacity reaches its end: two units of history behind the
                # watermark, and unit 2 in flight.
                self.assertTrue(cache.resize(3 * self.TPB, 3 * self.TPB - 1))
                batch.publish()

                out = torch.full((1, 1, 1), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices([BufferId(0, "key")], out, handle)
                torch.cuda.synchronize()
                index = int(out[0][0][0])
                self.assertNotEqual(index, BAD_PAGE_INDEX)

                written = self._pattern(self.BUF, 53)
                source = (ctypes.c_ubyte * self.BUF).from_buffer(bytearray(written))
                (err,) = cudart.cudaMemcpy(
                    arena + index * self.BUF,
                    ctypes.addressof(source),
                    self.BUF,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                )
                self.assertEqual(int(err), 0)

                # Paint the history pages differently, so a copy over the in-flight cell
                # would be visible rather than coincidentally matching.
                pages = [int(x) for x in cache.get_base_page_indices(lg)]
                for ordinal in range(2):
                    ctypes.memmove(
                        pool + pages[ordinal] * stride,
                        self._pattern(self.BUF, 60 + ordinal),
                        self.BUF,
                    )

                # A full-width selection of the two eligible units, so the fetch fills every
                # cell the reservation has beyond the one in flight.
                selected = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
                fetched = torch.full((1, 1, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
                batch.fetch_sparse_pages([BufferId(0, "key")], selected, fetched, handle)
                torch.cuda.synchronize()

                after = torch.full((1, 1, 1), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices([BufferId(0, "key")], after, handle)
                torch.cuda.synchronize()
                self.assertEqual(int(after[0][0][0]), index, "the fetch moved the in-flight cell")

                got = bytearray(self.BUF)
                sink = (ctypes.c_ubyte * self.BUF).from_buffer(got)
                (err,) = cudart.cudaMemcpy(
                    ctypes.addressof(sink),
                    arena + index * self.BUF,
                    self.BUF,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                )
                self.assertEqual(int(err), 0)
                self.assertEqual(bytes(got), written, "the fetch overwrote the in-flight cell")
                # Removal returns the lease and discards the GPU cache, so the
                # write-back record has to match the history being given up.
                batch.flush_sparse_units([3 * self.TPB - 1])
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()


class TestSparseQuantisedDataPath(unittest.TestCase):
    """The quantised shape end to end: one layer, two buffers, two pools.

    Every other sparse data-path test runs a life cycle whose buffers are alike, so one pool
    serves them all and a single set of strides is right by accident. Here the data and its
    block scales differ in size, so they sit in pools -- and arena regions -- of their own,
    and the fetch is one launch per pool. A copy that used the wrong pool's cell size, slot
    stride or region base would read or write the wrong bytes, which is what this reads back.
    """

    TPB = 128
    DATA = 4096
    SCALE = 128
    SELECTED = 2
    CELLS = 4

    def setUp(self) -> None:
        init_cuda_once()

    @classmethod
    def _manager(cls) -> KVCacheManager:
        def buffer(role: str, size: int) -> BufferConfig:
            return BufferConfig(
                role,
                size,
                is_sparse=True,
            )

        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=cls.TPB,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 2)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            buffer("key", cls.DATA),
                            buffer("key_scale", cls.SCALE),
                            # A pool group sizes its slots from its device-backed pools.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=cls.SELECTED,
                            max_cached_units=cls.CELLS,
                            unit_tokens=cls.TPB,
                        ),
                    )
                ],
            )
        )

    def _deps(self):
        try:
            import ctypes

            import cuda.bindings.runtime as cudart
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch and the CUDA bindings are needed to address raw memory")
        return ctypes, cudart, torch

    @staticmethod
    def _pattern(size: int, seed: int) -> bytes:
        return bytes((i * seed + 13) % 251 for i in range(size))

    def test_each_buffer_is_fetched_into_its_own_pool_region(self):
        ctypes, cudart, torch = self._deps()
        manager = self._manager()
        cache = None
        roles = (("key", self.DATA, 7), ("key_scale", self.SCALE, 23))
        try:
            lg = manager.get_layer_group_id(0)
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                self.assertTrue(cache.resize(4 * self.TPB, 4 * self.TPB))

                # Paint one block's hot page in each pool with a pattern of its own, so a
                # copy that crossed pools reads bytes that cannot pass for the right ones.
                ordinal = 1
                pages = [int(x) for x in cache.get_base_page_indices(lg)]
                patterns = {}
                for role, size, seed in roles:
                    patterns[role] = self._pattern(size, seed)
                    pool = int(manager.get_mem_pool_base_address(LayerId(0), role))
                    stride = manager.get_page_stride(LayerId(0), role)
                    ctypes.memmove(pool + pages[ordinal] * stride, patterns[role], size)

                batch.publish()
                selected = torch.tensor([[ordinal, -1]], dtype=torch.int32, device="cuda")
                out = torch.full((1, 2, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
                batch.fetch_sparse_pages(
                    [BufferId(0, "key"), BufferId(0, "key_scale")],
                    selected,
                    out,
                    handle,
                )
                torch.cuda.synchronize()

                slots = batch.sparse_out_slots([BufferId(0, "key"), BufferId(0, "key_scale")])
                for position, (role, size, _) in enumerate(roles):
                    # At the buffer's slice, not its position: mirrored pools resolve to
                    # one index and share a slice, leaving the other holding the fill.
                    index = int(out[0][slots[position]][0])
                    self.assertNotEqual(index, 12345, f"{role}'s slice was never written")
                    self.assertNotEqual(index, BAD_PAGE_INDEX, role)
                    arena = int(batch.get_sparse_cache_base_address(LayerId(0), role))
                    got = bytearray(size)
                    sink = (ctypes.c_ubyte * size).from_buffer(got)
                    (err,) = cudart.cudaMemcpy(
                        ctypes.addressof(sink),
                        arena + index * size,
                        size,
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    )
                    self.assertEqual(int(err), 0, role)
                    self.assertEqual(
                        bytes(got), patterns[role], f"{role}'s cell does not hold its page"
                    )
                # Removal returns the lease and discards the GPU cache, so the
                # write-back record has to match the history being given up.
                batch.flush_sparse_units([4 * self.TPB])
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_each_buffer_is_written_back_to_its_own_hot_page(self):
        ctypes, cudart, torch = self._deps()
        manager = self._manager()
        cache = None
        roles = (("key", self.DATA, 31), ("key_scale", self.SCALE, 37))
        try:
            lg = manager.get_layer_group_id(0)
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                # Capacity one token past a watermark that has not reached unit 0, so unit 0
                # is in flight and the resolve pins a cell for it in both pools.
                self.assertTrue(cache.resize(self.TPB, self.TPB - 1))
                batch.publish()
                selected = torch.tensor([[-1, -1]], dtype=torch.int32, device="cuda")
                out = torch.full((1, 2, self.SELECTED), 12345, dtype=torch.int32, device="cuda")
                batch.fetch_sparse_pages(
                    [BufferId(0, "key"), BufferId(0, "key_scale")],
                    selected,
                    out,
                    handle,
                )
                torch.cuda.synchronize()

                resident = _introspection.sparse_cache_resident_ordinals(cache, lg)
                self.assertIn(0, resident, "the in-flight unit must hold a cell")
                entry = resident.index(0)

                patterns = {}
                for pool_index, (role, size, seed) in enumerate(roles):
                    patterns[role] = self._pattern(size, seed)
                    arena = int(batch.get_sparse_cache_base_address(LayerId(0), role))
                    cell = _introspection.sparse_cache_base_cell(cache, lg, pool_index) + entry
                    source = (ctypes.c_ubyte * size).from_buffer(bytearray(patterns[role]))
                    (err,) = cudart.cudaMemcpy(
                        arena + cell * size,
                        ctypes.addressof(source),
                        size,
                        cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    )
                    self.assertEqual(int(err), 0, role)

                batch.wait_published()
                # The watermark crosses unit 0, so both pools' cells are written back. The
                # flush runs before the move, since a block must reach its host page before
                # it becomes selectable.
                batch.flush_sparse_units([self.TPB])
                self.assertTrue(cache.resize(self.TPB + 1, self.TPB))
                torch.cuda.synchronize()

                pages = [int(x) for x in cache.get_base_page_indices(lg)]
                for role, size, _ in roles:
                    pool = int(manager.get_mem_pool_base_address(LayerId(0), role))
                    stride = manager.get_page_stride(LayerId(0), role)
                    landed = ctypes.string_at(pool + pages[0] * stride, size)
                    self.assertEqual(landed, patterns[role], f"{role}'s write-back went astray")
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()


class TestSparseFlush(unittest.TestCase):
    """Writing a unit back to its host page once the watermark passes it."""

    # The shape of the test that drives a Batch. Its units are whole blocks, so the bound
    # holds two of them in flight.
    TPB = 128
    BUF = 4096
    SELECTED = 2
    IN_FLIGHT_TOKENS = 2 * TPB

    def setUp(self) -> None:
        init_cuda_once()

    def test_only_units_the_watermark_crossed_are_listed(self):
        # Entries hold units 3, 7, 11 and one free entry.
        resident = [3, 7, 11, BAD_PAGE_INDEX]
        result = _introspection.sparse_flush_list(
            resident,
            num_layers=1,
            entries_per_layer=4,
            from_units=5,
            to_units=11,
            max_flush_units=4,
        )
        self.assertEqual(result.count, [1], "only unit 7 is in [5, 11)")
        self.assertEqual(
            result.total, [1], "the list is compacted, so its total says how far it is filled"
        )
        self.assertEqual(result.ordinal[0], 7)
        self.assertEqual(result.slot[0], 1)
        self.assertEqual(
            result.row[0], 0, "the entry carries its row, since position no longer does"
        )

        stationary = _introspection.sparse_flush_list(
            resident, num_layers=1, entries_per_layer=4, from_units=8, to_units=8, max_flush_units=4
        )
        self.assertEqual(stationary.count, [0])

    def test_layers_are_scanned_independently(self):
        # Layer 0 holds unit 4, layer 1 holds unit 9; only layer 0's is in range.
        resident = [4, BAD_PAGE_INDEX, 9, BAD_PAGE_INDEX]
        result = _introspection.sparse_flush_list(
            resident, num_layers=2, entries_per_layer=2, from_units=0, to_units=5, max_flush_units=2
        )
        self.assertEqual(result.count, [1, 0])
        # One list per layer, each with its own counter, so layer 1's stays empty.
        self.assertEqual(result.total, [1, 0])
        self.assertEqual(result.ordinal[0], 4)

    def test_write_back_inverts_the_fetch(self):
        """Fetching a unit and writing it back must reproduce the cold page."""
        unit, units = 16, 2
        page_stride = unit * units
        cold = [(i * 5 + 3) % 251 for i in range(page_stride)]
        common = dict(
            host_page_stride=page_stride,
            page_table=[0],
            base_cell=0,
            num_blocks=1,
            cells_per_buffer=1,
            buffer_bytes=page_stride,
            num_chunks=1,
            chunk_bytes=unit,
            chunk_stride=0,
            unit_stride=unit,
            expansion=units,
            miss_ordinal=[1],
            miss_slot=[1],
            miss_count=[1],
            selection_width=1,
            buffer_layer=list(range(1)),
        )
        hot = _introspection.sparse_unit_copy(
            host_pool=cold, device_arena=[0] * page_stride, write_back=False, **common
        )
        self.assertEqual(hot[unit:], cold[unit:], "the fetch landed the unit")

        # Write that entry back over a distinct non-zero page; unit 1 updates and unit 0 stays untouched.
        sentinel = [0xA5] * page_stride
        restored = _introspection.sparse_unit_copy(
            host_pool=sentinel, device_arena=hot, write_back=True, **common
        )
        self.assertEqual(restored[unit:], cold[unit:], "the write-back restored the unit")
        self.assertEqual(restored[:unit], sentinel[:unit], "only the listed unit moved")

    def test_a_unit_capacity_dropped_keeps_its_cell_and_is_overwritten_in_place(self):
        """A written unit keeps its cell while capacity does not cover it, and is rewritten there.

        The model writes a unit, capacity then shrinks below it, and once capacity covers it
        again the model writes it a second time. The second write has to land in the cell the
        write-back reads, so the unit's entry must neither be given away nor be assigned anew.

        The cache holds exactly a selection beside the in-flight units, and two selections
        sharing no unit are fetched a step apart while the unit is uncovered. The second has
        only the first one's entries to evict, each used more recently than the uncovered
        unit's, so an entry that had become evictable would be the first one taken.
        """
        try:
            import ctypes

            import cuda.bindings.runtime as cudart
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch and the CUDA bindings are needed to address raw memory")

        in_flight_units = self.IN_FLIGHT_TOKENS // self.TPB
        # History for the two selections, and the whole bound in flight above it.
        units = list(range(2 * self.SELECTED))
        history = len(units) * self.TPB
        full = history + self.IN_FLIGHT_TOKENS
        dropped = full // self.TPB - 1
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=self.TPB,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 2)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig("key", self.BUF, is_sparse=True),
                            # A pool group sizes its slots from its device-backed pools.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=self.SELECTED,
                            # No entry to spare, so a selection that misses has to evict.
                            max_cached_units=self.SELECTED + in_flight_units,
                            unit_tokens=self.TPB,
                        ),
                    )
                ],
                sparse_max_in_flight_tokens=self.IN_FLIGHT_TOKENS,
            )
        )
        cache = None
        batch = None
        try:
            lg = manager.get_layer_group_id(0)
            pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
            stride = manager.get_page_stride(LayerId(0), "key")
            buffers = [BufferId(0, "key")]
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=1,
                    max_blocks_per_seq=8,
                    index_tables=manager.sparse_index_table_specs(),
                )
                arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                self.assertTrue(cache.resize(full, history))
                batch.publish()

                first = torch.full((1, 1, in_flight_units), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices(buffers, first, handle)
                torch.cuda.synchronize()
                cell = int(first[0][0][dropped - history // self.TPB])
                self.assertNotEqual(cell, BAD_PAGE_INDEX, "the unit is in flight")

                def write(payload: bytes) -> None:
                    source = (ctypes.c_ubyte * self.BUF).from_buffer(bytearray(payload))
                    (err,) = cudart.cudaMemcpy(
                        arena + cell * self.BUF,
                        ctypes.addressof(source),
                        self.BUF,
                        cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    )
                    self.assertEqual(int(err), 0)

                stale, fresh = b"\x11" * self.BUF, b"\x22" * self.BUF
                write(stale)

                # One token short of the unit's end no longer covers it, and history stays
                # below it.
                self.assertEqual(list(batch.resize([full - 1], [history])), [1])
                for selection in (units[: self.SELECTED], units[self.SELECTED :]):
                    # The list of units to copy is reset by publish, so a selection that
                    # misses in full takes a step of its own.
                    batch.wait_published()
                    batch.publish()
                    selected = torch.tensor([selection], dtype=torch.int32, device="cuda")
                    fetched = torch.full(
                        (1, 1, self.SELECTED), 12345, dtype=torch.int32, device="cuda"
                    )
                    batch.fetch_sparse_pages(buffers, selected, fetched, handle)
                    torch.cuda.synchronize()
                    self.assertEqual(
                        _introspection.sparse_cache_resident_ordinals(cache, lg).count(dropped),
                        1,
                        f"fetching {selection} took the entry of the unit capacity dropped",
                    )

                self.assertEqual(list(batch.resize([full], [history])), [1])
                again = torch.full((1, 1, in_flight_units), 12345, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                batch.prepare_sparse_write_indices(buffers, again, handle)
                torch.cuda.synchronize()
                self.assertEqual(
                    again.tolist(), first.tolist(), "a unit covered again must return to its cell"
                )
                self.assertEqual(
                    _introspection.sparse_cache_resident_ordinals(cache, lg).count(dropped),
                    1,
                    "covering the unit again gave it a second entry",
                )
                write(fresh)

                batch.wait_published()
                # History passes the unit, so its cell is written back. The flush runs before
                # the move, since a unit must reach its host page before it becomes selectable.
                batch.flush_sparse_units([full])
                self.assertTrue(cache.resize(full, full))
                torch.cuda.synchronize()

                pages = [int(x) for x in cache.get_base_page_indices(lg)]
                landed = ctypes.string_at(pool + pages[dropped] * stride, self.BUF)
                self.assertEqual(landed, fresh, "the page did not receive the rewritten bytes")
                batch.remove_kv_cache(cache)
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    # Leaving needs the history recorded as written back, and repeating
                    # the current one copies nothing.
                    batch.flush_sparse_units([cache.history_length])
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()


class TestFakeEngineKernels(unittest.TestCase):
    def test_batch_writes_selected_tokens_at_page_offsets(self) -> None:
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to inspect the encoded device values")

        init_cuda_once()
        page_tokens = 4
        fields = 4
        pages = torch.zeros((2, page_tokens, fields), dtype=torch.int32, device="cuda")
        stream = cast(CudaStream, torch.cuda.current_stream().cuda_stream)
        batch = ValueBatch(array.array("I", [999, 17, 28, 39]))
        for page, offset, first_token, count in ((0, 1, 1, 2), (1, 2, 3, 1)):
            batch.add(
                address=pages[page, offset].data_ptr(),
                values_per_head=1,
                num_heads=1,
                page_tokens=page_tokens,
                layer=3,
                buffer=2,
                beam=1,
                token_offset=first_token,
                token_count=count,
            )
        batch.launch(stream, check=False)

        blank = [0, 0, 0, 0]
        self.assertEqual(
            pages.tolist(),
            [
                [blank, [17, 3, 2, 1], [28, 3, 2, 1], blank],
                [blank, blank, [39, 3, 2, 1], blank],
            ],
        )

    def test_batch_check_raises_device_assert_on_corrupt_value(self) -> None:
        # A device assertion leaves the CUDA context unusable for later tests.
        child = textwrap.dedent("""
            import array
            import sys

            from cuda.bindings import driver as drv

            sys.path.insert(0, sys.argv[1])
            from cuda_test_utils import _unwrap, init_cuda_once
            from _kvcm2_test_kernels import ValueBatch

            init_cuda_once()
            stream = drv.CUstream(0)
            page = _unwrap(drv.cuMemAlloc(16))
            _unwrap(drv.cuMemsetD32Async(page, 0, 4, stream))

            batch = ValueBatch(array.array("I", [42]))
            batch.add(
                address=int(page),
                values_per_head=1,
                num_heads=1,
                page_tokens=1,
                layer=0,
                buffer=0,
                beam=0,
                token_offset=0,
                token_count=1,
            )
            batch.launch(stream, check=True)
            (result,) = drv.cuStreamSynchronize(stream)
            if result != drv.CUresult.CUDA_ERROR_ASSERT:
                raise RuntimeError(f"Expected CUDA_ERROR_ASSERT, got {result!r}")
            """)
        result = subprocess.run(
            [sys.executable, "-c", child, _TEST_DIR],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_batch_preserves_head_stride_across_payload_split(self) -> None:
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to inspect the encoded device values")

        init_cuda_once()
        page_tokens = 8192
        stream = cast(CudaStream, torch.cuda.current_stream().cuda_stream)
        source = array.array("I", range(1, page_tokens + 1))
        for count in (8178, 8179):
            with self.subTest(count=count):
                page = torch.zeros((2, page_tokens, 4), dtype=torch.int32, device="cuda")
                batch = ValueBatch(source)
                batch.add(
                    address=page[0, 1].data_ptr(),
                    values_per_head=1,
                    num_heads=2,
                    page_tokens=page_tokens,
                    layer=3,
                    buffer=2,
                    beam=1,
                    token_offset=2,
                    token_count=count,
                )
                batch.launch(stream, check=False)

                expected = torch.zeros_like(page, device="cpu")
                expected[:, 1 : count + 1, 0] = torch.arange(3, count + 3)
                expected[:, 1 : count + 1, 1:] = torch.tensor([3, 2, 1])
                torch.testing.assert_close(page.cpu(), expected)

    def test_partial_attention_fill_uses_each_heads_token_stride(self) -> None:
        init_cuda_once()
        page_tokens = 4
        value_size = ctypes.sizeof(Value)
        cfg = KVCacheManagerConfig(
            tokens_per_block=page_tokens,
            cache_tiers=[GpuCacheTierConfig(4 << 20)],
            layers=[AttentionLayerConfig(0, [BufferConfig("key", 2 * page_tokens * value_size)])],
        )
        manager = KVCacheManager(cfg)
        cache = manager.create_kv_cache()
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                self.assertTrue(cache.resume(handle))
                self.assertTrue(cache.resize(page_tokens))
                engine = FakeEngine(cfg, num_heads=2)
                engine.execute([Step(cache, [17], [])], handle)
                self.assertTrue(cache.resize(page_tokens, 1))
                engine.execute([Step(cache, [28], [17])], handle)

                layer = LayerId(0)
                mode = PageIndexMode.SHARED
                group = manager.get_layer_group_id(layer)
                page = int(cache.get_base_page_indices(group)[0])
                base = manager.get_mem_pool_base_address(layer, Role.KEY, mode)
                stride = manager.get_page_stride(layer, Role.KEY)
                for head in range(2):
                    address = MemAddress(base + stride * page + head * page_tokens * value_size)
                    values = debug_dump_tokens(address, value_size, 2, handle)
                    self.assertEqual([value.token for value in values], [17, 28])
                cache.close()
            stream.take_finish_event().synchronize()
        finally:
            if cache.status != _KVCache.Status.CLOSED:
                cache.close()
            manager.shutdown()


class _SparseAdvanceRig:
    """One sparse layer, a Batch over it, and raw access to its cells and host pages."""

    SENTINEL = 0xA5

    def __init__(self, ctypes, cudart, torch, manager, batch, handle, unit_tokens: int) -> None:
        self.ctypes = ctypes
        self.cudart = cudart
        self.torch = torch
        self.manager = manager
        self.batch = batch
        self.handle = handle
        self.unit_tokens = unit_tokens
        self.caches: list = []
        self.buffers = [BufferId(0, "key")]
        self.layer_group = manager.get_layer_group_id(0)
        self.units_per_page = TestSparseHistoryAdvance.TPB // unit_tokens
        self.unit_bytes = TestSparseHistoryAdvance.BUF // self.units_per_page
        self.pool = int(manager.get_mem_pool_base_address(LayerId(0), "key"))
        self.stride = manager.get_page_stride(LayerId(0), "key")
        self.arena = int(batch.get_sparse_cache_base_address(LayerId(0), "key"))
        self.width = manager.get_sparse_cache_max_in_flight_units(LayerId(0))

    def seat(self, history: int, capacity: int):
        """Seat a cache holding `history` tokens and room up to `capacity`.

        Resized before it joins, so its row is seeded with that history and the cache needs
        no write-back to leave again.
        """
        cache = self.manager.create_kv_cache()
        self.caches.append(cache)
        assert cache.resume(self.handle)
        assert cache.resize(capacity, history)
        self.batch.add_kv_cache(cache)
        return cache

    def publish(self) -> None:
        self.batch.wait_published()
        self.batch.publish()

    def units(self, begin_tokens: int, end_tokens: int) -> range:
        """The units a history watermark passes on its way from one token count to another."""
        return range(begin_tokens // self.unit_tokens, end_tokens // self.unit_tokens)

    def write_cells(self) -> list[list[int]]:
        """Each row's cells for its in-flight units, from the first unit above its history."""
        rows = self.batch.max_batch_size
        out = self.torch.full((rows, 1, self.width), 12345, dtype=self.torch.int32, device="cuda")
        # The fill runs on torch's stream, which the Batch's non-blocking stream does not follow.
        self.torch.cuda.synchronize()
        self.batch.prepare_sparse_write_indices(self.buffers, out, self.handle)
        self.torch.cuda.synchronize()
        return out[:, 0, :].tolist()

    def payload(self, unit: int, version: int) -> bytes:
        seed = unit + 1 + 1000 * version
        return bytes((i * seed + 13) % 251 for i in range(self.unit_bytes))

    def fill(self, cell: int, payload: bytes) -> None:
        """Write a unit's bytes into its cell, as the model would."""
        source = (self.ctypes.c_ubyte * self.unit_bytes).from_buffer(bytearray(payload))
        (err,) = self.cudart.cudaMemcpy(
            self.arena + cell * self.unit_bytes,
            self.ctypes.addressof(source),
            self.unit_bytes,
            self.cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
        )
        assert int(err) == 0

    def _host(self, cache, unit: int) -> int:
        pages = [int(x) for x in cache.get_base_page_indices(self.layer_group)]
        page, unit_in_page = divmod(unit, self.units_per_page)
        return self.pool + pages[page] * self.stride + unit_in_page * self.unit_bytes

    def poison(self, cache, units) -> None:
        """Mark the host bytes of `units`, so a write-back that reached them shows."""
        for unit in units:
            self.ctypes.memset(self._host(cache, unit), self.SENTINEL, self.unit_bytes)

    def landed(self, cache, unit: int) -> bytes:
        return self.ctypes.string_at(self._host(cache, unit), self.unit_bytes)

    @property
    def untouched(self) -> bytes:
        return bytes([self.SENTINEL]) * self.unit_bytes

    def advance(self, tokens: list[int]) -> None:
        """Advance every row by a count the device holds, and wait for the write-back."""
        advances = self.torch.tensor(tokens, dtype=self.torch.int32, device="cuda")
        self.batch.advance_sparse_history(advances)
        self.torch.cuda.synchronize()

    def histories(self) -> list[int]:
        """The histories the device holds, which are what a resolve reads."""
        self.torch.cuda.synchronize()
        return _introspection.batch_watermarks(self.batch)[0]


class TestSparseHistoryAdvance(unittest.TestCase):
    """advance_sparse_history: a step's write-back and watermark move, taken from the device.

    A step that writes several tokens per request and keeps a prefix of them produces the
    count kept on the device. These cover that the units a row keeps are written back and no
    others, that the watermark a resolve reads moves by that count while the member's own
    stays behind, that a publish leaves it alone, and what a member whose count is behind
    may and may not do.
    """

    TPB = 128
    BUF = 4096
    SELECTED = 2
    CELLS = 4
    # Not a multiple of four, so with four-token units the span ends inside a unit.
    IN_FLIGHT_TOKENS = 10
    # Four tokens short of a block boundary, so the in-flight span reaches into a second
    # host page at either unit size.
    HISTORY = TPB - 4
    CAPACITY = HISTORY + IN_FLIGHT_TOKENS
    # More members than the advance's CTA has threads, so some threads take two of them.
    WIDE_ROWS = 1100

    def setUp(self) -> None:
        init_cuda_once()

    @classmethod
    @contextlib.contextmanager
    def _rig(cls, unit_tokens: int = 1, rows: int = 1, partial_units: bool = False):
        try:
            import ctypes

            import cuda.bindings.runtime as cudart
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch and the CUDA bindings are needed to address raw memory")
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=cls.TPB,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 4)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig("key", cls.BUF, is_sparse=True),
                            # A pool group sizes its slots from its device-backed pools.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=cls.SELECTED,
                            max_cached_units=cls.CELLS * (cls.TPB // unit_tokens),
                            unit_tokens=unit_tokens,
                            include_partial_units=partial_units,
                        ),
                    )
                ],
                sparse_max_in_flight_tokens=1 if partial_units else cls.IN_FLIGHT_TOKENS,
            )
        )
        rig = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                # Held by the rig alone, so a test can drop the Batch by clearing rig.batch.
                rig = _SparseAdvanceRig(
                    ctypes,
                    cudart,
                    torch,
                    manager,
                    Batch(
                        manager,
                        handle,
                        max_batch_size=rows,
                        max_blocks_per_seq=8,
                        index_tables=manager.sparse_index_table_specs(),
                    ),
                    handle,
                    unit_tokens,
                )
                yield rig
        finally:
            if rig is not None:
                for cache in rig.caches:
                    if rig.batch is not None and rig.batch.row_of(cache) is not None:
                        rig.batch.remove_kv_cache(cache)
                    cache.close()
            manager.shutdown()

    def _write_in_flight(self, rig, cache, cells: list[int], history: int, version: int) -> dict:
        """Fill every in-flight unit's cell, and return what each unit was given."""
        in_flight = rig.units(history, self.CAPACITY)
        live = cells[: len(in_flight)]
        self.assertNotIn(BAD_PAGE_INDEX, live, f"a unit in flight has no cell: {cells}")
        written = {}
        for unit, cell in zip(in_flight, live):
            written[unit] = rig.payload(unit, version)
            rig.fill(cell, written[unit])
        return written

    def test_an_advance_writes_back_what_a_row_keeps_and_moves_the_watermark_a_resolve_reads(self):
        """The write-back stops at the count kept, and only the device's history moves.

        Every in-flight unit is written and its host bytes marked, so a write-back that ran
        to capacity instead of to the count kept shows in the units the row did not keep.
        """
        kept = 5
        for unit_tokens in (1, 4):
            with self.subTest(unit_tokens=unit_tokens), self._rig(unit_tokens) as rig:
                in_flight = rig.units(self.HISTORY, self.CAPACITY)
                passed = rig.units(self.HISTORY, self.HISTORY + kept)
                self.assertTrue(
                    0 < len(passed) < len(in_flight), "the advance must split the in-flight span"
                )
                cache = rig.seat(self.HISTORY, self.CAPACITY)
                rig.publish()
                written = self._write_in_flight(rig, cache, rig.write_cells()[0], self.HISTORY, 0)
                rig.poison(cache, in_flight)

                rig.advance([kept])

                for unit in in_flight:
                    expected = written[unit] if unit in passed else rig.untouched
                    self.assertEqual(
                        rig.landed(cache, unit),
                        expected,
                        f"unit {unit} was {'not ' if unit in passed else ''}written back",
                    )
                self.assertEqual(rig.histories(), [self.HISTORY + kept])
                self.assertTrue(rig.batch.history_on_device(0))
                self.assertEqual(
                    cache.history_length, self.HISTORY, "the member's own count moved with it"
                )

                # The host takes the count up once it has read it, with no flush of its own.
                rig.batch.wait_published()
                self.assertTrue(cache.resize(None, self.HISTORY + kept))
                rig.publish()
                self.assertEqual(rig.histories(), [self.HISTORY + kept])
                # The row kept no write-back record for that history, and the member leaves
                # without one.
                rig.batch.remove_kv_cache(cache)

    def test_advance_rejects_partial_units(self):
        with self._rig(unit_tokens=self.TPB, partial_units=True) as rig:
            rig.seat(self.HISTORY, self.HISTORY + 1)
            rig.publish()
            with self.assertRaisesRegex(RuntimeError, "includes partial units"):
                rig.advance([1])

    def test_one_advance_serves_every_row_by_its_own_count(self):
        """Rows keep different counts in one call, and a row that keeps nothing stays put."""
        with self._rig(rows=4) as rig:
            kept = [5, 0, 2]
            caches = [rig.seat(self.HISTORY, self.CAPACITY) for _ in range(4)]
            rig.batch.remove_kv_cache(caches.pop(1))
            rig.publish()
            cells = rig.write_cells()
            in_flight = rig.units(self.HISTORY, self.CAPACITY)
            written = []
            for row, cache in enumerate(caches):
                written.append(
                    self._write_in_flight(
                        rig, cache, cells[rig.batch.row_of(cache)], self.HISTORY, row
                    )
                )
                rig.poison(cache, in_flight)

            rows = rig.torch.tensor([3, 0, 2], dtype=rig.torch.int32, device="cuda")
            counts = rig.torch.tensor([2, 5, 0], dtype=rig.torch.int32, device="cuda")
            rig.torch.cuda.synchronize()
            rig.batch.advance_sparse_history(counts, rows)
            rig.torch.cuda.synchronize()

            for row, cache in enumerate(caches):
                passed = rig.units(self.HISTORY, self.HISTORY + kept[row])
                for unit in in_flight:
                    expected = written[row][unit] if unit in passed else rig.untouched
                    self.assertEqual(rig.landed(cache, unit), expected, f"row {row}, unit {unit}")
            histories = [self.HISTORY + 5, 0, self.HISTORY, self.HISTORY + 2]
            self.assertEqual(rig.histories(), histories)

            # Repeating the step with zero advances must not replay its old flush ranges.
            for cache in caches:
                rig.poison(cache, in_flight)
            counts.zero_()
            rig.torch.cuda.synchronize()
            rig.batch.advance_sparse_history(counts, rows)
            self.assertEqual(rig.histories(), histories)
            for cache in caches:
                for unit in in_flight:
                    self.assertEqual(rig.landed(cache, unit), rig.untouched)

    def test_a_map_wider_than_the_advance_threads_moves_every_row_once(self):
        """Each row moves by its own count, also where a thread takes several members."""
        rows = self.WIDE_ROWS
        room = self.CAPACITY - self.HISTORY
        with self._rig(rows=rows) as rig:
            for _ in range(rows):
                rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            # In reverse, so no member's position in the map is its row.
            order = list(reversed(range(rows)))
            batch_rows = rig.torch.tensor(order, dtype=rig.torch.int32, device="cuda")
            counts = rig.torch.tensor(
                [row % (room + 1) for row in order], dtype=rig.torch.int32, device="cuda"
            )
            rig.torch.cuda.synchronize()
            rig.batch.advance_sparse_history(counts, batch_rows)
            rig.torch.cuda.synchronize()
            self.assertEqual(
                rig.histories(), [self.HISTORY + row % (room + 1) for row in range(rows)]
            )

    def test_a_publish_leaves_a_history_the_device_advanced(self):
        """A row is published from its member's count when it is seated, and not again.

        The first member's own count stays behind the device's throughout, which is where a
        host that has not yet read a step's count stands when it publishes for the next one.
        """
        with self._rig(rows=2) as rig:
            first = rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            rig.advance([5, 0])
            self.assertEqual(rig.histories(), [self.HISTORY + 5, 0])

            # A second member joins: its row is seeded from its own count, and the first
            # row keeps the device's.
            second = rig.seat(64, 70)
            rig.publish()
            self.assertEqual(rig.histories(), [self.HISTORY + 5, 64])
            self.assertEqual(first.history_length, self.HISTORY)

            rig.advance([0, 3])
            rig.publish()
            self.assertEqual(rig.histories(), [self.HISTORY + 5, 67])

            # Catching up changes nothing on the device.
            rig.batch.wait_published()
            self.assertTrue(first.resize(None, self.HISTORY + 5))
            rig.publish()
            self.assertEqual(rig.histories(), [self.HISTORY + 5, 67])

            # The device's history leaves with the member, and the next occupant of the row
            # is published from its own count.
            rig.batch.remove_kv_cache(first)
            rig.publish()
            self.assertEqual(rig.histories(), [0, 67])
            rig.seat(32, 40)
            rig.publish()
            self.assertEqual(rig.histories(), [32, 67])
            self.assertFalse(rig.batch.history_on_device(0))
            self.assertTrue(rig.batch.history_on_device(1))
            self.assertEqual(second.history_length, 64)

    def test_a_unit_a_step_did_not_keep_is_rewritten_in_place_and_written_back_once_kept(self):
        """Two steps over one span: what the first did not keep, the second overwrites.

        The member's own count never moves, and a publish runs between the steps, so the
        second step's cells are found from the device's history alone. With four-token units
        the first step keeps too few tokens to complete a unit: nothing is written back, and
        the unit reaches its host page with the second step's bytes.
        """
        first_kept, second_kept = 2, 3
        for unit_tokens in (1, 4):
            with self.subTest(unit_tokens=unit_tokens), self._rig(unit_tokens) as rig:
                in_flight = rig.units(self.HISTORY, self.CAPACITY)
                cache = rig.seat(self.HISTORY, self.CAPACITY)
                rig.publish()
                first_cells = rig.write_cells()[0]
                first = self._write_in_flight(rig, cache, first_cells, self.HISTORY, 0)
                rig.poison(cache, in_flight)
                rig.advance([first_kept])

                after_first = self.HISTORY + first_kept
                rig.publish()
                second_cells = rig.write_cells()[0]
                still_in_flight = rig.units(after_first, self.CAPACITY)
                offset = still_in_flight[0] - in_flight[0]
                self.assertEqual(
                    second_cells[: len(still_in_flight)],
                    first_cells[offset : offset + len(still_in_flight)],
                    "a unit the first step did not keep must keep its cell",
                )
                second = self._write_in_flight(rig, cache, second_cells, after_first, 1)
                rig.advance([second_kept])

                after_second = after_first + second_kept
                kept_by_first = rig.units(self.HISTORY, after_first)
                kept_by_second = rig.units(after_first, after_second)
                self.assertTrue(kept_by_second, "the second step must complete a unit")
                for unit in in_flight:
                    if unit in kept_by_first:
                        expected = first[unit]
                    elif unit in kept_by_second:
                        expected = second[unit]
                    else:
                        expected = rig.untouched
                    self.assertEqual(rig.landed(cache, unit), expected, f"unit {unit}")
                self.assertEqual(rig.histories(), [after_second])
                self.assertEqual(cache.history_length, self.HISTORY)

    def test_a_member_leaves_with_its_count_behind_and_returns_once_it_has_caught_up(self):
        """A member may leave before the host has read what its last step kept.

        Nothing waits for the write-back before the removal. It is ordered ahead of the
        lease reset on the Batch's stream, so what the row kept is in its host pages once
        both have run. The member takes the count up while it is out, and its row is seeded
        from that when it is seated again.
        """
        kept = 5
        with self._rig() as rig:
            in_flight = rig.units(self.HISTORY, self.CAPACITY)
            passed = rig.units(self.HISTORY, self.HISTORY + kept)
            cache = rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            written = self._write_in_flight(rig, cache, rig.write_cells()[0], self.HISTORY, 0)
            rig.poison(cache, in_flight)
            advances = rig.torch.tensor([kept], dtype=rig.torch.int32, device="cuda")
            rig.batch.advance_sparse_history(advances)

            # Before anything waits for the write-back: it is ordered ahead of the lease
            # reset on the Batch's stream.
            rig.batch.remove_kv_cache(cache)
            rig.torch.cuda.synchronize()
            for unit in passed:
                self.assertEqual(rig.landed(cache, unit), written[unit], f"unit {unit}")
            self.assertEqual(cache.history_length, self.HISTORY)

            self.assertTrue(cache.resize(None, self.HISTORY + kept))
            row = rig.batch.add_kv_cache(cache)
            rig.publish()
            self.assertEqual(rig.histories(), [self.HISTORY + kept])
            self.assertFalse(rig.batch.history_on_device(row))
            # The cells above the new history are fresh ones: the lease came back empty.
            cells = rig.write_cells()[0]
            remaining = rig.units(self.HISTORY + kept, self.CAPACITY)
            self.assertNotIn(BAD_PAGE_INDEX, cells[: len(remaining)])

    def test_an_advance_refuses_a_member_the_device_has_not_been_told_of(self):
        """The kernel reads a row through what the last publish carried."""
        with self._rig() as rig:
            rig.seat(self.HISTORY, self.CAPACITY)
            advances = rig.torch.zeros(1, dtype=rig.torch.int32, device="cuda")
            # The fill runs on torch's stream, which the Batch's stream does not follow.
            rig.torch.cuda.synchronize()
            with self.assertRaisesRegex(RuntimeError, "seated after the last publish"):
                rig.batch.advance_sparse_history(advances)
            self.assertFalse(rig.batch.history_on_device(0))
            rig.publish()
            rig.batch.advance_sparse_history(advances)
            self.assertTrue(rig.batch.history_on_device(0))

    def test_an_advance_refuses_a_member_that_left_since_the_last_publish(self):
        """The device takes the row for a member until the next publish."""
        with self._rig(rows=2) as rig:
            rig.seat(self.HISTORY, self.CAPACITY)
            leaving = rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            rig.batch.remove_kv_cache(leaving)
            advances = rig.torch.zeros(2, dtype=rig.torch.int32, device="cuda")
            with self.assertRaisesRegex(Exception, "left since"):
                rig.batch.advance_sparse_history(advances)
            count = rig.torch.zeros(1, dtype=rig.torch.int32, device="cuda")
            row = rig.torch.zeros(1, dtype=rig.torch.int32, device="cuda")
            # The fills run on torch's stream, which the Batch's stream does not follow.
            rig.torch.cuda.synchronize()
            with self.assertRaisesRegex(Exception, "left since"):
                rig.batch.advance_sparse_history(count, row)
            self.assertFalse(rig.batch.history_on_device(0))
            rig.publish()
            rig.batch.advance_sparse_history(advances)
            self.assertTrue(rig.batch.history_on_device(0))

    def test_a_sleep_keeps_the_history_the_device_holds(self):
        """A preserving sleep keeps the device's count and the in-flight cells.

        The sleep refuses an advance, and the next advance after it writes back from where
        the device left off.
        """
        with self._rig() as rig:
            cache = rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            written = self._write_in_flight(rig, cache, rig.write_cells()[0], self.HISTORY, 0)
            rig.advance([2])

            rig.manager.release_gpu_memory(discard=False)
            advances = rig.torch.tensor([3], dtype=rig.torch.int32, device="cuda")
            rig.torch.cuda.synchronize()
            with self.assertRaisesRegex(RuntimeError, "Batch memory is released"):
                rig.batch.advance_sparse_history(advances)
            rig.manager.materialize_gpu_memory()

            self.assertTrue(rig.batch.history_on_device(0))
            self.assertEqual(rig.histories(), [self.HISTORY + 2])
            remaining = rig.units(self.HISTORY + 2, self.CAPACITY)
            rig.poison(cache, remaining)
            rig.advance([3])
            passed = rig.units(self.HISTORY + 2, self.HISTORY + 5)
            for unit in remaining:
                expected = written[unit] if unit in passed else rig.untouched
                self.assertEqual(rig.landed(cache, unit), expected, f"unit {unit}")
            self.assertEqual(rig.histories(), [self.HISTORY + 5])

    def test_a_batch_dropped_while_asleep_lets_a_row_the_device_advances_go(self):
        """A Batch dropped while asleep lets go of a row the device advances.

        The row keeps no write-back record, as on removal: each advance issued its own, and
        the member takes the count up with no flush.
        """
        with self._rig() as rig:
            cache = rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            rig.advance([2])
            rig.batch.wait_published()
            self.assertTrue(cache.resize(None, self.HISTORY + 2))

            rig.manager.release_gpu_memory(discard=False)
            rig.batch = None
            gc.collect()
            rig.manager.materialize_gpu_memory()

            self.assertTrue(rig.manager.is_memory_ready())
            self.assertIsNone(cache.batch_row, "the dropped Batch still holds the member")
            self.assertTrue(cache.is_active)
            self.assertEqual(cache.history_length, self.HISTORY + 2)

    def test_an_advance_takes_one_count_per_row(self):
        with self._rig(rows=2) as rig:
            rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            short = rig.torch.zeros(1, dtype=rig.torch.int32, device="cuda")
            with self.assertRaisesRegex(RuntimeError, "one entry per batch row"):
                rig.batch.advance_sparse_history(short)
            with self.assertRaisesRegex(RuntimeError, "same positive length"):
                rig.batch.advance_sparse_history(short, short.repeat(2))
            with self.assertRaisesRegex(Exception, "every published member"):
                rig.batch.advance_sparse_history(short.repeat(2), short.repeat(2))

    def test_a_host_flush_may_only_repeat_the_history_of_a_row_the_device_advances(self):
        """The member's count may be behind, so a range taken from it would be wrong."""
        with self._rig() as rig:
            cache = rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            rig.advance([5])
            rig.batch.flush_sparse_units([cache.history_length])
            with self.assertRaisesRegex(Exception, "advanced on the device"):
                rig.batch.flush_sparse_units([self.HISTORY + 5])

    def test_a_row_the_device_advances_cannot_be_moved(self):
        with self._rig(rows=2) as rig:
            rig.seat(self.HISTORY, self.CAPACITY)
            rig.publish()
            rig.advance([5, 0])
            with self.assertRaisesRegex(Exception, "not supported yet"):
                rig.batch.move(1, 0)

    def test_a_manager_without_a_sparse_cache_has_no_history_to_advance(self):
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")
        manager = TestBatch._manager()
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=1, max_blocks_per_seq=4
                )
                advances = torch.zeros(1, dtype=torch.int32, device="cuda")
                with self.assertRaisesRegex(Exception, "no sparse cache"):
                    batch.advance_sparse_history(advances)
        finally:
            manager.shutdown()

    def test_an_advance_past_capacity_stops_the_process(self):
        """Tokens above a row's capacity were never written, so there is nothing to keep.

        The advance stops the device instead of moving the watermark over them.
        """
        self._assert_the_advance_stops_its_process("_advance_a_row_past_its_capacity")

    def test_an_advance_naming_a_row_twice_stops_the_process(self):
        """Two entries for one row would race on its history and leave another member out."""
        self._assert_the_advance_stops_its_process("_advance_naming_a_row_twice")

    def test_an_advance_naming_a_row_twice_far_apart_stops_the_process(self):
        """The repeat is caught where one thread takes the first entry and another the last."""
        self._assert_the_advance_stops_its_process("_advance_naming_a_row_twice_far_apart")

    def test_an_advance_naming_a_free_row_stops_the_process(self):
        """A map names members only, so a free row in it stands where a member should."""
        self._assert_the_advance_stops_its_process("_advance_naming_a_free_row")

    def _assert_the_advance_stops_its_process(self, entry: str) -> None:
        """Run ``entry`` in a process of its own and require its advance to stop the device.

        A stopped device is unusable to the process that stopped it.
        """
        try:
            import torch  # noqa: F401
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import runpy, sys; runpy.run_path(sys.argv[1])[{entry!r}]()",
                os.path.abspath(__file__),
            ],
            env=_env_outside_the_mpi_job(),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        output = result.stdout + result.stderr
        self.assertRegex(result.stdout, rf"(?s){_ADVANCE_STOPPED}: .*(?:{_DEVICE_STOP})", output)
        self.assertNotIn(_ADVANCE_RETURNED, result.stdout, output)


_ADVANCE_STOPPED = "SPARSE_ADVANCE_STOPPED"
_ADVANCE_RETURNED = "SPARSE_ADVANCE_RETURNED"


def _advance_a_row_past_its_capacity() -> None:
    """Advance a row one token further than its capacity reaches, and say what happened.

    The entry point of a process of its own: once the advance stops the device nothing here
    can use it again, so the process leaves without running the destructors that would try.
    """
    init_cuda_once()
    cls = TestSparseHistoryAdvance
    with cls._rig() as rig:
        rig.seat(cls.HISTORY, cls.CAPACITY)
        rig.publish()
        try:
            rig.advance([cls.CAPACITY - cls.HISTORY + 1])
        except RuntimeError as error:
            print(f"{_ADVANCE_STOPPED}: {error}", flush=True)
        else:
            print(f"{_ADVANCE_RETURNED}: {rig.histories()}", flush=True)
        os._exit(0)


def _advance_naming_a_row_twice() -> None:
    """Advance two members through a map that names the first row twice, and say what happened.

    The entry point of a process of its own, like ``_advance_a_row_past_its_capacity``.
    """
    init_cuda_once()
    cls = TestSparseHistoryAdvance
    with cls._rig(rows=2) as rig:
        rig.seat(cls.HISTORY, cls.CAPACITY)
        rig.seat(cls.HISTORY, cls.CAPACITY)
        rig.publish()
        rows = rig.torch.zeros(2, dtype=rig.torch.int32, device="cuda")
        counts = rig.torch.ones(2, dtype=rig.torch.int32, device="cuda")
        # The inputs are filled on torch's stream, which the Batch's stream does not follow.
        rig.torch.cuda.synchronize()
        try:
            rig.batch.advance_sparse_history(counts, rows)
            rig.torch.cuda.synchronize()
        except RuntimeError as error:
            print(f"{_ADVANCE_STOPPED}: {error}", flush=True)
        else:
            print(f"{_ADVANCE_RETURNED}: {rig.histories()}", flush=True)
        os._exit(0)


def _advance_naming_a_row_twice_far_apart() -> None:
    """Advance a wide map whose last entry repeats its first row, and say what happened.

    The map has more entries than the advance's CTA has threads, so the two entries naming
    the row are taken in different passes. The entry point of a process of its own, like
    ``_advance_a_row_past_its_capacity``.
    """
    init_cuda_once()
    cls = TestSparseHistoryAdvance
    rows = cls.WIDE_ROWS
    with cls._rig(rows=rows) as rig:
        for _ in range(rows):
            rig.seat(cls.HISTORY, cls.CAPACITY)
        rig.publish()
        order = list(range(rows))
        order[-1] = order[0]
        batch_rows = rig.torch.tensor(order, dtype=rig.torch.int32, device="cuda")
        counts = rig.torch.ones(rows, dtype=rig.torch.int32, device="cuda")
        # The inputs are filled on torch's stream, which the Batch's stream does not follow.
        rig.torch.cuda.synchronize()
        try:
            rig.batch.advance_sparse_history(counts, batch_rows)
            rig.torch.cuda.synchronize()
        except RuntimeError as error:
            print(f"{_ADVANCE_STOPPED}: {error}", flush=True)
        else:
            print(f"{_ADVANCE_RETURNED}: {rig.histories()}", flush=True)
        os._exit(0)


def _advance_naming_a_free_row() -> None:
    """Advance the one member through a map naming the free row instead, and say what happened.

    The entry point of a process of its own, like ``_advance_a_row_past_its_capacity``.
    """
    init_cuda_once()
    cls = TestSparseHistoryAdvance
    with cls._rig(rows=2) as rig:
        rig.seat(cls.HISTORY, cls.CAPACITY)
        rig.publish()
        rows = rig.torch.ones(1, dtype=rig.torch.int32, device="cuda")
        counts = rig.torch.ones(1, dtype=rig.torch.int32, device="cuda")
        # The inputs are filled on torch's stream, which the Batch's stream does not follow.
        rig.torch.cuda.synchronize()
        try:
            rig.batch.advance_sparse_history(counts, rows)
            rig.torch.cuda.synchronize()
        except RuntimeError as error:
            print(f"{_ADVANCE_STOPPED}: {error}", flush=True)
        else:
            print(f"{_ADVANCE_RETURNED}: {rig.histories()}", flush=True)
        os._exit(0)


class TestBatch(unittest.TestCase):
    """Row order and the device-side page table the sparse fetch reads."""

    BAD = BAD_PAGE_INDEX

    def setUp(self) -> None:
        init_cuda_once()

    @staticmethod
    def _manager() -> KVCacheManager:
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=128,
                cache_tiers=[GpuCacheTierConfig(4 << 20)],
                layers=[AttentionLayerConfig(0, [BufferConfig("key", 4096)])],
            )
        )

    def test_device_arrays_are_consumable_as_dlpack(self) -> None:
        """The page table and watermarks are what a caller actually receives.

        Imported lazily: the fast-mode path deliberately avoids loading the whole package.
        """
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to consume a DLPack array")

        manager = self._manager()
        try:
            batch = Batch(
                manager, NULL_STREAM, index_tables=[], max_batch_size=2, max_blocks_per_seq=4
            )
            lg_id = manager.get_layer_group_id(0)
            table = torch.from_dlpack(_introspection.batch_gpu_coalesced_page_table(batch, lg_id))
            history = torch.from_dlpack(batch.history_lengths())
            capacity = torch.from_dlpack(batch.capacities())

            self.assertEqual(tuple(table.shape), (2, 4))
            self.assertEqual(tuple(history.shape), (2,))
            self.assertEqual(tuple(capacity.shape), (2,))
            for arr in (table, history, capacity):
                self.assertEqual(arr.dtype, torch.int32)
                self.assertEqual(arr.device.type, "cuda")
            # Unoccupied rows: absent blocks, and nothing eligible.
            self.assertTrue(bool((table == BAD_PAGE_INDEX).all()))
            self.assertTrue(bool((history == 0).all()))
            self.assertTrue(bool((capacity == 0).all()))
            self.assertEqual(_introspection.batch_page_table(batch, lg_id), [self.BAD] * 8)
        finally:
            manager.shutdown()

    def test_sparse_leases_are_staged_per_row(self):
        """What is mirrored is the handle, not the memory: the reservation stays per request.

        A view appears for a member holding one and stays absent for a free row, so the
        fetch can tell the two apart.
        """
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=128,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                # The cache arena is reserved up front, so a sparse deployment must say
                # how many requests run together.
                constraints=[
                    BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=0)] * 4)
                ],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig(
                                "key",
                                4096,
                                is_sparse=True,
                            ),
                            # A pool group is sized from its device-backed pools, so a sparse layer
                            # carries one. This is also the shape a model uses: an indexer and the
                            # data it selects over are one attention computation.
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=2, max_cached_units=4, unit_tokens=128
                        ),
                    )
                ],
            )
        )
        cache = None
        batch = None
        try:
            lg_id = manager.get_layer_group_id(0)
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager,
                    handle,
                    max_batch_size=2,
                    max_blocks_per_seq=4,
                    index_tables=manager.sparse_index_table_specs(),
                )
                # Before anyone resumes, no reservation exists, so no view does either.
                batch.publish()
                self.assertEqual(_introspection.batch_sparse_entries_per_row(batch, lg_id), [0, 0])

                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                batch.publish()
                entries = _introspection.batch_sparse_entries_per_row(batch, lg_id)
                self.assertEqual(entries[0], manager.get_sparse_cache_max_units(0))
                self.assertEqual(entries[1], 0, "the free row stays absent")

                # Leaving releases the reservation, so the view must go with it rather than
                # leaving the fetch a handle into freed memory. A member is removed before
                # it suspends -- suspending in place would write its row behind the Batch's
                # back.
                batch.wait_published()
                batch.remove_kv_cache(cache)
                cache.suspend()
                batch.publish()
                self.assertEqual(_introspection.batch_sparse_entries_per_row(batch, lg_id), [0, 0])
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_membership_slots_and_hole_reuse(self) -> None:
        """Rows are stable slots: removing a middle member opens a visible hole that is reused."""
        manager = self._manager()
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=3, max_blocks_per_seq=4
                )
                self.assertEqual(batch.num_kv_caches, 0)
                self.assertTrue(batch.is_contiguous, "an empty batch has no hole")

                caches = [manager.create_kv_cache() for _ in range(3)]
                for idx, cache in enumerate(caches):
                    self.assertTrue(cache.resume(handle))
                    self.assertEqual(batch.add_kv_cache(cache), idx)
                self.assertEqual(batch.num_kv_caches, 3)
                self.assertTrue(batch.is_contiguous)

                # Removing the middle member must not shift the ones after it.
                batch.remove_kv_cache(caches[1])
                self.assertEqual(batch.num_kv_caches, 2)
                self.assertFalse(batch.is_contiguous)
                self.assertEqual(batch.row_of(caches[2]), 2)
                self.assertEqual(batch.row_of(caches[1]), None)

                # Refilling the hole closes it; dropping the tail never opens one.
                fourth = manager.create_kv_cache()
                self.assertTrue(fourth.resume(handle))
                self.assertEqual(batch.add_kv_cache(fourth), 1, "the hole is reused")
                self.assertTrue(batch.is_contiguous)
                batch.remove_kv_cache(caches[2])
                self.assertEqual(batch.num_kv_caches, 2)
                self.assertTrue(batch.is_contiguous)

                for cache in (*caches, fourth):
                    if batch.row_of(cache) is not None:
                        batch.remove_kv_cache(cache)
                    cache.close()
        finally:
            manager.shutdown()

    def test_a_taken_row_is_refused_rather_than_overwritten(self):
        """Seating over a member, beyond max_batch_size, or into a full batch is refused."""
        manager = self._manager()
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=2, max_blocks_per_seq=4
                )
                first = manager.create_kv_cache()
                second = manager.create_kv_cache()
                third = manager.create_kv_cache()
                for cache in (first, second, third):
                    self.assertTrue(cache.resume(handle))
                self.assertEqual(batch.add_kv_cache(first, 0), 0)

                with self.assertRaisesRegex(Exception, "already occupied"):
                    batch.add_kv_cache(second, 0)
                with self.assertRaisesRegex(Exception, "beyond max_batch_size"):
                    batch.add_kv_cache(second, 2)
                # Neither attempt seated it, and neither disturbed the member already there.
                self.assertEqual(batch.row_of(second), None)
                self.assertEqual(batch.row_of(first), 0)
                self.assertEqual(batch.num_kv_caches, 1)

                # The row it was refused is still free; filling it makes the batch full.
                self.assertEqual(batch.add_kv_cache(second), 1)
                with self.assertRaisesRegex(Exception, "full"):
                    batch.add_kv_cache(third)
                batch.remove_kv_cache(first)
                batch.remove_kv_cache(second)
                first.close()
                second.close()
                third.close()
        finally:
            manager.shutdown()

    def test_indexing_a_row_gives_its_member_or_none(self) -> None:
        """The inverse of row_of(). None is an empty row, never a bad index."""
        manager = self._manager()
        caches = []
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=3, max_blocks_per_seq=4
                )
                cache = manager.create_kv_cache()
                caches.append(cache)
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache, 1)

                seated = batch[1]
                self.assertIsNotNone(seated)
                # Compared through row_of rather than identity: whether nanobind hands back
                # the same Python object is its business, not this API's contract.
                self.assertEqual(batch.row_of(seated), 1)
                self.assertIsNone(batch[0], "a free row reads as empty")
                self.assertIsNone(batch[2])

                # Out of range is a different answer from empty, and must not be confusable.
                for bad in (3, -1, 99):
                    with self.assertRaises(IndexError):
                        batch[bad]
        finally:
            for cache in caches:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_move_carries_bindings_and_watermarks_to_the_empty_row(self) -> None:
        try:
            import torch
        except ImportError:  # pragma: no cover - fast mode without torch
            raise unittest.SkipTest("torch is needed to pass device arrays")

        manager = self._manager()
        caches = []
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=3, max_blocks_per_seq=4
                )
                lg = manager.get_layer_group_id(0)
                table = torch.from_dlpack(_introspection.batch_gpu_coalesced_page_table(batch, lg))
                address = table.data_ptr()
                for history in (17, 31):
                    cache = manager.create_kv_cache()
                    caches.append(cache)
                    self.assertTrue(cache.resume(handle))
                    self.assertTrue(cache.resize(128, history))
                    batch.add_kv_cache(cache)
                batch.flush_sparse_units([17, 31, 0])
                batch.publish()

                # Row 1 to the free row 2. Row 0 is a bystander and must not move.
                batch.move(2, 1)
                self.assertEqual([batch.row_of(cache) for cache in caches], [0, 2])
                self.assertEqual(batch.flushed_history(2), 31, "the watermark travels")
                self.assertEqual(batch.flushed_history(0), 17, "the bystander is untouched")

                batch.publish()
                torch.cuda.synchronize()
                self.assertEqual(table.data_ptr(), address, "device tables keep their addresses")
                self.assertEqual(table[0].tolist(), list(caches[0].get_base_page_indices(lg)))
                self.assertEqual(table[2].tolist(), list(caches[1].get_base_page_indices(lg)))
                self.assertTrue(
                    bool((table[1] == BAD_PAGE_INDEX).all()),
                    "the vacated row publishes as free, not as a stale copy of the member",
                )
                self.assertEqual(torch.from_dlpack(batch.history_lengths()).tolist(), [17, 0, 31])
                self.assertEqual(torch.from_dlpack(batch.capacities()).tolist(), [128, 0, 128])
        finally:
            for cache in caches:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_move_rejects_a_bad_pair_without_changing_rows(self) -> None:
        manager = self._manager()
        caches = []
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=3, max_blocks_per_seq=4
                )
                for _ in range(2):
                    cache = manager.create_kv_cache()
                    caches.append(cache)
                    self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(caches[0], 0)
                batch.add_kv_cache(caches[1], 1)

                # Matched on the message rather than the type, so each case is pinned to the
                # reason it is refused: a type alone would not distinguish them.
                #
                # (dst, src). dst == src is both faults at once, and is reported as the
                # occupied destination -- a row cannot be occupied and empty together.
                rejected = {
                    (0, 1): "destination row is already occupied",
                    (1, 1): "destination row is already occupied",
                    (0, 0): "destination row is already occupied",
                    (1, 2): "source row holds no member",
                    (3, 0): "beyond max_batch_size",
                    (2, 3): "beyond max_batch_size",
                    (-1, 0): "beyond max_batch_size",
                    (2, -1): "beyond max_batch_size",
                }
                for (dst, src), message in rejected.items():
                    with self.assertRaisesRegex(Exception, message):
                        batch.move(dst, src)
                    self.assertEqual([batch.row_of(cache) for cache in caches], [0, 1])

                # Still usable afterwards: a refusal must not have half-moved anything.
                batch.move(2, 1)
                self.assertEqual([batch.row_of(cache) for cache in caches], [0, 2])
        finally:
            for cache in caches:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_the_batch_keeps_a_seated_member_alive(self):
        """A caller may keep only the Batch: seating is what holds the cache up.

        Dropping the caller's reference and then getting the cache back from the Batch is
        the whole contract -- if the row held a raw pointer the object would already be
        gone, and what came back would name freed memory.
        """
        manager = self._manager()
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=2, max_blocks_per_seq=4
                )
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                row = batch.add_kv_cache(cache)

                # Drop the caller's only reference. Were the row raw, this would destroy the
                # cache and poison on the way out, since a member must not outlive its row.
                del cache
                self.assertEqual(batch.num_kv_caches, 1)

                # Leaving hands it back, still usable -- which a dangling row could not do.
                returned = batch.remove_row(row)
                self.assertIsNotNone(returned)
                self.assertEqual(batch.num_kv_caches, 0)
                self.assertEqual(batch.row_of(returned), None)
                returned.close()

                # A row nobody occupies has nothing to hand back.
                self.assertIsNone(batch.remove_row(0))
        finally:
            manager.shutdown()

    def test_batch_destruction_releases_python_callback_with_gil(self):
        """The final cache reference can own a Python callback through native code."""
        import weakref

        class Priority:
            def __call__(self, ordinal, lifecycle):
                return 0

        manager = self._manager()
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=1, max_blocks_per_seq=4
                )
                callback = Priority()
                reference = weakref.ref(callback)
                cache = manager.create_kv_cache(custom_priority_callback=callback)
                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                del cache, callback
                self.assertIsNotNone(reference())
                del batch
                self.assertIsNone(reference())
        finally:
            manager.shutdown()

    def test_membership_is_exclusive(self):
        manager = self._manager()
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                one = Batch(
                    manager, handle, index_tables=[], max_batch_size=2, max_blocks_per_seq=4
                )
                two = Batch(
                    manager, handle, index_tables=[], max_batch_size=2, max_blocks_per_seq=4
                )
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                one.add_kv_cache(cache)
                with self.assertRaisesRegex(Exception, "at most one Batch"):
                    two.add_kv_cache(cache)
                one.remove_kv_cache(cache)
                # Free to join another batch once released.
                two.add_kv_cache(cache)
                two.remove_kv_cache(cache)
                cache.close()
        finally:
            manager.shutdown()

    def test_beam_search_is_refused_rather_than_half_mirrored(self):
        """Only beam 0 is staged, so a wider request would have every beam read beam 0."""
        # Partial commit forbids beam_width changes, so this manager disables it.
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=128,
                cache_tiers=[GpuCacheTierConfig(64 << 20), HostCacheTierConfig(64 << 20)],
                layers=[AttentionLayerConfig(0, [BufferConfig("key", 4096)])],
                enable_partial_commit=False,
            )
        )
        cache = None
        try:
            batch = Batch(
                manager, NULL_STREAM, index_tables=[], max_batch_size=1, max_blocks_per_seq=4
            )
            cache = manager.create_kv_cache()
            cache.beam_width = 2
            with self.assertRaisesRegex(Exception, "beam"):
                batch.add_kv_cache(cache)
            self.assertEqual(batch.row_of(cache), None, "a refused member takes no row")
        finally:
            if cache is not None:
                cache.close()
            manager.shutdown()

    def test_publish_mirrors_and_republishes_after_waiting(self) -> None:
        """wait_published is a no-op when idle, publish mirrors rows, and waiting allows republish."""
        manager = self._manager()
        cache = None
        batch = None
        try:
            lg_id = manager.get_layer_group_id(0)
            cache = manager.create_kv_cache()
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=2, max_blocks_per_seq=8
                )
                batch.wait_published()
                batch.wait_published()

                self.assertTrue(cache.resume(handle))
                batch.add_kv_cache(cache)
                cache.resize(256, 0)  # 128-token blocks, so two of them
                batch.publish()
                table = _introspection.batch_page_table(batch, lg_id)

                row = list(cache.get_base_page_indices(lg_id))
                self.assertEqual(len(row), 8)
                self.assertEqual(table[:8], row, "row 0 mirrors the member")
                self.assertTrue(all(i != self.BAD for i in row[:2]), row)
                self.assertEqual(row[2:], [self.BAD] * 6, "past the member's blocks")
                self.assertEqual(table[8:], [self.BAD] * 8)

                batch.wait_published()
                cache.resize(512, 0)
                batch.publish()
                second = _introspection.batch_page_table(batch, lg_id)
                self.assertEqual(second[:8], list(cache.get_base_page_indices(lg_id)))
                self.assertEqual(sum(i != self.BAD for i in second[:8]), 4)
                self.assertEqual(second[8:], [self.BAD] * 8)
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_batch_resize_advances_every_member_and_publishes_watermarks(self) -> None:
        """One transfer carries both watermarks and page tables for all rows."""
        manager = self._manager()
        caches = []
        batch = None
        try:
            lg_id = manager.get_layer_group_id(0)
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=3, max_blocks_per_seq=8
                )
                for _ in range(2):
                    cache = manager.create_kv_cache()
                    caches.append(cache)
                    self.assertTrue(cache.resume(handle))
                    batch.add_kv_cache(cache)

                results = batch.resize([256, 384, None], [0, 0, None])
                self.assertEqual(results, [True, True, False])
                self.assertEqual(caches[0].capacity, 256)
                self.assertEqual(caches[1].capacity, 384)
                table = _introspection.batch_page_table(batch, lg_id)
                self.assertEqual(sum(1 for i in table[0:8] if i != self.BAD), 2)
                self.assertEqual(sum(1 for i in table[8:16] if i != self.BAD), 3)
                self.assertEqual(table[16:24], [self.BAD] * 8, "the free row stays absent")

                batch.resize([256, 384, None], [128, 256, None])
                history, capacity = _introspection.batch_watermarks(batch)
                self.assertEqual(history, [128, 256, 0])
                self.assertEqual(capacity, [256, 384, 0], "a free row reads as nothing eligible")
                table = _introspection.batch_page_table(batch, lg_id)
                for row, hist in enumerate(history):
                    num_blocks = hist // 128
                    valid = table[row * 8 : row * 8 + num_blocks]
                    self.assertTrue(
                        all(i != self.BAD for i in valid),
                        f"row {row} must have {num_blocks} valid entries, got {valid}",
                    )
        finally:
            for cache in caches:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_removed_and_rejoined_row_updates_watermarks_and_page_table(self) -> None:
        """Removal clears watermarks and page table; a pre-advanced rejoin publishes its own."""
        manager = self._manager()
        caches = []
        batch = None
        try:
            lg_id = manager.get_layer_group_id(0)
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=1, max_blocks_per_seq=8
                )
                first = manager.create_kv_cache()
                caches.append(first)
                self.assertTrue(first.resume(handle))
                self.assertTrue(first.resize(256, 128))
                batch.add_kv_cache(first)
                batch.resize([256], [128])
                self.assertEqual(_introspection.batch_watermarks(batch)[0], [128])

                batch.remove_kv_cache(first)
                batch.publish()
                self.assertEqual(_introspection.batch_watermarks(batch), ([0], [0]))
                self.assertEqual(_introspection.batch_page_table(batch, lg_id), [self.BAD] * 8)

                batch.wait_published()
                second = manager.create_kv_cache()
                caches.append(second)
                self.assertTrue(second.resume(handle))
                self.assertTrue(second.resize(384, 256))
                batch.add_kv_cache(second)
                batch.publish()
                self.assertEqual(
                    _introspection.batch_watermarks(batch),
                    ([256], [384]),
                    "the row must describe the member that now occupies it",
                )
                self.assertEqual(
                    _introspection.batch_page_table(batch, lg_id),
                    list(second.get_base_page_indices(lg_id)),
                )
        finally:
            for cache in caches:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_history_may_not_outrun_the_capacity_the_row_already_had(self):
        """batch.resize validates list lengths and rejects history beyond prior capacity or decreasing."""
        manager = self._manager()
        cache = None
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=2, max_blocks_per_seq=8
                )
                with self.assertRaisesRegex(Exception, "per row"):
                    batch.resize([128], [0])
                cache = manager.create_kv_cache()
                self.assertTrue(cache.resume(handle))
                self.assertTrue(cache.resize(256, 128))
                batch.add_kv_cache(cache)
                batch.resize([256, None], [128, None])

                with self.assertRaisesRegex(Exception, "capacity the row already had"):
                    batch.resize([512, None], [384, None])
                self.assertEqual(_introspection.batch_watermarks(batch), ([128, 0], [256, 0]))

                with self.assertRaisesRegex(Exception, "cannot be decreased"):
                    batch.resize([256, None], [64, None])
                self.assertEqual(_introspection.batch_watermarks(batch), ([128, 0], [256, 0]))
        finally:
            if cache is not None:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()

    def test_a_row_whose_growth_fails_still_advances_its_history(self):
        """The advance needs no slots, and is what frees the cells the growth wanted."""
        tpb, page = 128, 4096
        # The pool bottoms out at 512 blocks whatever the quota, so two rows of 256 fill
        # it and a third-party grow to 512 has nowhere to come from. Measured, not derived
        # from the quota: a small quota does not shrink the pool below that floor.
        blocks, pool = 256, 512
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=tpb,
                cache_tiers=[GpuCacheTierConfig(pool * page)],
                layers=[AttentionLayerConfig(0, [BufferConfig("key", page)])],
            )
        )
        caches = []
        batch = None
        try:
            with TemporaryCudaStream([]) as stream:
                handle = cast(CudaStream, stream.handle)
                batch = Batch(
                    manager, handle, index_tables=[], max_batch_size=2, max_blocks_per_seq=pool
                )
                for _ in range(2):
                    cache = manager.create_kv_cache()
                    caches.append(cache)
                    self.assertTrue(cache.resume(handle))
                    batch.add_kv_cache(cache)

                each = blocks * tpb
                self.assertEqual(list(batch.resize([each, each], [0, 0])), [1, 1])

                # The two rows now hold the whole pool, so row 1's grow has nowhere to come
                # from and rolls back. Row 0 only advances history, which never allocates.
                results = list(batch.resize([each, pool * tpb], [each, each]))
                self.assertEqual(results[0], 1)
                self.assertEqual(
                    results[1], 0, "the grow must actually fail or this proves nothing"
                )

                history, capacity = _introspection.batch_watermarks(batch)
                self.assertEqual(history, [each, each], "both advanced; neither needed a slot")
                self.assertEqual(capacity, [each, each], "row 1's growth rolled itself back")
        finally:
            for cache in caches:
                if batch is not None and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                cache.close()
            manager.shutdown()


class TestKVCacheManagerV2(unittest.TestCase):
    engine: FakeEngine
    cfg: KVCacheManagerConfig
    manager: KVCacheManager
    _token_id_gen: Iterator[int]
    disk_tier_options: dict = {}

    def setUp(self) -> None:
        init_cuda_once()
        self._token_id_gen = itertools.count()
        gc.collect()
        gc.disable()

    def tearDown(self) -> None:
        gc.enable()
        if hasattr(self, "manager"):
            # Drop the manager even if shutdown() raises, which it does when a test leaves a KV
            # cache open. Holding on to it would keep the poison latch un-clearable and fail
            # every later test instead of just this one.
            try:
                self.manager.shutdown()
            finally:
                del self.manager

    def next_token(self) -> TokenIdExt:
        token_id = next(self._token_id_gen)
        if token_id % 100 == 99:
            return randbytes(32)
        else:
            return TokenId(token_id)

    def prepare(
        self,
        gpu_quota: int,
        host_quota: int,
        disk_quota: int,
        num_layers: int,
        window_size: SlidingWindowSize,
        sink_tokens: int,
        tokens_per_block: int = 32,
        kv_buf_size: int = 8192,
        block_quant_buf_size: int | None = None,
    ) -> None:
        self.cfg = create_config(
            tokens_per_block,
            gpu_quota,
            host_quota,
            disk_quota,
            num_layers,
            window_size,
            sink_tokens,
            kv_buf_size,
            block_quant_buf_size,
            disk_tier_options=self.disk_tier_options,
        )
        self.engine = FakeEngine(self.cfg)
        self.manager = KVCacheManager(self.cfg)


class TestRetention(TestKVCacheManagerV2):
    def setUp(self) -> None:
        super().setUp()
        self.caches: list[_KVCache] = []
        self.stream = CachedCudaStream()

    def tearDown(self) -> None:
        self._close_caches()
        super().tearDown()

    def _close_caches(self) -> None:
        for cache in reversed(self.caches):
            cache.close()
        self.caches.clear()

    def _prepare_retention(
        self,
        *,
        host_quota: int = 0,
        window_size: SlidingWindowSize = None,
        enable_partial_commit: bool = True,
        offload_threshold: int = DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY,
    ) -> None:
        self.cfg = create_config(4, 2 << 20, host_quota, 0, 1, window_size, 0, 65536)
        self.cfg.enable_partial_commit = enable_partial_commit
        self.cfg.cold_tier_offload_min_priority = offload_threshold
        self.engine = FakeEngine(self.cfg)
        self.manager = KVCacheManager(self.cfg)

    def _new_cache(
        self,
        tokens: list[TokenIdExt],
        config: KvCacheRetentionConfig | None = None,
        prompt_length: int | None = None,
    ) -> _KVCache:
        cache = self.manager.create_kv_cache(
            input_tokens=tokens,
            expected_prompt_length=len(tokens) if prompt_length is None else prompt_length,
            kv_cache_retention_config=config,
        )
        self.caches.append(cache)
        return cache

    def _cache(
        self,
        tokens: list[TokenIdExt],
        config: KvCacheRetentionConfig | None = None,
        prompt_length: int | None = None,
    ) -> _KVCache:
        cache = self._new_cache(tokens, config, prompt_length)
        self.assertTrue(cache.resume(self.stream.handle))
        self.assertTrue(cache.resize(len(tokens)))
        remaining = tokens[cache.num_committed_tokens :]
        if tokens:
            self.engine.execute(
                [Step(cache, remaining, tokens[: cache.num_committed_tokens])], self.stream.handle
            )
        if remaining:
            cache.commit(remaining)
        return cache

    def _apply_memory_pressure(self) -> _KVCache:
        free = self.manager.get_storage_statistics(GPU_LEVEL)[0].free
        pressure = self._cache([])
        self.assertTrue(pressure.resize((free + 1) * self.cfg.tokens_per_block))
        return pressure

    @staticmethod
    def _config(
        priority: int | None, duration: timedelta | None = None
    ) -> KvCacheRetentionConfig | None:
        if priority is None:
            return None
        return KvCacheRetentionConfig(
            [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, priority, duration)]
        )

    def test_page_priorities_reject_invalid_layer_groups(self) -> None:
        self._prepare_retention()
        for num_tokens in (0, 4):
            cache = self._cache(list(range(num_tokens)))
            for layer_group in (-1, 1):
                with self.subTest(num_tokens=num_tokens, layer_group=layer_group):
                    with self.assertRaises(IndexError):
                        cache.get_page_priorities(layer_group)
            self.assertEqual(cache.get_page_priorities(0), [35] * (num_tokens // 4))

    @parameterized.expand([(4, False), (4, True), (5, False), (5, True)])
    def test_beam_priorities_share_prompt_and_keep_private_tail(
        self, prompt_length: int, commit: bool
    ) -> None:
        self._prepare_retention(enable_partial_commit=False)
        config = KvCacheRetentionConfig(
            [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, 80)],
            decode_retention_priority=10,
        )
        tokens = list(range(prompt_length))
        cache = self._new_cache(tokens, config)
        self.assertTrue(cache.resume(self.stream.handle))
        self.assertTrue(cache.resize(12))
        self.engine.execute([Step(cache, tokens, [])], self.stream.handle)
        if commit:
            cache.commit(tokens)
        cache.stop_committing()
        cache.beam_width = 3

        prompt_blocks = div_up(prompt_length, 4)
        shared_blocks = prompt_length // 4
        for capacity in (12, 16):
            self.assertTrue(cache.resize(capacity))
            indices = [cache.get_aggregated_page_indices(0, beam) for beam in range(3)]
            for beam in range(3):
                self.assertEqual(
                    cache.get_page_priorities(0, beam),
                    [80] * prompt_blocks + [10] * (capacity // 4 - prompt_blocks),
                )
                if beam:
                    self.assertEqual(
                        indices[beam][:shared_blocks], [BAD_PAGE_INDEX] * shared_blocks
                    )
            # The partial prompt tail and both preallocated and newly allocated decode pages
            # are writable independently by every beam.
            for ordinal in range(shared_blocks, capacity // 4):
                pages = {row[ordinal] for row in indices}
                self.assertNotIn(BAD_PAGE_INDEX, pages)
                self.assertEqual(len(pages), 3)
        for invalid_beam in (-1, 3):
            with self.assertRaises(IndexError):
                cache.get_page_priorities(0, invalid_beam)
        self.stream.synchronize()

    def test_beam_priorities_read_each_private_page(self) -> None:
        self._prepare_retention(enable_partial_commit=False)
        priority = 60
        tokens = list(range(5))
        cache = self.manager.create_kv_cache(
            input_tokens=tokens,
            expected_prompt_length=len(tokens),
            custom_priority_callback=lambda ordinal, lifecycle: priority,
        )
        self.caches.append(cache)
        self.assertTrue(cache.resume(self.stream.handle))
        self.assertTrue(cache.resize(12))
        self.engine.execute([Step(cache, tokens, [])], self.stream.handle)
        cache.stop_committing()
        # Give each new beam's private pages a distinct allocation-time priority.
        for beam_width, priority in ((2, 80), (3, 90)):
            cache.beam_width = beam_width
        self.assertEqual(cache.get_page_priorities(0, 0), [60, 60, 60])
        self.assertEqual(cache.get_page_priorities(0, 1), [60, 80, 80])
        self.assertEqual(cache.get_page_priorities(0, 2), [60, 90, 90])
        self.stream.synchronize()

    @parameterized.expand(
        [(80, 10, False), (80, 10, True), (10, 80, False), (10, 80, True), (80, None, False)]
    )
    def test_shared_claim_order_controls_eviction(
        self, first: int, second: int | None, close_newer_first: bool
    ) -> None:
        self._prepare_retention()
        prompt = [1, 2, 3, 4]
        late = self._new_cache(prompt, self._config(100))
        self.assertTrue(late.resume(self.stream.handle))
        self.assertTrue(late.resize(len(prompt)))
        self.engine.execute([Step(late, prompt, [])], self.stream.handle)
        older = self._cache(prompt, self._config(first))
        newer = self._cache(prompt, self._config(second))
        priority = first if second is None else second
        # Deduplicating an already computed page is not a new request claim.
        late.commit(prompt)
        self.assertEqual(late.get_page_priorities(0), [priority])
        late.close()
        self.assertEqual(older.get_page_priorities(0), [priority])
        self.assertEqual(newer.get_aggregated_page_indices(0), older.get_aggregated_page_indices(0))
        requests = [newer, older] if close_newer_first else [older, newer]
        requests[0].close()
        self.assertEqual(requests[1].get_page_priorities(0), [priority])
        competitor = self._cache([5, 6, 7, 8], self._config(50))
        competitor.close()
        # Referenced pages cannot be permanently evicted, irrespective of priority.
        pin = self._apply_memory_pressure()
        self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 4)
        self.assertEqual(self.manager.probe_reuse(input_tokens=[5, 6, 7, 8]), 0)
        pin.close()
        requests[1].close()
        competitor = self._cache([5, 6, 7, 8], self._config(50))
        competitor.close()
        self._apply_memory_pressure()
        self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 4 if priority > 50 else 0)
        self.assertEqual(
            self.manager.probe_reuse(input_tokens=[5, 6, 7, 8]), 0 if priority > 50 else 4
        )

    def test_prompt_and_decode_priorities_expire_after_last_release(self) -> None:
        self._prepare_retention()
        duration = timedelta(milliseconds=20)
        config = KvCacheRetentionConfig(
            [KvCacheRetentionConfig.TokenRangeRetentionConfig(1, None, 80, duration)],
            decode_retention_priority=10,
            decode_duration_ms=duration,
        )
        tokens = list(range(12))
        # A five-token prompt occupies two blocks; its partial second block stays context.
        first = self._cache(tokens[:5], config)
        self.assertTrue(first.resize(len(tokens)))
        self.engine.execute([Step(first, tokens[5:], tokens[:5])], self.stream.handle)
        first.commit(tokens[5:])
        second = self._cache(tokens, config, prompt_length=5)
        self.assertEqual(first.get_page_priorities(0), [35, 80, 10])
        first.close()
        time.sleep(0.04)
        self.manager.refresh_retention()
        self.assertEqual(second.get_page_priorities(0), [35, 80, 10])
        second.close()
        time.sleep(0.04)
        self.assertTrue(self.manager.prefetch_reuse(ReuseScope(), tokens, GPU_LEVEL))
        self.manager.refresh_retention()
        reclaimed = self._cache(tokens)
        self.assertEqual(reclaimed.get_page_priorities(0), [35, 35, 35])

    def test_unconfigured_claim_preserves_priority_and_clears_expiry(self) -> None:
        self._prepare_retention()
        tokens = list(range(12))
        duration = timedelta(seconds=1)
        config = KvCacheRetentionConfig(
            [KvCacheRetentionConfig.TokenRangeRetentionConfig(1, None, 80, duration)],
            decode_retention_priority=10,
            decode_duration_ms=duration,
        )
        timed = self._cache(tokens, config, prompt_length=5)
        timed.close()
        untimed = self._cache(tokens)
        untimed.close()
        time.sleep(duration.total_seconds() + 0.05)
        self.manager.refresh_retention()
        self.assertEqual(self._cache(tokens).get_page_priorities(0), [35, 80, 10])

    @parameterized.expand([(False,), (True,)])
    def test_sliding_window_release_preserves_priority_without_expiry(self, shared: bool) -> None:
        self._prepare_retention(window_size=4)
        tokens = list(range(8))
        config = self._config(80, timedelta(milliseconds=20))
        source = self._cache(tokens[:4], config)
        sharer = self._cache(tokens[:4], config) if shared else None
        self.assertTrue(source.resize(8))
        self.engine.execute([Step(source, tokens[4:], tokens[:4])], self.stream.handle)
        source.commit(tokens[4:])
        source.close()
        if sharer is not None:
            sharer.close()
        time.sleep(0.04)
        self.manager.refresh_retention()
        self.assertEqual(self._cache(tokens[:4]).get_page_priorities(0), [80])

    def test_prefetch_rejects_invalid_cache_levels(self) -> None:
        self._prepare_retention()
        for level in (-1, 1):
            with self.subTest(level=level), self.assertRaises(IndexError):
                self.manager.prefetch_reuse(ReuseScope(), [1, 2, 3, 4], CacheLevel(level))

    def test_restore_reuses_host_slots_before_evicting_more_prefixes(self) -> None:
        # Full-attention and SWA layers have distinct slot sizes, so each lifecycle owns an
        # exclusive pool group. With a 2:1 split over 6 MiB, both the full-attention tier
        # (2 KiB/page) and the SWA tier (1 KiB/page) hold 2,048 four-token pages per level.
        base_cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[
                GpuCacheTierConfig(quota=6 << 20),
                HostCacheTierConfig(quota=6 << 20),
            ],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=1024),
                        BufferConfig(role=Role.VALUE, size=1024),
                    ],
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=512),
                        BufferConfig(role=Role.VALUE, size=512),
                    ],
                    sliding_window_size=16,
                    num_sink_tokens=0,
                ),
            ],
            initial_pool_ratio=[2 / 3, 1 / 3],
        )
        self.assertFalse(base_cfg._batch_host_restores)
        tokens = list(range(16384))
        prefix = tokens[:4096]
        survivor = tokens[6144:8192]
        for batch_host_restores in (False, True):
            with self.subTest(batch_host_restores=batch_host_restores):
                self.cfg = replace(base_cfg, _batch_host_restores=batch_host_restores)
                self.engine = FakeEngine(self.cfg)
                self.manager = KVCacheManager(self.cfg)
                try:
                    for seq in (
                        prefix,
                        tokens[4096:6144],
                        survivor,
                        tokens[8192:12288],
                        tokens[12288:],
                    ):
                        self._cache(seq)
                        self._close_caches()

                    # Restore the oldest prefix. Batched restore reuses its host slots to hold
                    # the pages leaving the GPU, whereas unbatched restore evicts the survivor.
                    cache = self._new_cache(prefix)
                    self.assertEqual(list(cache.cached_tokens_by_level), [0, len(prefix)])
                    self.assertTrue(cache.resume(self.stream.handle))
                    self.assertEqual(cache.num_committed_tokens, len(prefix))
                    self.engine.execute([Step(cache, [], prefix)], self.stream.handle)
                    survivor_reuse = self.manager.probe_reuse(None, survivor)
                    if batch_host_restores:
                        self.assertEqual(survivor_reuse, len(survivor))
                    else:
                        self.assertLess(survivor_reuse, len(survivor))
                    self.stream.synchronize()
                finally:
                    self._close_caches()
                    self.manager.shutdown()
                    del self.manager

    def test_offload_reload_preserves_priority_and_partial_reuse(self) -> None:
        fresh_cfg = create_config(4, 2 << 20, 0, 0, 1, None, 0, 65536)
        self.assertEqual(
            fresh_cfg.cold_tier_offload_min_priority, DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY
        )
        fresh_cfg.cold_tier_offload_min_priority = 80
        self.assertEqual(replace(fresh_cfg).cold_tier_offload_min_priority, 80)
        self.assertEqual(
            replace(fresh_cfg, cold_tier_offload_min_priority=0).cold_tier_offload_min_priority, 0
        )
        self._prepare_retention(host_quota=2 << 20)
        tokens = [1, 2, 3, 4]
        cached = self._cache(tokens, self._config(80))
        cached.suspend()
        pressure = self._apply_memory_pressure()
        self.assertEqual(_introspection.active_page_stats(cached)[0], [0, 1])
        pressure.close()
        self.assertTrue(cached.resume(self.stream.handle))
        self.assertEqual(cached.get_page_priorities(0), [80])
        # The resume brought the page back: active on the hot level, gone from host.
        self.assertEqual(_introspection.active_page_stats(cached)[0], [1, 0])
        self.engine.execute([Step(cached, [], tokens)], self.stream.handle)
        self.stream.synchronize()
        for config in (None, self._config(10)):
            partial = self._cache(tokens[:3], config)
            self.assertEqual(partial.num_committed_tokens, 3)
            self.assertEqual(partial.get_page_priorities(0), [80])
            self.assertEqual(cached.get_page_priorities(0), [80])
            self.assertNotEqual(
                partial.get_aggregated_page_indices(0), cached.get_aggregated_page_indices(0)
            )
        self._close_caches()
        self.manager.clear_reusable_blocks()
        for level in (GPU_LEVEL, CacheLevel(1)):
            for stats in self.manager.get_storage_statistics(level):
                self.assertEqual(stats.free, stats.total)
                self.assertEqual(stats.evictable, 0)

    def test_failed_resize_preserves_capacity_priority_and_data(self) -> None:
        self._prepare_retention(host_quota=2 << 20)
        tokens = [1, 2, 3, 4]
        cached = self._cache(tokens, self._config(80))
        capacity = cached.capacity
        total = self.manager.get_storage_statistics()[0].total
        self.assertFalse(cached.resize((total + 1) * 4))
        self.assertEqual(cached.capacity, capacity)
        self.assertEqual(cached.get_page_priorities(0), [80])
        self.engine.execute([Step(cached, [], tokens)], self.stream.handle)
        self.stream.synchronize()

    def test_unsupported_transfer_modes_do_not_claim_reusable_pages(self) -> None:
        self._prepare_retention(host_quota=2 << 20)
        tokens = [1, 2, 3, 4]
        self._cache(tokens, self._config(80)).close()
        # Unsupported file-transfer semantics fail before claiming any reusable pages.
        for mode in (KvCacheTransferMode.GDS, KvCacheTransferMode.POSIX_DEBUG_FALLBACK):
            config = KvCacheRetentionConfig([], transfer_mode=mode, directory="/tmp")
            with (
                self.subTest(mode=mode.name),
                self.assertRaisesRegex(ValueError, "per-request GDS/POSIX"),
            ):
                self.manager.create_kv_cache(input_tokens=tokens, kv_cache_retention_config=config)
        self.assertEqual(self._cache(tokens).get_page_priorities(0), [80])

    def test_deferred_partial_copies_use_latest_claim_priority(self) -> None:
        self._prepare_retention(host_quota=2 << 20)
        donor = self._cache(list(range(8)), self._config(80))
        donor.close()
        pending = [self._new_cache(list(range(3)), self._config(priority)) for priority in (10, 90)]
        for copy in pending:
            self.assertTrue(copy.resume(self.stream.handle))
            self.assertEqual(copy.get_page_priorities(0), [90])
            self.engine.execute([Step(copy, [], list(range(3)))], self.stream.handle)
        self.stream.synchronize()

    @parameterized.expand([(29, 30), (30, 30), (0, -1), (100, 101)])
    def test_released_offload_threshold(self, priority: int, threshold: int) -> None:
        self._prepare_retention(host_quota=2 << 20, offload_threshold=threshold)
        tokens = [1, 2, 3, 4]
        cached = self._cache(tokens, self._config(priority, timedelta(seconds=2)))
        cached.close()
        pressure = self._apply_memory_pressure()
        retained = priority >= threshold
        self.assertEqual(self.manager.probe_reuse(input_tokens=tokens), 4 if retained else 0)
        self.assertEqual(
            self.manager.get_storage_statistics(CacheLevel(1))[0].evictable, 1 if retained else 0
        )
        pressure.close()
        self.assertEqual(self._cache(tokens).get_page_priorities(0), [priority if retained else 35])

    def test_eviction_offload_preserves_priority_and_clears_expiry(self) -> None:
        self._prepare_retention(host_quota=2 << 20, offload_threshold=50)
        tokens = [1, 2, 3, 4]
        window = timedelta(seconds=1)
        self._cache(tokens, self._config(80, window)).close()
        pressure = self._apply_memory_pressure()
        self.assertEqual(self.manager.probe_reuse(input_tokens=tokens), 4)
        self.assertEqual(self.manager.get_storage_statistics(CacheLevel(1))[0].evictable, 1)
        pressure.close()
        time.sleep(window.total_seconds() + 0.05)
        self.manager.refresh_retention()
        # GPU eviction-driven offload clears the old duration, retaining the priority.
        self.assertEqual(self._cache(tokens).get_page_priorities(0), [80])


class TestStorageStatistics(TestKVCacheManagerV2):
    def test_statistics_are_detached_snapshots(self) -> None:
        self.prepare(8 << 20, 8 << 20, 0, 2, 16, 0, tokens_per_block=4, kv_buf_size=4096)

        def values(stats):
            return [
                (
                    item.slot_sizes,
                    item.total,
                    item.free,
                    item.evictable,
                    item.available,
                    item.unavailable,
                )
                for item in stats
            ]

        snapshots = [self.manager.get_storage_statistics(CacheLevel(level)) for level in range(2)]
        saved = [values(stats) for stats in snapshots]
        for level, stats in enumerate(snapshots):
            self.assertTrue(stats)
            mapping = self.manager.get_life_cycle_pool_group_indices(CacheLevel(level))
            # Both life cycles have the same slot sizes and share one pool group at each level.
            self.assertEqual(mapping, [0, 0])
            self.assertTrue(all(0 <= pool_group < len(stats) for pool_group in mapping))
            mapping[0] = -1
            self.assertNotEqual(
                self.manager.get_life_cycle_pool_group_indices(CacheLevel(level))[0], -1
            )
            for item in stats:
                self.assertEqual(item.total, item.available + item.unavailable)
                self.assertEqual(item.available, item.free + item.evictable + item.retained_copies)
                sizes = item.slot_sizes
                sizes[0] = 0
            self.assertEqual(
                values(self.manager.get_storage_statistics(CacheLevel(level))), saved[level]
            )

        with TemporaryCudaStream([]) as stream:
            cache = self.manager.create_kv_cache()
            try:
                self.assertTrue(cache.resume(cast(CudaStream, stream.handle)))
                cache.resize(self.manager.tokens_per_block)
                current = self.manager.get_storage_statistics()
                self.assertGreater(sum(item.unavailable for item in current), 0)
                self.assertEqual([values(stats) for stats in snapshots], saved)
            finally:
                cache.close()
        stream.take_finish_event().synchronize()
        self.assertEqual(values(self.manager.get_storage_statistics()), saved[0])


class _NoBatchingWorkload(TestKVCacheManagerV2):
    class Request(NamedTuple):
        id: int
        kv_cache: _KVCache
        prompt: list[TokenIdExt]
        decode_len: int

    def new_request(
        self, req_id: int, lora_task_id: int | None, prompt_len: int, decode_len: int
    ) -> Request:
        prompt = [self.next_token() for _ in range(prompt_len)]
        reuse_scope = ReuseScope(lora_id=lora_task_id)
        return self.Request(
            req_id, self.manager.create_kv_cache(reuse_scope, prompt), prompt, decode_len
        )

    def run_request(
        self, req: Request, interval: int, refcheck: bool, delay_commit: bool = False
    ) -> float:
        req_id, kv_cache, prompt, decode_len = req
        assert kv_cache.status == _KVCache.Status.ACTIVE
        stream = kv_cache.cuda_stream
        tic = time.perf_counter()
        # prefill
        num_reused = kv_cache.num_committed_tokens
        if not kv_cache.resize(round_up(len(prompt), interval)):
            raise OutOfPagesError("Not enough pages in GPU memory")
        capacity = kv_cache.capacity
        history = prompt[:num_reused]
        input = prompt[num_reused:]
        if refcheck:
            self.engine.execute([Step(kv_cache, input, history)], stream)
        if input:
            kv_cache.commit(input)
            history.extend(input)
        # decode
        for _ in range(decode_len):
            required_capacity = len(history) + 1
            if required_capacity > capacity:
                if not delay_commit:
                    kv_cache.commit(history[kv_cache.history_length :])
                if not kv_cache.resize(round_up(required_capacity, interval)):
                    raise OutOfPagesError("Not enough pages in GPU memory")
                capacity = kv_cache.capacity
            input_token = self.next_token()
            if refcheck:
                self.engine.execute([Step(kv_cache, [input_token], history)], stream)
            history.append(input_token)
        kv_cache.commit(history[kv_cache.history_length :])
        # last check
        if refcheck:
            self.engine.execute([Step(kv_cache, [], history)], stream)
        toc = time.perf_counter()
        time_taken = toc - tic
        # print(f"Time taken: {time_taken} seconds")
        return time_taken

    def run_naive(
        self,
        seq_len: int,
        interval: int = 1,
        refcheck: bool = True,
        use_external_page_index_buf: bool = False,
        delay_commit: bool = False,
    ) -> float:
        prompt_len = 1
        decode_len = seq_len - prompt_len

        req_id = 0
        lora_task_id = None
        req0 = self.new_request(req_id, lora_task_id, prompt_len, decode_len)
        if use_external_page_index_buf:
            max_num_blocks = div_up(seq_len, self.cfg.tokens_per_block)
            num_layer_groups = len(self.manager.layer_grouping)
            base_page_indices = [
                array.array("i", [-1]) * max_num_blocks for _ in range(num_layer_groups)
            ]
            for id in range(num_layer_groups):
                req0.kv_cache.set_base_page_index_buf(
                    DEFAULT_BEAM_INDEX, LayerGroupId(id), memoryview(base_page_indices[id])
                )
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv_cache = req0.kv_cache
            success = kv_cache.resume(stream)
            assert success
            time_taken = self.run_request(req0, interval, refcheck, delay_commit)

        s.take_finish_event().synchronize()
        kv_cache.close()
        self.manager.clear_reusable_blocks()
        return time_taken


class TestNoBatching(_NoBatchingWorkload):
    @parameterized.expand([(False, 0), (False, 1), (True, 0), (True, 1)])
    def test_prefetch_reuse_without_a_cache_owner(self, release_cache: bool, target: int) -> None:
        """Prefetch must own the manager while constructing its temporary cache."""
        self.prepare(2 << 20, 2 << 20, 0, 1, None, 0, tokens_per_block=4)
        if release_cache:
            cache = self.manager.create_kv_cache()
            cache.close()
            del cache
            gc.collect()

        # Each call releases its temporary cache, so the next call must also
        # work without a persistent cache keeping the manager's owner alive.
        for _ in range(2):
            self.assertTrue(
                self.manager.prefetch_reuse(ReuseScope(), [1, 2, 3, 4], CacheLevel(target))
            )

    def test_rejected_discard_preserves_reuse_version(self) -> None:
        self.prepare(8 << 20, 8 << 20, 0, 1, 0, 0, tokens_per_block=4, kv_buf_size=4096)
        cache = self.manager.create_kv_cache(id=1)
        version = self.manager.get_reuse_state_version()
        try:
            for operation in (
                self.manager.validate_memory_release,
                self.manager.release_gpu_memory,
            ):
                with self.assertRaisesRegex(RuntimeError, "user requests to be drained"):
                    operation(discard=True)
                self.assertEqual(self.manager.get_reuse_state_version(), version)
                self.assertTrue(self.manager.is_memory_ready())
            self.manager.mark_stats_excluded(1)
            self.manager.validate_memory_release(discard=True)
            self.assertEqual(self.manager.get_reuse_state_version(), version)
        finally:
            cache.close()
        self.manager.clear_reusable_blocks()
        self.assertEqual(self.manager.get_reuse_state_version(), version + 1)

    def test_sleep_capacity_rejection_keeps_batch_usable(self) -> None:
        import torch

        self.manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=4,
                cache_tiers=[GpuCacheTierConfig(4 << 20)],
                layers=[AttentionLayerConfig(0, [BufferConfig("key", 4096)])],
            )
        )
        stream = torch.cuda.Stream()
        cache = self.manager.create_kv_cache()
        batch = Batch(
            self.manager,
            stream.cuda_stream,
            index_tables=[IndexTableSpec([BufferId(0, "key")])],
            max_batch_size=1,
            max_blocks_per_seq=4,
        )
        try:
            self.assertTrue(cache.resume(stream.cuda_stream))
            self.assertTrue(cache.resize(4, 0))
            batch.add_kv_cache(cache)
            batch.publish()
            batch.wait_published()
            for _ in range(2):
                with self.assertRaises(OutOfPagesError):
                    self.manager.release_gpu_memory(discard=False)
                self.assertTrue(self.manager.is_memory_ready())
                self.assertTrue(cache.is_active)
                self.assertEqual(batch.row_of(cache), 0)
                batch.publish()
                batch.wait_published()
            self.assertTrue(cache.resize(8, 0))
        finally:
            batch.remove_kv_cache(cache)
            cache.close()
            stream.synchronize()

    def test_side_stream_waits_for_a_busy_recycled_slot(self) -> None:
        """A full pool hands out a slot its previous owner's stream still writes.

        The cache's stream waits for the slot, so a writer outside every stream,
        such as the NIC, can allocate on a side stream and synchronize only it.
        """
        import torch

        tokens_per_block = 4
        self.manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=tokens_per_block,
                cache_tiers=[GpuCacheTierConfig(4 << 20)],
                layers=[AttentionLayerConfig(0, [BufferConfig("key", 4096)])],
            )
        )
        owner_stream = torch.cuda.Stream()
        loader_stream = torch.cuda.Stream()
        execution_stream = torch.cuda.Stream()

        owner = self.manager.create_kv_cache()
        self.assertTrue(owner.resume(owner_stream.cuda_stream))
        capacity = tokens_per_block
        while owner.resize(capacity + tokens_per_block):
            capacity += tokens_per_block
        with torch.cuda.stream(owner_stream):
            torch.cuda._sleep(1 << 31)
            owner_done = torch.cuda.Event()
            owner_done.record(owner_stream)
        owner.close()

        loader = self.manager.create_kv_cache()
        try:
            self.assertTrue(loader.resume(loader_stream.cuda_stream))
            self.assertTrue(loader.resize(tokens_per_block))
            self.assertFalse(owner_done.query(), "the owner's work finished before the check")
            loader_stream.synchronize()
            self.assertTrue(owner_done.query())
            # Adopting the cache orders the new stream behind the old one.
            loader.cuda_stream = execution_stream.cuda_stream
        finally:
            loader.close()
        execution_stream.synchronize()

    @parameterized.expand(
        [
            (f"{name}_{'sparse' if sparse_fetch else 'swa'}", zero, discard, sparse_fetch)
            for name, zero, discard in [
                ("none", False, True),
                ("memset", True, True),
                ("preserve", False, False),
            ]
            for sparse_fetch in (False, True)
        ]
    )
    def test_sleep_preserves_native_batch_state(
        self, _name: str, zero: bool, discard: bool, sparse_fetch: bool
    ) -> None:
        import ctypes

        import torch
        from cuda.bindings import runtime as cudart

        self.manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=4,
                cache_tiers=[GpuCacheTierConfig(8 << 20), HostCacheTierConfig(32 << 20)],
                layers=[
                    AttentionLayerConfig(
                        0,
                        [
                            BufferConfig("key", 4096, is_sparse=True),
                            BufferConfig("index", 256),
                        ],
                        sparse_cache=SparseCacheConfig(
                            num_selected_blocks=2, max_cached_units=4, unit_tokens=4
                        )
                        if sparse_fetch
                        else None,
                    ),
                    AttentionLayerConfig(1, [BufferConfig("key", 4096)], sliding_window_size=4),
                    SsmLayerConfig(2, [BufferConfig("ssm_state", 4096)]),
                ],
                swa_scratch_reuse=SwaScratchReuseConfig(),
                commit_min_snapshot=True,
            )
        )
        cache = self.manager.create_kv_cache(id=1)
        never_resumed = self.manager.create_kv_cache(id=2)
        hole = self.manager.create_kv_cache(id=3)
        self.manager.mark_stats_excluded(1)
        self.manager.mark_stats_excluded(2)
        sparse = self.manager.get_layer_group_id(0)
        swa = self.manager.get_layer_group_id(1)
        ssm = self.manager.get_layer_group_id(2)
        stream = torch.cuda.Stream()
        batch = Batch(
            self.manager,
            stream.cuda_stream,
            index_tables=[IndexTableSpec([BufferId(0, "key")])],
            max_batch_size=3,
            max_blocks_per_seq=4,
        )
        table = graph = None
        with torch.cuda.stream(stream):
            try:
                self.assertTrue(hole.resume(stream.cuda_stream))
                self.assertTrue(hole.resize(1 if sparse_fetch else 4, 0))
                self.assertTrue(cache.resume(stream.cuda_stream))
                cache.stop_committing()
                if sparse_fetch:
                    # Sparse fetch currently admits one token per step. A separate
                    # chunked path exercises SWA scratch without enabling sparse fetch.
                    for capacity in range(1, 17):
                        self.assertTrue(cache.resize(capacity, capacity - 1))
                else:
                    self.assertTrue(cache.resize(8, 0))
                    self.assertTrue(cache.resize(16, 8))
                logical_state = (cache.capacity, cache.history_length)
                self.assertEqual(cache.has_scratch_slots, not sparse_fetch)
                hole.close()
                batch.add_kv_cache(cache, 2)
                batch.move(1, 2)
                batch.publish()
                table = torch.from_dlpack(batch.converted_index_table(0))
                table_address = table.data_ptr()
                arena_address = (
                    batch.get_sparse_cache_base_address(LayerId(0), "key") if sparse_fetch else None
                )
                lease = _introspection.sparse_cache_base_cell(cache, sparse)
                scratch_count = len(cache.get_scratch_slots(swa))
                swa_valid = [i != BAD_PAGE_INDEX for i in cache.get_base_page_indices(swa)]
                addresses = [
                    pool.base_address
                    for group in self.manager.pool_group_descs
                    for pool in group.pools
                ]
                capacities = [
                    [stat.total for stat in self.manager.get_storage_statistics(CacheLevel(level))]
                    for level in range(2)
                ]
                observed = torch.empty_like(table)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    observed.copy_(table)

                for _ in range(2):
                    stream.synchronize()
                    version = self.manager.get_reuse_state_version()
                    self.manager.validate_memory_release(discard=discard)
                    self.manager.release_gpu_memory(discard=discard)
                    self.assertEqual(self.manager.get_reuse_state_version(), version + 1)
                    for operation in (
                        self.manager.adjust,
                        lambda: self.manager.resize(CacheLevel(0), 8 << 20),
                        self.manager.create_kv_cache,
                        lambda: self.manager.prefetch_reuse(
                            ReuseScope(), [1, 2, 3, 4], CacheLevel(0)
                        ),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "Cache memory is not ready"):
                            operation()
                    self.assertEqual(
                        cache.status,
                        _KVCache.Status.UNMATERIALIZED if discard else _KVCache.Status.SUSPENDED,
                    )
                    self.assertEqual((cache.capacity, cache.history_length), logical_state)
                    self.assertEqual(batch.row_of(cache), 1)
                    self.assertEqual(
                        list(cache.get_base_page_indices(sparse)), [BAD_PAGE_INDEX] * 4
                    )
                    self.assertTrue(
                        all(
                            stat.total == 0
                            for level in range(2 if discard else 1)
                            for stat in self.manager.get_storage_statistics(CacheLevel(level))
                        )
                    )
                    with self.assertRaisesRegex(RuntimeError, "Batch memory is released"):
                        batch.publish()

                    self.manager.materialize_gpu_memory(zero=zero)
                    self.assertEqual(
                        [
                            [
                                stat.total
                                for stat in self.manager.get_storage_statistics(CacheLevel(level))
                            ]
                            for level in range(2)
                        ],
                        capacities,
                    )
                    self.assertEqual(never_resumed.status, _KVCache.Status.SUSPENDED)
                    self.assertTrue(cache.is_active)
                    self.assertEqual(batch.row_of(cache), 1)
                    self.assertEqual(_introspection.sparse_cache_base_cell(cache, sparse), lease)
                    self.assertEqual(len(cache.get_scratch_slots(swa)), scratch_count)
                    self.assertEqual(
                        [
                            pool.base_address
                            for group in self.manager.pool_group_descs
                            for pool in group.pools
                        ],
                        addresses,
                    )
                    if sparse_fetch:
                        self.assertEqual(
                            batch.get_sparse_cache_base_address(LayerId(0), "key"), arena_address
                        )
                        # The kernel's over-read tail must be zero even for zero=False.
                        units = self.manager.get_sparse_cache_max_units(LayerId(0))
                        unit_bytes = 4096 // self.manager.get_sparse_cache_units_per_page(
                            LayerId(0)
                        )
                        tail = bytearray(unit_bytes)
                        sink = (ctypes.c_ubyte * unit_bytes).from_buffer(tail)
                        (error,) = cudart.cudaMemcpy(
                            ctypes.addressof(sink),
                            int(arena_address) + 3 * units * unit_bytes,
                            unit_bytes,
                            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                        )
                        self.assertEqual(int(error), 0)
                        self.assertEqual(tail, bytearray(unit_bytes))
                    self.assertEqual(
                        [i != BAD_PAGE_INDEX for i in cache.get_base_page_indices(swa)], swa_valid
                    )
                    self.assertNotEqual(cache.get_ssm_block_base_index(ssm), BAD_PAGE_INDEX)
                    self.assertEqual(table.data_ptr(), table_address)
                    graph.replay()
                    stream.synchronize()
                    self.assertTrue(torch.equal(observed, table))
                    converted = self.manager.get_page_index_converter(LayerId(0), "key")(
                        list(cache.get_base_page_indices(sparse))
                    )
                    self.assertEqual(table[1, 0].cpu().tolist(), list(converted))
                    self.assertTrue(bool((table[0] == BAD_PAGE_INDEX).all()))
                    self.assertTrue(bool((table[2] == BAD_PAGE_INDEX).all()))
            finally:
                stream.synchronize()
                if cache.is_active and batch.row_of(cache) is not None:
                    batch.remove_kv_cache(cache)
                del table, graph, batch
                cache.close()
                never_resumed.close()
                hole.close()

    def _run_cold_page_codec_round_trip(
        self,
        expected_num_pages: int,
        expected_cold_pages: dict[LayerGroupId, tuple[int, int, int]],
    ) -> None:
        """Force one request through cold storage, then validate its promoted KV."""
        requests: list[TestNoBatching.Request] = []
        try:
            first = self.new_request(0, None, 3 * self.cfg.tokens_per_block, 0)
            requests.append(first)
            with TemporaryCudaStream([]) as stream_holder:
                stream = cast(CudaStream, stream_holder.handle)
                self.assertTrue(first.kv_cache.resume(stream))
                self.run_request(first, self.cfg.tokens_per_block, True)
            stream_holder.take_finish_event().synchronize()
            self.assertEqual(
                _introspection.active_page_stats(first.kv_cache)[0],
                [expected_num_pages, 0],
            )
            first.kv_cache.suspend()
            self.manager.get_and_reset_iteration_stats()

            second = self.new_request(1, None, 3 * self.cfg.tokens_per_block, 0)
            requests.append(second)
            with TemporaryCudaStream([]) as stream_holder:
                stream = cast(CudaStream, stream_holder.handle)
                self.assertTrue(second.kv_cache.resume(stream))
                self.run_request(second, self.cfg.tokens_per_block, True)
            stream_holder.take_finish_event().synchronize()

            # Hot storage has exactly one request worth of slots, so every page of the
            # suspended request must now use the padded cold representation.
            self.assertEqual(
                _introspection.active_page_stats(first.kv_cache)[0],
                [0, expected_num_pages],
            )
            offload_stats = self.manager.get_and_reset_iteration_stats()
            for life_cycle_id, (offload_pages, _, page_bytes) in expected_cold_pages.items():
                self.assertEqual(offload_stats[life_cycle_id].iter_offload_blocks, offload_pages)
                self.assertEqual(
                    offload_stats[life_cycle_id].iter_offload_bytes,
                    offload_pages * page_bytes,
                )

            second.kv_cache.close()
            with TemporaryCudaStream([]) as stream_holder:
                stream = cast(CudaStream, stream_holder.handle)
                self.assertTrue(first.kv_cache.resume(stream))
                self.run_request(first, self.cfg.tokens_per_block, True)
            stream_holder.take_finish_event().synchronize()
            self.assertEqual(
                _introspection.active_page_stats(first.kv_cache)[0],
                [expected_num_pages, 0],
            )
            onboard_stats = self.manager.get_and_reset_iteration_stats()
            for life_cycle_id, (_, onboard_pages, page_bytes) in expected_cold_pages.items():
                self.assertEqual(onboard_stats[life_cycle_id].iter_onboard_blocks, onboard_pages)
                self.assertEqual(
                    onboard_stats[life_cycle_id].iter_onboard_bytes,
                    onboard_pages * page_bytes,
                )
        finally:
            for request in requests:
                if request.kv_cache.status != _KVCache.Status.CLOSED:
                    request.kv_cache.close()
            if hasattr(self, "manager"):
                self.manager.clear_reusable_blocks()

    def test_cold_codec_merges_lifecycles_from_different_hot_pool_groups(self) -> None:
        """Padding merges full attention with one of two differently-sized SWA LCs."""
        unit = 1 << 20
        self.cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[
                GpuCacheTierConfig(quota=24 * unit),
                GpuCacheTierConfig(quota=64 * unit),
            ],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[BufferConfig(role=Role.KEY, size=4 * unit)],
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[BufferConfig(role=Role.KEY, size=2 * unit)],
                    sliding_window_size=4,
                    num_sink_tokens=0,
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(2),
                    buffers=[BufferConfig(role=Role.KEY, size=2 * unit)],
                    sliding_window_size=8,
                    num_sink_tokens=0,
                ),
            ],
            initial_pool_ratio=[1 / 3, 1 / 3, 1 / 3],
            constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=12, history_length=0)])],
            max_util_for_resume=1.0,
        )
        self.engine = FakeEngine(self.cfg)
        codec = _introspection.create_test_padding_cold_page_codec(
            {0: 4 * unit, 1: 4 * unit, 2: 2 * unit}
        )
        self.manager = KVCacheManager(self.cfg, cold_page_codec=codec)

        full_lc, short_swa_lc, long_swa_lc = [
            self.manager.get_layer_group_id(LayerId(layer_id)) for layer_id in range(3)
        ]
        hot_mapping = self.manager.get_life_cycle_pool_group_indices(GPU_LEVEL)
        cold_mapping = self.manager.get_life_cycle_pool_group_indices(CacheLevel(1))
        hot_groups = [hot_mapping[lc_id] for lc_id in (full_lc, short_swa_lc, long_swa_lc)]
        cold_groups = [cold_mapping[lc_id] for lc_id in (full_lc, short_swa_lc, long_swa_lc)]
        self.assertNotEqual(hot_groups[0], hot_groups[1])
        self.assertEqual(hot_groups[1], hot_groups[2])
        self.assertEqual(cold_groups[0], cold_groups[1])
        self.assertNotEqual(cold_groups[1], cold_groups[2])

        hot_stats = self.manager.get_storage_statistics(GPU_LEVEL)
        self.assertEqual(hot_stats[hot_groups[0]].total, 3)
        self.assertEqual(hot_stats[hot_groups[1]].total, 6)
        self._run_cold_page_codec_round_trip(
            expected_num_pages=6,
            expected_cold_pages={
                full_lc: (3, 3, 4 * unit),
                short_swa_lc: (3, 1, 4 * unit),
                long_swa_lc: (3, 2, 2 * unit),
            },
        )

    def test_cold_codec_splits_lifecycles_from_one_hot_pool_group(self) -> None:
        """Padding one SWA lifecycle splits a shared hot pool group in cold storage."""
        unit = 1 << 20
        self.cfg = KVCacheManagerConfig(
            tokens_per_block=4,
            cache_tiers=[
                GpuCacheTierConfig(quota=12 * unit),
                GpuCacheTierConfig(quota=32 * unit),
            ],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[BufferConfig(role=Role.KEY, size=2 * unit)],
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[BufferConfig(role=Role.KEY, size=2 * unit)],
                    sliding_window_size=8,
                    num_sink_tokens=0,
                ),
            ],
            initial_pool_ratio=[0.5, 0.5],
            constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=12, history_length=0)])],
            max_util_for_resume=1.0,
        )
        self.engine = FakeEngine(self.cfg)
        codec = _introspection.create_test_padding_cold_page_codec({0: 2 * unit, 1: 4 * unit})
        self.manager = KVCacheManager(self.cfg, cold_page_codec=codec)

        full_lc, swa_lc = [
            self.manager.get_layer_group_id(LayerId(layer_id)) for layer_id in range(2)
        ]
        hot_mapping = self.manager.get_life_cycle_pool_group_indices(GPU_LEVEL)
        cold_mapping = self.manager.get_life_cycle_pool_group_indices(CacheLevel(1))
        hot_groups = [hot_mapping[lc_id] for lc_id in (full_lc, swa_lc)]
        cold_groups = [cold_mapping[lc_id] for lc_id in (full_lc, swa_lc)]
        self.assertEqual(hot_groups[0], hot_groups[1])
        self.assertNotEqual(cold_groups[0], cold_groups[1])

        hot_stats = self.manager.get_storage_statistics(GPU_LEVEL)
        self.assertEqual(hot_stats[hot_groups[0]].total, 6)
        self._run_cold_page_codec_round_trip(
            expected_num_pages=5,
            expected_cold_pages={full_lc: (3, 3, 2 * unit), swa_lc: (3, 2, 4 * unit)},
        )

    @parameterized.expand([(False,), (True,)])
    def test_shrink_capacity(self, use_external_page_index_buf: bool) -> None:
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 10
        req0 = self.new_request(0, None, 32, seq_len - 32)
        if use_external_page_index_buf:
            max_num_blocks = div_up(seq_len, self.cfg.tokens_per_block)
            num_layer_groups = len(self.manager.layer_grouping)
            base_page_indices = [
                array.array("i", [-1]) * max_num_blocks for _ in range(num_layer_groups)
            ]
            for id in range(num_layer_groups):
                req0.kv_cache.set_base_page_index_buf(
                    DEFAULT_BEAM_INDEX, LayerGroupId(id), memoryview(base_page_indices[id])
                )
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv_cache = req0.kv_cache
            success = kv_cache.resume(stream)
            assert success
            success = kv_cache.resize(seq_len)
            assert success
            for capacity in range(seq_len, len(req0.prompt), -1):
                success = kv_cache.resize(capacity)
                assert success
        s.take_finish_event()
        kv_cache.close()

    def test_small_quota(self) -> None:
        self.prepare(5619712, 0, 0, 8, None, 0)
        assert self.manager.get_quota(cast(CacheLevel, GPU_LEVEL)) >= 5619712

    # @assert_no_ref_cycle
    def test_sol_mem_utilization(self) -> None:
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        # if we have n blocks, we need 8192*2*18*(1+5+n) bytes of memory. For the (1+5+n), 1 is for sink
        # blocks, 5 is for SWA (window=128), n is for full attention.
        max_seq_len = 32 * 22  # 23 blocks will require more than 32MB memory
        seq_len = max_seq_len

        # create a request and suspend it. It shall not consume any GPU memory after suspend.
        req0 = self.new_request(0, None, 256, seq_len - 256)
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            success = req0.kv_cache.resume(stream)
            assert success
            self.run_request(req0, 32, False)
        s.take_finish_event()
        req0.kv_cache.suspend()

        # run another request that will take all the GPU memory
        req1 = self.new_request(0, None, 256, seq_len - 256)
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            success = req1.kv_cache.resume(stream)
            assert success
            self.run_request(req1, 1, True)
        s.take_finish_event()

        req1.kv_cache.close()
        req0.kv_cache.close()

        # run another longer request and expect OutOfPagesError
        # This also tests eviction to disk.
        self.assertRaises(OutOfPagesError, lambda: self.run_naive(seq_len + 1, 1, False))

    def test_resume_rejects_if_any_pool_group_exceeds_threshold(self) -> None:
        cfg = KVCacheManagerConfig(
            tokens_per_block=32,
            cache_tiers=[GpuCacheTierConfig(quota=4 << 20)],
            max_util_for_resume=0.9,
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[BufferConfig(role=Role.KEY, size=(1 << 20) + 1)],
                    sliding_window_size=32,
                    num_sink_tokens=0,
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[BufferConfig(role=Role.KEY, size=1024)],
                    sliding_window_size=None,
                ),
            ],
            typical_step=BatchDesc(kv_caches=[KVCacheDesc(capacity=32, history_length=0)]),
            constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=32, history_length=0)])],
        )
        self.manager = KVCacheManager(cfg)

        def stat_slot_sizes(stat) -> list[int]:
            if hasattr(stat, "slot_sizes"):
                return stat.slot_sizes
            return stat.slot_size

        def overall_utilization() -> float:
            numerator = 0
            denominator = 0
            for stat in self.manager.get_storage_statistics():
                slot_size = sum(stat_slot_sizes(stat))
                numerator += slot_size * stat.unavailable
                denominator += slot_size * stat.total
            return numerator / denominator

        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prior_caches: list[_KVCache] = []
        try:
            # The worst-case SWA slot reservation means a single sequence cannot
            # push a pool group past max_util_for_resume, so resume sequences until
            # the big-slot SWA pool group crosses the threshold.
            for _ in range(64):
                if max(_introspection.storage_utilization(self.manager, GPU_LEVEL)) > (
                    cfg.max_util_for_resume
                ):
                    break
                kv_cache = self.manager.create_kv_cache()
                if not kv_cache.resume(stream):
                    kv_cache.close()
                    break
                self.assertTrue(kv_cache.resize(cfg.tokens_per_block))
                prior_caches.append(kv_cache)

            utilizations = _introspection.storage_utilization(self.manager, GPU_LEVEL)
            self.assertGreater(max(utilizations), cfg.max_util_for_resume)
            self.assertLess(overall_utilization(), cfg.max_util_for_resume)

            # One pool group is now over the limit, so a further resume is rejected.
            rejected_cache = self.manager.create_kv_cache()
            prior_caches.append(rejected_cache)
            self.assertFalse(rejected_cache.resume(stream))
            self.assertEqual(rejected_cache.status, _KVCache.Status.SUSPENDED)
        finally:
            for kv_cache in prior_caches:
                if kv_cache.status != _KVCache.Status.CLOSED:
                    kv_cache.close()

    @parameterized.expand([(1,), (2,), (4,)])
    # @assert_no_ref_cycle
    def test_cache_reuse(self, num_reusable_requests: int) -> None:
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        # if we have n blocks, we need 8192*2*18*(1+5+n) bytes of memory. For the (1+5+n), 1 is for sink
        # blocks, 5 is for SWA (window=128), n is for full attention.
        max_seq_len = 32 * 22  # 23 blocks will require more than 32MB memory
        seq_len = max_seq_len

        req_id_gen = itertools.count()
        reusable_requests = []
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            for _ in range(num_reusable_requests):
                req = self.new_request(next(req_id_gen), None, 256, seq_len - 256)
                reusable_requests.append(req)
                success = req.kv_cache.resume(stream)
                assert success
                self.run_request(req, 32, True)
                req.kv_cache.close()
        s.take_finish_event()

        self.assertTrue(_introspection.all_tree_pages_droppable(self.manager))

        req0 = reusable_requests[0]
        prompt1 = req0.kv_cache.committed_tokens[: (seq_len // 2 - 7)]
        # request id must be same as req0 because we wrote it into the kv cache.
        req1 = self.Request(
            next(req_id_gen),
            self.manager.create_kv_cache(None, prompt1),
            prompt1,
            seq_len - len(prompt1),
        )
        assert req1.kv_cache.num_committed_tokens == len(prompt1)
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            success = req1.kv_cache.resume(stream)
            assert success
            self.run_request(req1, 32, True)
        s.take_finish_event()
        req1.kv_cache.close()

        self.manager.clear_reusable_blocks()

    def test_commit_min_snapshot_reuses_swa_post_commit_prefix(self) -> None:
        tokens_per_block = 32
        window_size = 64
        prompt = [TokenId(i) for i in range(tokens_per_block * 4)]
        cfg = KVCacheManagerConfig(
            tokens_per_block=tokens_per_block,
            cache_tiers=[GpuCacheTierConfig(quota=16 << 20)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=8192),
                        BufferConfig(role=Role.VALUE, size=8192),
                    ],
                    sliding_window_size=window_size,
                )
            ],
            commit_min_snapshot=True,
        )
        self.manager = KVCacheManager(cfg)

        with TemporaryCudaStream([]) as stream_holder:
            stream = cast(CudaStream, stream_holder.handle)
            kv1 = self.manager.create_kv_cache()
            self.assertTrue(kv1.resume(stream))
            self.assertTrue(kv1.resize(len(prompt), len(prompt)))
            kv1.commit(prompt)
            kv1.close()
        stream_holder.take_finish_event().synchronize()

        swa_lc_id = _introspection.swa_life_cycle_ids(self.manager)[0]
        num_tokens, pages = _introspection.reuse_match_pages(
            self.manager, ReuseScope(), prompt, swa_lc_id
        )
        self.assertEqual(num_tokens, len(prompt))
        self.assertEqual(len(pages), 4)
        # The committed snapshot is reusable at the post-commit token count, but
        # old SWA blocks outside that window should not keep reusable pages.
        self.assertIsNone(pages[0])
        self.assertIsNone(pages[1])
        self.assertIsNotNone(pages[2])
        self.assertIsNotNone(pages[3])
        self.assertEqual(
            self.manager.probe_reuse(input_tokens=prompt[: tokens_per_block * 3]),
            0,
        )

        kv2 = self.manager.create_kv_cache(input_tokens=prompt)
        self.assertEqual(kv2.num_committed_tokens, len(prompt))
        kv2.close()

    @parameterized.expand([("tokens", 1, True), ("blocks", 8, False)])
    def test_reuse_match_backoff_trims_the_tail_of_every_match(
        self, _case: str, alignment: int, partial_reuse: bool
    ) -> None:
        """A pool holding state that reads D tokens ahead cannot use the last D.

        Set for a one-model speculative decoding draft pool, whose KV at position
        i is a function of tokens [0, i + D]: a match of m tokens only describes
        the first m - D positions. Applied inside match(), so probe_reuse and the
        claim agree and neither needs a second tree walk. Commit is untouched --
        the blocks are stored in full; only what a later match may use shrinks.

        With `reuse_match_alignment`, the trimmed match is then aligned down.
        """
        tokens_per_block = 8
        backoff = 3
        prompt = [TokenId(i) for i in range(tokens_per_block * 4)]
        self.manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=tokens_per_block,
                cache_tiers=[GpuCacheTierConfig(quota=16 << 20)],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(0),
                        buffers=[
                            BufferConfig(role=Role.KEY, size=1024),
                            BufferConfig(role=Role.VALUE, size=1024),
                        ],
                    )
                ],
                reuse_match_backoff=backoff,
                reuse_match_alignment=alignment,
                enable_partial_reuse=partial_reuse,
            )
        )

        with TemporaryCudaStream([]) as stream_holder:
            stream = cast(CudaStream, stream_holder.handle)
            kv = self.manager.create_kv_cache()
            self.assertTrue(kv.resume(stream))
            self.assertTrue(kv.resize(len(prompt), len(prompt)))
            kv.commit(prompt)
            self.assertEqual(kv.num_committed_tokens, len(prompt))
            kv.close()
        stream_holder.take_finish_event().synchronize()

        # Every other test in this file runs with the default backoff of 0 and
        # matches the full prompt, so the delta here is the backoff alone. The
        # trim crosses a block boundary rather than stopping at one.
        expected = (len(prompt) - backoff) // alignment * alignment
        self.assertEqual(self.manager.probe_reuse(None, prompt), expected)

        # A match shorter than the backoff collapses to nothing, not negative.
        self.assertEqual(self.manager.probe_reuse(None, prompt[: backoff - 1]), 0)

        # The first new block holds the first token past the trimmed, aligned match.
        keys = list(sequence_to_blockchain_keys(tokens_per_block, ReuseScope(), prompt))
        self.assertEqual(
            self.manager.probe_first_new_block_key(None, prompt),
            keys[expected // tokens_per_block + 1][1],
        )

        # The claim agrees with the probe: same trim, no second tree walk.
        kv2 = self.manager.create_kv_cache(input_tokens=prompt)
        self.assertEqual(kv2.num_committed_tokens, expected)
        kv2.close()

    def test_replace_preserves_reuse_match_alignment(self) -> None:
        """`dataclasses.replace()` on the binding config keeps `reuse_match_alignment`.

        A field missing from the spec in `tensorrt_llm/runtime/kv_cache_manager_v2/__init__.py`
        is silently reset to its default.
        """
        layers = [
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=Role.KEY, size=1024)],
            )
        ]
        config = KVCacheManagerConfig(
            tokens_per_block=8,
            cache_tiers=[GpuCacheTierConfig(quota=16 << 20)],
            layers=layers,
            reuse_match_alignment=8,
        )
        self.assertEqual(config.reuse_match_alignment, 8)
        self.assertEqual(replace(config, layers=config.layers).reuse_match_alignment, 8)
        self.assertEqual(replace(config).reuse_match_alignment, 8)

    @parameterized.expand([("backoff_0", 0), ("backoff_1", 1)])
    def test_planned_drop_handle(self, _case: str, reuse_match_backoff: int) -> None:
        window_size = 8
        self.cfg = create_config(8, 16 << 20, 0, 0, 2, window_size, 0)
        self.cfg.reuse_match_backoff = reuse_match_backoff
        self.manager = KVCacheManager(self.cfg)
        long_tokens = [self.next_token() for _ in range(24)]
        short_tokens = long_tokens[:8]

        def plan_drop(tokens: list[TokenIdExt]) -> PlannedDropHandle:
            kv_cache = self.manager.create_kv_cache(None, tokens)
            with TemporaryCudaStream([]) as stream_holder:
                stream = cast(CudaStream, stream_holder.handle)
                self.assertTrue(kv_cache.resume(stream))
                self.assertTrue(kv_cache.resize(len(tokens)))
                uncommitted = tokens[kv_cache.num_committed_tokens :]
                if uncommitted:
                    kv_cache.commit(uncommitted)
                kv_cache.stop_committing()
                drop_handle = kv_cache.plan_committed_block_drop()
                self.assertIsNotNone(drop_handle)
                self.assertIsInstance(drop_handle, PlannedDropHandle)
            _ = stream_holder.take_finish_event()
            kv_cache.close()
            assert drop_handle is not None
            return drop_handle

        long_handle = plan_drop(long_tokens)
        short_handle = plan_drop(short_tokens)
        self.assertEqual(
            self.manager.probe_reuse(None, short_tokens),
            len(short_tokens) - reuse_match_backoff,
        )

        short_handle.drop()
        self.assertEqual(self.manager.probe_reuse(None, short_tokens), 0)
        self.assertEqual(
            self.manager.probe_reuse(None, long_tokens),
            len(long_tokens) - reuse_match_backoff,
        )

        long_handle.drop()
        # The SWA window is dropped, while older full-attention blocks remain reusable.
        self.assertEqual(
            self.manager.probe_reuse(None, long_tokens), len(long_tokens) - window_size
        )
        with self.assertRaisesRegex(RuntimeError, "already been dropped"):
            long_handle.drop()

    def test_int32_ndarray_ingest_matches_list(self) -> None:
        """Zero-copy int32-ndarray ingest must hash identically to the list path.

        The int32-ndarray path must agree with the per-element list path across
        create_kv_cache / commit / probe_reuse.

        A digest-free int32 token is bit-identical to a normal 4-byte TokenIdExt,
        so the C++ binding reinterprets a contiguous int32 buffer to TokenIdExt*
        with no copy. If that reinterpret disagreed with the list path by even one
        bit, blocks committed via the ndarray path would not be found by a list
        probe (and vice versa), so the equalities below would fail.
        """
        import numpy as np

        tokens_per_block = 8
        self.prepare(16 << 20, 0, 0, 2, None, 0, tokens_per_block=tokens_per_block)
        # Pure-int prompt (no randbytes/digest tokens) so the int32 fast path applies.
        prompt = [TokenId(i) for i in range(tokens_per_block * 3)]
        prompt_np = np.asarray(prompt, dtype=np.int32)
        assert prompt_np.dtype == np.int32 and prompt_np.flags["C_CONTIGUOUS"]

        def commit_prompt(tokens: "Sequence[TokenIdExt] | np.ndarray") -> None:
            kv_cache = self.manager.create_kv_cache(None, tokens)
            with TemporaryCudaStream([]) as stream_holder:
                stream = cast(CudaStream, stream_holder.handle)
                self.assertTrue(kv_cache.resume(stream))
                self.assertTrue(kv_cache.resize(len(prompt)))
                committed = kv_cache.num_committed_tokens
                if committed < len(prompt):
                    kv_cache.commit(tokens[committed:])
                kv_cache.stop_committing()
            _ = stream_holder.take_finish_event()
            kv_cache.close()

        # Commit via the int32-ndarray fast path (both create_kv_cache and commit).
        commit_prompt(prompt_np)

        # Probing with a list and with an int32 ndarray must both fully match —
        # proving the ndarray commit hashes like the list path, and the ndarray
        # probe hashes like the list probe.
        self.assertEqual(self.manager.probe_reuse(None, prompt), len(prompt))
        self.assertEqual(self.manager.probe_reuse(None, prompt_np), len(prompt))

        # Reverse direction: commit via the list path in a fresh tree, probe via
        # the int32-ndarray path → full match.
        self.manager.clear_reusable_blocks()
        self.assertEqual(self.manager.probe_reuse(None, prompt_np), 0)
        commit_prompt(prompt)
        self.assertEqual(self.manager.probe_reuse(None, prompt_np), len(prompt))

    def test_token_scan_walk_matches_exact_prefixes(self) -> None:
        """Digest-free walks match exactly the committed blocks, by token scan or by key.

        Nodes of up to eight children are scanned by tokens; wider nodes are looked up by key.
        """
        import numpy as np

        tpb = 8
        self.prepare(16 << 20, 0, 0, 2, None, 0, tokens_per_block=tpb)
        prompt = np.arange(1000, 1000 + 16 * tpb, dtype=np.int32)

        def commit_prompt(tokens: "np.ndarray") -> None:
            kv_cache = self.manager.create_kv_cache(None, tokens)
            with TemporaryCudaStream([]) as stream_holder:
                self.assertTrue(kv_cache.resume(cast(CudaStream, stream_holder.handle)))
                self.assertTrue(kv_cache.resize(len(tokens)))
                if kv_cache.num_committed_tokens < len(tokens):
                    kv_cache.commit(tokens[kv_cache.num_committed_tokens :])
                kv_cache.stop_committing()
            _ = stream_holder.take_finish_event()
            kv_cache.close()

        def probe(tokens: "np.ndarray") -> int:
            return self.manager.probe_reuse(None, tokens)

        commit_prompt(prompt)
        changed = prompt.copy()
        changed[10 * tpb] = 7
        self.assertEqual(probe(changed), 10 * tpb)
        self.assertEqual(probe(prompt[: 9 * tpb]), 9 * tpb)
        self.assertEqual(probe(np.concatenate([prompt, prompt[:tpb]])), len(prompt))

        # Ten more children after block 4 put that node past the scan limit.
        branches = [prompt.copy() for _ in range(10)]
        for i, branch in enumerate(branches):
            branch[4 * tpb :] += 100000 * (i + 1)
            commit_prompt(branch)
        for branch in [prompt, *branches]:
            self.assertEqual(probe(branch), len(branch))
        branches[3][6 * tpb] = 3
        self.assertEqual(probe(branches[3]), 6 * tpb)
        unseen = prompt.copy()
        unseen[4 * tpb :] += 5000000
        self.assertEqual(probe(unseen), 4 * tpb)
        self.assertEqual(self.manager.probe_reuse(ReuseScope(lora_id=7, salt="11"), prompt), 0)

    def test_reuse_scope_isolates_reuse(self) -> None:
        self.prepare(16 << 20, 0, 0, 2, None, 0, tokens_per_block=8)
        tokens = [TokenId(i) for i in range(64)]
        capacity = 128
        default_scope = ReuseScope()
        scoped = ReuseScope(lora_id=7, salt="11")

        def commit_for(reuse_scope: ReuseScope | None) -> None:
            kv_cache = self.manager.create_kv_cache(reuse_scope, tokens[:-1])
            self.assertEqual(kv_cache.reuse_scope, reuse_scope or default_scope)
            with TemporaryCudaStream([]) as stream_holder:
                stream = cast(CudaStream, stream_holder.handle)
                self.assertTrue(kv_cache.resume(stream))
                self.assertTrue(kv_cache.resize(capacity))
                uncommitted = tokens[kv_cache.num_committed_tokens :]
                if uncommitted:
                    kv_cache.commit(uncommitted)
                kv_cache.stop_committing()
            stream_holder.take_finish_event()
            kv_cache.close()

        def num_reused(reuse_scope: ReuseScope | None) -> int:
            probed = self.manager.probe_reuse(reuse_scope, tokens[:-1])
            kv_cache = self.manager.create_kv_cache(reuse_scope, tokens[:-1])
            self.assertEqual(kv_cache.reuse_scope, reuse_scope or default_scope)
            ret = kv_cache.num_committed_tokens
            kv_cache.close()
            self.assertEqual(probed, ret)
            return ret

        commit_for(scoped)
        self.assertGreater(num_reused(scoped), 0)
        self.assertEqual(num_reused(ReuseScope(lora_id=7, salt="12")), 0)
        self.assertEqual(num_reused(ReuseScope(lora_id=8, salt="11")), 0)
        self.assertEqual(num_reused(ReuseScope(lora_id=7)), 0)
        self.assertEqual(num_reused(ReuseScope(salt="11")), 0)
        self.assertEqual(num_reused(None), 0)

        commit_for(None)
        self.assertGreater(num_reused(None), 0)
        self.assertGreater(num_reused(default_scope), 0)

    def test_create_kv_cache_accepts_sequence_input_tokens(self) -> None:
        self.prepare(8 << 20, 0, 0, 2, None, 0, tokens_per_block=4, kv_buf_size=1024)
        prompt = [self.next_token() for _ in range(8)]

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv_cache = self.manager.create_kv_cache()
            try:
                self.assertTrue(kv_cache.resume(stream))
                self.assertTrue(kv_cache.resize(len(prompt), len(prompt)))
                kv_cache.commit(prompt)
                kv_cache.stop_committing()
            finally:
                if kv_cache.status != _KVCache.Status.CLOSED:
                    kv_cache.close()
        s.take_finish_event()

        kv_cache = self.manager.create_kv_cache(input_tokens=tuple(prompt))
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            try:
                self.assertTrue(kv_cache.resume(stream))
                self.assertEqual(kv_cache.num_committed_tokens, len(prompt))
            finally:
                if kv_cache.status != _KVCache.Status.CLOSED:
                    kv_cache.close()
        s.take_finish_event()

    def test_create_kv_cache_custom_priority_callback_gets_lifecycle(self) -> None:
        self.prepare(8 << 20, 0, 0, 2, 128, 0, tokens_per_block=4, kv_buf_size=1024)
        seen_life_cycles = []

        def custom_priority_callback(_ordinal, life_cycle):
            seen_life_cycles.append(life_cycle)
            self.assertNotIsInstance(life_cycle, int)
            self.assertTrue(hasattr(life_cycle, "get_stale_range"))
            return 42

        kv_cache = self.manager.create_kv_cache(custom_priority_callback=custom_priority_callback)
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            try:
                self.assertTrue(kv_cache.resume(stream))
                self.assertTrue(kv_cache.resize(4, 4))
            finally:
                if kv_cache.status != _KVCache.Status.CLOSED:
                    kv_cache.close()
        s.take_finish_event()

        self.assertTrue(seen_life_cycles)

    def test_cached_cuda_event_constructor_and_null(self) -> None:
        cached_cuda_event = get_cached_cuda_event_type()
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            event = cached_cuda_event(stream)
            self.assertFalse(event.is_closed())
            event.wait_in_stream(stream)
            event.synchronize()
            self.assertTrue(event.is_closed())

            null_event = cached_cuda_event.NULL
            self.assertTrue(null_event.is_closed())
            self.assertTrue(null_event.query_complete())
            null_event.synchronize()
            null_event.wait_in_stream(stream)
        s.take_finish_event()

    def test_base_page_index_external_buffer_validation(self) -> None:
        self.prepare(8 << 20, 0, 0, 2, None, 0, tokens_per_block=4, kv_buf_size=1024)
        kv_cache = self.manager.create_kv_cache()
        try:
            with TemporaryCudaStream([]) as s:
                stream = cast(CudaStream, s.handle)
                self.assertTrue(kv_cache.resume(stream))
                self.assertTrue(kv_cache.resize(8))
                num_blocks = kv_cache.num_blocks

                undersized = array.array("i", [BAD_PAGE_INDEX]) * (num_blocks - 1)
                with self.assertRaises((AssertionError, ValueError)):
                    kv_cache.set_base_page_index_buf(
                        DEFAULT_BEAM_INDEX, LayerGroupId(0), memoryview(undersized)
                    )

                oversized = array.array("i", [123]) * (num_blocks + 2)
                kv_cache.set_base_page_index_buf(
                    DEFAULT_BEAM_INDEX, LayerGroupId(0), memoryview(oversized)
                )
                self.assertEqual(list(oversized[num_blocks:]), [BAD_PAGE_INDEX, BAD_PAGE_INDEX])
                kv_cache.close()
            s.take_finish_event()
        finally:
            if kv_cache.status != _KVCache.Status.CLOSED:
                kv_cache.close()

    def test_buffer_id_tuple_hash_protocol(self) -> None:
        buffer_id = BufferId(LayerId(1), Role.KEY)
        same_buffer_id = BufferId(LayerId(1), Role.KEY)
        as_tuple = (LayerId(1), Role.KEY)

        self.assertEqual(tuple(buffer_id), as_tuple)
        self.assertEqual(buffer_id[0], as_tuple[0])
        self.assertEqual(buffer_id[-1], as_tuple[1])
        self.assertEqual(len(buffer_id), 2)
        self.assertEqual(buffer_id, as_tuple)
        self.assertEqual(as_tuple, buffer_id)
        self.assertEqual(buffer_id, same_buffer_id)
        self.assertEqual(hash(buffer_id), hash(as_tuple))
        self.assertEqual({buffer_id: 7}[same_buffer_id], 7)
        self.assertEqual({buffer_id: 7}[as_tuple], 7)
        with self.assertRaises(AttributeError):
            buffer_id.layer_id = LayerId(2)

    def test_shrink_capacity_truncates_base_page_indices(self) -> None:
        self.prepare(8 << 20, 0, 0, 2, None, 0, tokens_per_block=4, kv_buf_size=1024)
        kv_cache = self.manager.create_kv_cache()
        layer_group = self.manager.get_layer_group_id(LayerId(0))

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            try:
                self.assertTrue(kv_cache.resume(stream))
                self.assertTrue(kv_cache.resize(8, 0))
                self.assertEqual(kv_cache.num_blocks, 2)
                self.assertEqual(len(kv_cache.get_base_page_indices(layer_group)), 2)

                self.assertTrue(kv_cache.resize(4, 0))
                self.assertEqual(kv_cache.num_blocks, 1)
                self.assertEqual(len(kv_cache.get_base_page_indices(layer_group)), 1)
            finally:
                if kv_cache.status != _KVCache.Status.CLOSED:
                    kv_cache.close()
        s.take_finish_event()

    @parameterized.expand(list(itertools.product([False, True], repeat=3)))
    # @assert_no_ref_cycle
    def test_naive(
        self,
        use_external_page_index_buf: bool,
        use_block_quant: bool,
        delay_commit: bool,
    ) -> None:
        self.prepare(
            256 << 20,
            256 << 20,
            1 << 30,
            36,
            128,
            48,
            block_quant_buf_size=(1024 if use_block_quant else None),
        )
        self.run_naive(512, 1, True, use_external_page_index_buf, delay_commit=delay_commit)

    @parameterized.expand([(2**i, False) for i in range(12)])
    # @parameterized.expand([(32, True)])
    # @assert_no_ref_cycle
    def test_naive_perf(self, interval, profile: bool) -> None:
        if not PRINT_TIME:
            self.skipTest("Skipping perf test")
        self.prepare(256 << 20, 256 << 20, 1 << 30, 36, 128, 48)
        seq_len = 10240
        self.run_naive(seq_len, interval, False)  # warm up for numba jit
        profiler = None
        if profile:
            import cProfile

            profiler = cProfile.Profile()
            profiler.enable()
        time_taken = [
            self.run_naive(seq_len, interval, False) for _ in range(11 if profiler is None else 1)
        ]
        median_time_taken = median(time_taken)
        if PRINT_TIME:
            print(
                f"Throughput: {round(seq_len / median_time_taken)} tokens/sec for interval {interval}"
            )
        if profiler is not None:
            profiler.disable()
            profiler.print_stats(sort="cumtime")
            profiler.dump_stats("profiler.prof")


class TestLivingKvCacheGuard(TestKVCacheManagerV2):
    """Living-cache handling of the two reuse-state entry points.

    `shutdown()` frees the storage the pages live in, so it must reject the call while a
    KV cache is still open. `clear_reusable_blocks()` (reset_prefix_cache after a weight
    refit, with requests in flight) instead keeps every open cache: the cache stays
    active on its pages, stops committing (VIRTUAL_STOP), and only the reuse tree is
    dropped -- the V1 manager's semantics.
    """

    # TLLM_CHECK_WITH_INFO throws a TllmException (a std::runtime_error), which nanobind
    # surfaces as RuntimeError.
    GuardError = RuntimeError

    def _seed_reusable_prompt(self) -> list[TokenIdExt]:
        """Commit and close a sequence so the radix tree actually holds reusable blocks.

        Without this the tree is empty, and a regression that cleared it *before* raising
        would still pass — there would be nothing left to observe.
        """
        prompt = [self.next_token() for _ in range(64)]
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        seed = self.manager.create_kv_cache()
        seed.resume(stream)
        seed.capacity = 32
        seed.commit(prompt[:32])
        seed.capacity = 64
        seed.commit(prompt[32:])
        seed.stop_committing()
        seed.close()
        self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 64)
        return prompt

    def _open_cache(self) -> _KVCache:
        return self.manager.create_kv_cache(
            ReuseScope(lora_id=None), [self.next_token() for _ in range(64)]
        )

    def _open_and_commit(self, num_blocks: int, tpb: int = 32) -> tuple[_KVCache, list[TokenIdExt]]:
        prompt = [self.next_token() for _ in range(num_blocks * tpb)]
        stream = cast(CudaStream, CachedCudaStream().handle)
        kv_cache = self.manager.create_kv_cache(ReuseScope(lora_id=None), prompt)
        self.assertTrue(kv_cache.resume(stream))
        self.assertTrue(kv_cache.resize(len(prompt)))
        kv_cache.commit(prompt)
        return kv_cache, prompt

    def test_clear_reusable_blocks_keeps_open_kv_cache_and_clears_tree(self) -> None:
        tpb = 32
        self.prepare(32 << 20, 32 << 20, 1 << 30, 4, 128, 1, tokens_per_block=tpb)
        kv_cache, prompt = self._open_and_commit(4, tpb)
        try:
            self.assertEqual(self.manager.probe_reuse(None, prompt), len(prompt))
            # Allowed with the cache open: the tree is dropped, the cache stays active.
            self.manager.clear_reusable_blocks()
            self.assertEqual(self.manager.probe_reuse(None, prompt), 0)
            self.assertEqual(kv_cache.status, _KVCache.Status.ACTIVE)
            # Further commits are no-ops for the tree: no stale block is re-registered.
            extra = [self.next_token() for _ in range(tpb)]
            self.assertTrue(kv_cache.resize(len(prompt) + tpb))
            kv_cache.commit(extra)
            self.assertEqual(self.manager.probe_reuse(None, prompt + extra), 0)
            self.assertEqual(self.manager.probe_reuse(None, prompt), 0)
            # Tokens are still tracked as history so suspend()/close() invariants hold.
            self.assertEqual(kv_cache.num_committed_tokens, len(prompt) + tpb)
            self.assertEqual(kv_cache.history_length, len(prompt) + tpb)
            kv_cache.suspend()
            self.assertEqual(kv_cache.status, _KVCache.Status.SUSPENDED)
        finally:
            kv_cache.close()

        # A second clear with everything closed is still fine (idempotent).
        self.manager.clear_reusable_blocks()
        self.assertEqual(self.manager.probe_reuse(None, prompt), 0)

    def test_clear_reusable_blocks_then_same_prompt_reuses_nothing_and_commits_fresh(
        self,
    ) -> None:
        tpb = 32
        self.prepare(32 << 20, 0, 0, 4, 128, 1, tokens_per_block=tpb, kv_buf_size=32768)
        req0, prompt = self._open_and_commit(2, tpb)
        req1: _KVCache | None = None
        try:
            self.assertEqual(self.manager.probe_reuse(None, prompt), len(prompt))
            self.manager.clear_reusable_blocks()  # req0 still open

            # Same prompt again: nothing to reuse, and fresh commits rebuild the tree.
            req1 = self.manager.create_kv_cache(ReuseScope(lora_id=None), prompt)
            self.assertEqual(req1.num_committed_tokens, 0)
            stream = cast(CudaStream, CachedCudaStream().handle)
            self.assertTrue(req1.resume(stream))
            self.assertTrue(req1.resize(len(prompt)))
            req1.commit(prompt)
            self.assertEqual(self.manager.probe_reuse(None, prompt), len(prompt))
        finally:
            if req1 is not None:
                req1.close()
            req0.close()

    def test_clear_reusable_blocks_keeps_suspended_open_kv_cache(self) -> None:
        tpb = 32
        self.prepare(32 << 20, 0, 0, 4, 128, 1, tokens_per_block=tpb, kv_buf_size=32768)
        prompt = self._seed_reusable_prompt()
        # Create a cache that matches the reusable prefix while still SUSPENDED.
        kv_cache = self.manager.create_kv_cache(ReuseScope(lora_id=None), prompt)
        try:
            self.assertEqual(kv_cache.status, _KVCache.Status.SUSPENDED)
            self.assertEqual(kv_cache.num_committed_tokens, len(prompt))

            self.manager.clear_reusable_blocks()
            self.assertEqual(self.manager.probe_reuse(None, prompt), 0)
            self.assertEqual(kv_cache.status, _KVCache.Status.SUSPENDED)

            stream = cast(CudaStream, CachedCudaStream().handle)
            self.assertTrue(kv_cache.resume(stream))
            extra = [self.next_token() for _ in range(tpb)]
            self.assertTrue(kv_cache.resize(len(prompt) + tpb))
            kv_cache.commit(extra)
            self.assertEqual(kv_cache.num_committed_tokens, len(prompt) + tpb)
            self.assertEqual(self.manager.probe_reuse(None, prompt), 0)
            self.assertEqual(self.manager.probe_reuse(None, prompt + extra), 0)
        finally:
            kv_cache.close()

        stats = self.manager.get_storage_statistics(GPU_LEVEL)
        self.assertEqual([s.free for s in stats], [s.total for s in stats])

    def test_clear_reusable_blocks_releases_stale_swa_pages(self) -> None:
        # With commit_min_snapshot off (the default) a sliding-window layer keeps the
        # out-of-window pages of its uncommitted blocks held while commits are allowed.
        # Resetting ends that possibility, so it must release those held stale pages.
        tpb = 32
        self.prepare(32 << 20, 0, 0, 4, 128, 1, tokens_per_block=tpb, kv_buf_size=32768)
        kv, _ = self._open_and_commit(4, tpb)
        try:
            # Generation-style growth with the commit deferred: at history 320 the live
            # window is tokens 193..320, so SWA blocks 4 and 5 are uncommitted and held.
            for capacity in range(tpb * 5, tpb * 11, tpb):
                self.assertTrue(kv.resize(capacity, capacity - tpb))
            self.assertTrue(kv.resize(tpb * 10, tpb * 10))
            active_before = _introspection.active_page_stats(kv)

            self.manager.clear_reusable_blocks()

            # Held stale pages are gone: unavailable pages are strictly the live ones
            # (SWA: sink + 4 window blocks = 5; full-attention: all 10 blocks).
            swa_lcs = set(_introspection.swa_life_cycle_ids(self.manager))
            pool_group_of = list(self.manager.get_life_cycle_pool_group_indices(GPU_LEVEL))

            def unavailable_pages() -> list[int]:
                return [
                    s.total - s.free - s.evictable
                    for s in self.manager.get_storage_statistics(GPU_LEVEL)
                ]

            expected = [0] * len(unavailable_pages())
            for lc, pool_group in enumerate(pool_group_of):
                expected[pool_group] += 5 if lc in swa_lcs else 10
            self.assertEqual(unavailable_pages(), expected)
            self.assertEqual(_introspection.active_page_stats(kv), active_before)
            self.assertEqual(kv.status, _KVCache.Status.ACTIVE)

            # Subsequent blocks leaving the SWA window are released immediately.
            self.assertTrue(kv.resize(tpb * 11, tpb * 11))
            for lc, pool_group in enumerate(pool_group_of):
                expected[pool_group] += 0 if lc in swa_lcs else 1
            self.assertEqual(unavailable_pages(), expected)
            kv.suspend()
            self.assertEqual(kv.status, _KVCache.Status.SUSPENDED)
        finally:
            kv.close()

        stats = self.manager.get_storage_statistics(GPU_LEVEL)
        self.assertEqual([s.free for s in stats], [s.total for s in stats])

    def test_clear_reusable_blocks_blocks_plan_committed_block_drop_on_new_tree(self) -> None:
        tpb = 32
        self.manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=tpb,
                cache_tiers=[GpuCacheTierConfig(quota=32 << 20)],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(0),
                        buffers=[BufferConfig(role="kv", size=32768)],
                    ),
                    SsmLayerConfig(
                        layer_id=LayerId(1),
                        buffers=[BufferConfig(role="ssm_state", size=32768)],
                    ),
                ],
                commit_min_snapshot=True,
            )
        )
        prompt = [self.next_token() for _ in range(2 * tpb)]
        stream = cast(CudaStream, CachedCudaStream().handle)

        # Request A commits the first 32 tokens before the reset; A_stopped is
        # already in USER_STOP when the reset occurs.
        req_a = self.manager.create_kv_cache(ReuseScope(lora_id=None), prompt)
        req_a_stopped = self.manager.create_kv_cache(ReuseScope(lora_id=None), prompt)
        req_b: _KVCache | None = None
        try:
            self.assertTrue(req_a.resume(stream))
            self.assertTrue(req_a.resize(tpb, tpb))
            req_a.commit(prompt[:tpb])

            self.assertTrue(req_a_stopped.resume(stream))
            self.assertTrue(req_a_stopped.resize(2 * tpb, 2 * tpb))
            req_a_stopped.commit(prompt)
            req_a_stopped.stop_committing()

            # Reset while both A (ALLOWED) and A_stopped (USER_STOP) remain open.
            self.manager.clear_reusable_blocks()
            self.assertEqual(self.manager.probe_reuse(None, prompt), 0)

            # A commits the remaining 32 tokens privately and transitions to USER_STOP.
            self.assertTrue(req_a.resize(2 * tpb, 2 * tpb))
            req_a.commit(prompt[tpb:])
            req_a.stop_committing()

            # Request B recomputes the same 64-token prompt under the new weights and
            # commits SSM snapshots at both 32-token block boundaries.
            req_b = self.manager.create_kv_cache(ReuseScope(lora_id=None), prompt)
            self.assertEqual(req_b.num_committed_tokens, 0)
            self.assertTrue(req_b.resume(stream))
            self.assertTrue(req_b.resize(tpb, tpb))
            req_b.commit(prompt[:tpb])
            self.assertTrue(req_b.resize(2 * tpb, 2 * tpb))
            req_b.commit(prompt[tpb:])
            req_b.stop_committing()
            req_b.close()
            req_b = None
            self.assertEqual(self.manager.probe_reuse(None, prompt), 2 * tpb)

            # Neither stale cache may obtain a drop handle targeting B's new-tree pages.
            self.assertIsNone(req_a.plan_committed_block_drop())
            self.assertIsNone(req_a_stopped.plan_committed_block_drop())
            self.assertEqual(self.manager.probe_reuse(None, prompt), 2 * tpb)
        finally:
            if req_b is not None:
                req_b.close()
            req_a_stopped.close()
            req_a.close()

    def test_resize_many(self) -> None:
        tpb = 32
        self.prepare(8 << 20, 0, 0, 2, None, 0, tokens_per_block=tpb, kv_buf_size=256 << 10)
        self.assertEqual(self.manager.resize_many([], [], []), [])

        stream = cast(CudaStream, CachedCudaStream().handle)
        c0 = self.manager.create_kv_cache(ReuseScope(lora_id=None), [])
        c1 = self.manager.create_kv_cache(ReuseScope(lora_id=None), [])
        c2 = self.manager.create_kv_cache(ReuseScope(lora_id=None), [])
        other_cfg = KVCacheManagerConfig(
            tokens_per_block=tpb,
            cache_tiers=[GpuCacheTierConfig(quota=1 << 20)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[BufferConfig(role=Role.KEY, size=16 << 10)],
                )
            ],
        )
        other_mgr = KVCacheManager(other_cfg)
        foreign = other_mgr.create_kv_cache(ReuseScope(lora_id=None), [])
        try:
            for cache in (c0, c1, c2):
                self.assertTrue(cache.resume(stream))

            with self.assertRaisesRegex(RuntimeError, "same length"):
                self.manager.resize_many([c0, c1], [tpb], [tpb, tpb])

            with self.assertRaisesRegex(RuntimeError, "does not belong to this manager"):
                self.manager.resize_many([c0, foreign], [tpb, tpb], [tpb, tpb])
            # Ownership is validated before any cache in the batch is mutated.
            self.assertEqual((c0.capacity, c0.history_length), (0, 0))

            # Mixed capacities/history_lengths (including None) succeed together.
            self.assertEqual(
                self.manager.resize_many([c0, c1, c2], [tpb * 2, None, tpb], [tpb, None, tpb]),
                [True, True, True],
            )
            self.assertEqual((c0.capacity, c0.history_length), (tpb * 2, tpb))
            self.assertEqual((c1.capacity, c1.history_length), (0, 0))
            self.assertEqual((c2.capacity, c2.history_length), (tpb, tpb))

            # Partial OOM: an oversized resize returns False while siblings still succeed.
            self.assertEqual(
                self.manager.resize_many(
                    [c0, c1, c2], [tpb * 3, tpb * 10000, tpb * 2], [tpb * 2, tpb * 10000, tpb * 2]
                ),
                [True, False, True],
            )
            self.assertEqual((c0.capacity, c0.history_length), (tpb * 3, tpb * 2))
            self.assertEqual((c1.capacity, c1.history_length), (0, 0))
            self.assertEqual((c2.capacity, c2.history_length), (tpb * 2, tpb * 2))
        finally:
            foreign.close()
            other_mgr.shutdown()
            for cache in (c0, c1, c2):
                cache.close()

    def test_shutdown_rejects_open_kv_cache(self) -> None:
        self.prepare(32 << 20, 32 << 20, 1 << 30, 4, 128, 1)
        prompt = self._seed_reusable_prompt()
        kv_cache = self._open_cache()
        try:
            with self.assertRaises(self.GuardError) as ctx:
                self.manager.shutdown()
            self.assertIn("shutdown()", str(ctx.exception))
            self.assertIn("1 KV cache(s) still open", str(ctx.exception))
            # shutdown() frees the storage the pages live in, so a rejected call must
            # leave both the reuse state and the pool intact: the blocks are still
            # reusable, and the manager can still hand out and resume a new sequence.
            self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 64)
            stream_holder = CachedCudaStream()
            probe = self.manager.create_kv_cache()
            probe.resume(cast(CudaStream, stream_holder.handle))
            probe.close()
        finally:
            kv_cache.close()

        self.manager.shutdown()
        del self.manager

    def test_clear_reusable_blocks_keeps_private_padding(self) -> None:
        """Clear stale weight-dependent prefixes without closing graph padding."""
        self.prepare(32 << 20, 32 << 20, 1 << 30, 4, 128, 1)
        prompt = self._seed_reusable_prompt()
        padding = self.manager.create_kv_cache(id=123)
        self.manager.mark_stats_excluded(123)
        stream_holder = CachedCudaStream()
        try:
            padding.stop_committing()
            self.assertTrue(padding.resume(cast(CudaStream, stream_holder.handle)))
            padding.capacity = 32
            self.manager.clear_reusable_blocks()
            self.manager.clear_reusable_blocks()
            self.assertTrue(padding.is_active)
            self.assertEqual(padding.capacity, 32)
            self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 0)
            with self.assertRaises(self.GuardError):
                self.manager.shutdown()
        finally:
            padding.close()

    def test_guard_counts_only_open_caches(self) -> None:
        """The shutdown() guard counts sequences still open, not objects still referenced."""
        self.prepare(32 << 20, 32 << 20, 1 << 30, 4, 128, 1)
        caches = [
            self.manager.create_kv_cache(
                ReuseScope(lora_id=None), [self.next_token() for _ in range(64)]
            )
            for _ in range(3)
        ]
        try:
            with self.assertRaises(self.GuardError) as ctx:
                self.manager.shutdown()
            self.assertIn("3 KV cache(s) still open", str(ctx.exception))

            caches[0].close()
            with self.assertRaises(self.GuardError) as ctx:
                self.manager.shutdown()
            self.assertIn("2 KV cache(s) still open", str(ctx.exception))
        finally:
            # Close every cache, not just caches[1:]: if an assertion above fails before
            # caches[0] is closed, leaving it open makes tearDown's shutdown() raise and
            # mask the real failure. close() is idempotent, so the double close is fine.
            for kv_cache in caches:
                kv_cache.close()

        # `caches` still holds all three references, so a passing call here proves the
        # guard tracks close() rather than object liveness.
        self.manager.shutdown()
        del self.manager


class TestBatching(TestKVCacheManagerV2):
    num_requests: int
    avg_length: int
    past_sequences: list[list[TokenIdExt]]
    seq_len_dict: dict[_KVCache, int]
    batch: list[Step]
    suspended: list[Step]
    num_created: int
    num_finished: int
    req_id_gen: Iterator[int]
    acc_num_prompt_tokens: int
    acc_num_decode_tokens: int
    interval: int
    enable_reuse: bool

    def setUp(self) -> None:
        super().setUp()
        self.past_sequences = list[list[TokenIdExt]]()
        self.seq_len_dict = dict[_KVCache, int]()
        self.batch = list[Step]()
        self.suspended = list[Step]()
        self.num_finished = 0
        self.num_created = 0
        self.req_id_gen = itertools.count()
        self.acc_num_prompt_tokens = 0
        self.acc_num_decode_tokens = 0
        self.enable_reuse = False

    def gen_request(self) -> Step:
        if self.num_created >= self.num_requests:
            raise ValueError("Too many requests created")

        token_id_gen = cast(Iterator[TokenId], self._token_id_gen)

        def gen_length() -> int:
            return random.randint(int(self.avg_length * 0.6), int(self.avg_length * 1.4))

        if self.enable_reuse:
            if len(self.past_sequences) >= 32 and random.random() < 0.2:
                # continued multi-round dialog
                prompt = random.choice(self.past_sequences) + [
                    next(token_id_gen) for _ in range(gen_length())
                ]
            else:
                # new dialog
                if len(self.past_sequences) < 32 or random.random() < 0.5:
                    # completely new prompt
                    prompt = [next(token_id_gen) for _ in range(gen_length())]
                else:
                    # with reused tokens
                    reused = random.choice(self.past_sequences)
                    prompt = reused[: random.randint(0, min(gen_length(), len(reused)))] + [
                        next(token_id_gen) for _ in range(gen_length())
                    ]
        else:
            prompt = [next(token_id_gen) for _ in range(gen_length())]
        decode_len = gen_length()
        lora_task_id = None
        reuse_scope = ReuseScope(lora_id=lora_task_id)
        kv_cache = self.manager.create_kv_cache(
            reuse_scope, prompt[:-1] if self.enable_reuse else None, id=next(self.req_id_gen)
        )
        DBG_PRINT and print(  # type: ignore[arg-type]
            f"created {kv_cache.id} with {kv_cache.num_committed_tokens} tokens reused"
        )
        history = prompt[: kv_cache.num_committed_tokens]
        input = prompt[kv_cache.num_committed_tokens :]
        seq_len = len(prompt) + decode_len
        self.seq_len_dict[kv_cache] = seq_len
        self.num_created += 1
        assert input
        self.acc_num_prompt_tokens += len(prompt)
        self.acc_num_decode_tokens += decode_len
        return Step(kv_cache, input, history)

    def update_batch(self, stream: CudaStream) -> None:
        for s in self.batch:
            assert s.input
            if self.enable_reuse:
                s.kv_cache.commit(s.input)
            else:
                s.kv_cache.history_length += len(s.input)
            s.history.extend(s.input)
            s.input.clear()
        # remove finished requests first
        removed = remove_if(
            self.batch,
            lambda step: len(step.history) >= self.seq_len_dict[step.kv_cache],
        )
        for kv_cache, _, _ in removed:
            seq_len = self.seq_len_dict[kv_cache]
            if seq_len < self.avg_length * 3:
                self.past_sequences.append(kv_cache.committed_tokens[:seq_len])
            kv_cache.close()
            self.seq_len_dict.pop(kv_cache)
            self.num_finished += 1
        # fill input for remaining requests and increase capacity for them
        token_id_gen = cast(Iterator[TokenId], self._token_id_gen)
        for s in self.batch:
            assert not s.input
            length = min(self.interval, self.seq_len_dict[s.kv_cache] - len(s.history))
            s.input.extend(next(token_id_gen) for _ in range(length))
        for i in itertools.count():
            if i >= len(self.batch):
                break
            s = self.batch[i]
            while i < len(self.batch) and not s.kv_cache.resize(
                len(s.history) + len(s.input), None
            ):
                last = self.batch.pop()
                DBG_PRINT and print(f"suspending {last.kv_cache.id}")  # type: ignore[arg-type]
                last.kv_cache.suspend()
                self.suspended.append(last)

        # try to add new requests
        suspended = self.suspended
        while suspended or self.num_created < self.num_requests:
            if not suspended:
                assert self.num_created < self.num_requests
                suspended.append(self.gen_request())
            if suspended:
                step = suspended[-1]
                kv_cache = step.kv_cache
                ok = kv_cache.resume(stream)
                if ok and not self.enable_reuse and _introspection.is_commit_allowed(kv_cache):
                    kv_cache.stop_committing()
                ok = ok and kv_cache.resize(len(step.history) + len(step.input), None)
                if ok:
                    DBG_PRINT and print(f"activating {step.kv_cache.id}")  # type: ignore[arg-type]
                    self.batch.append(suspended.pop())
                else:
                    if kv_cache.status == _KVCache.Status.ACTIVE:
                        kv_cache.suspend()
                    break

        DBG_PRINT and print(  # type: ignore[arg-type]
            f"update_batch: found {len(removed)} finished requests, now with {len(self.batch)} requests"
        )

    @parameterized.expand(
        [
            (1000, 1000, 1024, True, 32, 32),
            (1000, 1000, 1024, True, 1, 32),
            (10000, 1000, 1024, True, 32, 32),
            (100, 100, 128, False, 1, 128),
            (100, 100, 128, False, 4, 64),
        ]
    )
    # @assert_no_ref_cycle
    def test_inflight_batching(
        self,
        num_requests: int,
        avg_length: int,
        gpu_quota_mb: int,
        skip_execution: bool,
        interval: int,
        tokens_per_block: int,
    ):
        self.prepare(
            gpu_quota_mb << 20, 4 << 30, 0 << 30, 36, 128, 0, tokens_per_block=tokens_per_block
        )
        self.num_requests = num_requests
        self.avg_length = avg_length
        self.interval = interval
        profile = False
        profiler = None
        if profile:
            import cProfile

            profiler = cProfile.Profile()
            profiler.enable()
        tic = time.perf_counter()
        with TemporaryCudaStream([]) as s, enable_kernel_delay():
            stream = cast(CudaStream, s.handle)
            i = itertools.count()
            self.update_batch(stream)
            while self.num_finished < self.num_requests:
                DBG_PRINT and print(  # type: ignore[arg-type]
                    f"Executing batch {next(i)} with size {len(self.batch)}"
                )
                assert self.batch
                if not skip_execution:
                    self.engine.execute(self.batch, stream)
                self.update_batch(stream)
        toc = time.perf_counter()
        if profiler is not None:
            profiler.disable()
            profiler.print_stats(sort="cumtime")
            profiler.dump_stats("profiler.prof")
        if DBG_PRINT or PRINT_TIME:
            print(
                f"Time taken: {toc - tic} seconds (num_prompt_tokens: {self.acc_num_prompt_tokens}, "
                f"num_decode_tokens: {self.acc_num_decode_tokens})"
            )
        s.take_finish_event().synchronize()


class TestDisagg(TestKVCacheManagerV2):
    @parameterized.expand([512])
    # @assert_no_ref_cycle
    def test_disagg(self, prompt_len: int) -> None:
        self.prepare(128 << 20, 128 << 20, 1 << 30, 36, 128, 0)
        lora_task_id = None
        prompt = [self.next_token() for _ in range(prompt_len)]
        reuse_scope = ReuseScope(lora_id=lora_task_id)
        kv_cache = self.manager.create_kv_cache(reuse_scope, prompt)
        assert kv_cache.num_committed_tokens == 0
        with TemporaryCudaStream([]) as stream:
            success = kv_cache.resume(cast(CudaStream, stream.handle))
            assert success
            success = kv_cache.resize(prompt_len, prompt_len)
            assert success

            def transfer() -> None:
                return None

            transfer()
            kv_cache.commit(prompt)
        kv_cache.close()
        stream.take_finish_event().synchronize()


class TestDisaggregatedServing(unittest.TestCase):
    @dataclass(slots=True)
    class NodeGroup:
        class Node(NamedTuple):
            manager: KVCacheManager
            stream: CachedCudaStream
            engine: FakeEngine
            kv_cache: _KVCache

        _nodes: list[Node]
        tp_size: int

        @property
        def pp_size(self) -> int:
            return exact_div(len(self._nodes), self.tp_size)

        def __getitem__(self, key: tuple[int, int]) -> Node:
            pp_rank, tp_rank = key
            assert 0 <= pp_rank < self.pp_size and 0 <= tp_rank < self.tp_size
            return self._nodes[pp_rank * self.tp_size + tp_rank]

        def __iter__(self) -> Iterator[Node]:
            return iter(self._nodes)

        def shutdown(self) -> None:
            for node in reversed(self._nodes):
                node.kv_cache.close()
                node.manager.shutdown()

        def __init__(
            self, full_config: KVCacheManagerConfig, num_heads: int, tp_size: int, pp_size: int
        ):
            self.tp_size = tp_size
            full_layers = full_config.layers
            assert len(full_layers) % pp_size == 0
            np = tp_size * pp_size
            cache_tiers = deepcopy(full_config.cache_tiers)
            for tier in cache_tiers:
                tier.quota = tier.quota // np
            num_local_layers = len(full_layers) // pp_size
            self._nodes = []
            for pp_rank in range(pp_size):
                layer_start = num_local_layers * pp_rank
                layers = deepcopy(full_layers[layer_start : layer_start + num_local_layers])
                for layer in layers:
                    for b in layer.buffers:
                        b.size = exact_div(b.size, tp_size)
                for tp_rank in range(tp_size):
                    config = deepcopy(full_config)
                    config.cache_tiers = cache_tiers
                    config.layers = layers
                    manager = KVCacheManager(config)
                    kv_cache = manager.create_kv_cache()
                    stream = CachedCudaStream()
                    kv_cache.resume(CudaStream(stream.handle))
                    kv_cache.stop_committing()
                    engine = FakeEngine(config, exact_div(num_heads, tp_size))
                    self._nodes.append(self.Node(manager, stream, engine, kv_cache))

    _token_id_gen: Iterator[int]
    full_config: KVCacheManagerConfig
    prefill: NodeGroup
    decode: NodeGroup

    def setUp(self) -> None:
        init_cuda_once()
        self._token_id_gen = itertools.count()
        gc.collect()
        gc.disable()

    def tearDown(self) -> None:
        gc.enable()
        if hasattr(self, "decode"):
            self.decode.shutdown()
            del self.decode
        if hasattr(self, "prefill"):
            self.prefill.shutdown()
            del self.prefill

    def next_token(self) -> TokenIdExt:
        token_id = next(self._token_id_gen)
        if token_id % 100 == 99:
            return randbytes(32)
        else:
            return TokenId(token_id)

    def prepare(
        self,
        prefill_pp_size: int = 1,
        prefill_tp_size: int = 1,
        decode_pp_size: int = 1,
        decode_tp_size: int = 1,
        gpu_quota: int = 128 << 20,
        host_quota: int = 128 << 20,
        disk_quota: int = 0,
        num_layers: int = 4,
        window_size: SlidingWindowSize = 128,
        sink_tokens: int = 0,
        tokens_per_block: int = 32,
        kv_buf_size: int = 8192,
        block_quant_buf_size: int | None = None,
    ) -> None:
        assert max(prefill_tp_size, decode_tp_size) % min(prefill_tp_size, decode_tp_size) == 0
        assert max(decode_pp_size, prefill_pp_size) % min(decode_pp_size, prefill_pp_size) == 0
        self.full_config = create_config(
            tokens_per_block,
            gpu_quota,
            host_quota,
            disk_quota,
            num_layers,
            window_size,
            sink_tokens,
            kv_buf_size,
            block_quant_buf_size,
        )
        num_heads = max(prefill_tp_size, decode_tp_size)
        self.prefill = self.NodeGroup(self.full_config, num_heads, prefill_tp_size, prefill_pp_size)
        self.decode = self.NodeGroup(self.full_config, num_heads, decode_tp_size, decode_pp_size)

    def transfer(self, stream: CudaStream) -> None:
        prefill = self.prefill
        decode = self.decode
        max_pp = max(prefill.pp_size, decode.pp_size)
        max_tp = max(prefill.tp_size, decode.tp_size)

        class Slice(NamedTuple):
            num_slices: int
            slice_rank: int

        def get_rank_and_slice(max_par_size: int, par_size: int, idx: int) -> tuple[int, Slice]:
            num_slices = exact_div(max_par_size, par_size)
            rank = idx // num_slices
            slice = Slice(num_slices, idx % num_slices)
            return rank, slice

        for pp_idx in range(max_pp):
            src_pp_rank, _ = get_rank_and_slice(max_pp, prefill.pp_size, pp_idx)
            dst_pp_rank, _ = get_rank_and_slice(max_pp, decode.pp_size, pp_idx)
            layers_per_slice = exact_div(len(self.full_config.layers), max_pp)
            layers = self.full_config.layers[
                layers_per_slice * pp_idx : layers_per_slice * (pp_idx + 1)
            ]
            buffers = sum(
                ([BufferId(layer.layer_id, b.role) for b in layer.buffers] for layer in layers), []
            )
            for tp_idx in range(max_tp):
                src_tp_rank, src_tp_slice = get_rank_and_slice(max_tp, prefill.tp_size, tp_idx)
                dst_tp_rank, dst_tp_slice = get_rank_and_slice(max_tp, decode.tp_size, tp_idx)
                src = prefill[src_pp_rank, src_tp_rank]
                dst = decode[dst_pp_rank, dst_tp_rank]
                src_pages = src.manager.get_aggregated_pages(buffers)
                dst_pages = dst.manager.get_aggregated_pages(buffers)
                for src_page, dst_page in zip(src_pages, dst_pages, strict=True):
                    assert src_page.buffers == dst_page.buffers
                    assert src_page.size * prefill.tp_size == dst_page.size * decode.tp_size
                    assert (
                        dst_page.size / dst_tp_slice.num_slices
                        == src_page.size / src_tp_slice.num_slices
                    )
                    dst_indices = dst.kv_cache.get_aggregated_page_indices(
                        dst_page.layer_group_id, valid_only=True
                    )
                    src_indices = src.kv_cache.get_aggregated_page_indices(
                        src_page.layer_group_id, valid_only=True
                    )
                    need_slicing = prefill.tp_size != decode.tp_size
                    tasks = []
                    num_bytes: int
                    if not need_slicing:
                        assert src_tp_slice.num_slices == 1 and dst_tp_slice.num_slices == 1
                        num_bytes = exact_div(src_page.size, src_tp_slice.num_slices)
                        for i, j in zip(dst_indices, src_indices, strict=True):
                            task = MemToMemTask(
                                MemAddress(dst_page.base + dst_page.stride * i),
                                MemAddress(src_page.base + src_page.stride * j),
                            )
                            tasks.append(task)
                    else:
                        num_buffers = len(dst_page.buffers)
                        dst_buf_size = exact_div(dst_page.size, num_buffers)
                        src_buf_size = exact_div(src_page.size, num_buffers)
                        num_bytes = exact_div(dst_buf_size, dst_tp_slice.num_slices)
                        assert num_bytes == exact_div(src_buf_size, src_tp_slice.num_slices)
                        for i, j in zip(dst_indices, src_indices, strict=True):
                            dst_base = (
                                dst_page.base
                                + dst_page.stride * i
                                + num_bytes * dst_tp_slice.slice_rank
                            )
                            src_base = (
                                src_page.base
                                + src_page.stride * j
                                + num_bytes * src_tp_slice.slice_rank
                            )
                            for b in range(num_buffers):
                                task = MemToMemTask(
                                    MemAddress(dst_base + dst_buf_size * b),
                                    MemAddress(src_base + src_buf_size * b),
                                )
                                tasks.append(task)
                    copy_device_to_device(tasks, num_bytes, stream)

    @parameterized.expand([(1, 1, 1, 1), (1, 2, 1, 1), (1, 1, 1, 2), (2, 1, 1, 1), (1, 1, 2, 1)])
    def test_disaggregated_serving(
        self,
        prefill_pp_size: int,
        prefill_tp_size: int,
        decode_pp_size: int,
        decode_tp_size: int,
    ) -> None:
        self.prepare(prefill_pp_size, prefill_tp_size, decode_pp_size, decode_tp_size)

        prompt_len = 185
        prompt = [self.next_token() for _ in range(prompt_len)]
        for node in self.prefill:
            node.kv_cache.capacity = prompt_len
            node.engine.execute(
                [Step(node.kv_cache, prompt, [])], cast(CudaStream, node.stream.handle)
            )
            node.kv_cache.history_length = prompt_len
        for node in self.decode:
            node.kv_cache.resize(prompt_len, prompt_len)
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            # make both prefill and decode pages available in the steam used for data copy
            for src in self.prefill:
                src.kv_cache.cuda_stream = stream
            for dst in self.decode:
                dst.kv_cache.cuda_stream = stream
            # Do that data transfer
            self.transfer(stream)
        # OK to close the prefill requests now.
        for node in self.prefill:
            node.kv_cache.close()
        _ = s.take_finish_event()  # no need to synchronize.
        # ref-check from decode nodes.
        for node in self.decode:
            stream = cast(CudaStream, node.stream.handle)
            node.kv_cache.cuda_stream = stream
            node.engine.execute([Step(node.kv_cache, [], prompt)], stream)
        for node in self.decode:
            node.stream.synchronize()
            node.kv_cache.close()


class TestComplexModels(unittest.TestCase):
    def setUp(self) -> None:
        init_cuda_once()
        gc.collect()
        gc.disable()

    def tearDown(self) -> None:
        gc.enable()

    def test_complex_model_0(self) -> None:
        role = DataRole("buf0")
        layers = [
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=role, size=131072)],
                sliding_window_size=128,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(1),
                buffers=[BufferConfig(role=role, size=131072)],
                sliding_window_size=128,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(2),
                buffers=[BufferConfig(role=role, size=98304)],
                sliding_window_size=None,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(3),
                buffers=[BufferConfig(role=role, size=163840)],
                sliding_window_size=64,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(4),
                buffers=[BufferConfig(role=role, size=163840)],
                sliding_window_size=64,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(5),
                buffers=[BufferConfig(role=role, size=65536)],
                sliding_window_size=None,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(6),
                buffers=[BufferConfig(role=role, size=131072)],
                sliding_window_size=64,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(7),
                buffers=[BufferConfig(role=role, size=131072)],
                sliding_window_size=64,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(8),
                buffers=[BufferConfig(role=role, size=131072)],
                sliding_window_size=128,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(9),
                buffers=[BufferConfig(role=role, size=32768)],
                sliding_window_size=None,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(10),
                buffers=[BufferConfig(role=role, size=262144)],
                sliding_window_size=128,
                num_sink_tokens=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(11),
                buffers=[BufferConfig(role=role, size=262144)],
                sliding_window_size=128,
                num_sink_tokens=None,
            ),
        ]

        config = KVCacheManagerConfig(
            tokens_per_block=128,
            cache_tiers=[
                GpuCacheTierConfig(quota=1024 * 1024 * 1024),
                HostCacheTierConfig(quota=8000 << 20),
            ],
            max_util_for_resume=0.95,
            layers=layers,
        )
        manager = KVCacheManager(config)
        del manager

    def test_complex_model_1(self) -> None:
        """Regression: large slot_size PGs with low slot_cnt caused deadloop."""
        role = DataRole("key")
        layers = [
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=role, size=65536)],
                sliding_window_size=128,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(1),
                buffers=[BufferConfig(role=role, size=65536)],
                sliding_window_size=128,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(2),
                buffers=[BufferConfig(role=role, size=16384)],
                sliding_window_size=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(3),
                buffers=[BufferConfig(role=role, size=524288)],
                sliding_window_size=8,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(4),
                buffers=[BufferConfig(role=role, size=524288)],
                sliding_window_size=8,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(5),
                buffers=[BufferConfig(role=role, size=4224)],
                sliding_window_size=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(6),
                buffers=[BufferConfig(role=role, size=131072)],
                sliding_window_size=8,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(7),
                buffers=[BufferConfig(role=role, size=131072)],
                sliding_window_size=8,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(8),
                buffers=[BufferConfig(role=role, size=65536)],
                sliding_window_size=128,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(9),
                buffers=[BufferConfig(role=role, size=512)],
                sliding_window_size=None,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(10),
                buffers=[BufferConfig(role=role, size=262144)],
                sliding_window_size=128,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(11),
                buffers=[BufferConfig(role=role, size=262144)],
                sliding_window_size=128,
            ),
        ]

        typical_step = BatchDesc(
            kv_caches=[KVCacheDesc(capacity=4197, history_length=4196)] * 3,
        )
        constraints = [
            BatchDesc([KVCacheDesc(capacity=4197, history_length=0)]),
            BatchDesc([KVCacheDesc(capacity=7168, history_length=0)]),
        ]

        config = KVCacheManagerConfig(
            tokens_per_block=128,
            cache_tiers=[GpuCacheTierConfig(quota=212549334)],
            layers=layers,
            typical_step=typical_step,
            constraints=constraints,
        )
        manager = KVCacheManager(config)
        del manager


class TestResizeQuota(TestKVCacheManagerV2):
    def test_resize_quota(self) -> None:
        self.prepare(64 << 20, 128 << 20, 128 << 20, 36, 128, 1, kv_buf_size=32768)
        # if we have n blocks, we need 8192*2*18*(1+5+n) bytes of memory. For the (1+5+n), 1 is for sink
        # blocks, 5 is for SWA (window=128), n is for full attention.
        max_seq_len = 32 * 22  # 23 blocks will require more than 32MB memory
        seq_len = max_seq_len
        tokens_per_block = self.cfg.tokens_per_block
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        # First commit some blocks to fill all levels of cache. This helps test the case where shrinking
        # the quota will drop some pages from the last-level cache.
        for _ in range(11):
            kv_cache = self.manager.create_kv_cache()
            kv_cache.resume(stream)
            for i in range(exact_div(seq_len, tokens_per_block)):
                kv_cache.capacity = tokens_per_block * (i + 1)
                input = [self.next_token() for _ in range(tokens_per_block)]
                kv_cache.commit(input)
            kv_cache.close()

        # Now create two requests.
        kv_cache_lst = [self.manager.create_kv_cache() for _ in range(2)]
        for kv_cache in kv_cache_lst:
            success = kv_cache.resume(stream)
            assert success
            kv_cache.stop_committing()
            success = kv_cache.resize(seq_len, seq_len)
            assert success
        # Without reversed, we will hit a corner case where all cache levels are
        # full, but the kv cache we want to resume is in the last level, while
        # the gpu cache level is occupied by the request we don't resume first.
        # Then we have a dead lock.
        # To fix this, we need to have a fallback non-batched iterative page
        # migration strategy instead of batched_lock_to_gpu. But this happens
        # only in very rare case, where the last-level cache can't hold all
        # suspended requests, and resume happens in FIFO order.
        for kv_cache in reversed(kv_cache_lst):
            kv_cache.suspend()
        GPU_LEVEL = CacheLevel(0)
        HOST_LEVEL = CacheLevel(1)
        DISK_LEVEL = CacheLevel(2)
        # Shrink the gpu quota
        success = self.manager.resize(GPU_LEVEL, 32 << 20)
        assert success and self.manager.get_quota(GPU_LEVEL) <= 32 << 20
        # also shrink the host quota, this would evict some pages to disk.
        # 16MB is the smallest shrink that still satisfies the SWA worst-case
        # min_slots floor (sink + window blocks across all pool groups).
        success = self.manager.resize(HOST_LEVEL, 16 << 20)
        assert success and self.manager.get_quota(HOST_LEVEL) <= 16 << 20
        # also shrink the disk quota, this would drop some old pages
        success = self.manager.resize(DISK_LEVEL, 32 << 20)
        assert success and self.manager.get_quota(DISK_LEVEL) <= 32 << 20
        success = kv_cache_lst[0].resume(stream)
        assert success
        # After shrinking, GPU memory can hold only one request, so expect failure
        # for resuming of the second request.
        success = kv_cache_lst[1].resume(stream)
        assert not success

        kv_cache_lst[0].suspend()
        # Expand it back to the original size
        success = self.manager.resize(GPU_LEVEL, 64 << 20)
        assert success
        success = self.manager.resize(HOST_LEVEL, 128 << 20)
        assert success
        prefetch_target = kv_cache_lst[1]
        # _introspection.active_page_stats returns (active counts, unscheduled evictable counts) by cache level.
        prefetch_counts_before, _ = _introspection.active_page_stats(prefetch_target)
        self.assertGreater(prefetch_counts_before[DISK_LEVEL], 0)
        success = prefetch_target.prefetch(HOST_LEVEL)
        self.assertEqual(success, True)
        prefetch_counts_after, unscheduled_evictable_after = _introspection.active_page_stats(
            prefetch_target
        )
        self.assertEqual(prefetch_counts_after[GPU_LEVEL], prefetch_counts_before[GPU_LEVEL])
        self.assertEqual(prefetch_counts_after[DISK_LEVEL], 0)
        self.assertEqual(
            prefetch_counts_after[HOST_LEVEL],
            prefetch_counts_before[HOST_LEVEL] + prefetch_counts_before[DISK_LEVEL],
        )
        self.assertEqual(unscheduled_evictable_after[HOST_LEVEL], 0)
        # The disk-prefetch counter measures what this call moved: every page that was on disk
        # beforehand, counted the way iterOnboardBlocks/iterOffloadBlocks count.
        moved_blocks = self.manager.get_and_reset_iteration_disk_prefetch_blocks()
        self.assertEqual(moved_blocks, prefetch_counts_before[DISK_LEVEL])
        # Nothing is left on disk now, so a second prefetch moves nothing and counts nothing.
        self.assertTrue(prefetch_target.prefetch(HOST_LEVEL))
        self.assertEqual(self.manager.get_and_reset_iteration_disk_prefetch_blocks(), 0)
        # Now both requests can resume
        for kv_cache in kv_cache_lst:
            success = kv_cache.resume(stream)
            assert success

        for kv_cache in kv_cache_lst:
            kv_cache.close()
        self.manager.shutdown()

    def test_resize_quota_best_efforts_with_active_cache(self) -> None:
        if self.disk_tier_options:
            self.skipTest("GPU-only best-efforts resize test does not configure a disk tier")
        self.prepare(64 << 20, 0, 0, 2, None, 0, tokens_per_block=32, kv_buf_size=262144)
        gpu_level = CacheLevel(0)
        tokens_per_block = self.cfg.tokens_per_block
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        initial_quota = self.manager.get_quota(gpu_level)
        lg = self.manager.get_layer_group_id(LayerId(0))

        # Hold low-index pages in an ACTIVE cache while committing DROPPABLE blocks into higher slots.
        active = self.manager.create_kv_cache()
        self.assertTrue(active.resume(stream))
        self.assertTrue(active.resize(tokens_per_block * 2))
        active_pages_before = list(active.get_base_page_indices(lg))

        # Write a deterministic non-uniform pattern into active block 0's layer-0 K buffer and
        # verify it survives both best-effort shrink and expansion untouched.
        import cuda.bindings.runtime as cudart

        kv_buf_bytes = 262144
        key_base = self.manager.get_mem_pool_base_address(LayerId(0), "key")
        key_stride = self.manager.get_page_stride(LayerId(0), "key")
        key_page_indices = self.manager.get_page_index_converter(LayerId(0), "key")(
            active_pages_before
        )
        active0_key_addr = key_base + key_page_indices[0] * key_stride
        pattern = bytes((i * 31 + 7) & 0xFF for i in range(kv_buf_bytes))
        src_buf = (ctypes.c_ubyte * kv_buf_bytes).from_buffer_copy(pattern)
        (err,) = cudart.cudaMemcpy(
            active0_key_addr,
            ctypes.addressof(src_buf),
            kv_buf_bytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
        )
        self.assertEqual(int(err), 0)

        def _assert_active0_key_intact() -> None:
            dst_buf = (ctypes.c_ubyte * kv_buf_bytes)()
            (copy_err,) = cudart.cudaMemcpy(
                ctypes.addressof(dst_buf),
                active0_key_addr,
                kv_buf_bytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            )
            self.assertEqual(int(copy_err), 0)
            self.assertEqual(bytes(dst_buf), pattern)

        with self.assertRaises(RuntimeError):
            self.manager.resize(gpu_level, 16 << 20, best_efforts=False)
        self.assertEqual(self.manager.get_quota(gpu_level), initial_quota)
        self.assertEqual(list(active.get_base_page_indices(lg)), active_pages_before)
        _assert_active0_key_intact()

        seed = self.manager.create_kv_cache()
        self.assertTrue(seed.resume(stream))
        seed_tokens = [self.next_token() for _ in range(tokens_per_block * 24)]
        for capacity in range(tokens_per_block, len(seed_tokens) + 1, tokens_per_block):
            self.assertTrue(seed.resize(capacity))
        seed.commit(seed_tokens)
        seed.close()
        self.assertEqual(self.manager.probe_reuse(input_tokens=seed_tokens), len(seed_tokens))

        # Best-effort shrink with min_batch_constraints holds at least ceil(24 / 0.97) == 25 slots
        # (25 MiB at 1 MiB/slot) even when requesting 16 MiB.
        min_batch = [
            BatchDesc(kv_caches=[KVCacheDesc(capacity=tokens_per_block * 24, history_length=0)])
        ]
        self.assertTrue(
            self.manager.resize(
                gpu_level, 16 << 20, best_efforts=True, min_batch_constraints=min_batch
            )
        )
        floored_quota = self.manager.get_quota(gpu_level)
        self.assertGreaterEqual(floored_quota, 25 << 20)
        self.assertLess(floored_quota, initial_quota)
        self.assertEqual(list(active.get_base_page_indices(lg)), active_pages_before)
        _assert_active0_key_intact()

        self.assertTrue(self.manager.resize(gpu_level, 16 << 20, best_efforts=True))
        shrunk_quota = self.manager.get_quota(gpu_level)
        self.assertLess(shrunk_quota, floored_quota)
        self.assertEqual(shrunk_quota, 16 << 20)
        self.assertEqual(list(active.get_base_page_indices(lg)), active_pages_before)
        _assert_active0_key_intact()
        # Tail reusable blocks above the shrink cutoff are dropped, while prefix blocks below the
        # cutoff remain reusable.
        retained_reuse = self.manager.probe_reuse(input_tokens=seed_tokens)
        self.assertGreater(retained_reuse, 0)
        self.assertLess(retained_reuse, len(seed_tokens))

        # Best-effort expand restores quota while the cache remains ACTIVE.
        self.assertTrue(self.manager.resize(gpu_level, initial_quota, best_efforts=True))
        self.assertEqual(self.manager.get_quota(gpu_level), initial_quota)
        self.assertEqual(list(active.get_base_page_indices(lg)), active_pages_before)
        _assert_active0_key_intact()

        active.close()
        self.manager.shutdown()


class TestHeteroTokensPerBlock(TestKVCacheManagerV2):
    def test_hetero_tokens_per_block(self) -> None:
        layers = [
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[
                    BufferConfig(role=Role.KEY, size=131072),
                    BufferConfig(role=Role.VALUE, size=131072),
                ],
            ),
            AttentionLayerConfig(
                layer_id=LayerId(1),
                buffers=[
                    BufferConfig(role=Role.KEY, size=131072, tokens_per_block_override=64),
                    BufferConfig(role=Role.VALUE, size=131072, tokens_per_block_override=64),
                ],
            ),
        ]
        self.cfg = KVCacheManagerConfig(
            tokens_per_block=128,
            cache_tiers=[
                GpuCacheTierConfig(quota=256 << 20),
                HostCacheTierConfig(quota=1 << 30),
            ],
            layers=layers,
        )
        self.engine = FakeEngine(self.cfg)
        self.manager = KVCacheManager(self.cfg)
        kv_cache = self.manager.create_kv_cache()
        prompt_len = 163
        prompt = [self.next_token() for _ in range(prompt_len)]
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        kv_cache.resume(stream)
        kv_cache.capacity = prompt_len
        history = []
        input = prompt
        self.engine.execute([Step(kv_cache, input, history)], stream)
        kv_cache.commit(input)
        history.extend(input)
        decode_len = 97
        for _ in range(decode_len):
            kv_cache.capacity = len(history) + 1
            input = [self.next_token()]
            self.engine.execute([Step(kv_cache, input, history)], stream)
            kv_cache.commit(input)
            history.extend(input)
        kv_cache.close()

        # test reuse.
        second_prompt_len = 79
        prompt = history + [self.next_token() for _ in range(second_prompt_len)]
        kv_cache = self.manager.create_kv_cache(None, prompt)
        kv_cache.resume(stream)
        assert kv_cache.num_committed_tokens == len(history)
        # empty input just for ref-check.
        input = []
        self.engine.execute([Step(kv_cache, input, history)], stream)
        kv_cache.close()


class TestKVCacheReusePerformance(TestKVCacheManagerV2):
    """Test class for measuring KV cache reuse performance."""

    def test_cache_reuse_performance(self, profile: bool = False) -> None:
        """Performance test for KV cache reuse (prefill only).

        - First pass: 20 requests with 1000 tokens per prompt (cold cache).
        - Second pass: Re-run the same 20 requests to achieve 100% cache hit rate.
        """
        self.prepare(
            gpu_quota=512 << 20,
            host_quota=512 << 20,
            disk_quota=1 << 30,
            num_layers=36,
            window_size=None,
            sink_tokens=0,
            tokens_per_block=32,
            kv_buf_size=8192,
        )

        num_requests = 20
        prompt_len = 1000

        prompts = []
        for _ in range(num_requests):
            prompt = [self.next_token() for _ in range(prompt_len)]
            prompts.append(prompt)

        def run_requests(prompts: list[list[TokenIdExt]]) -> dict:
            """Run all requests (prefill only) and return performance metrics."""
            results = {
                "total_time": 0.0,
                "num_reused_tokens": 0,
                "num_computed_tokens": 0,
            }

            tic_total = time.perf_counter()

            with TemporaryCudaStream([]) as s:
                stream = cast(CudaStream, s.handle)

                requests = []

                for req_id, prompt in enumerate(prompts):
                    kv_cache = self.manager.create_kv_cache(None, prompt)
                    num_reused = kv_cache.num_committed_tokens

                    success = kv_cache.resume(stream)
                    assert success, f"Failed to resume cache for request {req_id}"

                    results["num_reused_tokens"] += num_reused
                    results["num_computed_tokens"] += prompt_len - num_reused

                    if not kv_cache.resize(prompt_len + 1):
                        raise OutOfPagesError(f"Not enough pages for request {req_id}")

                    input_tokens = prompt[num_reused:]

                    requests.append(Step(kv_cache, input_tokens, prompt[:num_reused]))

                for r in requests:
                    r.kv_cache.commit(r.input)
                    r.kv_cache.close()

            s.take_finish_event().synchronize()

            toc_total = time.perf_counter()
            results["total_time"] = toc_total - tic_total

            return results

        profiler1 = None
        profiler2 = None
        if profile:
            import cProfile

            profiler1 = cProfile.Profile()
            profiler2 = cProfile.Profile()

        # First pass: No cache reuse expected
        if profiler1 is not None:
            profiler1.enable()
        run_requests(prompts)
        if profiler1 is not None:
            profiler1.disable()

        # Second pass: 100% cache reuse expected
        if profiler2 is not None:
            profiler2.enable()
        results_pass2 = run_requests(prompts)
        if profiler2 is not None:
            profiler2.disable()

        if PRINT_TIME:
            print(f"total_time = {results_pass2['total_time']}")

        # Verify 100% hit rate on second pass
        total_tokens_pass2 = (
            results_pass2["num_reused_tokens"] + results_pass2["num_computed_tokens"]
        )
        actual_hit_rate = (
            (results_pass2["num_reused_tokens"] / total_tokens_pass2 * 100)
            if total_tokens_pass2 > 0
            else 0
        )
        assert abs(actual_hit_rate - 100.0) < 0.01, (
            f"Expected 100% hit rate on second pass, got {actual_hit_rate:.2f}%"
        )

        if profile:
            profiler1.print_stats(sort="cumtime")
            profiler2.print_stats(sort="cumtime")
            profiler1.dump_stats("kv_cache_reuse_pass1.prof")
            profiler2.dump_stats("kv_cache_reuse_pass2.prof")


class TestSSMSupport(unittest.TestCase):
    """Tests for basic SSM (State Space Model / Mamba) support in KVCacheManager v2."""

    _token_id_gen: Iterator[int]

    def setUp(self) -> None:
        init_cuda_once()
        self._token_id_gen = itertools.count()
        gc.collect()
        gc.disable()

    def tearDown(self) -> None:
        gc.enable()
        if hasattr(self, "manager"):
            self.manager.shutdown()
            del self.manager

    def next_token(self) -> TokenIdExt:
        return TokenId(next(self._token_id_gen))

    def _make_ssm_config(
        self,
        tokens_per_block: int = 32,
        gpu_quota: int = 32 << 20,
        num_attn_layers: int = 2,
        num_ssm_layers: int = 2,
        window_size: SlidingWindowSize = None,
        commit_min_snapshot: bool = True,
        enable_partial_reuse: bool = False,
    ) -> KVCacheManagerConfig:
        layers = []
        lid = 0
        for _ in range(num_attn_layers):
            layers.append(
                AttentionLayerConfig(
                    layer_id=LayerId(lid),
                    buffers=[
                        BufferConfig(role=DataRole("key"), size=8192),
                        BufferConfig(role=DataRole("value"), size=8192),
                    ],
                    sliding_window_size=window_size,
                )
            )
            lid += 1
        for _ in range(num_ssm_layers):
            layers.append(
                SsmLayerConfig(
                    layer_id=LayerId(lid),
                    buffers=[
                        BufferConfig(role=DataRole("ssm_state"), size=8192),
                    ],
                )
            )
            lid += 1
        return KVCacheManagerConfig(
            tokens_per_block=tokens_per_block,
            cache_tiers=[GpuCacheTierConfig(quota=gpu_quota)],
            layers=layers,
            enable_partial_reuse=enable_partial_reuse,
            commit_min_snapshot=commit_min_snapshot,
        )

    def test_suspend_and_resume_with_ssm(self) -> None:
        """Suspend and resume work correctly (SSM page locks/unlocks)."""
        cfg = self._make_ssm_config()
        self.manager = KVCacheManager(cfg)
        kv_cache = self.manager.create_kv_cache()
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        kv_cache.resume(stream)
        # Find the SSM layer group ID from the config.
        ssm_lg = None
        for layer in cfg.layers:
            if isinstance(layer, SsmLayerConfig):
                ssm_lg = self.manager.get_layer_group_id(layer.layer_id)
                break
        assert ssm_lg is not None
        # Grow some capacity
        kv_cache.capacity = 100
        initial_slot = kv_cache.get_ssm_block_base_index(ssm_lg)
        self.assertNotEqual(initial_slot, BAD_PAGE_INDEX)
        # Suspend
        kv_cache.stop_committing()
        kv_cache.suspend()
        self.assertEqual(kv_cache.status, _KVCache.Status.SUSPENDED)
        # Resume
        success = kv_cache.resume(stream)
        self.assertTrue(success)
        self.assertEqual(kv_cache.status, _KVCache.Status.ACTIVE)
        # SSM slot should be the same
        resumed_slot = kv_cache.get_ssm_block_base_index(ssm_lg)
        self.assertEqual(initial_slot, resumed_slot, "SSM slot unchanged after suspend/resume")
        kv_cache.close()

    def test_get_ssm_block_base_indices(self) -> None:
        """Batched SSM base index lookup matches scalar lookup and validates inputs."""
        import numpy as np

        cfg = self._make_ssm_config()
        self.manager = KVCacheManager(cfg)
        ssm_lg = next(
            self.manager.get_layer_group_id(layer.layer_id)
            for layer in cfg.layers
            if isinstance(layer, SsmLayerConfig)
        )
        other_mgr = KVCacheManager(self._make_ssm_config())
        stream = cast(CudaStream, CachedCudaStream().handle)
        c0 = self.manager.create_kv_cache(ReuseScope(lora_id=None), [])
        c1 = self.manager.create_kv_cache(ReuseScope(lora_id=None), [])
        foreign = other_mgr.create_kv_cache(ReuseScope(lora_id=None), [])
        try:
            self.assertTrue(c0.resume(stream))
            self.assertTrue(c1.resume(stream))
            self.assertTrue(foreign.resume(stream))

            out = np.full(4, -99, dtype=np.int32)
            self.manager.get_ssm_block_base_indices([c0, c1], ssm_lg, out)
            expected = [
                c0.get_ssm_block_base_index(ssm_lg),
                c1.get_ssm_block_base_index(ssm_lg),
            ]
            self.assertEqual(out[:2].tolist(), expected)
            self.assertNotIn(BAD_PAGE_INDEX, expected)
            self.assertEqual(out[2:].tolist(), [-99, -99])

            small = np.empty(1, dtype=np.int32)
            with self.assertRaisesRegex(RuntimeError, "slots for 2 caches"):
                self.manager.get_ssm_block_base_indices([c0, c1], ssm_lg, small)

            with self.assertRaises(TypeError):
                self.manager.get_ssm_block_base_indices([c0, c1], ssm_lg, out[::2])

            out_before = np.full(2, -77, dtype=np.int32)
            with self.assertRaisesRegex(RuntimeError, "does not belong to this manager"):
                self.manager.get_ssm_block_base_indices([c0, foreign], ssm_lg, out_before)
            self.assertEqual(out_before.tolist(), [-77, -77])
        finally:
            foreign.close()
            other_mgr.shutdown()
            c0.close()
            c1.close()

    @parameterized.expand(
        [
            ("miss", None, 48, False, (1, 0, 1, 0, 48, 0, 0)),
            ("aligned_hit", 32, 48, False, (1, 1, 0, 32, 16, 1, 0)),
            ("unaligned_hit", 48, 64, True, (1, 1, 0, 48, 16, 0, 1)),
        ]
    )
    def test_ssm_snapshot_iteration_stats(
        self,
        _name: str,
        snapshot_length: int | None,
        lookup_length: int,
        enable_partial_reuse: bool,
        expected: tuple[int, int, int, int, int, int, int],
    ) -> None:
        tokens_per_block = 32
        cfg = self._make_ssm_config(
            tokens_per_block=tokens_per_block,
            enable_partial_reuse=enable_partial_reuse,
        )
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(lookup_length)]

        if snapshot_length is not None:
            seed = self.manager.create_kv_cache()
            seed.resume(stream)
            seed.capacity = snapshot_length
            seed.history_length = snapshot_length
            seed.commit(prompt[:snapshot_length], is_end=True)
            seed.close()

        reused = self.manager.create_kv_cache(
            input_tokens=prompt,
            id=101,
            # This is only a sizing hint; lookup telemetry must use the
            # actual input_tokens length.
            expected_prompt_length=lookup_length + 17,
        )
        self.assertEqual(reused.num_committed_tokens, expected[3])
        self.assertEqual(self.manager.get_dirty_stats_kv_cache_ids(), {101})
        reused.commit_pending_stats()
        self.assertEqual(self.manager.get_dirty_stats_kv_cache_ids(), set())

        ssm_life_cycle_id = _introspection.ssm_life_cycle_id(self.manager)
        assert ssm_life_cycle_id is not None
        snapshot_stats = self.manager.get_and_reset_ssm_snapshot_iteration_stats()
        self.assertEqual(set(snapshot_stats), {ssm_life_cycle_id})
        stats = snapshot_stats[ssm_life_cycle_id]
        self.assertEqual(
            (
                stats.iter_snapshot_lookups,
                stats.iter_snapshot_hits,
                stats.iter_snapshot_misses,
                stats.iter_reused_tokens,
                stats.iter_unreused_tokens,
                stats.iter_aligned_snapshot_hits,
                stats.iter_unaligned_snapshot_hits,
            ),
            expected,
        )
        self.assertEqual(stats.iter_snapshot_hit_rate, expected[1] / expected[0])
        self.assertEqual(self.manager.get_and_reset_ssm_snapshot_iteration_stats(), {})

        reused.resume(stream)
        reused.close()

    def test_discard_ssm_snapshot_stats_clears_dirty_state(self) -> None:
        cfg = self._make_ssm_config()
        self.manager = KVCacheManager(cfg)
        tokens = [self.next_token() for _ in range(16)]

        kv_cache = self.manager.create_kv_cache(input_tokens=tokens, id=101)
        self.assertEqual(self.manager.get_dirty_stats_kv_cache_ids(), {101})
        kv_cache.discard_pending_stats()

        self.assertEqual(self.manager.get_dirty_stats_kv_cache_ids(), set())
        self.assertEqual(self.manager.get_and_reset_ssm_snapshot_iteration_stats(), {})
        stream_holder = CachedCudaStream()
        kv_cache.resume(cast(CudaStream, stream_holder.handle))
        kv_cache.close()

    def test_ssm_resume_records_intra_device_copy(self) -> None:
        """The SSM deferred copy on resume is counted in iteration stats.

        First resume of a cache reusing an SSM snapshot copies the snapshot
        into a private slot; the copy must appear in the SSM life cycle's
        iteration stats (TRTLLM-15217). Offload, onboard and host-drop for the
        same life cycle are covered by KvCacheManagerV2StatsTest.
        """
        tokens_per_block = 32
        cfg = self._make_ssm_config(tokens_per_block=tokens_per_block)
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(48)]

        seed = self.manager.create_kv_cache()
        seed.resume(stream)
        seed.capacity = tokens_per_block
        seed.history_length = tokens_per_block
        seed.commit(prompt[:tokens_per_block], is_end=True)
        seed.close()

        reused = self.manager.create_kv_cache(input_tokens=prompt, id=101)
        self.assertEqual(reused.num_committed_tokens, tokens_per_block)
        reused.commit_pending_stats()
        # Drop everything recorded so far; only the resume below should count.
        self.manager.get_and_reset_ssm_snapshot_iteration_stats()
        self.manager.get_and_reset_iteration_stats()

        self.assertTrue(reused.resume(stream))
        ssm_life_cycle_id = _introspection.ssm_life_cycle_id(self.manager)
        assert ssm_life_cycle_id is not None
        stats = self.manager.get_and_reset_iteration_stats()
        self.assertIn(ssm_life_cycle_id, stats)
        self.assertEqual(stats[ssm_life_cycle_id].iter_intra_device_copy_blocks, 1)
        self.assertGreater(stats[ssm_life_cycle_id].iter_intra_device_copy_bytes, 0)
        reused.close()

    def test_ssm(self) -> None:
        """Inference with SSM layer: prefill 63 tokens, decode 52 tokens."""
        cfg = self._make_ssm_config()
        self.manager = KVCacheManager(cfg)
        engine = FakeEngine(cfg)
        kv_cache = self.manager.create_kv_cache()
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        kv_cache.resume(stream)
        kv_cache.stop_committing()
        # prefill
        prompt = [self.next_token() for _ in range(63)]
        kv_cache.capacity = len(prompt)
        engine.execute([Step(kv_cache, prompt, [])], stream)
        kv_cache.history_length = len(prompt)
        history = list(prompt)
        # decode
        for _ in range(52):
            kv_cache.capacity = len(history) + 1
            token = self.next_token()
            engine.execute([Step(kv_cache, [token], history)], stream)
            history.append(token)
            kv_cache.history_length = len(history)
        # final check
        engine.execute([Step(kv_cache, [], history)], stream)
        kv_cache.close()

    def test_ssm_reuse_snapshots_each_commit(self) -> None:
        """SSM keeps reusable snapshots across incremental commits and overlapping requests."""
        cfg = self._make_ssm_config(tokens_per_block=32)
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        prompt = [self.next_token() for _ in range(128)]
        early_prompt = prompt[:96]
        kv1 = self.manager.create_kv_cache()
        kv1.resume(stream)
        kv1.capacity = 32
        kv1.commit(early_prompt[:32])
        kv1.capacity = len(early_prompt)
        kv1.history_length = len(early_prompt)
        kv1.commit(early_prompt[32:])
        kv1.stop_committing()
        kv1.close()

        for lookup, expected in (
            (early_prompt[:32], 32),
            (early_prompt[:48], 32),
            (early_prompt, len(early_prompt)),
        ):
            kv = self.manager.create_kv_cache(input_tokens=lookup)
            self.assertEqual(kv.num_committed_tokens, expected)
            kv.resume(stream)
            kv.close()

        kv3 = self.manager.create_kv_cache()
        kv3.resume(stream)
        kv3.capacity = len(prompt)
        kv3.history_length = len(prompt)
        kv3.commit(prompt)
        kv3.stop_committing()
        kv3.close()

        kv4 = self.manager.create_kv_cache(input_tokens=prompt)
        self.assertEqual(kv4.num_committed_tokens, len(prompt))
        kv4.resume(stream)
        kv4.close()

        kv5 = self.manager.create_kv_cache(input_tokens=early_prompt)
        self.assertEqual(kv5.num_committed_tokens, len(early_prompt))
        kv5.resume(stream)
        kv5.close()

    def test_ssm_reuse_data_integrity(self) -> None:
        """After reuse, SSM data matches the snapshot (verified by FakeEngine)."""
        tokens_per_block = 32
        cfg = self._make_ssm_config(tokens_per_block=tokens_per_block)
        self.manager = KVCacheManager(cfg)
        engine = FakeEngine(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        # Request 1: prefill and commit
        prompt = [self.next_token() for _ in range(128)]
        kv1 = self.manager.create_kv_cache()
        kv1.resume(stream)
        kv1.capacity = len(prompt)
        engine.execute([Step(kv1, prompt, [])], stream)
        kv1.history_length = len(prompt)
        kv1.commit(prompt)
        kv1.stop_committing()
        kv1.close()

        # Request 2: reuse and verify data integrity
        kv2 = self.manager.create_kv_cache(input_tokens=prompt)
        kv2.resume(stream)
        # Grow capacity to match prompt
        kv2.capacity = len(prompt)
        kv2.history_length = len(prompt)
        # Check that the reused data is valid (FakeEngine verifies page contents)
        engine.execute([Step(kv2, [], prompt)], stream)
        # Decode some tokens on top
        history = list(prompt)
        for _ in range(10):
            kv2.capacity = len(history) + 1
            token = self.next_token()
            engine.execute([Step(kv2, [token], history)], stream)
            history.append(token)
            kv2.history_length = len(history)
        kv2.close()

    def test_first_new_block_probe_uses_snapshot_after_backoff(self) -> None:
        """Snapshot pruning determines which already-present block needs recomputation."""
        cfg = self._make_ssm_config(tokens_per_block=32, enable_partial_reuse=True)
        cfg.reuse_match_backoff = 1
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(64)]
        kv = self.manager.create_kv_cache()
        self.assertTrue(kv.resume(stream))
        kv.capacity = 32
        kv.commit(prompt[:32])
        kv.capacity = 64
        kv.commit(prompt[32:])
        kv.close()

        # Backoff reduces the attention match to 63; the last eligible SSM
        # snapshot is at 32. The second full block already has a tree key but
        # needs new computation, so an absent-key-only probe is insufficient.
        self.assertEqual(self.manager.probe_reuse(None, prompt), 32)
        keys = list(sequence_to_blockchain_keys(32, ReuseScope(), prompt))
        self.assertEqual(self.manager.probe_first_new_block_key(None, prompt), keys[2][1])
        claimed = self.manager.create_kv_cache(input_tokens=prompt)
        self.assertEqual(claimed.num_committed_tokens, 32)
        self.assertTrue(claimed.resume(stream))
        claimed.close()

    def test_reuse_match_alignment_applies_after_snapshot_pruning(self) -> None:
        """Alignment trims the snapshot-pruned match and the attention-only diagnostic.

        SSM snapshots sit at 32 and 40, so block alignment cuts the 40-token match to 32.
        The manager copies its config, so each alignment needs its own manager.
        """
        tokens_per_block = 32
        prompt = [self.next_token() for _ in range(64)]
        for alignment, expected in ((1, 40), (tokens_per_block, 32)):
            cfg = self._make_ssm_config(
                tokens_per_block=tokens_per_block, enable_partial_reuse=True
            )
            cfg.reuse_match_alignment = alignment
            self.manager = KVCacheManager(cfg)
            stream_holder = CachedCudaStream()
            stream = cast(CudaStream, stream_holder.handle)

            seed = self.manager.create_kv_cache()
            self.assertTrue(seed.resume(stream))
            seed.capacity = 32
            seed.commit(prompt[:32])
            seed.capacity = 40
            seed.commit(prompt[32:40])
            seed.close()

            kv = self.manager.create_kv_cache(input_tokens=prompt[:48])
            self.assertEqual(kv.num_committed_tokens, expected, f"alignment {alignment}")
            self.assertEqual(
                kv._get_num_reusable_tokens_before_hybrid_pruning(),
                expected,
                f"alignment {alignment}",
            )
            self.assertTrue(kv.resume(stream))
            kv.close()

            del seed, kv
            gc.collect()
            stream_holder.synchronize()
            self.manager.shutdown()
            del self.manager

    def test_reuse_alignment_retries_after_unaligned_snapshot(self) -> None:
        """An aligned attention match pruned to an SSM snapshot must be aligned again."""
        cfg = self._make_ssm_config(tokens_per_block=32, enable_partial_reuse=True)
        cfg.reuse_match_alignment = 16
        self.manager = KVCacheManager(cfg)
        prompt = [self.next_token() for _ in range(96)]
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        seed = self.manager.create_kv_cache()
        try:
            self.assertTrue(seed.resume(stream))
            for start, end in ((0, 32), (32, 40), (40, 96)):
                seed.capacity = end
                seed.commit(prompt[start:end])
        finally:
            seed.close()

        # Attention reaches 48 but the last SSM snapshot is at 40; realigning selects 32.
        kv = self.manager.create_kv_cache(input_tokens=prompt[:48])
        try:
            self.assertEqual(kv.num_committed_tokens, 32)
            # The attention-only diagnostic excludes SSM snapshot pruning.
            self.assertEqual(kv._get_num_reusable_tokens_before_hybrid_pruning(), 48)
            self.assertTrue(kv.resume(stream))
        finally:
            kv.close()
            stream_holder.synchronize()

    def test_reuse_match_reports_content_divergence_depth(self) -> None:
        """Raw walk depth, hybrid-pruned depth, and final reuse across all prefix regimes."""
        cfg = self._make_ssm_config(tokens_per_block=32, enable_partial_reuse=True)
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        prompt = [self.next_token() for _ in range(96)]
        kv1 = self.manager.create_kv_cache()
        kv1.resume(stream)
        kv1.capacity = 32
        kv1.commit(prompt[:32])
        kv1.capacity = 64
        kv1.commit(prompt[32:64])
        kv1.close()

        unrelated = [self.next_token() for _ in range(64)]
        sibling = prompt[:64] + [self.next_token() for _ in range(32)]
        for name, tokens, exp_div, exp_hybrid, exp_committed in (
            ("unrelated", unrelated, 0, 0, 0),
            ("before_first_snapshot", prompt[:16], 16, 16, 0),
            ("between_snapshots", prompt[:48], 48, 48, 32),
            ("exact_snapshot", prompt[:64], 64, 64, 64),
            ("diverging_after_prefix", sibling, 64, 64, 64),
        ):
            with self.subTest(case=name):
                kv = self.manager.create_kv_cache(input_tokens=tokens)
                self.assertEqual(kv._get_num_reusable_tokens_before_pruning(), exp_div)
                self.assertEqual(kv._get_num_reusable_tokens_before_hybrid_pruning(), exp_hybrid)
                self.assertEqual(kv.num_committed_tokens, exp_committed)
                kv.resume(stream)
                kv.close()

    def test_branch_snapshot_at_divergence_unlocks_sibling_reuse(self) -> None:
        """A snapshot at the fork lets later siblings reuse the shared prefix.

        This is the R1-R3 sequence the branch-snapshot feature targets: R1
        snapshots only at its own prompt end, which is past the fork and so
        useless to siblings. R2 snapshots at the divergence depth instead, and
        R3 then reuses the whole shared prefix.
        """
        cfg = self._make_ssm_config(tokens_per_block=32, enable_partial_reuse=True)
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        shared = [self.next_token() for _ in range(64)]
        r1_prompt = shared + [self.next_token() for _ in range(32)]
        r2_prompt = shared + [self.next_token() for _ in range(32)]
        r3_prompt = shared + [self.next_token() for _ in range(32)]

        # R1 commits once, so its only snapshot sits at its prompt end.
        kv1 = self.manager.create_kv_cache()
        kv1.resume(stream)
        kv1.capacity = len(r1_prompt)
        kv1.commit(r1_prompt)
        kv1.close()

        # A sibling locates the fork at 64 but reuses nothing: the sole snapshot
        # is at 96, past the point where the content diverges.
        probe = self.manager.create_kv_cache(input_tokens=r3_prompt)
        self.assertEqual(probe._get_num_reusable_tokens_before_pruning(), 64)
        self.assertEqual(probe._get_num_reusable_tokens_before_hybrid_pruning(), 64)
        self.assertEqual(probe.num_committed_tokens, 0)
        probe.resume(stream)
        probe.close()

        # R2 diverges at the same depth and snapshots there before continuing.
        kv2 = self.manager.create_kv_cache(input_tokens=r2_prompt)
        self.assertEqual(kv2._get_num_reusable_tokens_before_pruning(), 64)
        kv2.resume(stream)
        kv2.capacity = 64
        kv2.commit(r2_prompt[:64])
        kv2.capacity = len(r2_prompt)
        kv2.commit(r2_prompt[64:])
        kv2.close()

        # R3 now reuses the full shared prefix instead of re-prefilling it.
        kv3 = self.manager.create_kv_cache(input_tokens=r3_prompt)
        self.assertEqual(kv3.num_committed_tokens, 64)
        kv3.resume(stream)
        kv3.close()

    def test_ssm_planned_drop_targets_latest_snapshot_with_shared_plans(self) -> None:
        """Shared plans drop only their conversation endpoint snapshot."""
        cfg = self._make_ssm_config(tokens_per_block=32)
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(64)]

        kv_cache = self.manager.create_kv_cache()
        kv_cache.resume(stream)
        kv_cache.capacity = 32
        kv_cache.commit(prompt[:32])
        kv_cache.capacity = 64
        kv_cache.commit(prompt[32:])
        kv_cache.stop_committing()
        first_handle = kv_cache.plan_committed_block_drop()
        second_handle = kv_cache.plan_committed_block_drop()
        self.assertIsNotNone(first_handle)
        self.assertIsNotNone(second_handle)
        kv_cache.close()

        self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 64)
        assert first_handle is not None
        first_handle.drop()
        self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 64)
        assert second_handle is not None
        second_handle.drop()
        self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 32)

        empty_cache = self.manager.create_kv_cache()
        empty_cache.resume(stream)
        empty_cache.stop_committing()
        self.assertIsNone(empty_cache.plan_committed_block_drop())
        empty_cache.close()

    def test_ssm_planned_drop_includes_partial_swa_window(self) -> None:
        """Hybrid plans include SSM and every partial SWA-window page."""
        cfg = self._make_ssm_config(
            tokens_per_block=32,
            num_attn_layers=1,
            num_ssm_layers=1,
            window_size=32,
        )
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(48)]

        kv_cache = self.manager.create_kv_cache()
        kv_cache.resume(stream)
        kv_cache.capacity = len(prompt)
        kv_cache.commit(prompt)
        kv_cache.stop_committing()
        drop_handle = kv_cache.plan_committed_block_drop()
        self.assertIsNotNone(drop_handle)

        attn_lc_id = _introspection.attention_life_cycle_ids(self.manager)[0]
        ssm_lc_id = _introspection.ssm_life_cycle_id(self.manager)
        assert ssm_lc_id is not None
        num_tokens, attn_counts = _introspection.reuse_match_planned_drop_counts(
            self.manager, ReuseScope(), prompt, attn_lc_id, self.manager.enable_partial_match
        )
        self.assertEqual(num_tokens, len(prompt))
        # Every partial SWA-window attention page is planned for drop exactly once.
        self.assertTrue(attn_counts and all(count == 1 for count in attn_counts))
        _, ssm_counts = _introspection.reuse_match_planned_drop_counts(
            self.manager, ReuseScope(), prompt, ssm_lc_id, self.manager.enable_partial_match
        )
        # The SSM snapshot on the last committed block is planned for drop.
        self.assertEqual(ssm_counts[-1], 1)

        kv_cache.close()
        assert drop_handle is not None
        drop_handle.drop()
        self.assertEqual(self.manager.probe_reuse(input_tokens=prompt), 0)

    def test_ssm_same_block_snapshots_support_monotonic_multi_turn_reuse(self) -> None:
        cfg = self._make_ssm_config(tokens_per_block=32, enable_partial_reuse=True)
        self.manager = KVCacheManager(cfg)
        engine = FakeEngine(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        prompt = [self.next_token() for _ in range(64)]

        for snapshot_length, expected_reuse in ((10, 0), (20, 10), (25, 20)):
            kv_cache = self.manager.create_kv_cache(input_tokens=prompt[:snapshot_length])
            self.assertEqual(kv_cache.num_committed_tokens, expected_reuse)
            kv_cache.resume(stream)
            kv_cache.capacity = snapshot_length
            engine.execute(
                [
                    Step(
                        kv_cache,
                        prompt[expected_reuse:snapshot_length],
                        prompt[:expected_reuse],
                    )
                ],
                stream,
            )
            kv_cache.history_length = snapshot_length
            kv_cache.commit(prompt[expected_reuse:snapshot_length])
            kv_cache.close()

        exact = self.manager.create_kv_cache(input_tokens=prompt[:25])
        self.assertEqual(exact.num_committed_tokens, 25)
        exact.resume(stream)
        exact.capacity = 25
        exact.history_length = 25
        engine.execute([Step(exact, [], prompt[:25])], stream)
        exact.close()

    def test_ssm_same_block_forks_only_reuse_safe_snapshots(self) -> None:
        cfg = self._make_ssm_config(tokens_per_block=32, enable_partial_reuse=True)
        self.manager = KVCacheManager(cfg)
        engine = FakeEngine(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(64)]

        source = self.manager.create_kv_cache()
        source.resume(stream)
        commit_start = 0
        for commit_end in (10, 20):
            source.capacity = commit_end
            chunk = prompt[commit_start:commit_end]
            engine.execute([Step(source, chunk, prompt[:commit_start])], stream)
            source.history_length = commit_end
            source.commit(chunk)
            commit_start = commit_end
        source.close()

        # The retained 20-token state is in the future of a fork at token 15.
        # Falling back to zero reuse is safe; reusing that state would corrupt
        # the fork's SSM history.
        early_fork = prompt[:15] + [self.next_token() for _ in range(25)]
        early = self.manager.create_kv_cache(input_tokens=early_fork)
        self.assertEqual(early.num_committed_tokens, 0)
        early.resume(stream)
        early.capacity = len(early_fork)
        engine.execute([Step(early, early_fork, [])], stream)
        early.history_length = len(early_fork)
        engine.execute([Step(early, [], early_fork)], stream)
        early.close()

        later_fork = prompt[:25] + [self.next_token() for _ in range(15)]
        later = self.manager.create_kv_cache(input_tokens=later_fork)
        self.assertEqual(later.num_committed_tokens, 20)
        later.resume(stream)
        later.capacity = len(later_fork)
        engine.execute([Step(later, later_fork[20:], later_fork[:20])], stream)
        later.history_length = len(later_fork)
        engine.execute([Step(later, [], later_fork)], stream)
        later.close()

        aligned = self.manager.create_kv_cache(input_tokens=prompt[:32])
        self.assertEqual(aligned.num_committed_tokens, 20)
        aligned.resume(stream)
        aligned.capacity = 32
        engine.execute([Step(aligned, prompt[20:32], prompt[:20])], stream)
        aligned.history_length = 32
        aligned.commit(prompt[20:32])
        aligned.close()

        aligned_fork = prompt[:40] + [self.next_token() for _ in range(8)]
        reused = self.manager.create_kv_cache(input_tokens=aligned_fork)
        self.assertEqual(reused.num_committed_tokens, 32)
        reused.resume(stream)
        reused.capacity = len(aligned_fork)
        engine.execute([Step(reused, aligned_fork[32:], aligned_fork[:32])], stream)
        reused.history_length = len(aligned_fork)
        engine.execute([Step(reused, [], aligned_fork)], stream)
        reused.close()

    def test_ssm_partial_snapshot_respects_partial_reuse_setting(self) -> None:
        """Partial SSM snapshots are created, but partial prompt reuse remains optional."""
        tokens_per_block = 32
        prompt = [self.next_token() for _ in range(64)]

        for enable_partial_reuse, expected_long_match in ((False, 32), (True, 48)):
            cfg = self._make_ssm_config(
                tokens_per_block=tokens_per_block,
                enable_partial_reuse=enable_partial_reuse,
            )
            self.manager = KVCacheManager(cfg)
            stream_holder = CachedCudaStream()
            stream = cast(CudaStream, stream_holder.handle)

            kv1 = self.manager.create_kv_cache()
            kv1.resume(stream)
            kv1.capacity = 32
            kv1.commit(prompt[:32])

            kv1.capacity = 48
            kv1.commit(prompt[32:48])
            kv1.close()

            longer = self.manager.create_kv_cache(input_tokens=prompt)
            self.assertEqual(longer.num_committed_tokens, expected_long_match)
            longer.resume(stream)
            longer.close()

            exact = self.manager.create_kv_cache(input_tokens=prompt[:48])
            self.assertEqual(exact.num_committed_tokens, 48)
            exact.resume(stream)
            exact.close()

            ssm_lc_id = _introspection.ssm_life_cycle_id(self.manager)
            assert ssm_lc_id is not None
            num_tokens, pages = _introspection.reuse_match_pages(
                self.manager,
                ReuseScope(),
                prompt[:48],
                ssm_lc_id,
                self.manager.enable_partial_match,
            )
            self.assertEqual(num_tokens, 48)
            last_page = pages[-1]
            assert last_page is not None
            self.assertEqual(last_page[1], 16)

            del exact, kv1, longer
            gc.collect()
            stream_holder.synchronize()
            self.manager.shutdown()
            del self.manager

    def test_commit_is_end_moves_partial_attention_and_ssm_pages(self) -> None:
        """Final partial commits move live pages into the tree instead of copying them."""
        tokens_per_block = 32
        cfg = self._make_ssm_config(tokens_per_block=tokens_per_block, enable_partial_reuse=True)
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(48)]

        kv_cache = self.manager.create_kv_cache(
            expected_prompt_length=len(prompt),
            kv_cache_retention_config=KvCacheRetentionConfig(
                [
                    KvCacheRetentionConfig.TokenRangeRetentionConfig(
                        0, None, 80, timedelta(milliseconds=20)
                    )
                ]
            ),
        )
        kv_cache.resume(stream)
        kv_cache.capacity = len(prompt)
        kv_cache.history_length = len(prompt)

        attn_lc_id = _introspection.attention_life_cycle_ids(self.manager)[0]
        ssm_lc_id = _introspection.ssm_life_cycle_id(self.manager)
        assert ssm_lc_id is not None
        attn_tail_slot = kv_cache.get_base_page_indices(LayerGroupId(attn_lc_id))[1]
        ssm_slot = kv_cache.get_ssm_block_base_index(LayerGroupId(ssm_lc_id))

        kv_cache.commit(prompt, is_end=True)
        try:
            self.assertEqual(kv_cache.get_page_priorities(LayerGroupId(ssm_lc_id))[-1], 80)
        finally:
            kv_cache.close()

        _, attn_pages = _introspection.reuse_match_pages(
            self.manager, ReuseScope(), prompt, attn_lc_id, self.manager.enable_partial_match
        )
        num_tokens, ssm_pages = _introspection.reuse_match_pages(
            self.manager, ReuseScope(), prompt, ssm_lc_id, self.manager.enable_partial_match
        )
        self.assertEqual(num_tokens, len(prompt))

        attn_page = attn_pages[-1]
        ssm_page = ssm_pages[-1]
        assert attn_page is not None
        assert ssm_page is not None
        self.assertEqual(attn_page[0], attn_tail_slot)
        self.assertEqual(ssm_page[0], ssm_slot)
        self.assertEqual(ssm_page[1], 16)
        time.sleep(0.04)
        self.assertTrue(self.manager.prefetch_reuse(ReuseScope(), prompt, GPU_LEVEL))
        self.manager.refresh_retention()
        probe = self.manager.create_kv_cache(input_tokens=prompt)
        try:
            self.assertEqual(probe.get_page_priorities(LayerGroupId(ssm_lc_id))[-1], 35)
        finally:
            probe.close()

    def test_ssm_snapshot_moves_to_covering_block(self) -> None:
        """A snapshot on a partial block survives the full sibling that replaces it."""
        tokens_per_block = 32
        cfg = self._make_ssm_config(tokens_per_block=tokens_per_block, enable_partial_reuse=True)
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(96)]
        ssm_lc_id = _introspection.ssm_life_cycle_id(self.manager)
        assert ssm_lc_id is not None

        # Turn 1 ends at 48 tokens, i.e. 16 tokens into block 1.
        kv1 = self.manager.create_kv_cache()
        kv1.resume(stream)
        kv1.capacity = 48
        kv1.history_length = 48
        kv1.commit(prompt[:48])
        kv1.close()

        # Turn 2 fills blocks 0..2. Block 1 becomes a full 32-token block that replaces the
        # 16-token one, and its own SSM snapshot is taken on block 2, not block 1 -- so
        # without moving the pages over, the 48-token endpoint would be lost.
        kv2 = self.manager.create_kv_cache(input_tokens=prompt)
        kv2.resume(stream)
        kv2.capacity = len(prompt)
        kv2.history_length = len(prompt)
        kv2.commit(prompt[kv2.num_committed_tokens :])
        kv2.close()

        num_tokens, pages = _introspection.reuse_match_pages(
            self.manager, ReuseScope(), prompt[:48], ssm_lc_id, True
        )
        self.assertEqual(num_tokens, 48)
        self.assertEqual(len(pages), 2)
        self.assertIsNotNone(pages[-1])
        self.assertEqual(cast(tuple, pages[-1])[1], 16)
        # Block 1 is the full 32-token sibling, not the original 16-token block: the
        # 96-token prompt still matches end to end through it.
        full_match, _ = _introspection.reuse_match_pages(
            self.manager, ReuseScope(), prompt, ssm_lc_id, True
        )
        self.assertEqual(full_match, len(prompt))

        del kv1, kv2
        gc.collect()
        stream_holder.synchronize()

    def test_commit_min_snapshot_requires_history_alignment(self) -> None:
        """commit_min_snapshot requires commit() to start or end at history length."""
        cfg = self._make_ssm_config(tokens_per_block=32)
        self.manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prompt = [self.next_token() for _ in range(64)]

        kv1 = self.manager.create_kv_cache()
        kv1.resume(stream)
        kv1.capacity = 32
        kv1.commit(prompt[:32])
        kv1.close()

        kv2 = self.manager.create_kv_cache()
        kv2.resume(stream)
        kv2.capacity = 64
        kv2.history_length = 32
        kv2.commit(prompt[:32])
        kv2.close()

        kv3 = self.manager.create_kv_cache()
        kv3.resume(stream)
        kv3.capacity = 64
        kv3.history_length = 48
        with self.assertRaises(AssertionError):
            kv3.commit(prompt[:32])
        self.assertEqual(kv3.num_committed_tokens, 0)
        kv3.close()

        kv4 = self.manager.create_kv_cache()
        kv4.resume(stream)
        kv4.capacity = 48
        kv4.history_length = 48
        kv4.commit(prompt[:48])
        self.assertEqual(kv4.num_committed_tokens, 48)
        kv4.close()

    def test_ssm_reuse_config_validation(self) -> None:
        """SSM reuse requires commit_min_snapshot and allows partial reuse."""
        self.assertTrue(self._make_ssm_config(enable_partial_reuse=True).enable_partial_reuse)
        with self.assertRaises(AssertionError):
            self._make_ssm_config(commit_min_snapshot=False)


class TestClampMaxSeqLenForMem(unittest.TestCase):
    TOKENS_PER_BLOCK = 32
    SLOT_SIZE = 2 << 20

    def setUp(self) -> None:
        init_cuda_once()
        gc.collect()
        gc.disable()
        self.managers: list[KVCacheManager] = []

    def tearDown(self) -> None:
        for manager in self.managers:
            manager.shutdown()
        gc.enable()

    def _make_manager(
        self,
        sliding_window_sizes: list[int | None],
        slot_sizes: list[int] | None = None,
        gpu_quota: int | None = None,
    ) -> KVCacheManager:
        sizes = (
            slot_sizes if slot_sizes is not None else [self.SLOT_SIZE] * len(sliding_window_sizes)
        )
        layers = [
            AttentionLayerConfig(
                layer_id=LayerId(layer_id),
                buffers=[BufferConfig(role=Role.KEY, size=size)],
                sliding_window_size=window_size,
                num_sink_tokens=0 if window_size is not None else None,
            )
            for layer_id, (window_size, size) in enumerate(zip(sliding_window_sizes, sizes))
        ]
        quota = gpu_quota if gpu_quota is not None else sum(sizes)
        manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=self.TOKENS_PER_BLOCK,
                cache_tiers=[GpuCacheTierConfig(quota=quota)],
                layers=layers,
            )
        )
        self.managers.append(manager)
        return manager

    def test_clamp_max_seq_len_for_mem_single_group_bounds(self) -> None:
        manager = self._make_manager([None])
        try:
            for batch_size, upper, expected in (
                (1, 0, 0),
                (1, 32, 32),
                (1, 64, 32),
                (2, 64, 0),
                (3, 64, 0),
            ):
                with self.subTest(batch_size=batch_size, upper=upper):
                    self.assertEqual(
                        manager.clamp_max_seq_len_for_mem(
                            batch_size=batch_size, token_num_upper_bound=upper
                        ),
                        expected,
                    )
        finally:
            manager.shutdown()

    def test_clamp_max_seq_len_for_mem_sliding_window_reuses_slot(self):
        manager = self._make_manager([self.TOKENS_PER_BLOCK])

        self.assertEqual(
            manager.clamp_max_seq_len_for_mem(batch_size=1, token_num_upper_bound=96), 96
        )

    def test_clamp_max_seq_len_for_mem_multiple_pool_groups(self):
        # Two lifecycles sharing one pool group (equal buffer sizes): worst-case SWA
        # reservation sizes the pool to 4 slots (SWA floor 2 + full-attention floor 2).
        shared = self._make_manager([self.TOKENS_PER_BLOCK, None])
        self.assertEqual(len(shared.get_storage_statistics()), 1)
        self.assertEqual(
            shared.clamp_max_seq_len_for_mem(batch_size=1, token_num_upper_bound=96), 96
        )
        self.assertEqual(
            shared.clamp_max_seq_len_for_mem(batch_size=2, token_num_upper_bound=96), 32
        )

        # Two distinct pool groups (different buffer sizes): each pool group enforces its
        # own slot limit independently, so the tighter pool group bounds the result.
        split = self._make_manager(
            [self.TOKENS_PER_BLOCK, None],
            slot_sizes=[self.SLOT_SIZE // 2, self.SLOT_SIZE],
            gpu_quota=4 * self.SLOT_SIZE,
        )
        stats = split.get_storage_statistics()
        self.assertEqual(len(stats), 2)
        mapping = split.get_life_cycle_pool_group_indices()
        swa_slots = stats[mapping[split.get_layer_group_id(LayerId(0))]].total
        full_slots = stats[mapping[split.get_layer_group_id(LayerId(1))]].total
        self.assertGreaterEqual(swa_slots, 2)
        self.assertGreaterEqual(full_slots, 2)
        self.assertEqual(
            split.clamp_max_seq_len_for_mem(batch_size=1, token_num_upper_bound=256),
            min(256, full_slots * self.TOKENS_PER_BLOCK),
        )
        self.assertEqual(
            split.clamp_max_seq_len_for_mem(batch_size=2, token_num_upper_bound=256),
            min(256, (full_slots - 1) * self.TOKENS_PER_BLOCK),
        )
        # SWA with window == TOKENS_PER_BLOCK needs 1 slot for any length, so min_slots
        # sequences leave 1 SWA slot and (full_slots - min_slots + 1) full-attention slots;
        # min_slots + 1 exhausts the tighter pool group and clamps to 0.
        min_slots = min(swa_slots, full_slots)
        self.assertEqual(
            split.clamp_max_seq_len_for_mem(batch_size=min_slots, token_num_upper_bound=256),
            min(256, (full_slots - (min_slots - 1)) * self.TOKENS_PER_BLOCK),
        )
        self.assertEqual(
            split.clamp_max_seq_len_for_mem(batch_size=min_slots + 1, token_num_upper_bound=256),
            0,
        )


class TestInitRatioConfig(unittest.TestCase):
    """Tests for init_ratio computation from typical_step and constraints."""

    def setUp(self) -> None:
        init_cuda_once()
        gc.collect()
        gc.disable()

    def tearDown(self) -> None:
        gc.enable()

    # Shared constants for all tests.
    TOKENS_PER_BLOCK = 32
    WINDOW_SIZE = 128
    SINK_TOKENS = 32
    # Non-power-of-2 sizes so granularity rounding is non-trivial.
    PG0_SLOT_SIZE = 786432  # 768KB (windowed)
    PG1_SLOT_SIZE = 1310720  # 1280KB (non-windowed)
    SSM_STATE_SLOT_SIZE = 23592960
    SSM_CONV_SLOT_SIZE = 829440
    ATTN_SLOT_SIZE = 245760

    def _make_config(
        self,
        gpu_quota: int = 128 << 20,
        typical_step: BatchDesc | None = None,
        constraints: list[BatchDesc] | None = None,
        host_quota: int = 0,
        num_windowed_layers: int = 1,
        num_full_layers: int = 1,
        enable_swa_scratch_reuse: bool = False,
        initial_pool_ratio: list[float] | None = None,
    ) -> KVCacheManagerConfig:
        """Create a config with two pool groups (windowed vs non-windowed).

        Uses large, non-power-of-2 buffer sizes so 2MB granularity rounding
        is non-trivial and constraint clamping is exercised.

        With num_windowed_layers / num_full_layers > 1 and
        scratch reuse enabled, multiple layers per lifecycle give
        frac_max < 1, making scratch savings visible in capacity planning.
        """
        cache_tiers: list = [GpuCacheTierConfig(quota=gpu_quota)]
        if host_quota > 0:
            cache_tiers.append(HostCacheTierConfig(quota=host_quota))
        layers: list = []
        lid = 0
        for _ in range(num_windowed_layers):
            layers.append(
                AttentionLayerConfig(
                    layer_id=LayerId(lid),
                    buffers=[BufferConfig(role=Role.KEY, size=self.PG0_SLOT_SIZE)],
                    sliding_window_size=self.WINDOW_SIZE,
                    num_sink_tokens=self.SINK_TOKENS,
                )
            )
            lid += 1
        for _ in range(num_full_layers):
            layers.append(
                AttentionLayerConfig(
                    layer_id=LayerId(lid),
                    buffers=[BufferConfig(role=Role.KEY, size=self.PG1_SLOT_SIZE)],
                )
            )
            lid += 1
        return KVCacheManagerConfig(
            tokens_per_block=self.TOKENS_PER_BLOCK,
            cache_tiers=cache_tiers,
            layers=layers,
            typical_step=typical_step,
            constraints=constraints or [],
            initial_pool_ratio=initial_pool_ratio,
            swa_scratch_reuse=(SwaScratchReuseConfig() if enable_swa_scratch_reuse else None),
        )

    def _make_hybrid_config(
        self,
        gpu_quota: int = 128 << 20,
        host_quota: int = 0,
        typical_step: BatchDesc | None = None,
        cold_typical_step: BatchDesc | None = None,
    ) -> KVCacheManagerConfig:
        cache_tiers: list = [GpuCacheTierConfig(quota=gpu_quota)]
        if host_quota > 0:
            cache_tiers.append(HostCacheTierConfig(quota=host_quota))
        return KVCacheManagerConfig(
            tokens_per_block=self.TOKENS_PER_BLOCK,
            typical_step=typical_step,
            cold_typical_step=cold_typical_step,
            cache_tiers=cache_tiers,
            layers=[
                SsmLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[
                        BufferConfig(
                            role=DataRole("ssm_state"),
                            size=self.SSM_STATE_SLOT_SIZE,
                        ),
                        BufferConfig(
                            role=DataRole("conv_state"),
                            size=self.SSM_CONV_SLOT_SIZE,
                        ),
                    ],
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[
                        BufferConfig(
                            role=DataRole("key"),
                            size=self.ATTN_SLOT_SIZE,
                        ),
                    ],
                ),
            ],
            enable_partial_reuse=False,
            commit_min_snapshot=True,
        )

    def test_default_init_ratio(self):
        """Without typical_step or constraints, uses hardcoded fallback."""
        cfg = self._make_config()
        manager = KVCacheManager(cfg)
        ratio = _introspection.current_gpu_ratio(manager)
        self.assertEqual(len(ratio), 2)
        self.assertAlmostEqual(sum(ratio), 1.0, places=6)
        # Windowed layers need fewer blocks than non-windowed at history=2048.
        self.assertLess(ratio[0], ratio[1])
        manager.shutdown()

    def test_typical_step_sequences(self) -> None:
        cases = (
            (64, 32, 64),
            (4096, 4000, 32),
        )
        for capacity, history, requests in cases:
            with self.subTest(capacity=capacity):
                step = BatchDesc(
                    kv_caches=[KVCacheDesc(capacity=capacity, history_length=history)] * requests
                )
                manager = KVCacheManager(self._make_config(typical_step=step))
                try:
                    ratio = _introspection.current_gpu_ratio(manager)
                    self.assertEqual(len(ratio), 2)
                    self.assertAlmostEqual(sum(ratio), 1.0, places=6)
                    if capacity < 128:
                        self.assertAlmostEqual(ratio[0] / ratio[1], 0.6, delta=0.15)
                    else:
                        self.assertLess(ratio[0], ratio[1])
                        self.assertLess(ratio[0], 0.15)
                finally:
                    manager.shutdown()

    def _hybrid_slot_counts(self, manager: KVCacheManager, level: CacheLevel) -> tuple[int, int]:
        """(SSM slots, attention slots) of a hybrid manager at one cache level."""
        ssm_lc = _introspection.ssm_life_cycle_id(manager)
        assert ssm_lc is not None
        attn_lc = manager.get_layer_group_id(LayerId(1))
        mapping = manager.get_life_cycle_pool_group_indices(level)
        stats = manager.get_storage_statistics(level)
        self.assertNotEqual(mapping[ssm_lc], mapping[attn_lc])
        return stats[mapping[ssm_lc]].total, stats[mapping[attn_lc]].total

    def test_cold_typical_step_sizes_cold_tier_only(self):
        """cold_typical_step re-splits the host tier; the GPU tier is unchanged.

        Without it the host tier keeps the GPU tier's slot proportions. With one state per typical
        request instead of four, host bytes move from recurrent-state slots to attention pages.
        """
        capacity = 64 * self.TOKENS_PER_BLOCK
        slice_desc = KVCacheDesc(capacity=capacity // 4, history_length=capacity // 4 - 1)
        hot_step = BatchDesc(kv_caches=[slice_desc] * 4)
        cold_step = BatchDesc(
            kv_caches=[KVCacheDesc(capacity=capacity, history_length=capacity - 1)]
        )
        host_quota = 1 << 30

        def build(cold):
            return KVCacheManager(
                self._make_hybrid_config(
                    gpu_quota=512 << 20,
                    host_quota=host_quota,
                    typical_step=hot_step,
                    cold_typical_step=cold,
                )
            )

        default = build(None)
        gpu_ssm, gpu_attn = self._hybrid_slot_counts(default, GPU_LEVEL)
        default_ssm, default_attn = self._hybrid_slot_counts(default, CacheLevel(1))
        default.shutdown()

        resplit = build(cold_step)
        self.assertEqual(self._hybrid_slot_counts(resplit, GPU_LEVEL), (gpu_ssm, gpu_attn))
        self.assertAlmostEqual(
            default_attn / default_ssm, gpu_attn / gpu_ssm, delta=0.15 * gpu_attn / gpu_ssm
        )
        resplit_ssm, resplit_attn = self._hybrid_slot_counts(resplit, CacheLevel(1))
        self.assertLess(resplit_ssm, default_ssm)
        self.assertGreater(resplit_attn, default_attn)
        # One SSM slot per `capacity` tokens of attention pages.
        blocks_per_request = capacity // self.TOKENS_PER_BLOCK
        self.assertAlmostEqual(
            resplit_attn / resplit_ssm, blocks_per_request, delta=0.2 * blocks_per_request
        )
        stats = resplit.get_storage_statistics(CacheLevel(1))
        self.assertLessEqual(sum(sum(s.slot_sizes) * s.total for s in stats), host_quota)
        resplit.shutdown()

    def test_cold_typical_step_config(self):
        """Verify cold_typical_step replace(), clearing, empty-step rejection, and dummy SSM slots."""
        cold_step = BatchDesc(kv_caches=[KVCacheDesc(capacity=128, history_length=127)])
        cfg = replace(self._make_hybrid_config(host_quota=64 << 20), cold_typical_step=cold_step)
        self.assertEqual(
            replace(cfg, layers=cfg.layers).cold_typical_step.kv_caches[0].capacity, 128
        )
        cfg.cold_typical_step = None
        self.assertIsNone(cfg.cold_typical_step)
        with self.assertRaises(RuntimeError):
            self._make_hybrid_config(host_quota=64 << 20, cold_typical_step=BatchDesc(kv_caches=[]))
        no_pages = BatchDesc(kv_caches=[KVCacheDesc(capacity=0, history_length=0)])
        manager = KVCacheManager(
            self._make_hybrid_config(host_quota=64 << 20, cold_typical_step=no_pages)
        )
        self.assertTrue(all(s.total > 0 for s in manager.get_storage_statistics(CacheLevel(1))))

        ssm_lc = _introspection.ssm_life_cycle_id(manager)
        assert ssm_lc is not None
        ssm_pg = manager.get_life_cycle_pool_group_indices()[ssm_lc]
        attn_pg = 1 - ssm_pg
        batch = BatchDesc(
            kv_caches=[
                KVCacheDesc(capacity=64, history_length=63),
                KVCacheDesc(capacity=0, history_length=0),
            ]
        )
        slots = _introspection.compute_slots_for_batch(manager, batch, self.TOKENS_PER_BLOCK, None)
        self.assertEqual(slots[ssm_pg], 2)
        self.assertEqual(slots[attn_pg], 2)
        manager.shutdown()

    def test_constraint_reserves_resume_headroom(self):
        """A full constraint batch must stay below the resume utilization gate."""
        num_requests = 32
        constraint = BatchDesc(kv_caches=[KVCacheDesc(capacity=1, history_length=0)] * num_requests)
        granularity = 2 << 20
        gpu_quota = round_up(num_requests * self.PG0_SLOT_SIZE, granularity) + round_up(
            num_requests * self.PG1_SLOT_SIZE, granularity
        )
        cfg = self._make_config(gpu_quota=gpu_quota, constraints=[constraint])
        cfg.max_util_for_resume = 0.95
        manager = KVCacheManager(cfg)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        kv_caches = []
        for _ in range(num_requests):
            kv_cache = manager.create_kv_cache()
            self.assertTrue(kv_cache.resume(stream))
            kv_cache.capacity = 1
            kv_caches.append(kv_cache)

        for kv_cache in kv_caches:
            kv_cache.close()
        manager.shutdown()

    @pytest.mark.no_xdist
    def test_constraint_floor_overrides_infeasible_initial_pool_ratio(self):
        """A constraint's feasibility floor overrides an infeasible initial_pool_ratio.

        initial_pool_ratio is the target split and still overrides typical_step, but
        constraints stay feasibility floors (mirrors PR #16269): if a declared batch
        needs more slots than its target share can hold, that pool group's share is
        clamped up so the batch can be resumed, rather than starving it during warmup.
        Here pool group 1's 0.2 target cannot satisfy the 256-request constraint, so
        its share is clamped above 0.2 and pool group 0 gives up the remainder.
        """
        typical = BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=4000)] * 32)
        constraint = BatchDesc(kv_caches=[KVCacheDesc(capacity=256, history_length=128)] * 256)
        cfg = self._make_config(
            typical_step=typical,
            constraints=[constraint],
            initial_pool_ratio=[0.8, 0.2],
        )
        manager = KVCacheManager(cfg)
        try:
            ratio = _introspection.current_gpu_ratio(manager)
        finally:
            manager.shutdown()

        self.assertGreater(ratio[1], 0.2)
        self.assertLess(ratio[0], 0.8)
        self.assertAlmostEqual(sum(ratio), 1.0, places=6)

    def test_initial_ratio_is_per_layer_group_when_hot_group_is_shared(self):
        config = KVCacheManagerConfig(
            tokens_per_block=self.TOKENS_PER_BLOCK,
            cache_tiers=[GpuCacheTierConfig(quota=128 << 20)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[BufferConfig(role=Role.KEY, size=self.PG0_SLOT_SIZE)],
                    sliding_window_size=self.WINDOW_SIZE,
                    num_sink_tokens=self.SINK_TOKENS,
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[BufferConfig(role=Role.KEY, size=self.PG0_SLOT_SIZE)],
                ),
            ],
            initial_pool_ratio=[0.25, 0.75],
        )
        manager = KVCacheManager(config)
        self.assertEqual(_introspection.current_gpu_ratio(manager), [1.0])
        manager.shutdown()

    @parameterized.expand(
        [
            ("empty", [], "initial_pool_ratio length"),
            ("wrong_length", [1.0], "initial_pool_ratio length"),
            ("zero", [0.0, 1.0], "initial_pool_ratio values must be positive"),
            ("negative", [-0.1, 1.1], "initial_pool_ratio values must be positive"),
            ("wrong_sum", [0.4, 0.5], "initial_pool_ratio values must sum to 1.0"),
        ]
    )
    def test_invalid_initial_pool_ratio(self, _name: str, ratio: list[float], error: str):
        cfg = self._make_config(initial_pool_ratio=ratio)

        with self.assertRaisesRegex(ValueError, error):
            KVCacheManager(cfg)

    @parameterized.expand(
        [("zero", 0.0), ("negative", -0.1), ("greater_than_one", 1.1), ("nan", math.nan)]
    )
    def test_invalid_max_util_for_resume(self, _name: str, max_util_for_resume: float):
        cfg = self._make_config()
        cfg.max_util_for_resume = max_util_for_resume

        with self.assertRaisesRegex((ValueError, RuntimeError), "max_util_for_resume must be in"):
            KVCacheManager(cfg)

    def test_a_slot_one_byte_under_a_grain_still_costs_a_whole_grain(self):
        """Rounding is per pool and per grain, so a slightly smaller slot buys nothing.

        Both groups cost one grain a slot -- `grain - 1` rounds up -- so five grains buy
        five slots however they are split. Which group takes the odd one is decided by the
        ratio, and these two tie exactly, so this does not pin that.
        """
        grain = 2 << 20
        cfg = KVCacheManagerConfig(
            tokens_per_block=self.TOKENS_PER_BLOCK,
            cache_tiers=[GpuCacheTierConfig(quota=5 * grain)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[BufferConfig(role=Role.KEY, size=grain - 1)],
                    sliding_window_size=self.TOKENS_PER_BLOCK,
                    num_sink_tokens=0,
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[BufferConfig(role=Role.KEY, size=grain)],
                ),
            ],
            constraints=[
                BatchDesc(kv_caches=[KVCacheDesc(capacity=self.TOKENS_PER_BLOCK, history_length=0)])
            ],
        )
        manager = KVCacheManager(cfg)

        def stat_slot_sizes(stat) -> list[int]:
            if hasattr(stat, "slot_sizes"):
                return stat.slot_sizes
            return stat.slot_size

        slots_by_size = {
            tuple(stat_slot_sizes(stat)): stat.total for stat in manager.get_storage_statistics()
        }
        small = slots_by_size[(grain - 1,)]
        full = slots_by_size[(grain,)]
        self.assertEqual(small + full, 5, "five grains buy five slots, not one more")
        self.assertEqual({small, full}, {2, 3}, "and they are split as evenly as five allows")
        manager.shutdown()

    @parameterized.expand([(0,), (50,), (256,)])
    def test_constraint_guarantees_batch_can_run(self, system_prompt_length: int):
        """Quota is tight; without constraint clamping the batch would fail.

        Without constraint clamping, the typical_step ratio would starve a
        pool group. With system_prompt_length > 0, a warm request commits
        the system prompt so batch requests reuse those shared blocks.
        """
        granularity = 2 << 20  # 2MB
        num_requests = 4
        capacity = 512  # > WINDOW_SIZE so windowed layers have stale blocks
        tpb = self.TOKENS_PER_BLOCK

        # sys_blocks: full blocks of the system prompt that can be shared.
        sys_blocks = system_prompt_length // tpb
        total_blocks = div_up(capacity, tpb)

        # PG1 (non-windowed): no stale blocks.
        slots_pg1 = sys_blocks + num_requests * (total_blocks - sys_blocks)

        # PG0 (windowed): stale blocks depend on history_length at resize time.
        history = system_prompt_length  # = num_committed_tokens from prefix reuse
        num_sink_blocks = self.SINK_TOKENS // tpb
        stale_beg = min(total_blocks, num_sink_blocks)
        stale_end = (
            max(stale_beg, (history + 1 - self.WINDOW_SIZE) // tpb)
            if history >= self.WINDOW_SIZE
            else stale_beg
        )
        non_stale_pg0 = total_blocks - (stale_end - stale_beg)
        stale_sys = intersect(HalfOpenRange(stale_beg, stale_end), HalfOpenRange(0, sys_blocks))
        shared_pg0 = sys_blocks - (len(stale_sys) if stale_sys else 0)
        unique_pg0 = non_stale_pg0 - shared_pg0
        slots_pg0 = shared_pg0 + num_requests * unique_pg0

        # Tight quota: exact bytes for each pool group, no padding.
        pg0_bytes = round_up(slots_pg0 * self.PG0_SLOT_SIZE, granularity)
        pg1_bytes = round_up(slots_pg1 * self.PG1_SLOT_SIZE, granularity)
        gpu_quota = pg0_bytes + pg1_bytes

        # history_length at resize time = num_committed_tokens from prefix reuse.
        resize_history = system_prompt_length
        constraint = BatchDesc(
            kv_caches=[KVCacheDesc(capacity=capacity, history_length=resize_history)]
            * num_requests,
            system_prompt_length=system_prompt_length,
        )
        typical = BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=4000)])
        cfg = self._make_config(
            gpu_quota=gpu_quota,
            typical_step=typical,
            constraints=[constraint],
            host_quota=gpu_quota,  # enables partial block copy for non-aligned sys prompts
        )
        manager = KVCacheManager(cfg)

        # Verify constraint clamping: each pool group has enough slots.
        stats = manager.get_storage_statistics()
        self.assertGreaterEqual(
            stats[0].total,
            slots_pg0,
            f"Pool group 0 must have >= {slots_pg0} slots for constraint batch",
        )
        self.assertGreaterEqual(
            stats[1].total,
            slots_pg1,
            f"Pool group 1 must have >= {slots_pg1} slots for constraint batch",
        )

        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        sys_tokens = [TokenId(i) for i in range(system_prompt_length)]

        if system_prompt_length > 0:
            # Warm request: commit system prompt into radix tree so batch reuses it.
            warm = manager.create_kv_cache(input_tokens=sys_tokens)
            warm.resume(stream)
            warm.capacity = capacity
            user_tokens = [TokenId(10000 + i) for i in range(capacity - system_prompt_length)]
            warm.commit(sys_tokens + user_tokens)
            warm.close()

        # Run the constrained batch. Without constraint clamping, resize would
        # fail with OutOfPagesError.
        kv_caches = []
        for i in range(num_requests):
            kv = manager.create_kv_cache(input_tokens=sys_tokens)
            kv.resume(stream)
            if sys_blocks > 0:
                self.assertGreaterEqual(
                    kv.num_committed_tokens,
                    sys_blocks * tpb,
                    "System prompt blocks should be reused",
                )
            kv.capacity = capacity
            kv_caches.append(kv)
        for kv in kv_caches:
            kv.close()
        manager.shutdown()

    def test_multiple_constraints_take_max(self):
        """Two constraints push different pool groups; element-wise max applies.

        c1: 16 short decode requests (capacity=128, history=127) -> PG0=64, PG1=64.
        c2: 1 long decode request (capacity=4096, history=4095) -> PG0=5, PG1=128.
        Neither dominates the other, so element-wise max requires PG0>=64 and PG1>=128.
        """
        granularity = 2 << 20

        c1 = BatchDesc(
            kv_caches=[KVCacheDesc(capacity=128, history_length=127)] * 16,
        )
        c2 = BatchDesc(
            kv_caches=[KVCacheDesc(capacity=4096, history_length=4095)],
        )

        # Tight quota matching the element-wise max (PG0=64 from c1, PG1=128 from c2).
        pg0_slots = 64
        pg1_slots = 128
        pg0_bytes = round_up(pg0_slots * self.PG0_SLOT_SIZE, granularity)
        pg1_bytes = round_up(pg1_slots * self.PG1_SLOT_SIZE, granularity)
        gpu_quota = pg0_bytes + pg1_bytes

        cfg = self._make_config(
            gpu_quota=gpu_quota,
            constraints=[c1, c2],
        )
        manager = KVCacheManager(cfg)
        stats = manager.get_storage_statistics()
        self.assertGreaterEqual(stats[0].total, pg0_slots)
        self.assertGreaterEqual(stats[1].total, pg1_slots)
        self.assertLess(stats[1].total, 64 + pg1_slots, "constraints must not be summed")

        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        # Run c1 batch: 16 short decode requests (needs 64 PG0 slots).
        kv_caches = []
        for _ in range(16):
            kv = manager.create_kv_cache()
            self.assertTrue(kv.resume(stream))
            self.assertTrue(kv.resize(128, 127))
            kv_caches.append(kv)
        for kv in kv_caches:
            kv.close()

        # Run c2 batch: 1 long decode request (needs 128 PG1 slots, 5 PG0 slots).
        kv = manager.create_kv_cache()
        self.assertTrue(kv.resume(stream))
        self.assertTrue(kv.resize(4096, 4095))
        kv.close()

        manager.shutdown()

    def test_typical_covers_constraint_ratio_unchanged(self):
        """When typical_batch covers constraint needs, ratio is fully determined by typical_batch.

        typical_batch: 4 requests at seqLen=1024 (windowed: 5 non-stale, non-windowed: 32).
        constraint:    4 requests at seqLen=512  (windowed: 5 non-stale, non-windowed: 16).
        Since typical needs more slots in every pool group, the constraint is
        already satisfied and should not distort the ratio.
        """
        granularity = 2 << 20
        tpb = self.TOKENS_PER_BLOCK
        num_requests = 4

        typical = BatchDesc(
            kv_caches=[KVCacheDesc(capacity=1024, history_length=1024)] * num_requests,
        )
        constraint = BatchDesc(
            kv_caches=[KVCacheDesc(capacity=512, history_length=512)] * num_requests,
        )

        # Tight quota: just enough for the typical batch.
        # PG1 (non-windowed): num_requests * div_up(1024, tpb) = 4 * 32 = 128 slots
        total_blocks_pg1 = num_requests * div_up(1024, tpb)
        pg1_bytes = round_up(total_blocks_pg1 * self.PG1_SLOT_SIZE, granularity)
        pg0_bytes = round_up(total_blocks_pg1 * self.PG0_SLOT_SIZE, granularity)
        gpu_quota = pg0_bytes + pg1_bytes

        # Ratio without constraints.
        cfg_no_constraint = self._make_config(
            gpu_quota=gpu_quota,
            typical_step=typical,
        )
        mgr_no_constraint = KVCacheManager(cfg_no_constraint)
        ratio_no_constraint = _introspection.current_gpu_ratio(mgr_no_constraint)

        # Ratio with constraint that typical already covers.
        cfg_with_constraint = self._make_config(
            gpu_quota=gpu_quota,
            typical_step=typical,
            constraints=[constraint],
        )
        mgr_with_constraint = KVCacheManager(cfg_with_constraint)
        ratio_with_constraint = _introspection.current_gpu_ratio(mgr_with_constraint)

        # Ratios should be identical since typical covers the constraint.
        for i in range(len(ratio_no_constraint)):
            self.assertAlmostEqual(
                ratio_no_constraint[i],
                ratio_with_constraint[i],
                places=6,
                msg=f"PG{i} ratio changed despite typical covering constraint",
            )

        mgr_no_constraint.shutdown()
        mgr_with_constraint.shutdown()

    # ----- scratch-aware capacity planning tests -----

    @pytest.mark.no_xdist
    def test_typical_step_scratch_reduces_windowed_ratio(self):
        """With scratch reuse, windowed PG needs fewer slots during prefill.

        16 SWA layers (frac_max=1/16) + 16 full layers.
        Typical step: 8 prefill requests (history=0, capacity=16384).

        Without scratch: both PGs need the same block count; ratio reflects
        the buffer-size difference only.
        With scratch: PG0 needs far fewer slots -> ratio shifts toward PG1.

        The quota is deliberately large and the sequences long so the SWA
        worst-case min_slots floor (sink + window blocks) is a negligible
        fraction and does not clamp the scratch-reduced windowed ratio.
        """
        step = BatchDesc(kv_caches=[KVCacheDesc(capacity=16384, history_length=0)] * 8)
        multi = dict(num_windowed_layers=16, num_full_layers=16)
        big_quota = 8 << 30
        cfg_no = self._make_config(
            gpu_quota=big_quota, typical_step=step, enable_swa_scratch_reuse=False, **multi
        )
        cfg_yes = self._make_config(
            gpu_quota=big_quota, typical_step=step, enable_swa_scratch_reuse=True, **multi
        )
        mgr_no = KVCacheManager(cfg_no)
        try:
            ratio_no = _introspection.current_gpu_ratio(mgr_no)
        finally:
            mgr_no.shutdown()
        mgr_yes = KVCacheManager(cfg_yes)
        try:
            ratio_yes = _introspection.current_gpu_ratio(mgr_yes)
        finally:
            mgr_yes.shutdown()

        # With scratch: PG0 (windowed) needs far fewer slots.
        self.assertLess(ratio_yes[0], ratio_no[0])
        self.assertGreater(ratio_yes[1], ratio_no[1])

    def test_constraint_with_scratch_accounts_for_scratch(self):
        """Constraint clamping uses scratch-aware slot counts.

        Tight quota computed from scratch-aware slot needs.  The batch runs
        successfully because constraint clamping allocates the right number
        of slots per pool group.
        """
        tpb = self.TOKENS_PER_BLOCK
        num_windowed = 16
        num_full = 16
        num_requests = 4
        capacity = 512
        history = 0
        granularity = 2 << 20

        total_blocks = div_up(capacity, tpb)  # 16

        # PG1 (non-windowed): no stale blocks.
        slots_pg1 = num_requests * total_blocks

        # PG0 (windowed) with scratch.
        # stale_at_capacity = [sink_blocks, (cap+1-window)//tpb)
        num_sink_blocks = div_up(self.SINK_TOKENS, tpb)  # 1
        stale_beg = min(total_blocks, num_sink_blocks)  # 1
        stale_end_at_cap = max(stale_beg, (capacity + 1 - self.WINDOW_SIZE) // tpb)  # 12
        # scratch = intersect([1,12), [0,16)) = [1,12) -> 11 blocks
        num_scratch_blocks = stale_end_at_cap - stale_beg
        # frac_max = 1/num_windowed, so scratch_slots = ceil(N / num_windowed)
        scratch_slots_per_req = div_up(num_scratch_blocks, num_windowed)  # ceil(11/16)=1
        normal_blocks = total_blocks - num_scratch_blocks  # 5
        slots_pg0 = num_requests * (normal_blocks + scratch_slots_per_req)

        # Slot sizes: num_layers_in_group * per-layer buffer size.
        pg0_slot_size = num_windowed * self.PG0_SLOT_SIZE
        pg1_slot_size = num_full * self.PG1_SLOT_SIZE

        pg0_bytes = round_up(slots_pg0 * pg0_slot_size, granularity)
        pg1_bytes = round_up(slots_pg1 * pg1_slot_size, granularity)
        gpu_quota = pg0_bytes + pg1_bytes

        constraint = BatchDesc(
            kv_caches=[KVCacheDesc(capacity=capacity, history_length=history)] * num_requests,
        )
        # typical_step: long-sequence decode (pushes ratio away from PG0).
        typical = BatchDesc(kv_caches=[KVCacheDesc(capacity=4096, history_length=4000)])

        cfg = self._make_config(
            gpu_quota=gpu_quota,
            typical_step=typical,
            constraints=[constraint],
            enable_swa_scratch_reuse=True,
            host_quota=gpu_quota,
            num_windowed_layers=num_windowed,
            num_full_layers=num_full,
        )
        manager = KVCacheManager(cfg)

        # Verify constraint clamping: each pool group has enough slots.
        stats = manager.get_storage_statistics()
        self.assertGreaterEqual(
            stats[0].total,
            slots_pg0,
            f"Pool group 0 must have >= {slots_pg0} slots for constraint batch",
        )
        self.assertGreaterEqual(
            stats[1].total,
            slots_pg1,
            f"Pool group 1 must have >= {slots_pg1} slots for constraint batch",
        )

        # Run the constrained batch to verify it actually works.
        # With scratch reuse enabled, must use resize() instead of capacity setter.
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        kv_caches = []
        for _ in range(num_requests):
            kv = manager.create_kv_cache()
            kv.resume(stream)
            success = kv.resize(capacity)
            self.assertTrue(success, "resize should succeed with scratch-aware constraint")
            kv_caches.append(kv)
        for kv in kv_caches:
            kv.close()
        manager.shutdown()


class TestScratchReuse(TestKVCacheManagerV2):
    """Tests for SWA prefill memory reuse (scratch slots)."""

    def _prepare_scratch(
        self,
        num_layers: int = 32,
        window_size: int = 128,
        tokens_per_block: int = 32,
        gpu_quota: int = 64 << 20,
        sink_tokens: int = 0,
        max_rewind_len: int = 0,
        kv_buf_size: int = 8192,
    ):
        """Prepare a manager with scratch reuse enabled."""
        self.cfg = KVCacheManagerConfig(
            tokens_per_block=tokens_per_block,
            cache_tiers=[GpuCacheTierConfig(quota=gpu_quota)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(i),
                    buffers=[
                        BufferConfig(role=DataRole("key"), size=kv_buf_size),
                        BufferConfig(role=DataRole("value"), size=kv_buf_size),
                    ],
                    sliding_window_size=window_size,
                    num_sink_tokens=sink_tokens,
                )
                for i in range(num_layers)
            ],
            swa_scratch_reuse=SwaScratchReuseConfig(max_rewind_len=max_rewind_len),
        )
        self.engine = FakeEngine(self.cfg)
        self.manager = KVCacheManager(self.cfg)

    @parameterized.expand([(0, 0), (127, 32)])
    def test_scratch_capacity_shrink_preserves_history(self, prefix_length: int, reserve: int):
        self._prepare_scratch(
            num_layers=8,
            window_size=64,
            tokens_per_block=32,
            max_rewind_len=reserve,
            gpu_quota=16 << 20,
        )
        prefix = [self.next_token() for _ in range(prefix_length)]
        suffix = [self.next_token() for _ in range(512)]
        kv = self.manager.create_kv_cache(None, prefix + suffix)
        old_capacity = prefix_length + reserve
        new_capacity = old_capacity + len(suffix)
        group = LayerGroupId(0)
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self.assertTrue(kv.resume(stream))
            if prefix:
                self.assertTrue(kv.resize(prefix_length))
                self.engine.execute([Step(kv, prefix, [])], stream)
                kv.commit(prefix)
            self.assertTrue(kv.resize(old_capacity))
            old_indices = list(kv.get_base_page_indices(group))
            kv.commit_pending_stats()
            for attempt in range(2):
                self.assertTrue(kv.resize(new_capacity))
                self.assertTrue(kv.has_scratch_slots)
                if attempt == 1:
                    # Written but uncommitted input leaves history unchanged.
                    self.engine.execute([Step(kv, suffix, prefix)], stream)
                with self.assertRaisesRegex(ValueError, "scratch blocks would remain"):
                    kv.resize(old_capacity + 256)
                with self.assertRaisesRegex(ValueError, "retained live block has no normal page"):
                    kv.resize(old_capacity + 32)
                # Advancing history still needs the rewind guarantee: scratch
                # cannot preserve an arbitrary prefix of the executed chunk.
                with self.assertRaisesRegex(
                    (RuntimeError, AssertionError), "old_capacity - max_rewind_len"
                ):
                    kv.resize(old_capacity + 32, old_capacity + 32)
                self.assertEqual(kv.capacity, new_capacity)
                self.assertEqual(kv.history_length, prefix_length)
                self.assertTrue(kv.resize(old_capacity))
                self.assertEqual(kv.capacity, old_capacity)
                self.assertEqual(kv.history_length, prefix_length)
                self.assertFalse(kv.has_scratch_slots)
                self.assertEqual(list(kv.get_base_page_indices(group)), old_indices)
                canceled = kv.commit_pending_stats()
                self.assertEqual(canceled.alloc_total_blocks, 0)
                self.assertEqual(canceled.alloc_new_blocks, 0)
                self.assertEqual(canceled.missed_blocks, 0)
                self.engine.execute([Step(kv, [], prefix)], stream)
                if attempt == 1 and reserve:
                    self.engine.execute([Step(kv, [], prefix + suffix[:reserve])], stream)
                kv.suspend()
                self.assertTrue(kv.resume(stream))
            self.assertTrue(kv.resize(new_capacity))
            self.engine.execute([Step(kv, suffix, prefix)], stream)
            kv.commit(suffix)
            self.assertGreater(kv.commit_pending_stats().alloc_total_blocks, 0)
            self.engine.execute([Step(kv, [], prefix + suffix)], stream)
            kv.stop_committing()
        s.take_finish_event().synchronize()
        kv.close()

    def test_excess_scratch_slot_waits_for_ready_event_on_new_stream(self):
        # 8 layers * 2 buffers * 512 KiB = 8 MiB per coalesced slot -> 2-slot 16 MiB pool.
        self._prepare_scratch(
            num_layers=8,
            window_size=32,
            tokens_per_block=32,
            gpu_quota=16 << 20,
            kv_buf_size=512 << 10,
        )
        producer_prompt = [self.next_token() for _ in range(64)]
        consumer_prompt = [self.next_token() for _ in range(256)]
        producer = self.manager.create_kv_cache(None, producer_prompt)
        consumer = self.manager.create_kv_cache(None, consumer_prompt)
        producer_stream_holder = CachedCudaStream()
        consumer_stream_holder = CachedCudaStream()
        producer_stream = cast(CudaStream, producer_stream_holder.handle)
        consumer_stream = cast(CudaStream, consumer_stream_holder.handle)
        cached_cuda_event = get_cached_cuda_event_type()
        producer_marker = None
        # Deterministically hold the producer stream open until released from
        # the host, so the ordering assertions below cannot pass vacuously
        # just because the producer happened to finish early.
        gate = HostGate()

        try:
            self.assertTrue(producer.resume(producer_stream))
            self.assertTrue(producer.resize(64))
            with enable_kernel_delay():
                for _ in range(8):
                    self.engine.execute([Step(producer, producer_prompt, [])], producer_stream)
            gate.block_stream(producer_stream)
            producer_marker = cached_cuda_event(producer_stream)
            producer.close()

            self.assertTrue(consumer.resume(producer_stream))
            self.assertTrue(consumer.resize(256))
            self.assertTrue(consumer.has_scratch_slots)

            consumer.cuda_stream = consumer_stream
            self.assertTrue(consumer.resize(288, 256))
            self.assertFalse(consumer.has_scratch_slots)

            consumer_marker = cached_cuda_event(consumer_stream)
            # While the producer gate is held, the consumer must not be able
            # to complete: its scratch->committed migration is ordered after
            # the producer's ready event, which is gated.
            self.assertFalse(producer_marker.query_complete())
            self.assertFalse(consumer_marker.query_complete())
            gate.release()
            consumer_marker.synchronize()
            self.assertTrue(producer_marker.query_complete())
        finally:
            gate.release()
            producer_stream_holder.synchronize()
            consumer_stream_holder.synchronize()
            if producer_marker is not None and not producer_marker.is_closed():
                producer_marker.synchronize()
            if producer.status != _KVCache.Status.CLOSED:
                producer.close()
            if consumer.status != _KVCache.Status.CLOSED:
                consumer.close()
            producer_stream_holder.synchronize()
            consumer_stream_holder.synchronize()
            gate.close()

    def test_request_scratch_toggle_for_two_round_inference(self):
        self._prepare_scratch(num_layers=8, window_size=32, tokens_per_block=32, gpu_quota=16 << 20)
        prompt = [self.next_token() for _ in range(256)]
        decode_token = self.next_token()
        second_prompt = [self.next_token() for _ in range(256)]
        history: list[TokenIdExt] = []
        kv = self.manager.create_kv_cache(None, prompt)
        lg_id = LayerGroupId(0)

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self.assertTrue(kv.resume(stream))
            self.assertTrue(kv.resize(len(prompt)))
            self.assertTrue(kv.enable_swa_scratch_reuse)
            self.assertIsNotNone(_scratch_desc(kv, lg_id))
            self.assertTrue(kv.has_scratch_slots)
            with self.assertRaisesRegex(ValueError, "scratch blocks are needed"):
                kv.enable_swa_scratch_reuse = False

            self.engine.execute([Step(kv, prompt, history)], stream)
            kv.commit(prompt)
            history.extend(prompt)
            self.assertIsNone(_scratch_desc(kv, lg_id))
            self.assertFalse(kv.has_scratch_slots)

            kv.enable_swa_scratch_reuse = False
            self.assertFalse(kv.enable_swa_scratch_reuse)
            kv.capacity = len(history) + 1
            self.assertFalse(kv.has_scratch_slots)
            self.assertIsNone(_scratch_desc(kv, lg_id))

            self.engine.execute([Step(kv, [decode_token], history)], stream)
            kv.commit([decode_token])
            history.append(decode_token)
            self.assertFalse(kv.has_scratch_slots)

            kv.enable_swa_scratch_reuse = True
            self.assertTrue(kv.enable_swa_scratch_reuse)
            self.assertTrue(kv.resize(len(history) + len(second_prompt), len(history)))
            self.assertIsNotNone(_scratch_desc(kv, lg_id))
            self.assertTrue(kv.has_scratch_slots)

            self.engine.execute([Step(kv, second_prompt, history)], stream)
            kv.commit(second_prompt)
            history.extend(second_prompt)
            self.assertIsNone(_scratch_desc(kv, lg_id))
            self.assertFalse(kv.has_scratch_slots)
            self.engine.execute([Step(kv, [], history)], stream)
            kv.stop_committing()

        s.take_finish_event().synchronize()
        kv.close()

    def test_scratch_slot_count(self):
        """Verify peak slot count is reduced with scratch reuse.

        32 SWA layers, prompt=1024, window=128, tokens_per_block=32:
        - Without scratch: 32 coalesced slots (one per block)
        - With scratch: ceil(27/32) = 1 scratch + 5 normal = 6 slots
        """
        num_layers = 32
        window_size = 128
        tokens_per_block = 32
        prompt_len = 1024
        # Need enough GPU memory for 32 slots without scratch
        gpu_quota = 64 << 20
        self._prepare_scratch(
            num_layers=num_layers,
            window_size=window_size,
            tokens_per_block=tokens_per_block,
            gpu_quota=gpu_quota,
        )

        prompt = [self.next_token() for _ in range(prompt_len)]
        kv = self.manager.create_kv_cache(None, prompt)

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            success = kv.resume(stream)
            self.assertTrue(success)

            # Resize to full prompt
            success = kv.resize(prompt_len)
            self.assertTrue(success)

            # Check that scratch slots are allocated
            self.assertTrue(kv.has_scratch_slots)

            # Check scratch range for the (only) layer group
            layer_groups = self.manager.layer_grouping
            self.assertEqual(len(layer_groups), 1)
            lg_id = LayerGroupId(0)

            scratch_desc = _scratch_desc(kv, lg_id)
            assert scratch_desc is not None
            self.assertIsNotNone(scratch_desc)
            num_blocks = div_up(prompt_len, tokens_per_block)  # 32

            # _get_scratch_range with hl=0, cap=1024 gives scratch = stale(1024) \ stale(0)
            num_scratch_blocks = scratch_desc.range.end - scratch_desc.range.beg
            self.assertGreater(num_scratch_blocks, 0)
            num_normal_blocks = num_blocks - num_scratch_blocks

            # num_sub_pages = num_layers (all same lifecycle) = 32
            num_sub_pages = num_layers
            expected_scratch_slots = div_up(num_scratch_blocks, num_sub_pages)
            expected_total = expected_scratch_slots + num_normal_blocks

            # Verify much less than 32 total slots
            self.assertLess(expected_total, num_blocks)

            # Scratch slot count matches expected
            self.assertEqual(len(scratch_desc.slot_ids), expected_scratch_slots)

            # Check base page indices: scratch blocks have BAD_PAGE_INDEX, normal have valid
            indices = kv.get_base_page_indices(lg_id)
            for i in range(num_blocks):
                if scratch_desc.range.beg <= i < scratch_desc.range.end:
                    self.assertEqual(
                        indices[i], BAD_PAGE_INDEX, f"Scratch block {i} should have BAD_PAGE_INDEX"
                    )
                else:
                    self.assertNotEqual(
                        indices[i], BAD_PAGE_INDEX, f"Normal block {i} has BAD_PAGE_INDEX"
                    )

            converter = self.manager.get_page_index_converter(LayerId(0), DataRole("key"))
            page_indices = converter(
                indices, PageIndexMode.PER_LAYER, scratch_desc.range, scratch_desc.slot_ids
            )
            for i in range(scratch_desc.range.beg, scratch_desc.range.end):
                self.assertNotEqual(
                    page_indices[i],
                    BAD_PAGE_INDEX,
                    f"Scratch block {i} should have valid converted page index",
                )

            # Commit all tokens — scratch slots are released once no input blocks use scratch.
            self.engine.execute([Step(kv, prompt, [])], stream)
            kv.commit(prompt)
            kv.stop_committing()
            self.assertFalse(kv.has_scratch_slots)

        s.take_finish_event().synchronize()

        # ---------------------------------------------------------
        # Verify that scratch blocks are properly bypassed during prefix reuse.
        # 1) Exact match reuse
        prompt2 = prompt.copy()
        kv2 = self.manager.create_kv_cache(None, prompt2)
        self.assertEqual(kv2.num_committed_tokens, prompt_len)

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv2.resume(stream)
            kv2.resize(prompt_len)
            self.engine.execute([Step(kv2, [], prompt2)], stream)
            kv2.commit([])
            kv2.stop_committing()

        s.take_finish_event().synchronize()

        # 2) Prefix match reuse
        prompt3 = prompt[:896]
        kv3 = self.manager.create_kv_cache(None, prompt3)
        self.assertEqual(kv3.num_committed_tokens, 0)

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv3.resume(stream)
            kv3.resize(896)
            # Since kv3 doesn't reuse out-of-window scratch blocks, input is prompt3
            self.engine.execute([Step(kv3, prompt3, [])], stream)
            kv3.commit(prompt3)
            kv3.stop_committing()

        s.take_finish_event().synchronize()

        kv.close()
        kv2.close()
        kv3.close()
        self.manager.clear_reusable_blocks()

    def test_scratch_shared_slot_ids_with_rewind(self) -> None:
        """Verify coalesced scratch slots leave a multi-block rewind tail intact."""
        rewind_len, expected_scratch_blocks = 64, 5
        # 8 layers, window=32, tokens_per_block=32, prompt=256
        # num_sub_pages = 8 (all layers in one group)
        # rewind_len=64: blocks 5-7 are protected from scratch by the rewind tail.
        self._prepare_scratch(
            num_layers=8,
            window_size=32,
            tokens_per_block=32,
            gpu_quota=16 << 20,
            max_rewind_len=rewind_len,
        )

        prompt = [self.next_token() for _ in range(256)]
        kv = self.manager.create_kv_cache(None, prompt)

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            success = kv.resume(stream)
            self.assertTrue(success)

            success = kv.resize(256)
            self.assertTrue(success)

            lg_id = LayerGroupId(0)
            scratch_desc = _scratch_desc(kv, lg_id)
            assert scratch_desc is not None
            self.assertIsNotNone(scratch_desc)

            self.assertEqual(scratch_desc.range.beg, 0)
            self.assertEqual(scratch_desc.range.end, expected_scratch_blocks)

            expected_scratch_slots = div_up(expected_scratch_blocks, 8)
            self.assertEqual(len(scratch_desc.slot_ids), expected_scratch_slots)

            # Verify scratch blocks have BAD_PAGE_INDEX in base_page_indices
            indices = kv.get_base_page_indices(lg_id)
            for i in range(scratch_desc.range.beg, scratch_desc.range.end):
                self.assertEqual(
                    indices[i],
                    BAD_PAGE_INDEX,
                    f"Scratch block {i} should have BAD_PAGE_INDEX in base_page_indices",
                )

            # Verify all protected rewind-tail blocks (blocks 5-7) have valid slot_ids
            for i in range(expected_scratch_blocks, 8):
                self.assertNotEqual(
                    indices[i],
                    BAD_PAGE_INDEX,
                    f"Protected block {i} should have valid slot_id",
                )

            # Verify PageIndexConverter.convert_all produces correct per-layer indices
            layer_id = LayerId(0)
            converter = self.manager.get_page_index_converter(layer_id, DataRole("key"))
            page_indices = converter(
                indices, PageIndexMode.PER_LAYER, scratch_desc.range, scratch_desc.slot_ids
            )
            # All scratch blocks should produce valid (non-BAD) page indices
            for i in range(scratch_desc.range.beg, scratch_desc.range.end):
                self.assertNotEqual(
                    page_indices[i],
                    BAD_PAGE_INDEX,
                    f"Scratch block {i} should have valid converted page index",
                )

            kv.commit(prompt)
            kv.stop_committing()

        s.take_finish_event().synchronize()
        kv.close()
        self.manager.clear_reusable_blocks()

    @parameterized.expand([(0, (0, 6), (8, 9)), (32, (0, 5), None)])
    def test_scratch_chunk_size_variation(
        self,
        rewind_len: int,
        chunk1_scratch_range: tuple[int, int],
        chunk2_scratch_range: tuple[int, int] | None,
    ):
        """Verify scratch block allocation with changing chunk sizes and multiple window sizes.

        This ensures both positive and negative net_alloc_counts code paths are tested
        simultaneously across different layers. The rewind_len parameter verifies
        that the protected rewind tail is kept out of scratch ranges.

        Layer 0: window_size = 64 (2 blocks)
        Layer 1: window_size = 256 (8 blocks)

        Chunk 1: resize(256) -> 8 blocks.
          - Layer 0 needs 6 scratch blocks without rewind, or 5 with rewind_len=32.
          - Layer 1 (stale 0-0): needs 0 scratch blocks (net_alloc_counts = 8 > 0)

        Chunk 2: resize(352, 256) -> 11 blocks.
          - Layer 0 needs 1 scratch block without rewind, or 0 with rewind_len=32.
          - Layer 1 (stale 0-3): needs 0 scratch blocks. delta_scratch = 0. New normal = 3.
            net_alloc_counts = 3 > 0
        """
        tokens_per_block = 32
        gpu_quota = 32 << 20
        kv_buf_size = 8192

        self.cfg = KVCacheManagerConfig(
            tokens_per_block=tokens_per_block,
            cache_tiers=[GpuCacheTierConfig(quota=gpu_quota)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[
                        BufferConfig(role=DataRole("key"), size=kv_buf_size),
                        BufferConfig(role=DataRole("value"), size=kv_buf_size),
                    ],
                    sliding_window_size=64,
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[
                        BufferConfig(role=DataRole("key"), size=kv_buf_size),
                        BufferConfig(role=DataRole("value"), size=kv_buf_size),
                    ],
                    sliding_window_size=256,
                ),
            ],
            swa_scratch_reuse=SwaScratchReuseConfig(max_rewind_len=rewind_len),
        )
        self.engine = FakeEngine(self.cfg)
        self.manager = KVCacheManager(self.cfg)

        prompt1 = [self.next_token() for _ in range(256)]
        prompt2 = [self.next_token() for _ in range(96)]
        kv = self.manager.create_kv_cache(None, prompt1)

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            success = kv.resume(stream)
            self.assertTrue(success)

            # Chunk 1: resize to 256
            success = kv.resize(256)
            self.assertTrue(success)

            lg_id_0 = LayerGroupId(0)
            lg_id_1 = LayerGroupId(1)

            scratch_desc_0 = _scratch_desc(kv, lg_id_0)
            self.assertIsNotNone(scratch_desc_0)
            self.assertEqual(scratch_desc_0.range.beg, chunk1_scratch_range[0])
            self.assertEqual(scratch_desc_0.range.end, chunk1_scratch_range[1])
            self.assertEqual(
                len(scratch_desc_0.slot_ids),
                chunk1_scratch_range[1] - chunk1_scratch_range[0],
            )

            # Layer 1 should have 0 scratch blocks
            scratch_desc_1 = _scratch_desc(kv, lg_id_1)
            self.assertIsNone(scratch_desc_1)

            self.engine.execute([Step(kv, prompt1, [])], stream)
            kv.commit(prompt1)

            # Test suspend/resume between chunks
            kv.suspend()
            self.assertFalse(kv.has_scratch_slots)
            success = kv.resume(stream)
            self.assertTrue(success)
            self.assertFalse(kv.has_scratch_slots)
            # Chunk 2: resize to 352 with history_length=256.
            success = kv.resize(352, 256)
            self.assertTrue(success)

            scratch_desc_0 = _scratch_desc(kv, lg_id_0)
            if chunk2_scratch_range is None:
                self.assertIsNone(scratch_desc_0)
            else:
                self.assertIsNotNone(scratch_desc_0)
                self.assertEqual(scratch_desc_0.range.beg, chunk2_scratch_range[0])
                self.assertEqual(scratch_desc_0.range.end, chunk2_scratch_range[1])

            # Layer 1 should still have 0 scratch blocks
            scratch_desc_1 = _scratch_desc(kv, lg_id_1)
            self.assertIsNone(scratch_desc_1)

            self.engine.execute([Step(kv, prompt2, prompt1)], stream)
            kv.commit(prompt2)
            kv.stop_committing()

            # Final check: verify all history
            self.engine.execute([Step(kv, [], prompt1 + prompt2)], stream)

        s.take_finish_event().synchronize()
        kv.close()
        self.manager.clear_reusable_blocks()

    def test_reuse_across_prefill_turns_keeps_only_window_minus_one(self) -> None:
        """SWA scratch reuse preserves winSize-1 history tokens across prefill turns.

        Two prefill turns, window=64, tokens_per_block=32, scratch reuse ON,
        commit_min_snapshot OFF:

        Turn 1 commits a 127-token prompt (= 2*window - 1). With scratch reuse the
        out-of-window input blocks share scratch slots, so after the turn the only
        preserved KV data is the last winSize-1 = 63 tokens (blocks 2 and 3,
        positions 64..126). Blocks 0 and 1 (positions 0..63) keep no page.

        Turn 2's prompt shares those first 127 tokens. It must still reuse the whole
        127-token committed prefix: for reuse at token 127, the first input token
        (position 127) is itself in the window, so only winSize-1 = 63 history tokens
        are required, and those are exactly the preserved blocks 2 and 3. The
        out-of-window blocks 0 and 1 are not needed even though they hold no page.
        """
        tokens_per_block = 32
        window_size = 64
        self._prepare_scratch(
            num_layers=1,
            window_size=window_size,
            tokens_per_block=tokens_per_block,
            gpu_quota=64 << 20,
        )
        swa_lc_id = _introspection.swa_life_cycle_ids(self.manager)[0]

        prompt1 = [TokenId(i) for i in range(2 * window_size - 1)]  # 127 tokens
        prompt2 = [TokenId(i) for i in range(200)]  # first 127 tokens identical to prompt1

        # ---- Turn 1: prefill + commit 127 tokens with scratch reuse, then close. ----
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv1 = self.manager.create_kv_cache()
            self.assertTrue(kv1.resume(stream))
            # resize(capacity, history_length): scratch reuse forbids the capacity setter.
            self.assertTrue(kv1.resize(len(prompt1), 0))
            self.assertTrue(kv1.has_scratch_slots)
            self.engine.execute([Step(kv1, prompt1, [])], stream)
            kv1.commit(prompt1)
            self.assertEqual(kv1.num_committed_tokens, len(prompt1))
            kv1.close()  # close() -> stop_committing() commits the partial tail block.
        s.take_finish_event().synchronize()

        # Turn 1 kept KV data only for the last winSize-1 = 63 tokens (blocks 2 and 3).
        # match() is documented volatile, so read what we need and drop the reference before
        # mutating the tree again (holding live Block refs across a later clear would leave the
        # eviction accounting inconsistent).
        num_tokens1, pages1 = _introspection.reuse_match_pages(
            self.manager, ReuseScope(), prompt1, swa_lc_id
        )
        self.assertEqual(num_tokens1, len(prompt1))
        self.assertEqual(len(pages1), 4)
        has_page = [p is not None for p in pages1]
        self.assertEqual(
            has_page,
            [False, False, True, True],  # positions 0..63 out of window; 64..126 in window
        )

        # Turn 2 reuses the full 127-token committed prefix despite blocks 0,1 lacking pages.
        self.assertEqual(self.manager.probe_reuse(input_tokens=prompt2), len(prompt1))

        # ---- Turn 2: reuse, prefill the rest, and validate the reused KV data. ----
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv2 = self.manager.create_kv_cache(input_tokens=prompt2)
            num_reused = kv2.num_committed_tokens
            self.assertEqual(num_reused, len(prompt1))
            self.assertTrue(kv2.resume(stream))
            self.assertTrue(kv2.resize(len(prompt2), num_reused))
            history = list(prompt2[:num_reused])
            inp = list(prompt2[num_reused:])
            # engine.execute checks the reused history KV against expected values, so a
            # successful run proves the reused blocks 2,3 hold correct (not scratch) data.
            self.engine.execute([Step(kv2, inp, history)], stream)
            kv2.commit(inp)
            kv2.stop_committing()
            self.engine.execute([Step(kv2, [], list(prompt2))], stream)
            kv2.close()
        s.take_finish_event().synchronize()
        self.manager.clear_reusable_blocks()


class TestPartialCoverageReuse(TestKVCacheManagerV2):
    """Pages that cover fewer tokens than their block spans.

    A rewind endpoint (a partial trailing block, e.g. 16 tokens of a 32-token block) used
    to be destroyed when a longer sibling was created, or refused when it was created
    second. The covering block may not have a committable page for every life cycle at
    that boundary. For SWA, commit_min_snapshot releases out-of-window
    pages, while scratch reuse uses temporary shared storage that is not preserved as a
    per-block page. Moving the partial sibling's pages into the covering block keeps the
    endpoint reusable, with each page tagged by its recorded token count.
    """

    TOKENS_PER_BLOCK = 32
    WINDOW_SIZE = 16

    def prepare_partial(
        self,
        gpu_quota: int = 64 << 20,
        window_size: int | None = None,
        reuse_match_backoff: int = 0,
        event_manager=None,
        reuse_match_alignment: int = 1,
    ) -> None:
        kv_buf_size = 8192
        window_size = self.WINDOW_SIZE if window_size is None else window_size
        self.cfg = KVCacheManagerConfig(
            tokens_per_block=self.TOKENS_PER_BLOCK,
            cache_tiers=[GpuCacheTierConfig(quota=gpu_quota)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=kv_buf_size),
                        BufferConfig(role=Role.VALUE, size=kv_buf_size),
                    ],
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=kv_buf_size),
                        BufferConfig(role=Role.VALUE, size=kv_buf_size),
                    ],
                    sliding_window_size=window_size,
                ),
            ],
            enable_partial_reuse=True,
            commit_min_snapshot=True,
            reuse_match_backoff=reuse_match_backoff,
            reuse_match_alignment=reuse_match_alignment,
        )
        self.engine = FakeEngine(self.cfg)
        self.manager = KVCacheManager(self.cfg, event_manager=event_manager)

    @property
    def _full_attn_lc_id(self) -> int:
        swa = set(_introspection.swa_life_cycle_ids(self.manager))
        return next(
            lc_id
            for lc_id in _introspection.attention_life_cycle_ids(self.manager)
            if lc_id not in swa
        )

    @property
    def _swa_lc_id(self) -> int:
        return _introspection.swa_life_cycle_ids(self.manager)[0]

    def run_turn(
        self,
        prompt: list[TokenIdExt],
        refcheck: bool = False,
        *,
        initialize_full_attention: bool = False,
    ) -> int:
        """Reuse what we can, prefill the rest, commit, close. Returns the reused count.

        `refcheck` runs FakeEngine, which validates the reused history KV against the
        expected values for every layer group, so a clean run proves the reused pages hold
        real data rather than uninitialized memory. It requires `resize()` to declare the
        pre-prefill history length so that every block the engine writes is in the SWA
        window; without it the manager is told the final length up front and skips
        allocating out-of-window blocks -- which is exactly the situation that leaves a
        partial page behind, so the two cannot be combined in the same turn.
        `initialize_full_attention` writes only full-attention pages and keeps that
        partial SWA page, for a later reference-checked turn.
        """
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv_cache = self.manager.create_kv_cache(input_tokens=prompt)
            num_reused = kv_cache.num_committed_tokens
            self.assertTrue(kv_cache.resume(stream))
            self.assertTrue(kv_cache.resize(len(prompt), num_reused if refcheck else len(prompt)))
            history = list(prompt[:num_reused])
            inp = list(prompt[num_reused:])
            if refcheck:
                self.engine.execute([Step(kv_cache, inp, history)], stream)
            elif initialize_full_attention:
                full_attention = [
                    layer
                    for layer in self.cfg.layers
                    if isinstance(layer, AttentionLayerConfig) and layer.sliding_window_size is None
                ]
                engine = FakeEngine(replace(self.cfg, layers=full_attention))
                engine.execute([Step(kv_cache, inp, history)], stream)
            kv_cache.commit(inp)
            kv_cache.close()
        s.take_finish_event().synchronize()
        return num_reused

    def _tail_coverage(self, prompt: list[TokenIdExt], lc_id: int) -> int:
        """Recorded token count of `lc_id`'s page on the last block matching `prompt`.

        Zero when that block holds no page for the life cycle. This is the tree block
        holding the tail of `prompt` (block 2 in these tests).
        """
        _, pages = _introspection.reuse_match_pages(self.manager, ReuseScope(), prompt, lc_id, True)
        self.assertTrue(pages)
        page = pages[-1]
        if page is None:
            return 0
        self.assertIsNotNone(page[1])
        return cast(int, page[1])

    def _assert_page_unlinked(self, kv_cache: Any, ordinal: int) -> None:
        """Every attention page the sequence holds at `ordinal` must be off the tree.

        A page pushed out of its slot keeps no pointer to the block, so nothing
        dereferences that block once it dies.
        """
        for lc_id in _introspection.attention_life_cycle_ids(self.manager):
            self.assertIs(
                _introspection.committed_page_is_linked(kv_cache, ordinal, lc_id),
                False,
                f"page at ordinal {ordinal} lc {lc_id} still points at a block",
            )

    def test_replaced_page_does_not_outlive_its_block(self) -> None:
        """A page pushed out of a slot must not keep a pointer to a block that dies first.

        turn1 ends inside block 2 and stays open, holding the 8-token pages it committed.
        turn2 grows that block to 16 tokens and commits over them; turn3 replaces the
        block with a 32-token one and destroys it.
        """
        self.prepare_partial()
        tpb = self.TOKENS_PER_BLOCK
        prompt = [TokenId(i) for i in range(3 * tpb)]
        turn1, turn2 = prompt[: 2 * tpb + 8], prompt[: 2 * tpb + 16]

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            kv1 = self.manager.create_kv_cache(input_tokens=turn1)
            self.assertTrue(kv1.resume(stream))
            self.assertTrue(kv1.resize(len(turn1), len(turn1)))
            kv1.commit(turn1[kv1.num_committed_tokens :], is_end=True)
            # kv1 stays open, holding block 2's 8-token pages.

            kv2 = self.manager.create_kv_cache(input_tokens=turn2)
            self.assertEqual(kv2.num_committed_tokens, len(turn1))
            self.assertTrue(kv2.resume(stream))
            self.assertTrue(kv2.resize(len(turn2), len(turn2)))
            # Block 2 becomes a 16-token block that commits over kv1's 8-token pages,
            # pushing them out of the slot while kv1 still holds them.
            kv2.commit(turn2[kv2.num_committed_tokens :], is_end=True)
            kv2.close()

            try:
                # kv1's 8-token pages left the slot but kv1 still holds them.
                self._assert_page_unlinked(kv1, 2)

                # A 32-token block replaces the 16-token one, which is then destroyed.
                self.run_turn(prompt)
                self._assert_page_unlinked(kv1, 2)
            finally:
                # Must run even on failure: leaving a sequence open makes teardown abort
                # the process, which would bury the assertion message.
                # Dereferences CommittedPage::block for the surviving 8-token pages.
                kv1.close()
        s.take_finish_event().synchronize()

    def test_replaced_reused_page_does_not_outlive_its_block(self) -> None:
        """Same defect as above, reached through reuse rather than through commit.

        The holder matches the 8-token endpoint and holds the tree's pages. It must not
        resume: resume()'s deferred copy swaps a reused partial page for a private one and
        drops the holder.
        """
        self.prepare_partial()
        tpb = self.TOKENS_PER_BLOCK
        prompt = [TokenId(i) for i in range(3 * tpb)]
        short, mid = prompt[: 2 * tpb + 8], prompt[: 2 * tpb + 16]

        self.assertEqual(self.run_turn(short), 0)

        with TemporaryCudaStream([]) as s:
            holder = self.manager.create_kv_cache(input_tokens=short)
            self.assertEqual(holder.num_committed_tokens, len(short))

            # Block 2 grows to 16 tokens, adopting the 8-token pages and then committing
            # over them while `holder` still holds them.
            try:
                self.assertEqual(self.run_turn(mid), len(short))
                self._assert_page_unlinked(holder, 2)
                # A 32-token block replaces the 16-token one, which is then destroyed.
                self.assertEqual(self.run_turn(prompt), len(mid))
                self._assert_page_unlinked(holder, 2)
            finally:
                # Must run even on failure -- see the note in the sibling test.
                holder.close()
        s.take_finish_event().synchronize()

    def test_rewind_endpoint_survives_longer_sibling_created_after(self) -> None:
        events = KVCacheEventManager(max_kv_event_entries=128)
        self.prepare_partial(event_manager=events)
        base = [TokenId(i) for i in range(80)]
        extended = base + [TokenId(i) for i in range(1000, 1080)]
        rewind = base + [TokenId(2000)]

        self.assertEqual(self.run_turn(base, refcheck=True), 0)
        self.assertEqual(self.run_turn(extended), len(base))
        # The 16-token endpoint block is gone, but its SWA page moved into the full
        # 32-token sibling and still covers the first 16 tokens. Full coverage of
        # TOKENS_PER_BLOCK also proves the block now spans a whole block, since a page
        # never records more tokens than its block holds.
        self.assertEqual(self._tail_coverage(rewind, self._full_attn_lc_id), self.TOKENS_PER_BLOCK)
        self.assertEqual(
            self._tail_coverage(rewind, self._swa_lc_id), len(base) % self.TOKENS_PER_BLOCK
        )
        self.assertEqual(self.manager.probe_reuse(input_tokens=rewind), len(base))
        # The partial SWA page is stale at the longer endpoint and must not constrain
        # the full-attention lifecycle's reusable prefix.
        self.assertEqual(self.manager.probe_reuse(input_tokens=extended), len(extended))
        events.flush_iteration_events()
        events.get_latest_events(0)
        claimant = self.manager.create_kv_cache(
            input_tokens=rewind,
            expected_prompt_length=len(rewind),
            kv_cache_retention_config=KvCacheRetentionConfig(
                [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, 80)]
            ),
        )
        try:
            events.flush_iteration_events()
            updates = [
                event
                for event in events.get_latest_events(0)
                if isinstance(event.data, KVCacheUpdatedData)
            ]
            self.assertTrue(updates)
            self.assertEqual({event.layer_group_id for event in updates}, {self._full_attn_lc_id})
        finally:
            claimant.close()

        # Verify the salvaged partial SWA page holds real KV data.
        self.assertEqual(
            self.run_turn(base + [TokenId(3000 + i) for i in range(40)], refcheck=True),
            len(base),
        )

    def test_rewind_endpoint_attaches_to_longer_sibling_created_before(self) -> None:
        self.prepare_partial()
        base = [TokenId(i) for i in range(80)]
        extended = base + [TokenId(i) for i in range(1000, 1080)]
        rewind = base + [TokenId(2000)]

        self.assertEqual(self.run_turn(extended), 0)
        # Block 2 already spans 32 tokens, so the 80-token prompt cannot create its own
        # 16-token endpoint block; its partial pages are attached to the longer sibling.
        self.assertEqual(self.run_turn(base), 0)
        self.assertEqual(self.manager.probe_reuse(input_tokens=rewind), len(base))

    def test_exact_boundary_ignores_stale_last_block_partial_coverage(self) -> None:
        self.prepare_partial(window_size=1)
        base = [TokenId(i) for i in range(80)]
        boundary = base + [TokenId(i) for i in range(1000, 1016)]

        self.assertEqual(self.run_turn(base), 0)
        self.assertEqual(self.run_turn(boundary), len(base))

        self.assertEqual(
            self._tail_coverage(boundary, self._full_attn_lc_id), self.TOKENS_PER_BLOCK
        )
        self.assertEqual(self._tail_coverage(boundary, self._swa_lc_id), 16)
        # At the 96-token boundary the input token is the entire size-1 SWA window, so no
        # historical SWA block is active. The partial SWA page must not constrain the full
        # attention lifecycle's reusable prefix.
        self.assertEqual(self.manager.probe_reuse(input_tokens=boundary), len(boundary))

    def test_reuse_backoff_rechecks_swa_coverage_at_final_endpoint(self) -> None:
        self.prepare_partial(window_size=33, reuse_match_backoff=1)
        base = [TokenId(i) for i in range(48)]
        boundary = base + [TokenId(i) for i in range(1000, 1048)]

        self.assertEqual(self.run_turn(base, refcheck=True), 0)
        self.run_turn(boundary, initialize_full_attention=True)
        self.assertEqual(self._tail_coverage(base, self._swa_lc_id), 16)

        # Backing off from 96 to 95 makes block 1's partial SWA page active, but
        # it only covers 16 of the required 32 tokens. The maximal safe endpoint
        # is the previously committed 48-token prefix.
        self.assertEqual(self.manager.probe_reuse(input_tokens=boundary), len(base))
        self.assertEqual(self.run_turn(boundary, refcheck=True), len(base))

    def test_reuse_alignment_rechecks_swa_coverage_at_final_endpoint(self) -> None:
        self.prepare_partial(window_size=33, reuse_match_backoff=1, reuse_match_alignment=16)
        base = [TokenId(i) for i in range(48)]
        boundary = base + [TokenId(i) for i in range(1000, 1048)]

        self.assertEqual(self.run_turn(base, refcheck=True), 0)
        self.run_turn(boundary, initialize_full_attention=True)
        self.assertEqual(self._tail_coverage(base, self._swa_lc_id), 16)

        # Backing off from 96 and aligning to 80 needs block 1's partial SWA page,
        # which covers only 16 of 32 tokens, so the safe endpoint is the 48-token base.
        self.assertEqual(self.manager.probe_reuse(input_tokens=boundary), len(base))
        self.assertEqual(self.run_turn(boundary, refcheck=True), len(base))

    def test_page_coverage_only_grows(self) -> None:
        self.prepare_partial()
        base = [TokenId(i) for i in range(80)]
        longer_partial = base + [TokenId(i) for i in range(1000, 1008)]  # 88 tokens
        rewind = base + [TokenId(2000)]

        self.run_turn(base)
        self.assertEqual(self._tail_coverage(rewind, self._swa_lc_id), 16)

        self.run_turn(longer_partial)
        # A slot keeps only the widest page. The 24-token snapshot supersedes the 16-token
        # one, and it still covers the shorter rewind endpoint.
        self.assertEqual(self._tail_coverage(rewind, self._swa_lc_id), 24)
        self.assertEqual(self.manager.probe_reuse(input_tokens=rewind), len(base))
        self.assertEqual(
            self.manager.probe_reuse(input_tokens=longer_partial + [TokenId(2000)]),
            len(longer_partial),
        )

        # A later shorter snapshot cannot replace the wider page.
        self.assertEqual(self.run_turn(base), len(base))
        self.assertEqual(self._tail_coverage(rewind, self._swa_lc_id), 24)
        self.assertEqual(
            self.manager.probe_reuse(input_tokens=longer_partial + [TokenId(2000)]),
            len(longer_partial),
        )


class TestPoolRebalance(TestKVCacheManagerV2):
    """Drive the auto-tuner's pool rebalance end to end.

    Everything goes through the manager, covering
    need_adjustment -> adjust() -> adjust_cache_level -> shrink/expand_pool_group.
    """

    _TOKENS_PER_BLOCK = 32
    _PROMPT_LEN = 64
    _DECODE_LEN = 96

    def prepare_two_pool_groups(self, gpu_quota: int = 256 << 20, **rebalance_overrides) -> None:
        """Two attention life cycles with different slot sizes -> two pool groups.

        Pool groups are formed per distinct slot layout, so differing window
        sizes alone are not enough -- the buffer sizes have to differ too.

        ``rebalance_overrides`` forwards to ``PoolRebalanceConfig`` (e.g.
        ``min_sampled_kv_caches=...``) for tests that exercise non-default
        auto-tuner gating.
        """
        self.cfg = KVCacheManagerConfig(
            tokens_per_block=self._TOKENS_PER_BLOCK,
            cache_tiers=[GpuCacheTierConfig(quota=gpu_quota)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=8192),
                        BufferConfig(role=Role.VALUE, size=8192),
                    ],
                    sliding_window_size=128,
                    num_sink_tokens=0,
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=2048),
                        BufferConfig(role=Role.VALUE, size=2048),
                    ],
                    sliding_window_size=None,
                ),
            ],
            typical_step=BatchDesc(kv_caches=[KVCacheDesc(capacity=160, history_length=0)]),
            constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=160, history_length=0)])],
            pool_rebalance=PoolRebalanceConfig(**rebalance_overrides),
        )
        self.engine = FakeEngine(self.cfg)
        self.manager = KVCacheManager(self.cfg)

    def _gpu_ratios(self) -> list[float]:
        return list(_introspection.current_gpu_ratio(self.manager))

    def _run_sequence(
        self, prompt: list[TokenIdExt] | None = None, expect_reuse: bool = False
    ) -> list[TokenIdExt]:
        """Prefill + decode one sequence with reference checking; return its prompt.

        Passing a previously used prompt exercises block reuse, so the reference
        check reads back KV from blocks committed before the pool resize.
        """
        if prompt is None:
            prompt = [self.next_token() for _ in range(self._PROMPT_LEN)]
        kv_cache = self.manager.create_kv_cache(ReuseScope(), prompt)
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self.assertTrue(kv_cache.resume(stream))
            num_reused = kv_cache.num_committed_tokens
            if expect_reuse:
                self.assertGreater(
                    num_reused, 0, "replay reused no blocks; the KV check would be vacuous"
                )
            self.assertTrue(kv_cache.resize(round_up(len(prompt), self._TOKENS_PER_BLOCK)))
            capacity = kv_cache.capacity
            history = prompt[:num_reused]
            new_tokens = prompt[num_reused:]
            self.engine.execute([Step(kv_cache, new_tokens, history)], stream)
            if new_tokens:
                kv_cache.commit(new_tokens)
                history.extend(new_tokens)
            for _ in range(self._DECODE_LEN):
                if len(history) + 1 > capacity:
                    kv_cache.commit(history[kv_cache.history_length :])
                    self.assertTrue(
                        kv_cache.resize(round_up(len(history) + 1, self._TOKENS_PER_BLOCK))
                    )
                    capacity = kv_cache.capacity
                token = self.next_token()
                self.engine.execute([Step(kv_cache, [token], history)], stream)
                history.append(token)
            kv_cache.commit(history[kv_cache.history_length :])
            self.engine.execute([Step(kv_cache, [], history)], stream)
        s.take_finish_event().synchronize()
        kv_cache.close()
        return prompt

    def _slot_totals(self) -> list[int]:
        return [s.total for s in self.manager.get_storage_statistics(GPU_LEVEL)]

    def _clear_cooldown(self) -> None:
        """Push the last adjustment far enough back to clear the configured cooldown.

        A literal 0.0 is not enough: on a freshly booted host ``time.monotonic()``
        can be smaller than the configured cooldown, which would leave the gate shut.
        """
        cooldown = self.cfg.pool_rebalance.cooldown_secs
        _introspection.set_last_adjustment_time(self.manager, time.monotonic() - cooldown - 1.0)

    def _skew_target_ratio(self, skew: float = 2.0) -> None:
        """Perturb the target GPU ratio without touching the sample/cooldown gates."""
        current = self._gpu_ratios()
        skewed = [current[0] * skew] + current[1:]
        total = sum(skewed)
        _introspection.set_target_ratio_list_gpu(self.manager, [x / total for x in skewed])

    def test_custom_min_sampled_kv_caches_gates_adjustment(self) -> None:
        """A non-default min_sampled_kv_caches must move the sample-count gate."""
        self.prepare_two_pool_groups(min_sampled_kv_caches=5000)
        self._skew_target_ratio()
        self._clear_cooldown()

        # Above the default threshold (2000) but below this config's custom one.
        _introspection.set_num_sampled_kv_caches(self.manager, 2001)
        self.assertFalse(
            self.manager.need_adjustment,
            "need_adjustment fired below the configured min_sampled_kv_caches",
        )

        # Exactly at the threshold: the gate is ``<``, so this must pass.
        _introspection.set_num_sampled_kv_caches(self.manager, 5000)
        self.assertTrue(
            self.manager.need_adjustment,
            "need_adjustment did not fire once min_sampled_kv_caches was reached",
        )

    def test_custom_cooldown_secs_gates_adjustment(self) -> None:
        """A non-default cooldown_secs must move the cooldown gate."""
        self.prepare_two_pool_groups(cooldown_secs=10_000.0)
        self._skew_target_ratio()
        _introspection.set_num_sampled_kv_caches(self.manager, 2001)

        # Recent adjustment: still within this config's long custom cooldown.
        _introspection.set_last_adjustment_time(self.manager, time.monotonic())
        self.assertFalse(
            self.manager.need_adjustment,
            "need_adjustment fired inside the configured cooldown_secs",
        )

        # Long-past adjustment: clears even a long custom cooldown.
        self._clear_cooldown()
        self.assertTrue(
            self.manager.need_adjustment,
            "need_adjustment did not fire once cooldown_secs elapsed",
        )

    def _set_uniform_target_drift(self, drift: float) -> None:
        """Set every pool group's target so that target/current == ``drift`` exactly."""
        _introspection.set_target_ratio_list_gpu(
            self.manager, [c * drift for c in self._gpu_ratios()]
        )

    def test_custom_ratio_tolerance_gates_symmetrically(self) -> None:
        """A non-default ratio_tolerance gates deviations symmetrically on both sides."""
        # tolerance=2.0 -> relative drift must exceed 3x in either direction.
        self.prepare_two_pool_groups(ratio_tolerance=2.0)
        _introspection.set_num_sampled_kv_caches(self.manager, 2001)
        self._clear_cooldown()

        for drift, expected in ((2.0, False), (0.5, False), (4.0, True), (0.25, True)):
            with self.subTest(drift=drift):
                self._set_uniform_target_drift(drift)
                self.assertEqual(
                    self.manager.need_adjustment,
                    expected,
                    f"drift={drift}: expected need_adjustment={expected}",
                )

    def test_invalid_rebalance_settings_raise(self) -> None:
        """PoolRebalanceConfig must reject invalid values at construction.

        The checks live in PoolRebalanceConfig::validate() (C++), which the binding's
        constructor calls; std::invalid_argument surfaces as ValueError.
        """
        invalid_overrides = {
            "negative_min_sampled_kv_caches": dict(min_sampled_kv_caches=-1),
            "negative_cooldown_secs": dict(cooldown_secs=-1.0),
            "non_finite_cooldown_secs": dict(cooldown_secs=math.inf),
            "non_positive_target_ratio_update_interval": dict(target_ratio_update_interval=0),
            "ratio_tolerance_zero": dict(ratio_tolerance=0.0),
            "ratio_tolerance_negative": dict(ratio_tolerance=-0.25),
            "non_finite_ratio_tolerance": dict(ratio_tolerance=math.inf),
            "moving_average_decay_zero": dict(moving_average_decay=0.0),
            "moving_average_decay_one": dict(moving_average_decay=1.0),
            "non_finite_moving_average_decay": dict(moving_average_decay=math.nan),
        }
        for name, override in invalid_overrides.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    PoolRebalanceConfig(**override)

    def test_replace_preserves_pool_rebalance(self) -> None:
        """dataclasses.replace() on a config must carry pool_rebalance over.

        KVCacheManagerV2._build_cache_config rebuilds the config it just built with
        replace(config, layers=...), so anything replace() drops never reaches the
        manager. The C++ binding replaces the Python dataclass, so
        replace() is keyed on the __dataclass_fields__ spec advertised in
        tensorrt_llm/runtime/kv_cache_manager_v2/__init__.py: a field missing from
        that spec is silently reset to its constructor default.
        """
        layers = [
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=Role.KEY, size=1024)],
            ),
        ]
        # All exactly representable, so the round trip through the binding's float
        # ratio_tolerance and double fields compares equal.
        rebalance = PoolRebalanceConfig(
            min_sampled_kv_caches=7,
            cooldown_secs=3.5,
            target_ratio_update_interval=11,
            ratio_tolerance=0.5,
            moving_average_decay=0.5,
        )
        config = KVCacheManagerConfig(
            tokens_per_block=self._TOKENS_PER_BLOCK,
            cache_tiers=[GpuCacheTierConfig(quota=1 << 20)],
            layers=layers,
            pool_rebalance=rebalance,
        )

        rebuilt = replace(config, layers=layers)

        for field, expected in (
            ("min_sampled_kv_caches", 7),
            ("cooldown_secs", 3.5),
            ("target_ratio_update_interval", 11),
            ("ratio_tolerance", 0.5),
            ("moving_average_decay", 0.5),
        ):
            with self.subTest(field):
                self.assertEqual(
                    getattr(rebuilt.pool_rebalance, field),
                    expected,
                    f"replace() dropped pool_rebalance.{field}",
                )

    def _close_one_cache(self, capacity: int, *, dummy: bool, cache_id: int) -> None:
        """Create, size and close one KV cache, optionally marked as a dummy.

        Only the close matters here: it is where the auto-tuner samples
        capacity and history length.
        """
        prompt = [self.next_token() for _ in range(self._TOKENS_PER_BLOCK)]
        kv_cache = self.manager.create_kv_cache(ReuseScope(), prompt, id=cache_id)
        if dummy:
            self.manager.mark_stats_excluded(cache_id)
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self.assertTrue(kv_cache.resume(stream))
            self.assertTrue(kv_cache.resize(capacity, capacity - 1))
        s.take_finish_event().synchronize()
        kv_cache.close()

    def test_dummy_kv_caches_do_not_feed_the_tuner(self) -> None:
        """Stats-excluded caches must not move the target pool ratio.

        Warmup and CUDA-graph padding requests reserve capacity at the model's
        full declared context rather than at a realistic sequence length, and
        the tuner averages the *square* of capacity -- so a handful of them
        dominates the statistic outright and the pools get sized for sequences
        that never arrive. Those caches are already marked stats-excluded at
        creation; ``_KVCache.close`` has to honour that.
        """
        self.prepare_two_pool_groups()

        # Open the sample-count and cooldown gates but leave the target ratio
        # alone -- unlike force_rebalance_precondition, which also skews it.
        # need_adjustment is then driven purely by whether a close moved the
        # target away from the current ratio.
        _introspection.set_num_sampled_kv_caches(self.manager, 2001)
        self._clear_cooldown()
        self.assertFalse(
            self.manager.need_adjustment,
            "target should still equal the current ratio before any close",
        )

        big = 64 * self._TOKENS_PER_BLOCK
        self._close_one_cache(big, dummy=True, cache_id=1)
        self.assertFalse(
            self.manager.need_adjustment,
            "a stats-excluded cache moved the target ratio; dummy requests are "
            "feeding the auto-tuner",
        )

        # Control: the same close *without* the exclusion must move the target,
        # otherwise the assertion above passes for the wrong reason.
        self._close_one_cache(big, dummy=False, cache_id=2)
        self.assertTrue(
            self.manager.need_adjustment,
            "a real close of the same shape did not move the target either, so "
            "the check above is vacuous",
        )

    def test_kv_survives_adjust(self) -> None:
        """adjust() resizes pool groups and committed blocks still verify after migration."""
        self.prepare_two_pool_groups()
        before = self._gpu_ratios()
        self.assertEqual(len(before), 2, f"expected two pool groups, got {before}")

        prompt = self._run_sequence()
        slots_before = self._slot_totals()

        _introspection.force_rebalance_precondition(self.manager, skew=2.0)
        self.assertTrue(self.manager.need_adjustment)
        self.manager.adjust()

        after = self._gpu_ratios()
        self.assertEqual(len(after), len(before))
        self.assertGreater(
            after[0] / after[1],
            before[0] / before[1],
            f"adjust() did not skew the pool ratios: {before} -> {after}",
        )
        slots_after = self._slot_totals()
        self.assertGreater(slots_after[0], slots_before[0], f"{slots_before} -> {slots_after}")
        self.assertLess(slots_after[1], slots_before[1], f"{slots_before} -> {slots_after}")

        # Replay the same prompt: it reuses the committed blocks, and the fake
        # engine's reference check reads back the KV those blocks point at.
        self._run_sequence(prompt=prompt, expect_reuse=True)


class TestCachedTokensByTier(TestKVCacheManagerV2):
    @contextmanager
    def _tiered_prefix(self):
        """Three committed blocks of 4 tokens spread over the configured cache levels.

        Per-(block, life cycle) levels are (0,0), (1,0), (1,2), so a match of 11 tokens makes
        blocks 0 and 1 full reuses and block 2 a partial one, with the two attention life cycles
        disagreeing on where the pages sit. Yields (tokens, life_cycles).
        """
        self.prepare(16 << 20, 16 << 20, 16 << 20, 2, 16, 0, tokens_per_block=4)
        tokens = [TokenId(i) for i in range(12)]
        life_cycles = _introspection.attention_life_cycle_ids(self.manager)
        coverage = [4 if i in life_cycles else 0 for i in range(max(life_cycles) + 1)]
        blocks = []
        try:
            parent = None
            for ordinal, levels in enumerate(((0, 0), (1, 0), (1, 2))):
                block = _introspection.make_test_block(
                    self.manager, tokens[ordinal * 4 : (ordinal + 1) * 4], coverage, parent
                )
                blocks.append(block)
                for life_cycle, level in zip(life_cycles, levels):
                    if level:
                        _introspection.set_test_block_page_cache_level(
                            block, life_cycle, CacheLevel(level)
                        )
                parent = block
            yield tokens, life_cycles
        finally:
            # Put every page back on GPU before closing, so teardown does not trip over a block
            # whose pages were parked on a cold level.
            for block in blocks:
                for life_cycle in life_cycles:
                    _introspection.set_test_block_page_cache_level(block, life_cycle, CacheLevel(0))
            for block in reversed(blocks):
                _introspection.close_test_block(block)

    def test_residency_and_iteration_accounting(self) -> None:
        """Current residency, per-level reused blocks, and iteration token attribution."""
        with self._tiered_prefix() as (tokens, life_cycles):
            cache = self.manager.create_kv_cache(input_tokens=tokens[:11])
            try:
                # Levels 0/1/2 are gpu/host/disk in this fixture's configured tier list.
                self.assertEqual(list(cache.cached_tokens_by_level), [4, 4, 3])
                self.assertEqual(cache._get_last_cached_token_level(), 2)
                # Nothing is reported until the sequence's pending stats are committed.
                self.assertEqual(
                    list(self.manager.get_and_reset_iteration_cached_tokens_by_level()), []
                )

                cache.commit_pending_stats()
                self.assertEqual(
                    list(self.manager.get_and_reset_iteration_cached_tokens_by_level()), [4, 4, 3]
                )
                by_level = self.manager.get_and_reset_iteration_reused_blocks_by_level()
                self.assertEqual(list(by_level[life_cycles[0]].full), [1, 1, 0])
                self.assertEqual(list(by_level[life_cycles[0]].partial), [0, 1, 0])
                self.assertEqual(list(by_level[life_cycles[1]].full), [2, 0, 0])
                self.assertEqual(list(by_level[life_cycles[1]].partial), [0, 0, 1])

                # Draining resets both accumulators and re-committing does not re-report.
                self.assertEqual(self.manager.get_and_reset_iteration_reused_blocks_by_level(), {})
                cache.commit_pending_stats()
                self.assertEqual(
                    list(self.manager.get_and_reset_iteration_cached_tokens_by_level()), []
                )
            finally:
                cache.close()

    def test_drop_cached_token_attribution(self) -> None:
        """Full and partial-block attribution drops suppress only the targeted blocks."""
        with self._tiered_prefix() as (tokens, _):
            for name, prefix_len, drop_all, expected in (
                ("drop_all", 11, True, []),
                ("drop_partial_tail", 11, False, [4, 4, 0]),
                ("drop_partial_aligned", 8, False, [4, 4, 0]),
            ):
                with self.subTest(case=name):
                    cache = self.manager.create_kv_cache(input_tokens=tokens[:prefix_len])
                    try:
                        if drop_all:
                            cache.drop_cached_token_attribution()
                        else:
                            cache.drop_partial_block_cached_token_attribution()
                        cache.commit_pending_stats()
                        self.assertEqual(
                            list(self.manager.get_and_reset_iteration_cached_tokens_by_level()),
                            expected,
                        )
                    finally:
                        cache.close()


@pytest.mark.cpu_only
class TestDiskTierConfig(unittest.TestCase):
    """Verify DiskCacheTierConfig defaults and validation without a GPU."""

    def test_config_defaults_and_validation(self) -> None:
        config = DiskCacheTierConfig(quota=1 << 20, path="/tmp")
        self.assertEqual(config.num_io_threads, 0)
        self.assertFalse(config.keep_copy_after_restore)
        self.assertFalse(config.write_through)
        self.assertAlmostEqual(config.protected_copy_fraction, 1.0)
        self.assertFalse(config.direct_io)
        self.assertAlmostEqual(config.host_reserve_fraction, 0.0)
        self.assertEqual(config.max_pending_write_bytes, 8 << 30)
        self.assertFalse(config.unfenced_disk_io)
        config.validate()

        config.host_reserve_fraction = 0.1
        with self.assertRaises(ValueError):
            config.validate()
        config.num_io_threads = 4
        with self.assertRaises(ValueError):
            config.validate()
        config.unfenced_disk_io = True
        config.validate()
        config.max_pending_write_bytes = 0
        with self.assertRaises(ValueError):
            config.validate()
        config.max_pending_write_bytes = 8 << 30
        for bad in (-0.1, 1.0, 1.5, float("nan")):
            config.host_reserve_fraction = bad
            with self.assertRaises(ValueError):
                config.validate()
        config.host_reserve_fraction = 0.0
        for bad in (-0.1, 1.5, float("nan")):
            config.protected_copy_fraction = bad
            with self.assertRaises(ValueError):
                config.validate()
        config.protected_copy_fraction = 1.0

        with self.assertRaises(AssertionError):
            KVCacheManagerConfig(
                tokens_per_block=4,
                cache_tiers=[
                    GpuCacheTierConfig(quota=1 << 20),
                    DiskCacheTierConfig(quota=1 << 20, path="/tmp", unfenced_disk_io=True),
                    DiskCacheTierConfig(quota=1 << 20, path="/tmp", unfenced_disk_io=False),
                ],
                layers=[AttentionLayerConfig(0, [BufferConfig("key", 4096)])],
            )


@pytest.mark.cpu_only
class TestBlockKeyHashing(unittest.TestCase):
    """Verify blockchain keys are bit-identical to the per-token reference (no GPU needed)."""

    @staticmethod
    def _chain(block: "list[int | bytes]") -> bytes:
        """The single block key for one whole-sequence block, and its parent root key."""
        keys = list(sequence_to_blockchain_keys(max(len(block), 1), ReuseScope(), block))
        return keys[-1][1]

    @staticmethod
    def _root() -> bytes:
        return next(iter(sequence_to_blockchain_keys(1, ReuseScope(), [])))[1]

    @staticmethod
    def _ref_update(parent_key: bytes, block: "list[int | bytes]") -> bytes:
        h = hashlib.sha256()
        h.update(parent_key)
        for item in block:
            # Normal token ids are packed as 4 little-endian bytes (31-bit range),
            # matching the 4-byte TokenIdExt layout.
            h.update(item.to_bytes(4, "little") if type(item) is int else item)
        return h.digest()

    def test_block_key_int_block_matches_reference(self) -> None:
        rng = random.Random(123)
        parent_key = self._root()
        for n in (1, 7, 32, 33, 257):
            block = [rng.randint(0, (1 << 31) - 1) for _ in range(n)]
            self.assertEqual(
                self._chain(block),
                self._ref_update(parent_key, block),
                f"int block of length {n}",
            )

    def test_block_keys_chain_across_blocks(self) -> None:
        """Each block key hashes its parent's key, so block N depends on blocks 0..N-1."""
        rng = random.Random(4242)
        tokens_per_block = 32
        # Three whole blocks plus a short tail: the tail is chunked like any other block,
        # so it gets a key of its own.
        tokens = [rng.randint(0, (1 << 31) - 1) for _ in range(3 * tokens_per_block + 5)]

        keys = [
            key for _, key in sequence_to_blockchain_keys(tokens_per_block, ReuseScope(), tokens)
        ]
        self.assertEqual(keys[0], self._root())
        self.assertEqual(len(keys), 5)

        expected = self._root()
        for ordinal in range(4):
            block = tokens[ordinal * tokens_per_block : (ordinal + 1) * tokens_per_block]
            expected = self._ref_update(expected, block)
            self.assertEqual(keys[ordinal + 1], expected, f"block {ordinal}")

        # Chaining runs forward only: rewriting the tail must not disturb the keys of the
        # blocks before it, which is what makes a matched prefix reusable.
        tail_rewritten = tokens[:-1] + [tokens[-1] ^ 1]
        rewritten_keys = [
            key
            for _, key in sequence_to_blockchain_keys(
                tokens_per_block, ReuseScope(), tail_rewritten
            )
        ]
        self.assertEqual(rewritten_keys[:-1], keys[:-1])
        self.assertNotEqual(rewritten_keys[-1], keys[-1])

    def test_block_key_mixed_multimodal_block(self) -> None:
        block = [randbytes(32), 5, 6, randbytes(32)] + list(range(20))
        self.assertEqual(self._chain(block), self._ref_update(self._root(), block))

    def test_multimodal_digest_requires_sha256_length(self) -> None:
        for digest_size in (31, 33):
            with self.subTest(digest_size=digest_size), self.assertRaises(ValueError):
                gen_multimodal_cache_key_tokens(100, bytes(digest_size), 1)


class TestPoison(TestKVCacheManagerV2):
    """The refusal path taken once KVCM2 records a broken invariant.

    Poisoning is set directly rather than by provoking a real violation, so these exercise the
    refusal and recovery machinery without depending on a specific bug.

    Each test disposes of its manager itself: leaving one alive would keep the latch
    un-clearable, and every test after it would then be blamed for this test's poisoning.
    """

    def setUp(self) -> None:
        super().setUp()
        if not hasattr(_introspection, "poison_for_testing"):
            raise unittest.SkipTest("the poison latch is C++-backend only")

    def _discard_poisoned_manager(self) -> None:
        del self.manager
        gc.collect()
        self.assertEqual(num_live_managers(), 0)

    def test_poisoned_manager_rejects_api_calls(self) -> None:
        self.prepare(5619712, 0, 0, 8, None, 0)
        # Held open across the poisoning. Disposal is exempt in two ways, and an open cache is
        # what separates them: shutdown() must return rather than raise CorruptedError, and it
        # must skip its cleanup, whose _checkNoLivingKvCaches() this cache would otherwise trip.
        kv_cache = self.manager.create_kv_cache()
        _introspection.poison_for_testing("deliberate test poisoning")

        # The refusal names the original violation, not whatever inconsistency the refused call
        # would have tripped over.
        with self.assertRaisesRegex(CorruptedError, "deliberate test poisoning"):
            self.manager.create_kv_cache()

        # A caller that detects corruption still has to be able to tear the manager down.
        self.manager.shutdown()

        del kv_cache
        self._discard_poisoned_manager()
        self.assertIn("deliberate test poisoning", take_poison())

    def test_take_poison_only_clears_once_no_manager_is_alive(self) -> None:
        self.prepare(5619712, 0, 0, 8, None, 0)
        # Two managers, so that "every manager is gone" is distinguishable from "a manager is
        # gone": with only one, an implementation that cleared on any destruction would pass.
        second = KVCacheManager(self.cfg)
        _introspection.poison_for_testing("deliberate test poisoning")

        # A live manager skipped its own cleanup when it was poisoned, so clearing now would
        # resume work on structures known to be inconsistent. The reason is still reported.
        self.assertEqual(num_live_managers(), 2)
        self.assertIn("deliberate test poisoning", take_poison())
        self.assertIsNotNone(poison_reason())

        del second
        gc.collect()
        self.assertEqual(num_live_managers(), 1)
        self.assertIn("deliberate test poisoning", take_poison())
        self.assertIsNotNone(poison_reason())

        self._discard_poisoned_manager()

        self.assertIn("deliberate test poisoning", take_poison())
        self.assertIsNone(poison_reason())


# Disk-tier configurations with every SSD offload option on.
# The disk I/O pool is process-wide and starts at the first nonzero num_io_threads, so once one of these classes has
# run, later tests in the same process that set num_io_threads=0 also use the pool. Disk contents and results are the
# same either way; only the I/O path differs.
_ALL_DISK_OPTIONS = {"num_io_threads": 4, "keep_copy_after_restore": True, "write_through": True}


class TestNoBatchingDiskOptions(_NoBatchingWorkload):
    disk_tier_options = _ALL_DISK_OPTIONS
    test_cache_reuse_0 = getattr(TestNoBatching, "test_cache_reuse_0")
    test_sol_mem_utilization = TestNoBatching.test_sol_mem_utilization

    def _run_and_close(self, req: "TestNoBatching.Request") -> None:
        with TemporaryCudaStream([]) as s:
            assert req.kv_cache.resume(cast(CudaStream, s.handle))
            self._run_by_block(req)
            req.kv_cache.close()
        s.take_finish_event()

    def _run_by_block(self, req: "TestNoBatching.Request", block: int = 32) -> None:
        # run_request with refcheck, but decoding a block of tokens per engine step instead of one: the pages
        # committed, and the sliding-window pages released as the sequence grows, are the same, with far fewer
        # refchecked steps. These tests only need requests to commit pages and push them down the tiers.
        _, kv_cache, prompt, decode_len = req
        stream = kv_cache.cuda_stream
        num_reused = kv_cache.num_committed_tokens
        if not kv_cache.resize(round_up(len(prompt), block)):
            raise OutOfPagesError("Not enough pages in GPU memory")
        history = prompt[:num_reused]
        new_tokens = prompt[num_reused:]
        self.engine.execute([Step(kv_cache, new_tokens, history)], stream)
        if new_tokens:
            kv_cache.commit(new_tokens)
            history.extend(new_tokens)
        remaining = decode_len
        while remaining > 0:
            count = min(block - len(history) % block, remaining)
            kv_cache.commit(history[kv_cache.history_length :])
            if not kv_cache.resize(round_up(len(history) + count, block)):
                raise OutOfPagesError("Not enough pages in GPU memory")
            tokens = [self.next_token() for _ in range(count)]
            self.engine.execute([Step(kv_cache, tokens, history)], stream)
            history.extend(tokens)
            remaining -= count
        kv_cache.commit(history[kv_cache.history_length :])
        self.engine.execute([Step(kv_cache, [], history)], stream)

    def _assert_copies_balance(self, counters: dict) -> None:
        # With one disk tier every retained copy is created once and leaves through exactly one counter.
        self.assertEqual(
            counters["retained"],
            counters["created"] - counters["reused"] - counters["reclaimed"] - counters["dropped"],
            counters,
        )

    def test_disk_io_threads_alone_restore_correctly(self) -> None:
        # Async disk I/O alone: restores from disk move the page back (no retained copies) and pass refcheck.
        self.disk_tier_options = {"num_io_threads": 4}
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        self.assertTrue(_introspection.async_disk_io_enabled())
        seq_len = 32 * 22
        req_ids = itertools.count()
        first = self.new_request(next(req_ids), None, 256, seq_len - 256)
        self._run_and_close(first)
        for _ in range(7):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        prompt = first.kv_cache.committed_tokens[: seq_len // 2]
        reuse = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(reuse.kv_cache.num_committed_tokens, 0)
        self._run_and_close(reuse)
        counters = _introspection.disk_copy_counters(self.manager)
        self.assertEqual(counters["created"], 0)
        self.assertEqual(counters["retained"], 0)
        self.manager.clear_reusable_blocks()

    def test_retained_disk_copies_are_reused_and_reclaimed(self) -> None:
        # GPU and host each hold about one request, so later requests push committed pages GPU -> host -> disk.
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 22
        req_ids = itertools.count()
        first = self.new_request(next(req_ids), None, 256, seq_len - 256)
        self._run_and_close(first)
        for _ in range(7):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))

        filled = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(filled["write_through_pages"], 0)
        # Host -> disk evictions of written-through pages took their disk slot back instead of writing.
        self.assertGreater(filled["reused"], 0)
        self._assert_copies_balance(filled)
        host = self.manager.get_storage_statistics(CacheLevel(1))
        disk = self.manager.get_storage_statistics(CacheLevel(2))
        disk_resident = sum(stats.total - stats.free - stats.retained_copies for stats in disk)
        self.assertGreater(disk_resident, 0)
        self.assertEqual(sum(stats.evicted_blocks for stats in host), disk_resident)

        # Restore the first request's prefix from disk; refcheck verifies the restored KV.
        prompt = first.kv_cache.committed_tokens[: seq_len // 2]
        reuse = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(reuse.kv_cache.num_committed_tokens, 0)
        self._run_and_close(reuse)
        restored = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(restored["retained"], 0)
        # The disk tier reports its retained copies apart from evictable pages.
        disk = self.manager.get_storage_statistics(CacheLevel(2))
        self.assertEqual(sum(stats.retained_copies for stats in disk), restored["retained"])
        for stats in disk:
            self.assertEqual(stats.available, stats.free + stats.evictable + stats.retained_copies)
        # Restoring the prefix kept its disk copies: more copies were created than written through.
        self.assertGreater(
            restored["created"] - filled["created"],
            restored["write_through_pages"] - filled["write_through_pages"],
        )
        self._assert_copies_balance(restored)

        # Growing the disk tier keeps the retained copies.
        self.assertTrue(self.manager.resize(CacheLevel(2), 2 << 30))
        grown = _introspection.disk_copy_counters(self.manager)
        self.assertEqual(grown["retained"], restored["retained"])
        self.assertEqual(grown["reclaimed"], restored["reclaimed"])

        # Shrinking the disk tier drops its retained copies; the pages themselves stay valid.
        self.assertTrue(self.manager.resize(CacheLevel(2), 512 << 20))
        shrunk = _introspection.disk_copy_counters(self.manager)
        self.assertEqual(shrunk["retained"], 0)
        self._assert_copies_balance(shrunk)
        self.assertGreater(shrunk["reclaimed"], restored["reclaimed"])
        # Push the prefix off the GPU and host again, then restore it from disk; refcheck verifies the KV. Only a
        # restore from disk keeps a copy without writing one, so created copies exceed written-through pages.
        for _ in range(4):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        evicted = _introspection.disk_copy_counters(self.manager)
        again = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(again.kv_cache.num_committed_tokens, 0)
        self._run_and_close(again)
        reread = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(
            reread["created"] - evicted["created"],
            reread["write_through_pages"] - evicted["write_through_pages"],
        )
        self._assert_copies_balance(reread)
        self.manager.clear_reusable_blocks()

    def test_write_through_without_keep_copy(self) -> None:
        # Write-through alone: pages evicted GPU -> host are copied to disk early and their host -> disk eviction
        # reuses the copy, while a restore from disk still frees the disk slot (no keep-copy).
        self.disk_tier_options = {"num_io_threads": 4, "write_through": True}
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 22
        req_ids = itertools.count()
        first = self.new_request(next(req_ids), None, 256, seq_len - 256)
        self._run_and_close(first)
        for _ in range(7):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        filled = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(filled["write_through_pages"], 0)
        self.assertGreater(filled["reused"], 0)

        # Restore the first request's prefix from disk; refcheck verifies the restored KV.
        prompt = first.kv_cache.committed_tokens[: seq_len // 2]
        reuse = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(reuse.kv_cache.num_committed_tokens, 0)
        self._run_and_close(reuse)
        restored = _introspection.disk_copy_counters(self.manager)
        # Without keep_copy_after_restore, restoring from disk does not create kept copies.
        self.assertEqual(
            restored["created"] - filled["created"],
            restored["write_through_pages"] - filled["write_through_pages"],
        )
        self._assert_copies_balance(restored)
        self.manager.clear_reusable_blocks()

    def test_keep_copy_without_write_through(self) -> None:
        # Keep-copy alone: nothing is copied early, a restore from disk keeps the disk copy, and when the restored
        # page falls back to disk it takes that slot back instead of being written again.
        self.disk_tier_options = {"num_io_threads": 4, "keep_copy_after_restore": True}
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 22
        req_ids = itertools.count()
        first = self.new_request(next(req_ids), None, 256, seq_len - 256)
        self._run_and_close(first)
        for _ in range(7):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        filled = _introspection.disk_copy_counters(self.manager)
        self.assertEqual(filled["write_through_pages"], 0)
        self.assertEqual(filled["created"], 0)

        # Restore the first request's prefix from disk; refcheck verifies the restored KV.
        prompt = first.kv_cache.committed_tokens[: seq_len // 2]
        reuse = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(reuse.kv_cache.num_committed_tokens, 0)
        self._run_and_close(reuse)
        restored = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(restored["created"], 0)
        self.assertGreater(restored["retained"], 0)
        self._assert_copies_balance(restored)

        # Push the restored prefix back down: its host -> disk eviction reuses the kept copies.
        for _ in range(4):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        pushed = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(pushed["reused"], restored["reused"])
        self.assertEqual(pushed["write_through_pages"], 0)
        self._assert_copies_balance(pushed)

        # The copies that were taken back hold the right bytes: restore from them again.
        again = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(again.kv_cache.num_committed_tokens, 0)
        self._run_and_close(again)
        self.manager.clear_reusable_blocks()

    def test_full_disk_evicts_lru_pages_before_retained_copies(self) -> None:
        # The disk holds only a few requests, so it fills with pages whose only copy is on disk. Further
        # evictions must drop the least recently used of those before reclaiming any retained copy.
        self.prepare(32 << 20, 32 << 20, 96 << 20, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 22
        req_ids = itertools.count()
        last = None
        for _ in range(10):
            last = self.new_request(next(req_ids), None, 256, seq_len - 256)
            self._run_and_close(last)
        counters = _introspection.disk_copy_counters(self.manager)
        disk = self.manager.get_storage_statistics(CacheLevel(2))
        self.assertGreaterEqual(max(1 - stats.free / stats.total for stats in disk), 0.9)
        self.assertGreater(counters["write_through_pages"], 0)
        self.assertGreater(counters["reused"], 0)
        self.assertEqual(counters["reclaimed"], 0)

        # The most recent request's prefix is still cached and restores correctly (refcheck).
        prompt = last.kv_cache.committed_tokens[: seq_len // 2]
        reuse = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(reuse.kv_cache.num_committed_tokens, 0)
        self._run_and_close(reuse)
        self.manager.clear_reusable_blocks()

    def test_protected_copy_fraction_zero_releases_copies_first(self) -> None:
        # With no protected copy share, write-through makes no copy, and on a full disk the copies kept after a
        # restore are released before any page whose only copy is on disk.
        self.disk_tier_options = dict(_ALL_DISK_OPTIONS, protected_copy_fraction=0.0)
        self.prepare(32 << 20, 32 << 20, 96 << 20, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 22
        req_ids = itertools.count()
        requests = []
        for _ in range(10):
            requests.append(self.new_request(next(req_ids), None, 256, seq_len - 256))
            self._run_and_close(requests[-1])
        filled = _introspection.disk_copy_counters(self.manager)
        self.assertEqual(filled["write_through_pages"], 0)
        self.assertGreater(filled["write_through_skipped"], 0)
        # Without write-through copies the disk fills a little less than in the tests above, but it is still full
        # enough that the evictions below run short of free slots.
        disk = self.manager.get_storage_statistics(CacheLevel(2))
        self.assertGreaterEqual(max(1 - stats.free / stats.total for stats in disk), 0.85)

        # GPU and host each hold about the last request, so this one's prefix is restored from disk, which keeps
        # copies of it; refcheck verifies the KV.
        prompt = requests[-3].kv_cache.committed_tokens[: seq_len // 2]
        reuse = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(reuse.kv_cache.num_committed_tokens, 0)
        self._run_and_close(reuse)
        restored = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(restored["created"], filled["created"])

        # Later evictions into the full disk release those copies first.
        for _ in range(2):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        pushed = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(pushed["reclaimed"], restored["reclaimed"])
        self._assert_copies_balance(pushed)
        self.manager.clear_reusable_blocks()

    def test_eviction_takes_back_copy_whose_write_is_still_running(self) -> None:
        # Background writes are delayed, so write-through copies stay in flight. Pushing their pages from host to
        # disk takes those copies back and promotes their writes to required ones, which are not delayed. The delay
        # must outlast the time from a copy's write to its take-back, which spans several GPU synchronizations; other
        # work that queues behind a delayed write waits at most the delay. Restoring the prefix then checks the KV.
        self.disk_tier_options = {"num_io_threads": 4, "write_through": True}
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 22
        req_ids = itertools.count()
        first = self.new_request(next(req_ids), None, 256, seq_len - 256)
        self._run_and_close(first)
        _introspection.delay_background_disk_writes_for_testing(10.0)
        try:
            for _ in range(4):
                self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
                counters = _introspection.disk_copy_counters(self.manager)
                if counters["reused_pending"] > 0:
                    break
        finally:
            _introspection.delay_background_disk_writes_for_testing(0.0)
        self.assertGreater(counters["write_through_pages"], 0)
        self.assertGreater(counters["reused_pending"], 0)
        self.assertLessEqual(counters["reused_pending"], counters["reused"])
        self._assert_copies_balance(counters)

        prompt = first.kv_cache.committed_tokens[: seq_len // 2]
        reuse = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(reuse.kv_cache.num_committed_tokens, 0)
        self._run_and_close(reuse)
        self.manager.clear_reusable_blocks()

    def test_write_through_uses_only_free_disk_slots(self) -> None:
        # A write-through copy only saves a later write. On a full disk it must not evict pages whose only copy is
        # on disk to make room for itself.
        self.prepare(32 << 20, 256 << 20, 96 << 20, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 22
        req_ids = itertools.count()
        for _ in range(10):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        # Shrinking the host tier pushes its pages down, so the disk fills with pages it holds the only copy of.
        # Growing it back leaves room on the host, so later GPU -> host evictions go no further.
        self.assertTrue(self.manager.resize(CacheLevel(1), 32 << 20))
        self.assertTrue(self.manager.resize(CacheLevel(1), 256 << 20))
        free_before = sum(
            stats.free for stats in self.manager.get_storage_statistics(CacheLevel(2))
        )
        before = _introspection.disk_copy_counters(self.manager)

        for _ in range(4):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        after = _introspection.disk_copy_counters(self.manager)
        self.assertLessEqual(
            after["write_through_pages"] - before["write_through_pages"], free_before
        )
        self.assertGreater(
            after.get("write_through_skipped", 0), before.get("write_through_skipped", 0)
        )
        self.manager.clear_reusable_blocks()

    def test_partial_tail_decoded_after_restore_reads_back_correctly(self) -> None:
        # A request that stops committing keeps decoding into its partially committed tail page. Each suspend
        # pushes its pages to disk and each resume restores them; a disk copy of the tail made on an earlier trip
        # must not stand in for the tokens decoded since.
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        req_ids = itertools.count()
        prompt = [self.next_token() for _ in range(32 * 10 + 7)]
        cache = self.manager.create_kv_cache(None, prompt)
        try:
            with TemporaryCudaStream([]) as s:
                stream = cast(CudaStream, s.handle)
                self.assertTrue(cache.resume(stream))
                self.assertTrue(cache.resize(round_up(len(prompt) + 24, 32)))
                self.engine.execute([Step(cache, prompt, [])], stream)
                cache.commit(prompt)
                cache.stop_committing()
                history = list(prompt)
                for _ in range(3):
                    for _ in range(8):
                        token = self.next_token()
                        self.engine.execute([Step(cache, [token], history)], stream)
                        history.append(token)
                    cache.suspend()
                    # GPU and host each hold about one request, so these push the suspended pages to disk.
                    for _ in range(3):
                        self._run_and_close(
                            self.new_request(next(req_ids), None, 256, 32 * 22 - 256)
                        )
                    self.assertTrue(cache.resume(stream))
                    self.engine.execute([Step(cache, [], history)], stream)
            s.take_finish_event()
        finally:
            cache.close()
        self.manager.clear_reusable_blocks()

    def test_failed_write_through_copy_is_not_reused(self) -> None:
        # A disk copy whose write failed holds stale bytes. When its page later falls to disk it must be written
        # again rather than take the copy's slot back; restoring the prefix checks the KV.
        self.prepare(32 << 20, 32 << 20, 1 << 30, 36, 128, 1, kv_buf_size=32768)
        seq_len = 32 * 22
        req_ids = itertools.count()
        first = self.new_request(next(req_ids), None, 256, seq_len - 256)
        self._run_and_close(first)
        # The next request evicts the first one's pages GPU -> host, and write-through copies them to disk.
        # Fail those writes once, then let the disk recover.
        _introspection.inject_disk_write_failures_for_testing(1 << 30)
        try:
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        finally:
            _introspection.inject_disk_write_failures_for_testing(0)
        before = _introspection.disk_copy_counters(self.manager)
        # Push the first request's pages from host to disk.
        for _ in range(4):
            self._run_and_close(self.new_request(next(req_ids), None, 256, seq_len - 256))
        after = _introspection.disk_copy_counters(self.manager)
        self.assertGreater(after["reclaimed"], before["reclaimed"])

        prompt = first.kv_cache.committed_tokens[: seq_len // 2]
        reuse = self.Request(next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 32)
        self.assertGreater(reuse.kv_cache.num_committed_tokens, 0)
        self._run_and_close(reuse)
        self.manager.clear_reusable_blocks()

    def test_held_pages_take_kept_copy_slots_on_a_full_disk(self) -> None:
        self._held_pages_on_full_disk(sleep=False)

    def test_sleep_reclaims_kept_copy_slots_for_held_pages(self) -> None:
        self._held_pages_on_full_disk(sleep=True)

    def _held_pages_on_full_disk(self, *, sleep: bool) -> None:
        # Held pages of a suspended request and droppable pages whose disk copies are kept fall into a disk tier
        # filled with exactly those copies. A kept copy only saves a write, so the held pages must get its slot.
        self.disk_tier_options = {"num_io_threads": 4, "keep_copy_after_restore": True}
        self.prepare(8 << 20, 0, 2 << 20, 1, None, 0, kv_buf_size=8192)
        gpu_pages = self.manager.get_storage_statistics(CacheLevel(0))[0].total
        disk_pages = self.manager.get_storage_statistics(CacheLevel(1))[0].total
        self.assertGreaterEqual(gpu_pages, 2 * disk_pages)
        req_ids = itertools.count()

        def tokens(num_blocks: int) -> list:
            return [self.next_token() for _ in range(32 * num_blocks)]

        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            # A fills the disk tier once it is pushed down.
            first = self.new_request(next(req_ids), None, 32 * disk_pages, 0)
            self.assertTrue(first.kv_cache.resume(stream))
            self.run_request(first, 32, False)
            first.kv_cache.close()
            # An uncommitted request takes the whole GPU, pushing A to disk, and frees its pages on close.
            filler = self.manager.create_kv_cache(None, tokens(gpu_pages))
            self.assertTrue(filler.resume(stream))
            self.assertTrue(filler.resize(32 * gpu_pages))
            filler.close()
            # Restoring A keeps every disk slot as a copy of one of its pages.
            prompt = first.kv_cache.committed_tokens
            restored = self.Request(
                next(req_ids), self.manager.create_kv_cache(None, prompt), prompt, 0
            )
            self.assertTrue(restored.kv_cache.resume(stream))
            self.run_request(restored, 32, False)
            restored.kv_cache.close()
            self.assertEqual(
                _introspection.disk_copy_counters(self.manager)["retained"], disk_pages
            )
            # A suspended request holds as many GPU pages as the disk has.
            held_tokens = tokens(disk_pages)
            held = self.manager.create_kv_cache(None, held_tokens)
            self.assertTrue(held.resume(stream))
            self.assertTrue(held.resize(32 * disk_pages))
            try:
                if sleep:
                    # A retained copy contributes exactly one slot, even when its
                    # primary is also an evictable GPU page.
                    self.assertTrue(held.resize(32 * (disk_pages + 1)))
                    with self.assertRaises(OutOfPagesError):
                        self.manager.validate_memory_release()
                    self.assertTrue(held.resize(32 * disk_pages))
                    self.engine.execute([Step(held, held_tokens, [])], stream)
                held.suspend()
                if sleep:
                    before = _introspection.disk_copy_counters(self.manager)
                    self.assertEqual(before["retained"], disk_pages)
                    self.manager.validate_memory_release()
                    self.assertEqual(_introspection.disk_copy_counters(self.manager), before)
                    self.manager.release_gpu_memory()
                    self.manager.materialize_gpu_memory()
                else:
                    # Taking the whole GPU pushes A and the held pages to disk together.
                    last = self.manager.create_kv_cache(None, tokens(gpu_pages))
                    try:
                        self.assertTrue(last.resume(stream))
                        self.assertTrue(last.resize(32 * gpu_pages))
                    finally:
                        last.close()
                self.assertTrue(held.resume(stream))
                if sleep:
                    self.engine.execute([Step(held, [], held_tokens)], stream)
            finally:
                held.close()
        s.take_finish_event()
        self.manager.clear_reusable_blocks()


class TestResizeQuotaDiskOptions(TestResizeQuota):
    disk_tier_options = _ALL_DISK_OPTIONS


class TestDiskTierUnfencedAndErrors(TestKVCacheManagerV2):
    """Disk tier unfenced async reads, prefix probes, host reserve, stats, and fault injection."""

    HOST_LEVEL = CacheLevel(1)
    DISK_LEVEL = CacheLevel(2)
    TOKENS_PER_BLOCK = 4

    @contextmanager
    def _paused_disk_io(self, timeout_s: float = 10.0) -> Iterator[None]:
        timed_out = False

        def unpause_on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            _introspection.set_disk_io_paused_for_testing(False)

        watchdog = threading.Timer(timeout_s, unpause_on_timeout)
        watchdog.daemon = True
        _introspection.set_disk_io_paused_for_testing(True)
        watchdog.start()
        try:
            yield
        finally:
            watchdog.cancel()
            _introspection.set_disk_io_paused_for_testing(False)
            watchdog.join(timeout=1.0)
        self.assertFalse(timed_out, "paused disk I/O watchdog timed out")

    def _prepare_disk(self, **disk_options: object) -> None:
        self.disk_tier_options = {
            "num_io_threads": 4,
            "keep_copy_after_restore": True,
            "direct_io": True,
            "unfenced_disk_io": True,
            **disk_options,
        }
        self.prepare(
            8 << 20,
            8 << 20,
            64 << 20,
            2,
            None,
            0,
            tokens_per_block=self.TOKENS_PER_BLOCK,
            kv_buf_size=4096,
        )
        # Drain process-wide DiskIoPool counters accumulated by earlier tests.
        self.manager.get_and_reset_disk_io_stats()

    def _commit(self, stream: CudaStream, tokens: list[TokenIdExt]) -> None:
        kv_cache = self.manager.create_kv_cache()
        try:
            self.assertTrue(kv_cache.resume(stream))
            self.assertTrue(kv_cache.resize(len(tokens), len(tokens)))
            kv_cache.commit(tokens)
            kv_cache.stop_committing()
        finally:
            kv_cache.close()

    def _push_prefix_to_disk(self, stream: CudaStream, prompt: list[TokenIdExt]) -> None:
        """Commit ``prompt``, then commit unrelated sequences until its blocks live only on disk."""
        self._commit(stream, prompt)
        for _ in range(64):
            probe = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                counts, _ = _introspection.active_page_stats(probe)
                if (
                    counts[GPU_LEVEL] == 0
                    and counts[self.HOST_LEVEL] == 0
                    and counts[self.DISK_LEVEL] > 0
                ):
                    # Wait for fenced host->disk writes so later pause tests do not deadlock.
                    import torch

                    self.assertEqual(probe.poll_disk_reads(wait=True), DiskReadStatus.OK)
                    torch.cuda.synchronize()
                    return
            finally:
                probe.close()
            filler = [self.next_token() for _ in range(512 * self.TOKENS_PER_BLOCK)]
            self._commit(stream, filler)
        self.fail("the prefix never reached the disk tier")

    def test_async_prefetch_poll_disk_reads_and_has_disk_resident_prefix(self) -> None:
        self._prepare_disk()
        self.assertTrue(_introspection.async_disk_io_enabled())
        prompt = [self.next_token() for _ in range(64)]
        prompt_reuse = [self.next_token() for _ in range(64)]
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self._push_prefix_to_disk(stream, prompt)
            self._push_prefix_to_disk(stream, prompt_reuse)
            self.assertTrue(self.manager.has_disk_resident_prefix(input_tokens=prompt))
            reader = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                num_reused = reader.num_committed_tokens
                self.assertGreater(num_reused, 0)
                with self._paused_disk_io():
                    self.assertTrue(reader.prefetch(self.HOST_LEVEL))
                    self.assertEqual(reader.poll_disk_reads(), DiskReadStatus.PENDING)
                    self.assertTrue(self.manager.has_disk_resident_prefix(input_tokens=prompt))
                self.assertEqual(reader.poll_disk_reads(wait=True), DiskReadStatus.OK)
                self.assertFalse(self.manager.has_disk_resident_prefix(input_tokens=prompt))
                counts, _ = _introspection.active_page_stats(reader)
                self.assertEqual(counts[self.DISK_LEVEL], 0)
                self.assertTrue(reader.resume(stream))
                self.assertEqual(reader.num_committed_tokens, num_reused)
            finally:
                reader.close()

            self.assertTrue(self.manager.has_disk_resident_prefix(input_tokens=prompt_reuse))
            prefetch_cache, migrated = self.manager.start_prefetch_reuse(
                reuse_scope=ReuseScope(), input_tokens=prompt_reuse, target=self.HOST_LEVEL
            )
            self.assertIsNotNone(prefetch_cache)
            assert prefetch_cache is not None
            try:
                self.assertGreater(migrated, 0)
                self.assertEqual(prefetch_cache.poll_disk_reads(wait=True), DiskReadStatus.OK)
                self.assertFalse(self.manager.has_disk_resident_prefix(input_tokens=prompt_reuse))
            finally:
                prefetch_cache.close()
        s.take_finish_event().synchronize()
        stats = self.manager.get_and_reset_disk_io_stats()
        self.assertIsInstance(stats, DiskIoStats)
        total_write_bytes = stats.write_bytes
        total_read_bytes = stats.read_bytes
        total_read_ops = stats.read_ops
        total_write_ops = stats.write_ops
        total_errors = stats.read_errors + stats.write_errors
        total_failed_pages = stats.failed_pages
        deadline = time.monotonic() + 10.0
        while (stats.pending_write_bytes > 0 or stats.queue_depth > 0) and (
            time.monotonic() < deadline
        ):
            time.sleep(0.01)
            stats = self.manager.get_and_reset_disk_io_stats()
            total_write_bytes += stats.write_bytes
            total_read_bytes += stats.read_bytes
            total_read_ops += stats.read_ops
            total_write_ops += stats.write_ops
            total_errors += stats.read_errors + stats.write_errors
            total_failed_pages += stats.failed_pages
        self.assertEqual(stats.pending_write_bytes, 0)
        self.assertEqual(stats.queue_depth, 0)
        self.assertGreater(total_write_bytes, 0)
        self.assertGreater(total_read_bytes, 0)
        self.assertGreater(total_read_ops, 0)
        self.assertGreater(total_write_ops, 0)
        self.assertEqual(total_errors, 0)
        self.assertEqual(total_failed_pages, 0)
        drained = self.manager.get_and_reset_disk_io_stats()
        self.assertEqual(drained.read_bytes, 0)
        self.assertEqual(drained.write_bytes, 0)

    def test_failed_read_drops_blocks_from_reuse_and_records_errors(self) -> None:
        self._prepare_disk()
        self.assertEqual(self.manager.disk_failure_count, 0)
        prompt = [self.next_token() for _ in range(64)]
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self._push_prefix_to_disk(stream, prompt)
            _introspection.inject_disk_io_faults_for_testing(1 << 20, 0)
            try:
                reader = self.manager.create_kv_cache(input_tokens=prompt)
                try:
                    self.assertGreater(reader.num_committed_tokens, 0)
                    self.assertTrue(reader.prefetch(self.HOST_LEVEL))
                    self.assertEqual(reader.poll_disk_reads(wait=True), DiskReadStatus.FAILED)
                    with self.assertRaises(DiskIoError):
                        reader.resume(stream)
                    self.assertEqual(self.manager.disk_failure_count, 1)
                finally:
                    reader.close()
            finally:
                _introspection.inject_disk_io_faults_for_testing(0, 0)
            # Every matched block lived on disk and every read failed, leaving nothing reusable.
            fresh = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                self.assertEqual(fresh.num_committed_tokens, 0)
            finally:
                fresh.close()
        s.take_finish_event()
        stats = self.manager.get_and_reset_disk_io_stats()
        self.assertGreater(stats.failed_pages, 0)
        self.assertGreater(stats.read_errors, 0)

    def test_has_disk_resident_prefix_vswa_and_ssm(self) -> None:
        disk_path = next(
            p for p in ("/workspace/", "/tmp/nvidia-mps/", "/tmp") if os.path.exists(p)
        )
        self.manager = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=self.TOKENS_PER_BLOCK,
                cache_tiers=[
                    GpuCacheTierConfig(quota=8 << 20),
                    HostCacheTierConfig(quota=8 << 20),
                    DiskCacheTierConfig(
                        quota=64 << 20,
                        path=disk_path,
                        num_io_threads=4,
                        unfenced_disk_io=True,
                    ),
                ],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(0),
                        buffers=[BufferConfig("key", 4096), BufferConfig("value", 4096)],
                        sliding_window_size=4,
                        num_sink_tokens=4,
                    ),
                    SsmLayerConfig(
                        layer_id=LayerId(1),
                        buffers=[BufferConfig("ssm_state", 4096)],
                    ),
                ],
                commit_min_snapshot=True,
            )
        )
        attn_lc = int(self.manager.get_layer_group_id(LayerId(0)))
        ssm_lc = int(self.manager.get_layer_group_id(LayerId(1)))
        num_lc = max(attn_lc, ssm_lc) + 1
        prompt = [self.next_token() for _ in range(16)]
        blocks = []
        populated: list[tuple[Any, int]] = []
        try:
            parent = None
            for ordinal in range(4):
                coverage = [0] * num_lc
                coverage[attn_lc] = self.TOKENS_PER_BLOCK
                if ordinal in (1, 3):
                    coverage[ssm_lc] = self.TOKENS_PER_BLOCK
                block = _introspection.make_test_block(
                    self.manager,
                    prompt[ordinal * self.TOKENS_PER_BLOCK : (ordinal + 1) * self.TOKENS_PER_BLOCK],
                    coverage,
                    parent,
                )
                blocks.append(block)
                populated.append((block, attn_lc))
                if ordinal in (1, 3):
                    populated.append((block, ssm_lc))
                parent = block

            self.assertEqual(self.manager.probe_reuse(ReuseScope(), prompt), 16)
            self.assertFalse(self.manager.has_disk_resident_prefix(input_tokens=prompt))

            cases = [
                (0, attn_lc, True),
                (1, attn_lc, False),
                (2, attn_lc, False),
                (3, attn_lc, True),
                (1, ssm_lc, False),
                (3, ssm_lc, True),
            ]
            for ordinal, lc, expected in cases:
                _introspection.set_test_block_page_cache_level(blocks[ordinal], lc, self.DISK_LEVEL)
                try:
                    self.assertEqual(
                        self.manager.has_disk_resident_prefix(input_tokens=prompt),
                        expected,
                    )
                finally:
                    _introspection.set_test_block_page_cache_level(blocks[ordinal], lc, GPU_LEVEL)

            self.assertFalse(self.manager.has_disk_resident_prefix(input_tokens=prompt))
        finally:
            for block, lc in populated:
                _introspection.set_test_block_page_cache_level(block, lc, GPU_LEVEL)
            for block in reversed(blocks):
                _introspection.close_test_block(block)

    def test_maintain_host_reserve_evicts_to_disk_and_keeps_reuse_intact(self) -> None:
        reserve_fraction = 0.25
        self._prepare_disk(host_reserve_fraction=reserve_fraction)
        prompt = [self.next_token() for _ in range(64)]
        with TemporaryCudaStream([]) as s:
            stream = cast(CudaStream, s.handle)
            self._commit(stream, prompt)
            for _ in range(32):
                host_stats = self.manager.get_storage_statistics(self.HOST_LEVEL)
                if any(
                    stat.free < math.ceil(stat.total * reserve_fraction) and stat.evictable > 0
                    for stat in host_stats
                ):
                    break
                filler = [self.next_token() for _ in range(256 * self.TOKENS_PER_BLOCK)]
                self._commit(stream, filler)
            moved = self.manager.maintain_host_reserve()
            self.assertGreater(moved, 0)
            # Drain reserve writes and reap deferred host slots so each host pool meets its reserve.
            deadline = time.monotonic() + 10.0
            total_reserve_evicted = 0
            while time.monotonic() < deadline:
                stats_step = self.manager.get_and_reset_disk_io_stats()
                total_reserve_evicted += stats_step.reserve_evicted_pages
                if stats_step.pending_write_bytes == 0 and stats_step.queue_depth == 0:
                    extra_moved = self.manager.maintain_host_reserve()
                    moved += extra_moved
                    stats_after = self.manager.get_and_reset_disk_io_stats()
                    total_reserve_evicted += stats_after.reserve_evicted_pages
                    host_ready = all(
                        stat.free >= math.ceil(stat.total * reserve_fraction)
                        for stat in self.manager.get_storage_statistics(self.HOST_LEVEL)
                    )
                    if (
                        extra_moved == 0
                        and stats_after.pending_write_bytes == 0
                        and stats_after.queue_depth == 0
                        and host_ready
                    ):
                        break
                time.sleep(0.01)
            for stat in self.manager.get_storage_statistics(self.HOST_LEVEL):
                self.assertGreaterEqual(stat.free, math.ceil(stat.total * reserve_fraction))
            probe = self.manager.create_kv_cache(input_tokens=prompt)
            try:
                self.assertGreater(probe.num_committed_tokens, 0)
                self.assertEqual(probe.poll_disk_reads(wait=True), DiskReadStatus.OK)
            finally:
                probe.close()
        s.take_finish_event()
        stats = self.manager.get_and_reset_disk_io_stats()
        total_reserve_evicted += stats.reserve_evicted_pages
        self.assertGreaterEqual(total_reserve_evicted, moved)


@pytest.mark.no_xdist
class TestTeardownWithoutCudaContext(TestKVCacheManagerV2):
    """Finalization on a thread that has no CUDA context must not poison the process.

    A manager or cache that was never shut down is freed by whichever thread drops its last
    reference, and a thread that never touched CUDA has no current context. Teardown then has to
    make the manager's own context current: otherwise its driver calls fail with
    CUDA_ERROR_INVALID_CONTEXT, and since a destructor can only report that through the
    process-wide latch, every later manager in the process would raise CorruptedError.

    Each test here leaves no manager alive, so a failure is blamed on it rather than on the test
    that happens to run next. Where the teardown releases device memory, the test also checks
    that the memory came back: a teardown that could not push the context leaks instead of
    poisoning, and would otherwise pass unnoticed. That check reads device-wide free memory,
    which other processes on the GPU change, so the class is marked no_xdist.
    """

    #: A teardown that deadlocks cannot be killed; failing here beats hanging the shard.
    JOIN_TIMEOUT_S = 120
    #: Device memory that may stay behind after a teardown (stream and event pools, driver
    #: bookkeeping); far below the 64 MiB pool a leaked manager would keep.
    FREE_MEMORY_SLACK = 4 << 20
    #: What the teardown has to give back for the memory check to mean anything.
    MIN_HELD_MEMORY = 16 << 20

    def setUp(self) -> None:
        super().setUp()
        if not hasattr(_introspection, "poison_for_testing"):
            raise unittest.SkipTest("the poison latch is C++-backend only")
        # A host tier as well, so the teardown also unregisters host memory.
        self.cfg = create_config(32, 64 << 20, 16 << 20, 0, 2, None, 0)
        # Outlives every cache opened here: a cache stays resumed on it until it is closed.
        self.stream_holder = CachedCudaStream()
        self.stream = cast(CudaStream, self.stream_holder.handle)

    def tearDown(self) -> None:
        super().tearDown()
        del self.stream_holder

    def _drop_without_cuda_context(self, holder: list[object]) -> None:
        """Drops everything in holder on a fresh thread, which has no current CUDA context."""
        errors: list[BaseException] = []

        def drop() -> None:
            try:
                holder.clear()
                gc.collect()
            except BaseException as error:  # noqa: BLE001 - re-raised on the test thread
                errors.append(error)

        thread = threading.Thread(target=drop, name="no-cuda-context")
        thread.start()
        thread.join(self.JOIN_TIMEOUT_S)
        self.assertFalse(thread.is_alive(), f"teardown did not finish in {self.JOIN_TIMEOUT_S}s")
        if errors:
            raise errors[0]

    @staticmethod
    def _device_free_memory() -> int:
        import cuda.bindings.runtime as cudart

        err, free, _total = cudart.cudaMemGetInfo()
        assert int(err) == int(cudart.cudaError_t.cudaSuccess)
        return free

    def _assert_memory_returned(self, free_before: int, free_while_held: int) -> None:
        """The device memory the teardown had to release is free again."""
        held = free_before - free_while_held
        self.assertGreaterEqual(held, self.MIN_HELD_MEMORY, "the check would be vacuous")
        free_after = self._device_free_memory()
        self.assertGreaterEqual(free_after, free_before - self.FREE_MEMORY_SLACK, f"{held} B held")

    def _open_cache(
        self, manager: KVCacheManager, tokens: list[TokenIdExt] | None = None
    ) -> _KVCache:
        """A resumed cache holding committed pages, so a teardown has pages to release."""
        if tokens is None:
            tokens = [self.next_token() for _ in range(64)]
        cache = manager.create_kv_cache(input_tokens=tokens)
        self.assertTrue(cache.resume(self.stream))
        self.assertTrue(cache.resize(len(tokens)))
        cache.commit(tokens[cache.num_committed_tokens :])
        return cache

    def _exercise(self, manager: KVCacheManager) -> None:
        """Runs a request through the manager, so the teardown has events and pages to release."""
        self._open_cache(manager).close()

    def _plan_drop(
        self, manager: KVCacheManager, num_tokens: int = 64
    ) -> tuple[PlannedDropHandle, list[TokenIdExt]]:
        """A live plan over a closed cache's committed blocks, as the executor keeps them.

        Also returns the cache's tokens: the plan has been applied once they stop matching.
        Full-attention blocks are never planned, so only a sliding-window manager yields a plan
        that drops anything.
        """
        tokens = [self.next_token() for _ in range(num_tokens)]
        cache = self._open_cache(manager, tokens)
        cache.stop_committing()
        handle = cache.plan_committed_block_drop()
        cache.close()
        assert handle is not None
        return handle, tokens

    def _assert_process_still_usable(self) -> None:
        self.assertIsNone(poison_reason())
        self.assertEqual(num_live_managers(), 0)
        fresh = KVCacheManager(self.cfg)
        try:
            self._exercise(fresh)
        finally:
            fresh.shutdown()
        self.assertIsNone(poison_reason())

    def test_manager_finalized_without_cuda_context_does_not_poison(self) -> None:
        free_before = self._device_free_memory()
        holder: list[object] = [KVCacheManager(self.cfg)]
        self._exercise(cast(KVCacheManager, holder[0]))
        free_while_held = self._device_free_memory()

        self._drop_without_cuda_context(holder)
        self._assert_process_still_usable()
        self._assert_memory_returned(free_before, free_while_held)

    def test_open_cache_and_manager_finalized_together_without_cuda_context(self) -> None:
        """The cache's own finalization closes it, which records its finish event."""
        free_before = self._device_free_memory()
        manager = KVCacheManager(self.cfg)
        holder: list[object] = [manager, self._open_cache(manager)]
        del manager
        free_while_held = self._device_free_memory()

        self._drop_without_cuda_context(holder)
        self._assert_process_still_usable()
        self._assert_memory_returned(free_before, free_while_held)

    def test_cache_finalized_without_cuda_context_leaves_the_manager_usable(self) -> None:
        self.manager = KVCacheManager(self.cfg)
        holder: list[object] = [self._open_cache(self.manager)]

        self._drop_without_cuda_context(holder)
        self.assertIsNone(poison_reason())
        self._exercise(self.manager)
        self.manager.shutdown()
        del self.manager
        gc.collect()
        self._assert_process_still_usable()

    def test_planned_drop_handle_finalized_without_cuda_context_applies_the_plan(self) -> None:
        """Dropping the handle is how the plan is applied; it may free a page's last owner."""
        # A window of one block: the plan covers the cache's whole single block.
        tokens_per_block = 32
        self.manager = KVCacheManager(
            create_config(tokens_per_block, 64 << 20, 16 << 20, 0, 2, tokens_per_block, 0)
        )
        handle, planned_tokens = self._plan_drop(self.manager, num_tokens=tokens_per_block)
        holder: list[object] = [handle]
        del handle
        # Planning alone keeps the block reusable; applying the plan is what drops it.
        self.assertGreater(self.manager.probe_reuse(input_tokens=planned_tokens), 0)

        self._drop_without_cuda_context(holder)
        self.assertIsNone(poison_reason())
        self.assertEqual(self.manager.probe_reuse(input_tokens=planned_tokens), 0)
        # The manager still plans drops and serves requests.
        self._plan_drop(self.manager)[0].drop()
        self._exercise(self.manager)
        self.manager.shutdown()
        del self.manager
        gc.collect()
        self._assert_process_still_usable()

    def test_batch_and_manager_finalized_together_without_cuda_context(self) -> None:
        """~Batch frees its device and pinned buffers itself, inside its context scope."""

        def new_batch(manager: KVCacheManager) -> Batch:
            # Large enough that a Batch left behind shows above FREE_MEMORY_SLACK on its own.
            return Batch(
                manager, self.stream, index_tables=[], max_batch_size=512, max_blocks_per_seq=8192
            )

        # The first Batch in a process loads the sparse-copy kernels, whose module memory
        # (about 68 MiB) the process keeps; measure from the second one.
        warm_up = KVCacheManager(self.cfg)
        new_batch(warm_up)
        warm_up.shutdown()
        del warm_up
        gc.collect()

        free_before = self._device_free_memory()
        manager = KVCacheManager(self.cfg)
        free_with_manager = self._device_free_memory()
        batch = new_batch(manager)
        holder: list[object] = [batch, manager]
        del batch, manager
        free_while_held = self._device_free_memory()
        self.assertGreaterEqual(
            free_with_manager - free_while_held,
            2 * self.FREE_MEMORY_SLACK,
            "the Batch holds too little device memory for a leak of it to be seen",
        )

        self._drop_without_cuda_context(holder)
        self._assert_process_still_usable()
        self._assert_memory_returned(free_before, free_while_held)

    def test_shut_down_manager_finalized_without_cuda_context_is_a_no_op(self) -> None:
        """After shutdown() the destructor has nothing to release, on any thread."""
        free_before = self._device_free_memory()
        manager = KVCacheManager(self.cfg)
        self._exercise(manager)
        manager.shutdown()
        manager.shutdown()  # idempotent
        self.assertGreaterEqual(
            self._device_free_memory(), free_before - self.FREE_MEMORY_SLACK, "shutdown() leaked"
        )
        holder: list[object] = [manager]
        del manager

        self._drop_without_cuda_context(holder)
        self._assert_process_still_usable()


if __name__ == "__main__":
    unittest.main()
