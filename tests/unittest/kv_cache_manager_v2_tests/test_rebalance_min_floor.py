# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pool rebalancing keeps one max_seq_len request schedulable (KVCacheManager.raise_hot_min_slots).

The construction constraints only floor each pool group at one fresh warmup chunk. A tuner target
can then shrink a group below one long request, and the V2 scheduler deadlocks once a request
needs more than the group holds. ``raise_hot_min_slots`` raises the floors to the batch it is given,
capped at the current slot counts. KVCacheManagerV2._raise_rebalance_floors gives it one request at its
last prefill chunk (one beam) and then at its last decode step (the configured beam width); the
tests here use the first -- max_seq_len blocks for full attention, window + chunk for a sliding
window. Checked here for VMM rebalancing (adjust()): a target that starves
a group stops at the raised floor, and without the raise it goes below it.

Run (the repo root must be first on PYTHONPATH, or a stale installed wheel is imported):
    PYTHONPATH=$REPO_ROOT python test_rebalance_min_floor.py -v
"""

import importlib
import math
import unittest

import torch

from tensorrt_llm.runtime import kv_cache_manager_v2 as kvm

intro = importlib.import_module(kvm.__name__ + "._introspection")

TPB = 32
WINDOW = 1024
CHUNK = 2048  # max_num_tokens
MAX_SEQ_LEN = 8192
MAX_UTIL = 0.95
KV_BYTES = (
    64 << 10
)  # per block per K or V per layer (VMM resizes in 2 MiB granules: keep them a few slots)
NUM_LAYERS = 6  # layer 5 full attention, layers 0-4 sliding window (Gemma-3 pattern)
FULL_LAYER, SWA_LAYER = 5, 0
QUOTA = 256 << 20
HOST_QUOTA = 8 << 20  # far too small for the pages a starved full-attention group evicts

# One request at its last prefill chunk: the first of the two requests the executor passes after
# clamping max_seq_len (without its one block of margin; the second is its last decode step).
FULL_NEED = MAX_SEQ_LEN // TPB  # 256 blocks
SWA_NEED = (WINDOW + CHUNK) // TPB  # 96 blocks (aligned chunk boundary)


def _floor_request(max_seq_len: int = MAX_SEQ_LEN, beam_width: int = 1) -> kvm.BatchDesc:
    return kvm.BatchDesc(
        [
            kvm.KVCacheDesc(
                capacity=max_seq_len,
                history_length=max(0, max_seq_len - CHUNK),
                beam_width=beam_width,
            )
        ]
    )


class _Manager:
    def __init__(
        self, pool_rebalance: kvm.PoolRebalanceConfig | None = None, host_quota: int = 0
    ) -> None:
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
            cache_tiers=[kvm.GpuCacheTierConfig(quota=QUOTA)]
            + ([kvm.HostCacheTierConfig(quota=host_quota)] if host_quota else []),
            layers=layers,
            max_util_for_resume=MAX_UTIL,
            # The executor's warmup constraint: one fresh context chunk.
            constraints=[kvm.BatchDesc([kvm.KVCacheDesc(capacity=CHUNK, history_length=0)])],
            pool_rebalance=pool_rebalance or kvm.PoolRebalanceConfig(),
        )
        self.mgr = kvm.KVCacheManager(config)
        pg_of_lc = list(self.mgr.get_life_cycle_pool_group_indices())
        self.full_pg = pg_of_lc[self.mgr.get_layer_group_id(FULL_LAYER)]
        self.swa_pg = pg_of_lc[self.mgr.get_layer_group_id(SWA_LAYER)]
        assert self.full_pg != self.swa_pg

    def hold(self, num_tokens: int) -> object:
        """A suspended cache holding `num_tokens` tokens of pages in every pool group."""
        stream = torch.cuda.current_stream().cuda_stream
        cache = self.mgr.create_kv_cache()
        assert cache.resume(stream)
        assert cache.resize(num_tokens)
        cache.suspend()
        torch.cuda.synchronize()
        return cache

    def slots(self) -> dict[int, int]:
        return {d.pool_group_index: d.num_slots for d in self.mgr.pool_group_descs}

    def set_starving_target(self, pg: int) -> None:
        """Set a target that gives `pg` almost nothing, with the sample gate and cooldown passed."""
        target = [0.999] * len(self.slots())
        target[pg] = 0.001
        total = sum(target)
        intro.set_num_sampled_kv_caches(self.mgr, 1 << 20)
        intro.set_last_adjustment_time(self.mgr, 0.0)
        intro.set_target_ratio_list_gpu(self.mgr, [t / total for t in target])

    def starve(self, pg: int) -> None:
        """Force a rebalance to a target that gives `pg` almost nothing."""
        self.set_starving_target(pg)
        self.mgr.adjust()
        torch.cuda.synchronize()


class RebalanceMinFloorTest(unittest.TestCase):
    def test_floor_values(self) -> None:
        m = _Manager()
        before = m.slots()
        floors = m.mgr.raise_hot_min_slots(_floor_request())
        self.assertEqual(floors[m.full_pg], min(math.ceil(FULL_NEED / MAX_UTIL), before[m.full_pg]))
        # Window + chunk, plus at most one block for a chunk boundary inside a block.
        self.assertGreaterEqual(floors[m.swa_pg], math.ceil(SWA_NEED / MAX_UTIL))
        self.assertLessEqual(floors[m.swa_pg], math.ceil((SWA_NEED + 1) / MAX_UTIL))
        self.assertEqual(m.slots(), before, "raising the floors must not move anything")

    def test_capped_at_current_and_never_lowered(self) -> None:
        m = _Manager()
        before = m.slots()
        floors = m.mgr.raise_hot_min_slots(_floor_request(1 << 20))  # far beyond the pool
        self.assertEqual(floors[m.full_pg], before[m.full_pg])
        lower = m.mgr.raise_hot_min_slots(_floor_request(4 * CHUNK))
        self.assertEqual(lower, floors, "floors must never drop")

    def test_vmm_rebalance_respects_floor(self) -> None:
        for pg_name in ("full_pg", "swa_pg"):
            with self.subTest(starved=pg_name):
                # Control: without the raise, the starving target goes below one request.
                control = _Manager()
                pg = getattr(control, pg_name)
                need = FULL_NEED if pg_name == "full_pg" else SWA_NEED
                control.starve(pg)
                self.assertLess(
                    control.slots()[pg], need, "control should shrink below one request"
                )

                m = _Manager()
                floors = m.mgr.raise_hot_min_slots(_floor_request())
                m.starve(pg)
                self.assertGreaterEqual(m.slots()[pg], floors[pg])
                self.assertGreaterEqual(m.slots()[pg], need)

    def test_unreachable_target_is_attempted_once_per_recompute(self) -> None:
        """One adjust() per target, even when the pools cannot reach it.

        The raised floor stops the starving target here, so the split stays outside the tolerance
        after adjust(). need_adjustment must still be false until the target is recomputed or set
        again, with the sample gate and cooldown passed; otherwise the executor calls adjust() on
        every check (cooldown_secs 0) until the target moves.
        """
        m = _Manager()
        m.mgr.raise_hot_min_slots(_floor_request())
        m.set_starving_target(m.full_pg)
        self.assertTrue(m.mgr.need_adjustment)
        m.mgr.adjust()
        torch.cuda.synchronize()
        reached = m.slots()
        intro.set_last_adjustment_time(m.mgr, 0.0)
        self.assertFalse(m.mgr.need_adjustment, "an unreachable target must not be retried")
        # Setting the target again (as a recompute does) allows exactly one more attempt.
        m.set_starving_target(m.full_pg)
        self.assertTrue(m.mgr.need_adjustment)
        m.mgr.adjust()
        torch.cuda.synchronize()
        self.assertEqual(m.slots(), reached, "the floor still stops the target")
        intro.set_last_adjustment_time(m.mgr, 0.0)
        self.assertFalse(m.mgr.need_adjustment)

    def test_beam_width_raises_the_floor(self) -> None:
        """Every beam needs its own copy of the blocks past the shared prefix."""
        one = _Manager().mgr.raise_hot_min_slots(_floor_request(beam_width=1))
        two = _Manager().mgr.raise_hot_min_slots(_floor_request(beam_width=2))
        self.assertTrue(all(b >= a for a, b in zip(one, two)))
        self.assertNotEqual(list(one), list(two))

    def test_adjust_that_throws_is_not_retried(self) -> None:
        """An adjust() that raises still uses up this target's one attempt.

        A shrink that has to evict pages a suspended cache holds, with too little room in the host
        tier for them, raises OutOfPagesError. The executor only logs it, so need_adjustment must
        stay false until the target is recomputed, or every check repeats the full rebalance pause.
        The host tier makes the shrink fail in eviction, after prepareForShrink, in every build:
        with the GPU as the only tier it fails at the persistent-page check first, which raises a
        RuntimeError instead when TLLM_DEBUG_MODE=1.
        """
        m = _Manager(host_quota=HOST_QUOTA)
        cache = m.hold(MAX_SEQ_LEN)
        try:
            m.set_starving_target(m.full_pg)
            self.assertTrue(m.mgr.need_adjustment)
            with self.assertRaises(kvm.OutOfPagesError):
                m.mgr.adjust()
            torch.cuda.synchronize()
            intro.set_last_adjustment_time(m.mgr, 0.0)
            self.assertFalse(m.mgr.need_adjustment, "a failed attempt must not be retried")
            m.set_starving_target(m.full_pg)  # a recompute allows one more attempt
            self.assertTrue(m.mgr.need_adjustment)
        finally:
            cache.close()

    def test_target_recompute_rearms_need_adjustment(self) -> None:
        """A target recompute re-arms need_adjustment after an unreachable target.

        tryUpdateTargetRatios bumps the target generation, which allows the next adjust().
        """
        m = _Manager(
            kvm.PoolRebalanceConfig(
                min_sampled_kv_caches=1,
                cooldown_secs=0.0,
                target_ratio_update_interval=1,
                moving_average_decay=0.5,
                ratio_tolerance=0.05,
            )
        )
        m.mgr.raise_hot_min_slots(_floor_request())
        m.starve(m.full_pg)  # the floor stops it: the split stays off the target
        self.assertFalse(m.mgr.need_adjustment)
        # One sampled cache closes; with an update interval of one, the target is recomputed
        # from it: a max_seq_len request past its window, which needs far more full-attention
        # blocks than the starved split has.
        stream = torch.cuda.current_stream().cuda_stream
        cache = m.mgr.create_kv_cache()
        self.assertTrue(cache.resume(stream))
        self.assertTrue(cache.resize(MAX_SEQ_LEN, MAX_SEQ_LEN - CHUNK))
        torch.cuda.synchronize()
        cache.close()
        self.assertTrue(m.mgr.need_adjustment, "a recomputed target must re-arm adjust()")


if __name__ == "__main__":
    unittest.main()
