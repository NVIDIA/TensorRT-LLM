# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for KVCacheManagerV2 rank-aware auto host tier sizing.

The auto-provisioned host tier is computed per rank but drawn from a
node-level memory budget, so it must be divided by the number of ranks
co-located on the same physical node to avoid host OOM.

The per-rank computation reads rank-local host state, so co-scheduled ranks
can arrive at divergent quotas; ``TestSyncHostTierQuota`` covers the
cross-rank ``allreduce(MIN)`` that reconciles them to the fleet minimum.
"""

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _compute_auto_host_tier_quota,
    _sync_host_tier_quota,
)
from tensorrt_llm.bindings.BuildInfo import ENABLE_MULTI_DEVICE

pytestmark = pytest.mark.cpu_only

GiB = 1 << 30


class TestComputeAutoHostTierQuota:
    def test_single_rank_uses_device_quota_when_memory_is_ample(self):
        # 1 rank, 440 GiB available: cap = 220 GiB > quota -> quota wins.
        assert (
            _compute_auto_host_tier_quota(
                quota=173 * GiB,
                local_ranks=1,
                mem_available=float(440 * GiB),
                memlock_limit=float("inf"),
            )
            == 173 * GiB
        )

    def test_colocated_ranks_divide_node_memory_budget(self):
        # 4 co-located ranks, 440 GiB available: each gets 440/4*0.5 = 55 GiB
        # instead of the full device quota (4 x 173 GiB would exceed node RAM).
        assert _compute_auto_host_tier_quota(
            quota=173 * GiB,
            local_ranks=4,
            mem_available=float(440 * GiB),
            memlock_limit=float("inf"),
        ) == int(440 * GiB / 4 * 0.5)

    def test_aggregate_across_ranks_stays_within_available_memory(self):
        local_ranks = 4
        mem_available = float(440 * GiB)
        per_rank = _compute_auto_host_tier_quota(
            quota=173 * GiB,
            local_ranks=local_ranks,
            mem_available=mem_available,
            memlock_limit=float("inf"),
        )
        assert per_rank * local_ranks <= mem_available

    def test_integrated_gpu_charges_device_quota_against_budget(self):
        # GB10 / DGX Spark. Host and device are one 119.69 GiB
        # unified pool, so SC_AVPHYS_PAGES counts bytes the device quota is
        # about to take. Without the charge the tier was sized 93.58/2 =
        # 46.79 GiB on top of an 81.68 GiB device quota -- 128.5 GiB requested
        # from a 119.69 GiB pool -- and the worker was OOM-killed.
        quota = 81 * GiB
        mem_available = float(93 * GiB)
        host_quota = _compute_auto_host_tier_quota(
            quota=quota,
            local_ranks=1,
            mem_available=mem_available,
            memlock_limit=float("inf"),
            shares_device_memory=True,
        )
        assert host_quota == int((93 - 81) * GiB / 1 * 0.5)
        # The invariant that actually matters on shared memory: both tiers
        # together must fit the one pool.
        assert quota + host_quota <= mem_available

    def test_integrated_gpu_without_headroom_provisions_no_tier(self):
        # The device quota consumes the whole budget. Returning `quota` here
        # (the non-integrated fallback) would ask for 2x the pool and get the
        # process SIGKILLed, so the tier must be dropped instead.
        assert (
            _compute_auto_host_tier_quota(
                quota=95 * GiB,
                local_ranks=1,
                mem_available=float(93 * GiB),
                memlock_limit=float("inf"),
                shares_device_memory=True,
            )
            == 0
        )

    def test_memlock_limit_caps_quota(self):
        assert _compute_auto_host_tier_quota(
            quota=173 * GiB,
            local_ranks=1,
            mem_available=float("inf"),
            memlock_limit=float(10 * GiB),
        ) == int(10 * GiB * 0.8)

    def test_unknown_limits_fall_back_to_device_quota(self):
        assert (
            _compute_auto_host_tier_quota(
                quota=173 * GiB,
                local_ranks=8,
                mem_available=float("inf"),
                memlock_limit=float("inf"),
            )
            == 173 * GiB
        )

    @pytest.mark.parametrize("memlock_limit", [0.0, float(1)])
    def test_non_positive_result_falls_back_to_device_quota(self, memlock_limit):
        # RLIMIT_MEMLOCK of 0 (common in restricted containers) would yield a
        # zero quota; a zero host tier would deadlock the MAX_UTILIZATION
        # scheduler's suspend/resume path, so fall back to the device quota.
        assert (
            _compute_auto_host_tier_quota(
                quota=173 * GiB,
                local_ranks=4,
                mem_available=float(440 * GiB),
                memlock_limit=memlock_limit,
            )
            == 173 * GiB
        )

    @pytest.mark.parametrize("memlock_limit", [0.0, float(1)])
    def test_offloaded_history_without_headroom_provisions_no_tier(self, memlock_limit):
        # Sparse KV cache offload has already pinned what the limits left, so the
        # device quota would pin past them; the manager decides what to do
        # without a tier instead.
        assert (
            _compute_auto_host_tier_quota(
                quota=173 * GiB,
                local_ranks=4,
                mem_available=float(440 * GiB),
                memlock_limit=memlock_limit,
                pins_offloaded_history=True,
            )
            == 0
        )

    def test_result_is_always_positive(self):
        # Exhausted node memory reading must not produce a non-positive tier.
        assert (
            _compute_auto_host_tier_quota(
                quota=173 * GiB,
                local_ranks=4,
                mem_available=0.0,
                memlock_limit=float("inf"),
            )
            > 0
        )


def _host_tier_sync_worker(per_rank_mem_gib):
    """Run on every MPI rank by the MpiPoolSession harness below.

    Each rank simulates reading a different amount of available host memory
    (as ``os.sysconf("SC_AVPHYS_PAGES")`` would differ across co-scheduled
    ranks), computes its own auto host-tier quota, then runs the real
    cross-rank sync. Returns this rank's pre- and post-sync quota so the parent
    process can assert on convergence.
    """
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        _compute_auto_host_tier_quota,
        _sync_host_tier_quota,
    )
    from tensorrt_llm._utils import mpi_rank, mpi_world_size
    from tensorrt_llm.mapping import Mapping

    rank = mpi_rank()
    world_size = mpi_world_size()

    # A large device quota so the (rank-local) available-memory budget is the
    # binding constraint, producing a different local quota on each rank.
    local_quota = _compute_auto_host_tier_quota(
        quota=1024 * GiB,
        local_ranks=1,
        mem_available=float(per_rank_mem_gib[rank] * GiB),
        memlock_limit=float("inf"),
    )
    mapping = Mapping(world_size=world_size, rank=rank, tp_size=world_size)
    synced_quota = _sync_host_tier_quota(local_quota, mapping)
    return {"rank": rank, "local_quota": local_quota, "synced_quota": synced_quota}


class TestSyncHostTierQuota:
    def test_single_rank_is_a_noop(self):
        # world_size == 1 must not touch the collective layer (no MPI needed);
        # the local quota is returned unchanged.
        class _FakeMapping:
            world_size = 1

        quota = 173 * GiB
        assert _sync_host_tier_quota(quota, _FakeMapping()) == quota

    @pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device (MPI) build required")
    def test_multi_rank_syncs_to_fleet_min(self):
        """Every rank must end up with the same host-tier quota after the sync.

        Regression guard for the hang fixed in PR #17380 (TRTLLM-15179): when
        co-scheduled ranks auto-compute divergent host quotas, per-rank
        MAX_UTILIZATION schedulers disagree about which suspended requests can
        resume and wedge collectives on non-attention-DP TP. The
        ``allreduce(MIN)`` in ``_sync_host_tier_quota`` makes the
        most-constrained rank set the fleet value.
        """
        from tensorrt_llm.executor.mpi_session import MpiPoolSession

        world_size = 2
        # rank 0 sees ~440 GiB available (-> 220 GiB local quota), rank 1 sees
        # ~880 GiB (-> 440 GiB). rank 0 is the most-constrained rank.
        per_rank_mem_gib = [440, 880]

        session = MpiPoolSession(n_workers=world_size)
        try:
            results = session.submit_sync(_host_tier_sync_worker, per_rank_mem_gib)
        finally:
            session.shutdown()

        results = sorted(results, key=lambda r: r["rank"])
        local_quotas = [r["local_quota"] for r in results]
        synced_quotas = [r["synced_quota"] for r in results]

        # Pre-sync the ranks genuinely disagreed (else the test proves nothing).
        assert local_quotas[0] != local_quotas[1], local_quotas
        # Post-sync every rank agrees...
        assert len(set(synced_quotas)) == 1, synced_quotas
        # ...on the global MIN (the most-constrained rank sets the fleet value).
        assert synced_quotas[0] == min(local_quotas)
        assert synced_quotas[0] == local_quotas[0]


class TestDiskWriteBehindHostBudget:
    """Bidirectional T9 host-memory budget coordination between write-behind and auto host sizing."""

    def test_uncommitted_write_behind_counts_once_and_excludes_resident_and_inactive(
        self, monkeypatch
    ):
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        # Active positive process cap 4 GiB with 1 GiB already resident -> 3 GiB uncommitted.
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 2, 1 * GiB))
        assert kv2._uncommitted_disk_write_behind_bytes() == 3 * GiB

        # Fully resident staging pool -> 0 uncommitted (already reflected in OS mem_available).
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 4 * GiB))
        assert kv2._uncommitted_disk_write_behind_bytes() == 0

        # No active positive instances after teardown -> 0 uncommitted even though cap stays sticky.
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 0, 0))
        assert kv2._uncommitted_disk_write_behind_bytes() == 0

    def test_positive_after_auto_host_checks_existing_uncommitted_and_multi_rank(self, monkeypatch):
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        class _FakeMapping:
            world_size = 1

        class _FakeImpl:
            def __init__(self, committed: int):
                self.committed = committed

            def committed_bytes(self, cache_level: int) -> int:
                assert cache_level == kv2.CACHE_LEVEL1
                return self.committed

        class _DummyManager:
            def __init__(self, committed: int):
                self.impl = _FakeImpl(committed)

        dummy_auto = _DummyManager(committed=2 * GiB)
        # Host tier committed bytes must come from HostSlotPool backing, NOT live_slab_bytes().
        monkeypatch.setattr(kv2, "live_slab_bytes", lambda: 0)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _mapping: kv2.HostMemoryLimits(
                local_ranks=2, mem_available=float(40 * GiB), memlock_limit=float("inf")
            ),
        )

        # Register an existing live auto-host manager with 12 GiB quota (2 GiB committed -> 10 GiB uncommitted).
        kv2._register_live_host_tier_quota(dummy_auto, 12 * GiB)
        try:
            assert kv2._uncommitted_live_host_tier_bytes() == 10 * GiB

            # When Manager 1's 12 GiB host tier is fully committed (even if slab metadata is tiny),
            # uncommitted bytes drop to 0 so Manager 2 is not double-charged against OS mem_available.
            dummy_auto.impl.committed = 12 * GiB
            assert kv2._uncommitted_live_host_tier_bytes() == 0
            assert (
                kv2._check_disk_write_behind_host_budget(4 * GiB, 8 * GiB, 0, _FakeMapping())
                == 4 * GiB
            )
            dummy_auto.impl.committed = 2 * GiB

            # 2 local ranks x (10 GiB existing + 8 GiB new host + 4 GiB write-behind) = 44 GiB > 40 GiB -> reject.
            with pytest.raises(ValueError, match="exceeds available host memory"):
                kv2._check_disk_write_behind_host_budget(4 * GiB, 8 * GiB, 0, _FakeMapping())

            # 2 local ranks x (10 GiB existing + 4 GiB new host + 4 GiB write-behind) = 36 GiB <= 40 GiB -> ok.
            assert (
                kv2._check_disk_write_behind_host_budget(4 * GiB, 4 * GiB, 0, _FakeMapping())
                == 4 * GiB
            )
        finally:
            kv2._unregister_live_host_tier_quota(dummy_auto)

        # Once the auto manager shuts down, the full 40 GiB is available again.
        assert kv2._uncommitted_live_host_tier_bytes() == 0
        assert (
            kv2._check_disk_write_behind_host_budget(4 * GiB, 8 * GiB, 0, _FakeMapping()) == 4 * GiB
        )

    def test_exhausted_process_reservations_do_not_fall_back_to_device_quota(self):
        # Discrete GPU (32 GiB quota) with 8 GiB available and 8 GiB already reserved by
        # live write-behind / another host tier leaves 0 headroom: must return 0 rather than
        # falling back to the 32 GiB device quota during creation or expansion.
        assert (
            _compute_auto_host_tier_quota(
                32 * GiB,
                local_ranks=1,
                mem_available=0.0,
                memlock_limit=float("inf"),
                shares_device_memory=False,
                pins_offloaded_history=False,
                has_process_reservations=True,
            )
            == 0
        )

        # When mem_available still has positive post-reservation headroom (e.g. 12 GiB -> 6 GiB share)
        # but RLIMIT_MEMLOCK=0 yields 0, fallback stays capped at the 6 GiB post-reservation headroom.
        assert (
            _compute_auto_host_tier_quota(
                32 * GiB,
                local_ranks=1,
                mem_available=float(12 * GiB),
                memlock_limit=0.0,
                shares_device_memory=False,
                pins_offloaded_history=False,
                has_process_reservations=True,
            )
            == 6 * GiB
        )

    def test_positive_conflict_uses_locked_process_cap_and_integrated_charges_gpu(
        self, monkeypatch
    ):
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        class _FakeMapping:
            world_size = 1

        # Existing process cap locked at 4 GiB (1 GiB resident). Requesting 16 GiB must check against
        # locked 4 GiB (3 GiB uncommitted), not 16 GiB or 20 GiB.
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 1 * GiB))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _mapping: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(10 * GiB), memlock_limit=float("inf")
            ),
        )
        assert (
            kv2._check_disk_write_behind_host_budget(16 * GiB, 6 * GiB, 0, _FakeMapping())
            == 4 * GiB
        )

        # On integrated GPUs, gpu_quota shares the same physical pool and must be charged too.
        with pytest.raises(ValueError, match="exceeds available host memory"):
            kv2._check_disk_write_behind_host_budget(
                16 * GiB,
                6 * GiB,
                0,
                _FakeMapping(),
                gpu_quota=2 * GiB,
                shares_device_memory=True,
            )

    def test_host_budget_snapshot_and_multi_rank_heterogeneous_coordination(self, monkeypatch):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        # Production snapshot API is preferred over testing stats and excludes transient bytes.
        monkeypatch.setattr(
            kv2._introspection,
            "disk_write_behind_host_budget_snapshot",
            lambda: {
                "process_capacity_bytes": 4 * GiB,
                "active_positive_instances": 1,
                "resident_bytes": 1 * GiB,
            },
            raising=False,
        )
        assert kv2._disk_write_behind_snapshot() == (4 * GiB, 1, 1 * GiB)
        assert kv2._uncommitted_disk_write_behind_bytes() == 3 * GiB

        # Multi-rank same-host asymmetric demands + positive/zero heterogeneous write-behind
        # must all participate symmetrically in the collective and sum exact per-rank demands.
        tls = threading.local()

        def _run_case(ranks, free_by_host, should_reject, *, donor=0):
            n = len(ranks)
            vals = [None] * n
            barrier = threading.Barrier(n, timeout=2.0)

            def _worker(i):
                host, host_gib, wb_gib = ranks[i]
                tls.host = host
                tls.free = free_by_host[host] * GiB
                tls.local = sum(1 for r in ranks if r[0] == host)
                tls.cap = wb_gib * GiB

                def _comm(val):
                    vals[i] = val
                    barrier.wait()
                    snap = list(vals)
                    barrier.wait()
                    return snap

                tls.allgather = _comm
                tls.allreduce = lambda v, op=None: max(_comm(v))
                try:
                    kv2._check_disk_write_behind_host_budget(
                        wb_gib * GiB,
                        host_gib * GiB,
                        0,
                        SimpleNamespace(rank=i, world_size=n),
                        unstarted_donor_bytes=donor * GiB,
                    )
                    return "accepted"
                except (ValueError, RuntimeError):
                    return "rejected"

            with ThreadPoolExecutor(max_workers=n) as ex:
                actual = list(ex.map(_worker, range(n)))
            assert actual == [("rejected" if should_reject else "accepted")] * n

        monkeypatch.setattr(kv2, "_local_host_identity", lambda: tls.host)
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=tls.local, mem_available=float(tls.free), memlock_limit=float("inf")
            ),
        )
        monkeypatch.setattr(
            kv2,
            "_disk_write_behind_snapshot",
            lambda: (tls.cap, int(tls.cap > 0), 0),
        )
        monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: tls))

        # Asymmetric co-located ranks: 1+1 + 5+1 = 8 GiB <= 9 GiB accepted (not 2 * 6 = 12 GiB).
        _run_case([("a", 1, 1), ("a", 5, 1)], {"a": 9}, False)
        _run_case([("a", 1, 1), ("a", 5, 1)], {"a": 7}, True)
        # Cross-host rejection propagates to all ranks together.
        _run_case([("a", 1, 1), ("a", 5, 1), ("b", 5, 1)], {"a": 9, "b": 5}, True)
        _run_case([("a", 1, 1), ("a", 5, 1), ("b", 5, 1)], {"a": 9, "b": 6}, False)
        # Positive + zero write-behind on same host: symmetric collective, exact 7 GiB sum.
        _run_case([("a", 1, 1), ("a", 5, 0)], {"a": 7}, False)
        _run_case([("a", 1, 1), ("a", 5, 0)], {"a": 6}, True)
        # Unstarted local donor bytes are charged.
        _run_case([("a", 4, 2)], {"a": 6}, True, donor=1)
        _run_case([("a", 4, 2)], {"a": 7}, False, donor=1)

    def test_expand_sparse_and_shutdown_host_quota_accounting(self, monkeypatch):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig

        # 1. _plan_host_history_budget and _grow_host_tier_into_unpinned_history
        #    reserve uncommitted write-behind staging bytes before sizing.
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(10 * GiB), memlock_limit=float("inf")
            ),
        )
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        monkeypatch.setattr(kv2, "sparse_history_floor_bytes", lambda *a, **kw: 0)
        monkeypatch.setattr(kv2, "sparse_history_bytes_per_block", lambda _layers: 1)

        single_rank_mapping = SimpleNamespace(world_size=1, rank=0, local_rank=0)

        sparse_mgr = object.__new__(kv2.KVCacheManagerV2)
        sparse_mgr.mapping = single_rank_mapping
        sparse_mgr._sparse_kv_offload = SimpleNamespace(host_history_size=None)
        sparse_mgr._sparse_batch_staging_bytes = 0
        sparse_mgr._get_offload_sizing_config = lambda *a, **kw: SimpleNamespace(
            layers=[], constraints=[], tokens_per_block=32, max_util_for_resume=1.0
        )
        sparse_mgr._get_host_tier_reserve_bytes = lambda *a, **kw: 0
        wb_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            disk_cache_size=16 * GiB,
            disk_cache_path="/tmp",
            disk_io_threads=2,
            host_cache_size=0,
            disk_write_behind_mib=4096,
        )
        sparse_mgr._plan_host_history_budget(wb_cfg, tokens_per_block=32)
        # 10 GiB available - 4 GiB uncommitted write-behind = 6 GiB -> 50% = 3 GiB.
        assert sparse_mgr._host_pinnable_bytes == 3 * GiB
        assert sparse_mgr._host_history_budget == 3 * GiB

        # During sparse host-tier growth, uncommitted write-behind caps live room.
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))
        quotas = {kv2.GPU_LEVEL: 8 * GiB, kv2.CACHE_LEVEL1: 1 * GiB}
        sparse_mgr.impl = SimpleNamespace(
            get_quota=lambda lvl: quotas[lvl],
            committed_bytes=lambda lvl: 1 * GiB if lvl == kv2.CACHE_LEVEL1 else 0,
            resize=lambda lvl, q: (quotas.__setitem__(lvl, q) or True),
        )
        sparse_mgr._get_host_backed_pool_bytes = lambda: 0
        sparse_mgr._host_pinnable_bytes = 8 * GiB
        try:
            sparse_mgr._grow_host_tier_into_unpinned_history()
            # live_mem_available = 10 + 1 - 4 = 7 GiB -> 50% = 3.5 GiB.
            assert quotas[kv2.CACHE_LEVEL1] == int(3.5 * GiB)
        finally:
            kv2._unregister_live_host_tier_quota(sparse_mgr)

        # 2. shutdown() retains live host quota if impl.shutdown() fails and
        #    unregisters only once impl.shutdown() succeeds.
        mgr_sd = object.__new__(kv2.KVCacheManagerV2)
        mgr_sd._guarding_construction = True
        mgr_sd.event_manager = None
        mgr_sd.enable_deferred_close = MagicMock()
        mgr_sd._sharing = None
        mgr_sd.kv_cache_map = {}
        mgr_sd._reserves_disagg_completion = False
        mgr_sd._retained_generation_allocations = {}
        mgr_sd._reserves_completion = False
        mgr_sd._logical_cap = {}
        mgr_sd._cpp_cap = {}
        mgr_sd._prealloc_floor_cpp = {}
        mgr_sd._next_swa_sync_hist = {}
        mgr_sd._deferred_hist_len = {}
        mgr_sd._disagg_prealloc_credit = {}
        mgr_sd._disagg_prealloc_inflight_used = {}
        mgr_sd._disagg_receive_ready = set()
        mgr_sd._on_allocation_stream = set()
        mgr_sd._allocation_ready = set()
        mgr_sd._request_stats_enabled_ids = set()
        mgr_sd._fresh_pages_filled = set()
        mgr_sd.conversation_manager = None
        mgr_sd._waiter_snapshot_points = None
        mgr_sd.mapping = single_rank_mapping
        kv2._register_live_host_tier_quota(mgr_sd, 4 * GiB)
        try:
            mgr_sd.impl = SimpleNamespace(
                shutdown=MagicMock(side_effect=RuntimeError("open cache busy")),
                committed_bytes=lambda _lvl: 0,
            )
            with pytest.raises(RuntimeError, match="open cache busy"):
                mgr_sd.shutdown()
            assert kv2._uncommitted_live_host_tier_bytes() == 4 * GiB

            mgr_sd.impl = SimpleNamespace(shutdown=MagicMock(), committed_bytes=lambda _lvl: 0)
            mgr_sd.shutdown()
            assert kv2._uncommitted_live_host_tier_bytes() == 0
        finally:
            kv2._unregister_live_host_tier_quota(mgr_sd)

        # 3. expand_from_estimation deducts uncommitted write-behind and sibling host-tier
        #    bytes while crediting its own committed bytes regardless of fill progress.
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(kv2, "_gpu_alloc_granularity", lambda _q: 2 << 20)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))
        sibling_committed = [0]
        sibling_mgr = object.__new__(kv2.KVCacheManagerV2)
        sibling_mgr.impl = SimpleNamespace(committed_bytes=lambda lvl: sibling_committed[0])
        kv2._register_live_host_tier_quota(sibling_mgr, 3 * GiB)
        try:
            true_free = 14 * GiB
            for r_self, r_other in ((1 * GiB, 0), (0, 3 * GiB), (1 * GiB, 2 * GiB)):
                sibling_committed[0] = r_other
                os_free = true_free - (r_self + r_other)
                monkeypatch.setattr(
                    kv2,
                    "get_host_memory_limits",
                    lambda _m, avail=os_free: kv2.HostMemoryLimits(
                        local_ranks=1, mem_available=float(avail), memlock_limit=float("inf")
                    ),
                )
                exp_mgr = object.__new__(kv2.KVCacheManagerV2)
                exp_mgr.mapping = single_rank_mapping
                exp_mgr.is_estimating_kv_cache = True
                exp_mgr.pool_generation = 0
                exp_mgr._gpu_max_tokens = None
                exp_mgr.kv_cache_map = {}
                exp_mgr._kv_alloc_extra_tokens = 0
                exp_mgr._reserves_disagg_completion = False
                exp_mgr._index_mapper_capacity = 4
                exp_mgr.max_seq_len = 512
                exp_mgr.max_blocks_per_seq = 16
                exp_mgr.kv_cache_manager_py_config = kv2.KVCacheManagerConfigPy(
                    tokens_per_block=32,
                    cache_tiers=[
                        kv2.GpuCacheTierConfig(quota=1 * GiB),
                        kv2.HostCacheTierConfig(quota=1 * GiB),
                    ],
                    layers=[],
                )
                exp_quotas = {kv2.GPU_LEVEL: 1 * GiB, kv2.CACHE_LEVEL1: 1 * GiB}
                exp_mgr.impl = SimpleNamespace(
                    get_quota=lambda lvl, q=exp_quotas: q[lvl],
                    committed_bytes=lambda lvl, rs=r_self: rs if lvl == kv2.CACHE_LEVEL1 else 0,
                    resize=lambda lvl, val, q=exp_quotas: (q.__setitem__(lvl, val) or True),
                )
                exp_mgr.enable_deferred_close = MagicMock()
                exp_mgr.release_guard_page_for_sleep = lambda: False
                exp_mgr._resolve_gpu_quota_from_config = lambda _cfg: 8 * GiB
                exp_mgr.reset_reuse_state = MagicMock()
                exp_mgr.check_invalid_values_in_kv_cache = MagicMock()
                exp_mgr.get_num_available_tokens = lambda token_num_upper_bound=None: 4096
                exp_mgr._get_max_blocks_per_seq = lambda seq_len: seq_len // 32
                exp_mgr._prepare_page_table_tensor = MagicMock()
                kv2._register_live_host_tier_quota(exp_mgr, 1 * GiB)
                try:
                    exp_cfg = KvCacheConfig(
                        use_kv_cache_manager_v2=True,
                        max_gpu_total_bytes=8 * GiB,
                        host_cache_size=None,
                    )
                    assert exp_mgr.expand_from_estimation(exp_cfg, max_seq_len=2048) is True
                    # effective_mem_available = (14 - r_self - r_other) + r_self - (3 - r_other) - 4
                    # = 7 GiB -> 50% = 3.5 GiB.
                    assert exp_quotas[kv2.CACHE_LEVEL1] == int(3.5 * GiB)
                    assert kv2._uncommitted_live_host_tier_bytes(exclude=sibling_mgr) == int(
                        3.5 * GiB - r_self
                    )
                finally:
                    kv2._unregister_live_host_tier_quota(exp_mgr)
        finally:
            kv2._unregister_live_host_tier_quota(sibling_mgr)
