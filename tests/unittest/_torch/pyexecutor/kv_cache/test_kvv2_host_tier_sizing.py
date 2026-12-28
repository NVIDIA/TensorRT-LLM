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
MiB = 1 << 20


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
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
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
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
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

        def _run_case(ranks, free_by_host, over_budget_hosts, *, donor=0):
            n = len(ranks)
            vals = [None] * n
            barrier = threading.Barrier(n, timeout=2.0)

            def _worker(i):
                entry = ranks[i]
                if len(entry) == 3:
                    host, host_gib, wb_gib = entry
                    live_gib = wb_gib
                    verified_host = host
                elif len(entry) == 4:
                    host, host_gib, wb_gib, live_gib = entry
                    verified_host = host
                else:
                    host, host_gib, wb_gib, live_gib, verified_host = entry
                tls.host = verified_host
                tls.free = free_by_host[host] * GiB
                tls.local = sum(1 for r in ranks if r[0] == host)
                tls.cap = live_gib * GiB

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
                        shares_device_memory=False,
                        unstarted_donor_bytes=donor * GiB,
                    )
                    return ("accepted", "")
                except kv2._HostBudgetRejected as exc:
                    return ("rejected", str(exc))

            with ThreadPoolExecutor(max_workers=n) as ex:
                actual = list(ex.map(_worker, range(n)))
            for idx, (kind, msg) in enumerate(actual):
                host = ranks[idx][0]
                if over_budget_hosts is None:
                    assert kind == "accepted", f"rank {idx} ({host}) unexpectedly failed: {msg}"
                else:
                    assert kind == "rejected", f"rank {idx} ({host}) got {kind}: {msg}"
                    if host in over_budget_hosts:
                        assert "exceeds available host memory" in msg
                    else:
                        assert "failed on another rank" in msg

        monkeypatch.setattr(kv2, "_verified_local_host_identity", lambda: tls.host)
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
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
        _run_case([("a", 1, 1), ("a", 5, 1)], {"a": 9}, None)
        _run_case([("a", 1, 1), ("a", 5, 1)], {"a": 7}, {"a"})
        # Cross-host rejection must let all ranks keep their current quota.
        _run_case([("a", 1, 1), ("a", 5, 1), ("b", 5, 1)], {"a": 9, "b": 5}, {"b"})
        _run_case([("a", 1, 1), ("a", 5, 1), ("b", 5, 1)], {"a": 9, "b": 6}, None)
        # Positive + zero write-behind on same host: both ranks raise ValueError on over-budget host.
        _run_case([("a", 1, 1), ("a", 5, 0)], {"a": 7}, None)
        _run_case([("a", 1, 1), ("a", 5, 0)], {"a": 6}, {"a"})
        # All incoming ranks disable write-behind, while rank 0 has live staging (4 GiB) on host a.
        _run_case([("a", 4, 0, 4), ("a", 4, 0, 0)], {"a": 11}, {"a"})
        _run_case([("a", 4, 0, 4), ("a", 4, 0, 0)], {"a": 12}, None)
        # Cross-host failure on host a aborts clean host b; clean host b without write-behind is unaffected.
        _run_case([("a", 4, 0, 4), ("a", 4, 0, 0), ("b", 4, 0, 0)], {"a": 11, "b": 10}, {"a"})
        _run_case([("a", 4, 0, 4), ("a", 4, 0, 0), ("b", 20, 0, 0)], {"a": 12, "b": 10}, None)
        # Intentional zero explicit host_cache_size on all co-located ranks stays valid.
        _run_case([("a", 0, 0, 4), ("a", 0, 0, 0)], {"a": 3}, None)
        # Co-located peer adding demand still charges rank 0's live uncommitted staging.
        _run_case([("a", 0, 0, 4), ("a", 5, 0, 0)], {"a": 8}, {"a"})
        _run_case([("a", 0, 0, 4), ("a", 5, 0, 0)], {"a": 9}, None)
        # Unstarted local donor bytes are charged.
        _run_case([("a", 4, 2)], {"a": 6}, {"a"}, donor=1)
        _run_case([("a", 4, 2)], {"a": 7}, None, donor=1)
        # Unverified host identity (boot_id unavailable on any rank) conservatively checks the
        # full fleet sum against every rank's local headroom; verified placement separates nodes.
        _run_case(
            [("a", 5, 1, 1, "a"), ("b", 0, 0, 0, None), ("a", 6, 0, 0, "a")],
            {"a": 12, "b": 12},
            None,
        )
        _run_case(
            [("a", 5, 1, 1, "a"), ("b", 0, 0, 0, None), ("a", 6, 0, 0, "a")],
            {"a": 12, "b": 10},
            {"b"},
        )
        _run_case(
            [("a", 5, 1, 1, "a"), ("b", 0, 0, 0, "b"), ("a", 6, 0, 0, None)],
            {"a": 12, "b": 10},
            {"b"},
        )
        _run_case(
            [("a", 5, 1, 1, "a"), ("b", 0, 0, 0, "b"), ("a", 6, 0, 0, "a")],
            {"a": 12, "b": 10},
            None,
        )

    def test_explicit_host_cache_with_write_behind_disabled_respects_live_staging(
        self, monkeypatch, tmp_path
    ):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        single = SimpleNamespace(rank=0, world_size=1)
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)

        # 1. Default-path fast return: no active write-behind (empty or sticky post-teardown)
        #    skips host-limit queries, device checks, before_measure, and allgather.
        for snap in ((0, 0, 0), (4 * GiB, 0, 0)):
            monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda s=snap: s)
            get_limits = MagicMock(side_effect=AssertionError("must not query host limits"))
            before_measure = MagicMock(side_effect=AssertionError("must not wait before_measure"))
            is_integrated = MagicMock(side_effect=AssertionError("must not check device"))
            host_id = MagicMock(side_effect=AssertionError("must not read host identity"))
            monkeypatch.setattr(kv2, "get_host_memory_limits", get_limits)
            monkeypatch.setattr(kv2, "is_device_integrated", is_integrated)
            monkeypatch.setattr(kv2, "_verified_local_host_identity", host_id)
            assert (
                kv2._check_disk_write_behind_host_budget(
                    0, 8 * GiB, 0, single, before_measure=before_measure
                )
                == 0
            )
            dist_mock = MagicMock()
            dist_mock.allreduce.return_value = 0
            dist_mock.allgather.side_effect = AssertionError("must not allgather")
            monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: dist_mock))
            assert (
                kv2._check_disk_write_behind_host_budget(
                    0,
                    8 * GiB,
                    0,
                    SimpleNamespace(rank=0, world_size=2),
                    before_measure=before_measure,
                )
                == 0
            )
            dist_mock.allreduce.assert_called_once_with(0, op=kv2.ReduceOp.MAX)
            get_limits.assert_not_called()
            before_measure.assert_not_called()
            is_integrated.assert_not_called()
            host_id.assert_not_called()

        # 2. Active live staging + write-behind disabled: checks explicit host_cache_size,
        #    sibling host quotas, resident staging, shared device/offload/donor demands,
        #    and awaits before_measure prior to measuring headroom.
        events = []
        avail = [10 * GiB]
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: (
                events.append("measure")
                or kv2.HostMemoryLimits(
                    local_ranks=1, mem_available=float(avail[0]), memlock_limit=float("inf")
                )
            ),
        )
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))

        with pytest.raises(ValueError, match=r"process cap 4\.00GiB, resident 0\.00GiB"):
            kv2._check_disk_write_behind_host_budget(
                0,
                7 * GiB,
                0,
                single,
                before_measure=lambda: events.append("wait_donor"),
            )
        assert events == ["wait_donor", "measure"]
        assert kv2._check_disk_write_behind_host_budget(0, 6 * GiB, 0, single) == 0

        # Intentional zero explicit host_cache_size stays valid on discrete GPU even under pressure.
        avail[0] = 2 * GiB
        assert kv2._check_disk_write_behind_host_budget(0, 0, 0, single) == 0

        # Fully resident staging is already in OS mem_available and is not double-counted.
        avail[0] = 8 * GiB
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 4 * GiB))
        assert kv2._check_disk_write_behind_host_budget(0, 8 * GiB, 0, single) == 0
        with pytest.raises(ValueError, match="exceeds available host memory"):
            kv2._check_disk_write_behind_host_budget(0, 9 * GiB, 0, single)

        # Coexisting sibling host tier: uncommitted bytes count, committed bytes do not.
        avail[0] = 10 * GiB
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 1 * GiB))
        sibling_committed = [1 * GiB]
        sibling = object.__new__(kv2.KVCacheManagerV2)
        sibling.impl = SimpleNamespace(committed_bytes=lambda _lvl: sibling_committed[0])
        kv2._register_live_host_tier_quota(sibling, 3 * GiB)
        try:
            # 3 GiB uncommitted wb + 2 GiB uncommitted sibling + 6 GiB new = 11 > 10 -> reject.
            with pytest.raises(ValueError, match="exceeds available host memory"):
                kv2._check_disk_write_behind_host_budget(0, 6 * GiB, 0, single)
            assert kv2._check_disk_write_behind_host_budget(0, 5 * GiB, 0, single) == 0
            sibling_committed[0] = 3 * GiB
            assert kv2._check_disk_write_behind_host_budget(0, 7 * GiB, 0, single) == 0
        finally:
            kv2._unregister_live_host_tier_quota(sibling)

        # Deterministic sampling order: a monotonic background host fill advancing between
        # committed_bytes and get_host_memory_limits cannot be double-excluded and let an
        # over-budget allocation slip through (10224 MiB free vs 4096 + 3072 + 3072 = 10240 MiB).
        MiB = 1 << 20
        order_events: list[str] = []
        race_committed = [0]
        race_avail = [10224 * MiB]

        def _race_committed(_lvl):
            order_events.append("committed")
            return race_committed[0]

        def _race_limits(_m):
            order_events.append("limits")
            # Return pre-fill mem_available (10224 MiB) and then advance monotonic fill by
            # 32 MiB; under the old limits-then-committed order, limits saw 10224 MiB free
            # while committed saw 32 MiB (10208 <= 10224, falsely admitting a 16 MiB deficit).
            # Under committed-then-limits, committed sees 0 and rejects 10240 > 10224.
            pre_avail = race_avail[0]
            race_committed[0] += 32 * MiB
            race_avail[0] -= 32 * MiB
            return kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(pre_avail), memlock_limit=float("inf")
            )

        race_sibling = object.__new__(kv2.KVCacheManagerV2)
        race_sibling.impl = SimpleNamespace(committed_bytes=_race_committed)
        kv2._register_live_host_tier_quota(race_sibling, 3072 * MiB)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4096 * MiB, 1, 0))
        monkeypatch.setattr(kv2, "get_host_memory_limits", _race_limits)
        try:
            with pytest.raises(ValueError, match="exceeds available host memory"):
                kv2._check_disk_write_behind_host_budget(0, 3072 * MiB, 0, single)
            assert order_events == ["committed", "limits"]
        finally:
            kv2._unregister_live_host_tier_quota(race_sibling)

        # Refreshing the staging snapshot after before_measure reflects trims released
        # during donor wait instead of keeping a stale resident credit.
        live_snap = [(4 * GiB, 1, 2 * GiB)]
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: live_snap[0])
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(10 * GiB), memlock_limit=float("inf")
            ),
        )
        with pytest.raises(ValueError, match=r"process cap 4\.00GiB, resident 0\.00GiB"):
            kv2._check_disk_write_behind_host_budget(
                0,
                7 * GiB,
                0,
                single,
                before_measure=lambda: live_snap.__setitem__(0, (4 * GiB, 1, 0)),
            )

        # Multi-rank samples committed host bytes and aligns via allgather before reading
        # mem_available so peer fills are not missed between reads.
        mr_events: list[str] = []
        mr_dist = MagicMock()
        mr_dist.allreduce.side_effect = lambda v, op=None: v
        mr_dist.allgather.side_effect = lambda item: (mr_events.append("allgather") or [item, item])
        monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: mr_dist))
        monkeypatch.setattr(kv2, "_verified_local_host_identity", lambda: "node-a")
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: (
                mr_events.append("limits")
                or kv2.HostMemoryLimits(
                    local_ranks=2, mem_available=float(32 * GiB), memlock_limit=float("inf")
                )
            ),
        )
        mr_sibling = object.__new__(kv2.KVCacheManagerV2)
        mr_sibling.impl = SimpleNamespace(
            committed_bytes=lambda _lvl: (mr_events.append("committed") or 0)
        )
        kv2._register_live_host_tier_quota(mr_sibling, 1 * GiB)
        try:
            assert (
                kv2._check_disk_write_behind_host_budget(
                    0, 2 * GiB, 0, SimpleNamespace(rank=0, world_size=2)
                )
                == 0
            )
            assert mr_events == ["committed", "allgather", "limits", "allgather"]
        finally:
            kv2._unregister_live_host_tier_quota(mr_sibling)

        # Restore helper limit probe for remaining checks.
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(avail[0]), memlock_limit=float("inf")
            ),
        )

        # Other shared host-memory consumers with host_cache_size=0 and write_behind=0.
        avail[0] = 9 * GiB
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))
        with pytest.raises(ValueError, match="shared device cache"):
            kv2._check_disk_write_behind_host_budget(
                0, 0, 0, single, gpu_quota=6 * GiB, shares_device_memory=True
            )
        assert (
            kv2._check_disk_write_behind_host_budget(
                0, 0, 0, single, gpu_quota=5 * GiB, shares_device_memory=True
            )
            == 0
        )
        with pytest.raises(ValueError, match="exceeds available host memory"):
            kv2._check_disk_write_behind_host_budget(0, 0, 6 * GiB, single)
        assert kv2._check_disk_write_behind_host_budget(0, 0, 5 * GiB, single) == 0
        with pytest.raises(ValueError, match="exceeds available host memory"):
            kv2._check_disk_write_behind_host_budget(0, 0, 0, single, unstarted_donor_bytes=6 * GiB)
        assert (
            kv2._check_disk_write_behind_host_budget(0, 0, 0, single, unstarted_donor_bytes=5 * GiB)
            == 0
        )

    def test_v2_init_rejects_over_budget_host_cache_and_checks_granularity(
        self, monkeypatch, tmp_path
    ):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2
        from tensorrt_llm.bindings import DataType
        from tensorrt_llm.bindings.internal.batch_manager import CacheType
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig
        from tensorrt_llm.mapping import Mapping
        from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferId

        # End-to-end KVCacheManagerV2.__init__ rejects both diskless and disk(mib=0)
        # explicit host_cache_size BEFORE allocating native pools when live staging exists.
        avail = [10 * GiB]
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(avail[0]), memlock_limit=float("inf")
            ),
        )
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))
        monkeypatch.setattr(kv2, "_check_disk_tier_space_local", lambda *a, **kw: None)

        last_impl_ctor: list[MagicMock] = []

        def _build_manager(
            cfg: KvCacheConfig,
            layers=None,
            base_config_fn=None,
            sparse_kv_offload_config=None,
            sparse_batch_buffer_bytes=None,
        ):
            built_layers = (
                layers
                if layers is not None
                else [
                    kv2.AttentionLayerConfig(
                        layer_id=kv2.LayerId(0),
                        buffers=[kv2.BufferConfig(role=kv2.Role.KEY, size=128)],
                    )
                ]
            )
            fake_impl = MagicMock()
            fake_impl.buffer_grouping = [
                [
                    BufferId(layer.layer_id, buf.role)
                    for layer in built_layers
                    for buf in layer.buffers
                ]
            ]
            fake_impl.pool_group_descs = []
            fake_impl.get_layer_group_id.side_effect = lambda _: 0
            fake_impl.get_quota.side_effect = lambda lvl: (
                int(cfg.host_cache_size or 0)
                if lvl == kv2.CACHE_LEVEL1
                else int(cfg.max_gpu_total_bytes or 0)
            )
            fake_impl.committed_bytes.return_value = 0
            fake_impl.sparse_backing_medium.return_value = None
            fake_impl.get_num_bytes.return_value = 0
            impl_ctor = MagicMock(return_value=fake_impl)
            last_impl_ctor[:] = [impl_ctor]
            with monkeypatch.context() as local_mp:
                local_mp.setattr(kv2, "KVCacheManagerPy", impl_ctor)
                local_mp.setattr(kv2, "IndexMapper", MagicMock())
                local_mp.setattr(
                    kv2.KVCacheManagerV2,
                    "_build_base_config",
                    base_config_fn
                    if base_config_fn is not None
                    else (
                        lambda self,
                        _cfg,
                        *,
                        tokens_per_block,
                        cache_tiers: kv2.KVCacheManagerConfigPy(
                            tokens_per_block=tokens_per_block,
                            cache_tiers=cache_tiers,
                            layers=built_layers,
                        )
                    ),
                )
                local_mp.setattr(
                    kv2.KVCacheManagerV2, "_build_cache_config", lambda self, config: config
                )
                local_mp.setattr(
                    kv2.KVCacheManagerV2,
                    "get_num_available_tokens",
                    lambda self, **kw: 128,
                )
                local_mp.setattr(
                    kv2.KVCacheManagerV2, "_prepare_page_table_tensor", lambda self, *a, **kw: None
                )
                local_mp.setattr(
                    kv2.KVCacheManagerV2,
                    "_estimate_initial_page_table_bytes",
                    lambda self, *a, **kw: (0, 0),
                )
                local_mp.setattr(
                    kv2.KVCacheManagerV2,
                    "_log_kv_cache_pool_lifecycle_mapping",
                    lambda self: None,
                )
                local_mp.setattr(kv2.KVCacheManagerV2, "_reserve_guard_page", lambda self: None)
                if sparse_batch_buffer_bytes is not None:
                    local_mp.setattr(
                        kv2.KVCacheManagerV2,
                        "_get_sparse_batch_buffer_bytes",
                        lambda self, *a, **kw: sparse_batch_buffer_bytes,
                    )
                mgr = kv2.KVCacheManagerV2(
                    cfg,
                    CacheType.SELFKONLY,
                    num_layers=1,
                    num_kv_heads=1,
                    head_dim=1,
                    tokens_per_block=32,
                    max_seq_len=128,
                    max_batch_size=1,
                    mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
                    dtype=DataType.HALF,
                    vocab_size=16,
                    execution_stream=MagicMock(),
                    sparse_kv_offload_config=sparse_kv_offload_config,
                )
            return mgr, impl_ctor

        for disk_kwargs, extra_transfer in (
            ({}, 0),
            (
                {
                    "disk_cache_size": 16 * GiB,
                    "disk_cache_path": str(tmp_path),
                    "disk_write_behind_mib": 0,
                },
                64 * MiB,
            ),
        ):
            avail[0] = 10 * GiB
            over_cfg = KvCacheConfig(
                use_kv_cache_manager_v2=True,
                max_gpu_total_bytes=16 << 20,
                host_cache_size=7 * GiB,
                enable_block_reuse=False,
                **disk_kwargs,
            )
            with pytest.raises(ValueError, match="exceeds available host memory"):
                _build_manager(over_cfg)
            last_impl_ctor[0].assert_not_called()

            fit_cfg = KvCacheConfig(
                use_kv_cache_manager_v2=True,
                max_gpu_total_bytes=16 << 20,
                host_cache_size=6 * GiB,
                enable_block_reuse=False,
                **disk_kwargs,
            )
            if extra_transfer > 0:
                # Disk tier allocates a 64 MiB native transfer buffer on top of 6 GiB host + 4 GiB live wb.
                with pytest.raises(ValueError, match="native transfer buffer"):
                    _build_manager(fit_cfg)
                last_impl_ctor[0].assert_not_called()
                avail[0] = 10 * GiB + extra_transfer
            mgr, impl_ctor = _build_manager(fit_cfg)
            try:
                impl_ctor.assert_called_once()
            finally:
                kv2._unregister_live_host_tier_quota(mgr)

        # 3b. Donor budget runs BEFORE _add_remote_level (start_donation), charges whole
        #     1 GiB donor chunks alongside native transfer buffer, and covers diskless wb=0
        #     host=0 managers adding an unstarted donor beside live staging.
        from tensorrt_llm._torch.pyexecutor.kv_cache.remote_donor import effective_donation_bytes
        from tensorrt_llm.llmapi.llm_args import RemoteCacheConfig, RemoteDonorConfig

        assert effective_donation_bytes(int(1.5 * GiB)) == 1 * GiB
        assert effective_donation_bytes(int(1.75 * GiB)) == 1 * GiB
        assert effective_donation_bytes(2 * GiB) == 2 * GiB

        donor_starts: list[int] = []

        def _fake_add_remote(self, remote_cfg, tiers):
            donor_starts.append(int(remote_cfg.donor.size))

        monkeypatch.setattr(kv2.KVCacheManagerV2, "_add_remote_level", _fake_add_remote)
        # Diskless wb=0, host=0, donor=8 GiB beside 4 GiB live wb with 10 GiB free rejects
        # BEFORE starting the donor.
        avail[0] = 10 * GiB
        donor_only_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            max_gpu_total_bytes=16 * MiB,
            host_cache_size=0,
            enable_block_reuse=False,
            remote_cache_config=RemoteCacheConfig(
                directory=str(tmp_path), donor=RemoteDonorConfig(size=8 * GiB)
            ),
        )
        with pytest.raises(ValueError, match="unstarted remote donor"):
            _build_manager(donor_only_cfg)
        assert donor_starts == []
        last_impl_ctor[0].assert_not_called()

        # Whole-chunk truncation (1.75 GiB -> 1 GiB) + 64 MiB disk transfer buffer + 4 GiB host
        # + 4 GiB wb = 9.0625 GiB: fits at 9.5 GiB (while 2 GiB donor rejects), and both reject
        # at 9 GiB + 32 MiB.
        for donor_size, free_bytes, expect_ok in (
            (int(1.75 * GiB), int(9.5 * GiB), True),
            (2 * GiB, int(9.5 * GiB), False),
            (int(1.75 * GiB), 9 * GiB + 32 * MiB, False),
            (2 * GiB, 9 * GiB + 32 * MiB, False),
        ):
            donor_starts.clear()
            avail[0] = free_bytes
            cfg_d = KvCacheConfig(
                use_kv_cache_manager_v2=True,
                max_gpu_total_bytes=16 * MiB,
                host_cache_size=4 * GiB,
                disk_cache_size=16 * GiB,
                disk_cache_path=str(tmp_path),
                disk_io_threads=4,
                disk_write_behind_mib=4096,
                enable_block_reuse=False,
                remote_cache_config=RemoteCacheConfig(
                    directory=str(tmp_path), donor=RemoteDonorConfig(size=donor_size)
                ),
            )
            if expect_ok:
                mgr, impl_ctor = _build_manager(cfg_d)
                try:
                    assert donor_starts == [donor_size]
                    impl_ctor.assert_called_once()
                finally:
                    kv2._unregister_live_host_tier_quota(mgr)
            else:
                with pytest.raises(ValueError, match="exceeds available host memory"):
                    _build_manager(cfg_d)
                assert donor_starts == []
                last_impl_ctor[0].assert_not_called()

        # 3c. Real SparseKvCacheOffloadConfig validation, _plan_host_history_budget, unequal
        #     device vs host batch staging (16 MiB device / 8 MiB host), and native
        #     host_sparse_pool_quota forwarding beside 8 GiB live write-behind with 12 GiB free
        #     (I5-B8): 7 GiB history + 1 GiB host rejects (16.00GiB > 12.00GiB) with 0 native
        #     calls, while 3 GiB history + 1 GiB host passes and forwards 3 GiB - 8 MiB.
        from tensorrt_llm.llmapi.llm_args import SparseKvCacheOffloadConfig
        from tensorrt_llm.runtime.kv_cache_manager_v2 import SparseCacheConfig

        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (8 * GiB, 1, 0))
        monkeypatch.setattr(kv2, "sparse_arena_bytes", lambda _cfg, _leases: 0)
        monkeypatch.setattr(kv2, "sparse_history_floor_bytes", lambda *a, **kw: 0)
        monkeypatch.setattr(kv2, "sparse_history_bytes_per_block", lambda _layers: 1)
        avail[0] = 12 * GiB
        sparse_layers = [
            kv2.AttentionLayerConfig(
                layer_id=kv2.LayerId(0),
                buffers=[
                    kv2.BufferConfig(role=kv2.Role.KEY, size=128, is_sparse=True),
                    kv2.BufferConfig(role=kv2.Role.VALUE, size=128),
                ],
                sparse_cache=SparseCacheConfig(
                    num_selected_blocks=1, max_cached_units=2, unit_tokens=32
                ),
            )
        ]
        for history_gib, expect_ok in ((7, False), (3, True)):
            cfg_sp = KvCacheConfig(
                use_kv_cache_manager_v2=True,
                max_gpu_total_bytes=64 * MiB,
                host_cache_size=1 * GiB,
                enable_block_reuse=False,
            )
            offload_cfg = SparseKvCacheOffloadConfig(host_history_size=history_gib * GiB)
            if expect_ok:
                mgr_sp, impl_ctor = _build_manager(
                    cfg_sp,
                    layers=sparse_layers,
                    sparse_kv_offload_config=offload_cfg,
                    sparse_batch_buffer_bytes=(16 * MiB, 8 * MiB),
                )
                try:
                    impl_ctor.assert_called_once()
                    native_cfg = impl_ctor.call_args.args[0]
                    assert native_cfg.host_sparse_pool_quota == 3 * GiB - 8 * MiB
                finally:
                    kv2._unregister_live_host_tier_quota(mgr_sp)
            else:
                with pytest.raises(ValueError, match=r"16\.00GiB.*7\.00GiB offloaded history"):
                    _build_manager(
                        cfg_sp,
                        layers=sparse_layers,
                        sparse_kv_offload_config=offload_cfg,
                        sparse_batch_buffer_bytes=(16 * MiB, 8 * MiB),
                    )
                last_impl_ctor[0].assert_not_called()

        # 3d. GPU-only manager with sparse host-backed pools (no CACHE_LEVEL1): uncommitted
        #     host accounting reads resident HOST_MEM bytes via level_host_committed_bytes(GPU_LEVEL)
        #     without touching GPU physical pages or failing on missing CACHE_LEVEL1.
        sparse_resident = [1 * GiB]
        gpu_only_mgr = object.__new__(kv2.KVCacheManagerV2)
        gpu_only_mgr.impl = SimpleNamespace(
            committed_bytes=MagicMock(side_effect=RuntimeError("no CACHE_LEVEL1"))
        )
        monkeypatch.setattr(
            kv2._introspection,
            "level_host_committed_bytes",
            lambda impl, lvl: (
                sparse_resident[0] if impl is gpu_only_mgr.impl and lvl == kv2.GPU_LEVEL else 0
            ),
            raising=False,
        )
        kv2._register_live_host_tier_quota(gpu_only_mgr, 0, sparse_host_quota=4 * GiB)
        try:
            assert kv2._uncommitted_live_host_tier_bytes() == 3 * GiB
            sparse_resident[0] = 4 * GiB
            assert kv2._uncommitted_live_host_tier_bytes() == 0
        finally:
            kv2._unregister_live_host_tier_quota(gpu_only_mgr)
        assert kv2._uncommitted_live_host_tier_bytes() == 0

        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))

        # 4. Native host allocation granularity (>= 2 MiB) and multi-pool-group min-quota
        #    apply to positive explicit host_cache_size while preserving explicit 0.
        monkeypatch.setattr(kv2, "_host_alloc_granularity", lambda _q=0: 2 * MiB)
        # Single pool group: 1 MiB explicit rounds up to 2 MiB.
        avail[0] = 4 * GiB + 1 * MiB
        small_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            max_gpu_total_bytes=16 * MiB,
            host_cache_size=1 * MiB,
            enable_block_reuse=False,
        )
        with pytest.raises(ValueError, match="exceeds available host memory"):
            _build_manager(small_cfg)
        last_impl_ctor[0].assert_not_called()

        avail[0] = 4 * GiB + 2 * MiB
        mgr, impl_ctor = _build_manager(small_cfg)
        try:
            impl_ctor.assert_called_once()
        finally:
            kv2._unregister_live_host_tier_quota(mgr)

        # Multi-group layout (2 distinct cold pool sizes -> min 4 MiB total): 2 MiB explicit
        # rises to 4 MiB before native pool construction; explicit 0 still creates no host tier.
        two_group_layers = [
            kv2.AttentionLayerConfig(
                layer_id=kv2.LayerId(0),
                buffers=[kv2.BufferConfig(role=kv2.Role.KEY, size=256 << 10)],
            ),
            kv2.AttentionLayerConfig(
                layer_id=kv2.LayerId(1),
                sliding_window_size=64,
                buffers=[kv2.BufferConfig(role=kv2.Role.KEY, size=512 << 10)],
            ),
        ]
        two_group_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            max_gpu_total_bytes=16 * MiB,
            host_cache_size=2 * MiB,
            enable_block_reuse=False,
        )
        avail[0] = 4 * GiB + 3 * MiB
        with pytest.raises(ValueError, match="exceeds available host memory"):
            _build_manager(two_group_cfg, layers=two_group_layers)
        last_impl_ctor[0].assert_not_called()

        avail[0] = 4 * GiB + 4 * MiB
        mgr, impl_ctor = _build_manager(two_group_cfg, layers=two_group_layers)
        try:
            impl_ctor.assert_called_once()
        finally:
            kv2._unregister_live_host_tier_quota(mgr)

        avail[0] = 2 * GiB
        zero_host_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            max_gpu_total_bytes=16 * MiB,
            host_cache_size=0,
            enable_block_reuse=False,
        )
        mgr, impl_ctor = _build_manager(zero_host_cfg, layers=two_group_layers)
        try:
            impl_ctor.assert_called_once()
        finally:
            kv2._unregister_live_host_tier_quota(mgr)

    def test_expand_sparse_and_shutdown_host_quota_accounting(self, monkeypatch):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig

        # 1. _plan_host_history_budget and _grow_host_tier_into_unpinned_history
        #    reserve uncommitted write-behind staging bytes before sizing.
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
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
                exp_mgr, exp_quotas, _ = self._make_expansion_v2_manager(
                    single_rank_mapping,
                    init_gpu=1 * GiB,
                    final_gpu=8 * GiB,
                    init_host=1 * GiB,
                    committed_host=r_self,
                    release_guard=False,
                )
                kv2._register_live_host_tier_quota(exp_mgr, 1 * GiB)
                try:
                    exp_cfg = KvCacheConfig(
                        use_kv_cache_manager_v2=True,
                        max_gpu_total_bytes=8 * GiB,
                        host_cache_size=None,
                    )
                    assert exp_mgr.expand_from_estimation(exp_cfg, max_seq_len=512) is True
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

    def test_expand_from_estimation_explicit_host_and_integrated_peak_growth(self, monkeypatch):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig

        monkeypatch.setattr(kv2, "_gpu_alloc_granularity", lambda _q: 2 << 20)
        _make_exp_mgr = self._make_expansion_v2_manager

        single = SimpleNamespace(world_size=1, rank=0, local_rank=0)

        # 0. Default path with no active write-behind skips host-limit and device queries.
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            MagicMock(side_effect=AssertionError("must not query host limits")),
        )
        monkeypatch.setattr(
            kv2,
            "is_device_integrated",
            MagicMock(side_effect=AssertionError("must not check device")),
        )
        mgr, quotas, _resize_mock = _make_exp_mgr(
            single,
            init_gpu=1 * GiB,
            final_gpu=4 * GiB,
            init_host=1 * GiB,
            committed_host=0,
        )
        try:
            default_cfg = KvCacheConfig(
                use_kv_cache_manager_v2=True,
                max_gpu_total_bytes=4 * GiB,
                host_cache_size=4 * GiB,
            )
            assert mgr.expand_from_estimation(default_cfg, max_seq_len=512) is True
            assert quotas == {kv2.GPU_LEVEL: 4 * GiB, kv2.CACHE_LEVEL1: 4 * GiB}
        finally:
            kv2._unregister_live_host_tier_quota(mgr)

        # 1. Explicit host_cache_size expansion rejects before mutating GPU/host tiers
        #    and accounts for committed bytes of both self and sibling managers.
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))
        sibling_committed = [0]
        sibling = object.__new__(kv2.KVCacheManagerV2)
        sibling.impl = SimpleNamespace(committed_bytes=lambda _lvl: sibling_committed[0])
        kv2._register_live_host_tier_quota(sibling, 3 * GiB)
        try:
            true_free = 14 * GiB
            for r_self, r_other in ((1 * GiB, 0), (0, 3 * GiB)):
                sibling_committed[0] = r_other
                os_free = true_free - (r_self + r_other)
                monkeypatch.setattr(
                    kv2,
                    "get_host_memory_limits",
                    lambda _m, avail=os_free: kv2.HostMemoryLimits(
                        local_ranks=1, mem_available=float(avail), memlock_limit=float("inf")
                    ),
                )
                mgr, quotas, resize_mock = _make_exp_mgr(
                    single,
                    init_gpu=1 * GiB,
                    final_gpu=8 * GiB,
                    init_host=1 * GiB,
                    committed_host=r_self,
                )
                kv2._register_live_host_tier_quota(mgr, 1 * GiB)
                try:
                    over_cfg = KvCacheConfig(
                        use_kv_cache_manager_v2=True,
                        max_gpu_total_bytes=8 * GiB,
                        host_cache_size=8 * GiB,
                    )
                    with pytest.raises(ValueError, match="exceeds available host memory"):
                        mgr.expand_from_estimation(over_cfg, max_seq_len=512)
                    resize_mock.assert_not_called()
                    mgr.reset_reuse_state.assert_not_called()
                    mgr.check_invalid_values_in_kv_cache.assert_not_called()
                    mgr.restore_guard_page_after_sleep.assert_called_once()
                    assert quotas == {kv2.GPU_LEVEL: 1 * GiB, kv2.CACHE_LEVEL1: 1 * GiB}
                    assert mgr.is_estimating_kv_cache is True

                    fit_cfg = KvCacheConfig(
                        use_kv_cache_manager_v2=True,
                        max_gpu_total_bytes=8 * GiB,
                        host_cache_size=7 * GiB,
                    )
                    assert mgr.expand_from_estimation(fit_cfg, max_seq_len=512) is True
                    assert quotas[kv2.CACHE_LEVEL1] == 7 * GiB
                finally:
                    kv2._unregister_live_host_tier_quota(mgr)

            # No-growth and shrink explicit host_cache_size succeed even when memory is tight.
            monkeypatch.setattr(
                kv2,
                "get_host_memory_limits",
                lambda _m: kv2.HostMemoryLimits(
                    local_ranks=1, mem_available=float(2 * GiB), memlock_limit=float("inf")
                ),
            )
            for target_host in (1 * GiB, 512 << 20):
                mgr, quotas, _resize_mock = _make_exp_mgr(
                    single,
                    init_gpu=1 * GiB,
                    final_gpu=4 * GiB,
                    init_host=1 * GiB,
                    committed_host=0,
                )
                kv2._register_live_host_tier_quota(mgr, 1 * GiB)
                try:
                    cfg = KvCacheConfig(
                        use_kv_cache_manager_v2=True,
                        max_gpu_total_bytes=4 * GiB,
                        host_cache_size=target_host,
                    )
                    assert mgr.expand_from_estimation(cfg, max_seq_len=512) is True
                    assert quotas[kv2.CACHE_LEVEL1] == target_host
                finally:
                    kv2._unregister_live_host_tier_quota(mgr)
        finally:
            kv2._unregister_live_host_tier_quota(sibling)

        # 2. Integrated GPU peak growth before shrink: GPU resizes before host and
        #    HostMem::resize joins any in-flight background fill to current_host_quota
        #    before shrinking, so peak demand is wb + gpu_growth + (current - committed):
        #    - fully committed (6 GiB): 4 + 4 + 0 = 8 GiB
        #    - partially filled (1 GiB of 6 GiB, shrinking to 3 GiB): 4 + 4 + 5 = 13 GiB
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: True)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))
        for committed_gib, free_gib, expect_ok in (
            (6, 7, False),
            (6, 8, True),
            (1, 10, False),
            (1, 12, False),
            (1, 13, True),
        ):
            monkeypatch.setattr(
                kv2,
                "get_host_memory_limits",
                lambda _m, avail=free_gib * GiB: kv2.HostMemoryLimits(
                    local_ranks=1, mem_available=float(avail), memlock_limit=float("inf")
                ),
            )
            mgr, quotas, resize_mock = _make_exp_mgr(
                single,
                init_gpu=10 * GiB,
                final_gpu=14 * GiB,
                init_host=6 * GiB,
                committed_host=committed_gib * GiB,
            )
            kv2._register_live_host_tier_quota(mgr, 6 * GiB)
            try:
                cfg = KvCacheConfig(
                    use_kv_cache_manager_v2=True,
                    max_gpu_total_bytes=14 * GiB,
                    host_cache_size=3 * GiB,
                )
                if expect_ok:
                    assert mgr.expand_from_estimation(cfg, max_seq_len=512) is True
                    assert quotas == {kv2.GPU_LEVEL: 14 * GiB, kv2.CACHE_LEVEL1: 3 * GiB}
                else:
                    with pytest.raises(ValueError, match="exceeds available host memory"):
                        mgr.expand_from_estimation(cfg, max_seq_len=512)
                    resize_mock.assert_not_called()
                    mgr.restore_guard_page_after_sleep.assert_called_once()
                    assert quotas == {kv2.GPU_LEVEL: 10 * GiB, kv2.CACHE_LEVEL1: 6 * GiB}
            finally:
                kv2._unregister_live_host_tier_quota(mgr)

        # Unaligned explicit host growth in expand_from_estimation rounds up to native
        # granularity (5 MiB -> 6 MiB on a 4 MiB committed host tier needs +2 MiB).
        MiB = 1 << 20
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(kv2, "_host_alloc_granularity", lambda _q=0: 2 * MiB)
        monkeypatch.setattr(kv2, "_existing_host_tier_min_quota", lambda _m, _g: 4 * MiB)
        for free_bytes, expect_ok in ((4 * GiB + 1 * MiB, False), (4 * GiB + 2 * MiB, True)):
            monkeypatch.setattr(
                kv2,
                "get_host_memory_limits",
                lambda _m, avail=free_bytes: kv2.HostMemoryLimits(
                    local_ranks=1, mem_available=float(avail), memlock_limit=float("inf")
                ),
            )
            mgr, quotas, resize_mock = _make_exp_mgr(
                single,
                init_gpu=1 * GiB,
                final_gpu=4 * GiB,
                init_host=4 * MiB,
                committed_host=4 * MiB,
            )
            kv2._register_live_host_tier_quota(mgr, 4 * MiB)
            try:
                cfg = KvCacheConfig(
                    use_kv_cache_manager_v2=True,
                    max_gpu_total_bytes=4 * GiB,
                    host_cache_size=5 * MiB,
                )
                if expect_ok:
                    assert mgr.expand_from_estimation(cfg, max_seq_len=512) is True
                    assert quotas[kv2.CACHE_LEVEL1] == 5 * MiB
                else:
                    with pytest.raises(ValueError, match="exceeds available host memory"):
                        mgr.expand_from_estimation(cfg, max_seq_len=512)
                    resize_mock.assert_not_called()
            finally:
                kv2._unregister_live_host_tier_quota(mgr)

        # 2b. Integrated GPU physical granularity on expand_from_estimation: growing GPU from
        #     10 GiB to 10 GiB + 1 MiB under 16 MiB VMM granularity commits +16 MiB physical GPU
        #     memory (not +1 MiB), so 4 GiB live wb + 16 MiB rejects at 4097 MiB and admits at 4112 MiB.
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: True)
        monkeypatch.setattr(kv2, "_gpu_alloc_granularity", lambda _q: 16 * MiB)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (4 * GiB, 1, 0))
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        for free_bytes, expect_ok in ((4097 * MiB, False), (4112 * MiB, True)):
            monkeypatch.setattr(
                kv2,
                "get_host_memory_limits",
                lambda _m, avail=free_bytes: kv2.HostMemoryLimits(
                    local_ranks=1, mem_available=float(avail), memlock_limit=float("inf")
                ),
            )
            mgr, quotas, resize_mock = _make_exp_mgr(
                single,
                init_gpu=10 * GiB,
                final_gpu=10 * GiB + 1 * MiB,
                init_host=1 * GiB,
                committed_host=1 * GiB,
            )
            kv2._register_live_host_tier_quota(mgr, 1 * GiB)
            try:
                cfg_ig = KvCacheConfig(
                    use_kv_cache_manager_v2=True,
                    max_gpu_total_bytes=10 * GiB + 1 * MiB,
                    host_cache_size=1 * GiB,
                )
                if expect_ok:
                    assert mgr.expand_from_estimation(cfg_ig, max_seq_len=512) is True
                else:
                    with pytest.raises(ValueError, match="shared device cache"):
                        mgr.expand_from_estimation(cfg_ig, max_seq_len=512)
                    resize_mock.assert_not_called()
                    mgr.reset_reuse_state.assert_not_called()
                    mgr.restore_guard_page_after_sleep.assert_called_once()
            finally:
                kv2._unregister_live_host_tier_quota(mgr)

        # 2c. Automatic host-tier topology crossings during in-place estimation expansion:
        #     - positive probe host tier whose auto target drops to 0 declines before scrub/resize;
        #     - tierless probe with automatic host_cache_size=None declines in both can_expand
        #       and direct expand_from_estimation while explicit host_cache_size=0 remains allowed.
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(kv2, "_gpu_alloc_granularity", lambda _q: 2 * MiB)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (8 * GiB, 1, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(8 * GiB), memlock_limit=float("inf")
            ),
        )
        mgr_drop, quotas_drop, resize_drop = _make_exp_mgr(
            single,
            init_gpu=1 * GiB,
            final_gpu=4 * GiB,
            init_host=1 * GiB,
            committed_host=0,
        )
        kv2._register_live_host_tier_quota(mgr_drop, 1 * GiB)
        try:
            auto_cfg = KvCacheConfig(
                use_kv_cache_manager_v2=True,
                max_gpu_total_bytes=4 * GiB,
                host_cache_size=None,
            )
            assert mgr_drop.expand_from_estimation(auto_cfg, max_seq_len=512) is False
            resize_drop.assert_not_called()
            mgr_drop.reset_reuse_state.assert_not_called()
            mgr_drop.restore_guard_page_after_sleep.assert_called_once()
            assert quotas_drop == {kv2.GPU_LEVEL: 1 * GiB, kv2.CACHE_LEVEL1: 1 * GiB}
            assert mgr_drop.is_estimating_kv_cache is True
        finally:
            kv2._unregister_live_host_tier_quota(mgr_drop)

        # Tierless probe manager (GPU tier only): auto host_cache_size=None must rebuild, while
        # explicit host_cache_size=0 can expand in place.
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        mgr_no_host, quotas_no_host, resize_no_host = _make_exp_mgr(
            single,
            init_gpu=1 * GiB,
            final_gpu=4 * GiB,
            init_host=0,
            committed_host=0,
        )
        mgr_no_host.kv_cache_manager_py_config = kv2.KVCacheManagerConfigPy(
            tokens_per_block=32,
            cache_tiers=[kv2.GpuCacheTierConfig(quota=1 * GiB)],
            layers=[],
        )
        mgr_no_host._has_sparse_kv_offload = False
        mgr_no_host.has_disk_tier = False
        mgr_no_host.has_remote_tier = False
        mgr_no_host._is_draft = False
        mgr_no_host._enable_block_reuse = False
        mgr_no_host.enable_partial_reuse = False
        mgr_no_host.copy_on_partial_reuse = False
        mgr_no_host.enable_kv_pool_rebalance = False
        mgr_no_host._sparse_kv_offload = None
        mgr_no_host._kv_cache_compression_config = None
        mgr_no_host._kv_connector_manager = None
        mgr_no_host._event_manager = None
        mgr_no_host._remote_donor = None
        mgr_no_host.is_draft = False
        mgr_no_host.kv_connector_manager = None
        mgr_no_host.event_manager = None
        mgr_no_host.enable_block_reuse = False
        mgr_no_host._enable_locality_domains = False
        mgr_no_host._enable_stats = False
        mgr_no_host.enable_stats = False
        mgr_no_host.mixed_precision_low_dtype = None
        mgr_no_host.layer_specs = None
        mgr_no_host._appended_draft_layer_specs = []
        mgr_no_host._region_layout = SimpleNamespace(regions=[])
        mgr_no_host._get_external_cache_bytes = lambda _impl: 0
        mgr_no_host.num_pools = 1
        mgr_no_host.is_vswa = False
        mgr_no_host.tokens_per_block = 32
        mgr_no_host.max_batch_size = 1
        mgr_no_host._num_layers = 1
        auto_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            max_gpu_total_bytes=4 * GiB,
            host_cache_size=None,
            enable_block_reuse=False,
        )
        zero_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            max_gpu_total_bytes=4 * GiB,
            host_cache_size=0,
            enable_block_reuse=False,
        )
        assert mgr_no_host.can_expand_from_estimation(auto_cfg) is False
        assert mgr_no_host.can_expand_from_estimation(zero_cfg) is True
        assert mgr_no_host.expand_from_estimation(auto_cfg, max_seq_len=2048) is False
        resize_no_host.assert_not_called()
        mgr_no_host.reset_reuse_state.assert_not_called()
        mgr_no_host.restore_guard_page_after_sleep.assert_called_once()

    def test_expand_from_estimation_multi_rank_collective_rejection(self, monkeypatch):
        import threading
        from types import SimpleNamespace

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig

        # Multi-rank expand_from_estimation rejects collectively before any tier resize
        # when only rank 0 has live staging and both ranks request explicit host growth.
        monkeypatch.setattr(kv2, "_gpu_alloc_granularity", lambda _q: 2 << 20)
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        tls = threading.local()
        monkeypatch.setattr(kv2, "_verified_local_host_identity", lambda: "a")
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=2, mem_available=float(tls.free), memlock_limit=float("inf")
            ),
        )
        monkeypatch.setattr(
            kv2, "_disk_write_behind_snapshot", lambda: (tls.cap, int(tls.cap > 0), 0)
        )
        monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: tls))

        # 2 ranks each grow host tier from 1 -> 5 GiB (10 GiB total) alongside 4 GiB live WB on
        # rank 0, plus transient pinned host page-table rebuild for max_seq_len=2048 (64 blocks):
        # per rank = 1 pool * 4 slots * 1 beam * 2 * 64 blocks * 4B + 2 * 1 pool * 4B = 2056 B.
        page_table_bytes = 2 * (1 * 4 * 1 * 2 * 64 * 4 + 2 * 1 * 4)
        required_free = 14 * GiB + page_table_bytes
        for free_bytes, expect_reject in ((required_free - 1, True), (required_free, False)):

            def _expand_worker(i, fb=free_bytes):
                tls.free = fb
                tls.cap = 4 * GiB if i == 0 else 0
                mgr, quotas, resize_mock = self._make_expansion_v2_manager(
                    SimpleNamespace(world_size=2, rank=i, local_rank=i),
                    init_gpu=1 * GiB,
                    final_gpu=4 * GiB,
                    init_host=1 * GiB,
                    committed_host=0,
                )
                cfg = KvCacheConfig(
                    use_kv_cache_manager_v2=True,
                    max_gpu_total_bytes=4 * GiB,
                    host_cache_size=5 * GiB,
                )
                try:
                    mgr.expand_from_estimation(cfg, max_seq_len=2048)
                    return ("accepted", quotas[kv2.CACHE_LEVEL1], resize_mock.call_count)
                except ValueError as exc:
                    assert "exceeds available host memory" in str(exc)
                    return ("value_error", quotas[kv2.CACHE_LEVEL1], resize_mock.call_count)
                finally:
                    kv2._unregister_live_host_tier_quota(mgr)

            results = self._run_two_rank_comm(tls, _expand_worker)
            if expect_reject:
                assert results == [("value_error", 1 * GiB, 0), ("value_error", 1 * GiB, 0)]
            else:
                assert results == [("accepted", 5 * GiB, 2), ("accepted", 5 * GiB, 2)]

    @staticmethod
    def _make_expansion_v2_manager(
        mapping,
        *,
        init_gpu: int,
        final_gpu: int,
        init_host: int,
        committed_host: int,
        release_guard: bool = True,
    ):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        mgr = object.__new__(kv2.KVCacheManagerV2)
        mgr.mapping = mapping
        mgr.is_estimating_kv_cache = True
        mgr.pool_generation = 0
        mgr._gpu_max_tokens = None
        mgr.kv_cache_map = {}
        mgr.num_extra_kv_tokens = 0
        mgr._shared_draft_block_width = 0
        mgr._reserves_disagg_completion = False
        mgr._index_mapper_capacity = 4
        mgr._ledger_tokens_per_block = 32
        mgr.num_pools = 1
        mgr.max_beam_width = 1
        mgr.max_copy_beam_width = 1
        mgr._use_per_layer_page_tables = False
        mgr.num_attention_op_pools = 1
        mgr.max_seq_len = 512
        mgr.max_blocks_per_seq = 16
        cache_tiers = [kv2.GpuCacheTierConfig(quota=init_gpu)]
        quotas = {kv2.GPU_LEVEL: init_gpu}
        if init_host > 0:
            cache_tiers.append(kv2.HostCacheTierConfig(quota=init_host))
            quotas[kv2.CACHE_LEVEL1] = init_host
        mgr.kv_cache_manager_py_config = kv2.KVCacheManagerConfigPy(
            tokens_per_block=32,
            cache_tiers=cache_tiers,
            layers=[],
        )
        resize_mock = MagicMock(side_effect=lambda lvl, val: (quotas.__setitem__(lvl, val) or True))
        mgr.impl = SimpleNamespace(
            get_quota=lambda lvl: quotas.get(lvl, 0),
            committed_bytes=lambda lvl: committed_host if lvl == kv2.CACHE_LEVEL1 else 0,
            resize=resize_mock,
        )
        mgr.enable_deferred_close = MagicMock()
        mgr.release_guard_page_for_sleep = lambda: release_guard
        mgr.restore_guard_page_after_sleep = MagicMock()
        mgr._resolve_gpu_quota_from_config = lambda _cfg: final_gpu
        mgr.reset_reuse_state = MagicMock()
        mgr.check_invalid_values_in_kv_cache = MagicMock()
        mgr.get_num_available_tokens = lambda token_num_upper_bound=None: 4096
        mgr._get_max_blocks_per_seq = lambda seq_len: seq_len // 32
        mgr._prepare_page_table_tensor = MagicMock()
        return mgr, quotas, resize_mock

    @staticmethod
    def _write_cgroup_node(
        root,
        rel: str = "",
        *,
        max_val: str | None = None,
        cur_val: str | None = "0",
        stat: str | None = "active_file 0\ninactive_file 0\n",
    ):
        d = root / rel.lstrip("/") if rel else root
        d.mkdir(parents=True, exist_ok=True)
        if max_val is not None:
            (d / "memory.max").write_text(f"{max_val}\n")
        if cur_val is not None:
            (d / "memory.current").write_text(f"{cur_val}\n")
        if stat is not None:
            (d / "memory.stat").write_text(stat)
        return d

    @staticmethod
    def _run_two_rank_comm(tls, worker_fn):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        vals = [None, None]
        barrier = threading.Barrier(2, timeout=2.0)

        def _entry(rank: int):
            def _comm(val):
                vals[rank] = val
                barrier.wait()
                snap = list(vals)
                barrier.wait()
                return snap

            tls.allgather = _comm
            tls.allreduce = lambda v, op=None: (
                min(_comm(v)) if op == kv2.ReduceOp.MIN else max(_comm(v))
            )
            return worker_fn(rank)

        with ThreadPoolExecutor(max_workers=2) as ex:
            return list(ex.map(_entry, range(2)))

    @staticmethod
    def _build_cgroup_test_snapshots(tmp_path):
        from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
            cgroup_memory_snapshot,
        )

        cg_root = tmp_path / "sys_cgroup"
        cg_root.mkdir()
        mountinfo = tmp_path / "mountinfo"
        mountinfo.write_text(
            f"32 25 0:27 / {cg_root} rw,nosuid,nodev,noexec,relatime shared:4 - cgroup2 cgroup2 rw\n"
        )

        def _make_cg(rel, max_val, cur_val="0"):
            return TestDiskWriteBehindHostBudget._write_cgroup_node(
                cg_root, rel, max_val=max_val, cur_val=cur_val
            )

        _make_cg("/p", "max")
        _make_cg("/p/a", str(4 * GiB))
        _make_cg("/p/b", str(18 * GiB))
        proc_a = tmp_path / "cgroup_a"
        proc_b = tmp_path / "cgroup_b"
        proc_a.write_text("0::/p/a\n")
        proc_b.write_text("0::/p/b\n")

        snap_a = cgroup_memory_snapshot(
            mountinfo_path=mountinfo, cgroup_proc_path=proc_a, host_available=20 * GiB
        )
        snap_b = cgroup_memory_snapshot(
            mountinfo_path=mountinfo, cgroup_proc_path=proc_b, host_available=20 * GiB
        )

        (cg_root / "p" / "memory.max").write_text(f"{9 * GiB}\n")
        snap_a_parent = cgroup_memory_snapshot(
            mountinfo_path=mountinfo, cgroup_proc_path=proc_a, host_available=20 * GiB
        )
        snap_b_parent = cgroup_memory_snapshot(
            mountinfo_path=mountinfo, cgroup_proc_path=proc_b, host_available=20 * GiB
        )

        (cg_root / "p" / "memory.max").write_text("not-a-number\n")
        snap_a_bad = cgroup_memory_snapshot(
            mountinfo_path=mountinfo, cgroup_proc_path=proc_a, host_available=20 * GiB
        )
        snap_b_bad = cgroup_memory_snapshot(
            mountinfo_path=mountinfo, cgroup_proc_path=proc_b, host_available=20 * GiB
        )

        proc_trav = tmp_path / "cgroup_trav"
        proc_trav.write_text("0::/../../\n")
        snap_trav = cgroup_memory_snapshot(
            mountinfo_path=mountinfo, cgroup_proc_path=proc_trav, host_available=20 * GiB
        )

        priv_root = tmp_path / "priv_cgroup"
        priv_root.mkdir()
        (priv_root / "memory.max").write_text(f"{10 * GiB}\n")
        (priv_root / "memory.current").write_text("0\n")
        (priv_root / "memory.stat").write_text("active_file 0\ninactive_file 0\n")
        priv_mountinfo = tmp_path / "priv_mountinfo"
        priv_mountinfo.write_text(f"32 25 0:27 / {priv_root} rw,relatime - cgroup2 cgroup2 rw\n")
        priv_proc = tmp_path / "priv_cgroup_proc"
        priv_proc.write_text("0::/\n")
        snap_priv = cgroup_memory_snapshot(
            mountinfo_path=priv_mountinfo, cgroup_proc_path=priv_proc, host_available=64 * GiB
        )

        return {
            "a": snap_a,
            "b": snap_b,
            "a_parent": snap_a_parent,
            "b_parent": snap_b_parent,
            "a_bad": snap_a_bad,
            "b_bad": snap_b_bad,
            "trav": snap_trav,
            "priv": snap_priv,
        }

    def test_cgroup_memory_snapshot_parsing_and_verification(self, tmp_path):
        snaps = self._build_cgroup_test_snapshots(tmp_path)
        assert snaps["a"].verified is True and snaps["a"].unreadable_limit is False
        assert snaps["b"].verified is True and snaps["b"].unreadable_limit is False
        assert snaps["a_parent"].verified is True and snaps["b_parent"].verified is True
        assert snaps["a_bad"].verified is False and snaps["a_bad"].unreadable_limit is True
        assert snaps["b_bad"].verified is False and snaps["b_bad"].unreadable_limit is True
        assert snaps["trav"].verified is False and snaps["trav"].unreadable_limit is True
        assert snaps["priv"].verified is False and snaps["priv"].unreadable_limit is False

    def test_cgroup_multi_rank_write_behind_admission_and_sizing(self, monkeypatch, tmp_path):
        import threading
        from types import SimpleNamespace

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        MiB = 1 << 20
        snaps = self._build_cgroup_test_snapshots(tmp_path)
        tls = threading.local()
        monkeypatch.setattr(kv2, "_verified_local_host_identity", lambda: "host-1")
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: tls.cg_snap)
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=2, mem_available=float(tls.mem_avail), memlock_limit=float("inf")
            ),
        )
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: tls))

        def _run_cg_budget(pair_snaps, avails, demands):
            def _w(i):
                tls.cg_snap = pair_snaps[i]
                tls.mem_avail = avails[i]
                wb, host = demands[i]
                try:
                    kv2._check_disk_write_behind_host_budget(
                        wb,
                        host,
                        0,
                        SimpleNamespace(rank=i, world_size=2),
                        shares_device_memory=False,
                    )
                    return ("accepted", "")
                except kv2._HostBudgetRejected as exc:
                    return ("value_error", str(exc))

            return self._run_two_rank_comm(tls, _w)

        def _run_sizing(pair_snaps, avails, debts, credits):
            def _w(i):
                tls.cg_snap = pair_snaps[i]
                tls.mem_avail = avails[i]
                return kv2._resolve_host_memory_for_sizing(
                    SimpleNamespace(rank=i, world_size=2),
                    local_debt=debts[i],
                    local_credit=credits[i],
                    local_has_reservations=debts[i] > 0,
                )

            return self._run_two_rank_comm(tls, _w)

        # Disjoint cgroups /p/a (4 GiB) & /p/b (18 GiB) on 20 GiB host.
        assert _run_cg_budget(
            [snaps["a"], snaps["b"]], [4 * GiB, 18 * GiB], [(1 * GiB, 1 * GiB), (0, 8 * GiB)]
        ) == [("accepted", ""), ("accepted", "")]
        res_a = _run_cg_budget(
            [snaps["a"], snaps["b"]], [4 * GiB, 18 * GiB], [(1 * GiB, 4 * GiB), (0, 8 * GiB)]
        )
        assert res_a[0][0] == "value_error" and "/p/a" in res_a[0][1]
        assert res_a[1][0] == "value_error" and "failed on another rank" in res_a[1][1]

        # Shared parent /p capped at 9 GiB: 2+8 = 10 > 9 fails on both ranks.
        res_p = _run_cg_budget(
            [snaps["a_parent"], snaps["b_parent"]],
            [4 * GiB, 9 * GiB],
            [(1 * GiB, 1 * GiB), (0, 8 * GiB)],
        )
        assert all(kind == "value_error" and "/p" in msg for kind, msg in res_p)

        # Unreadable shared parent /p fails closed even when leaf cgroups report 18 GiB each.
        res_bad = _run_cg_budget(
            [snaps["a_bad"], snaps["b_bad"]],
            [18 * GiB, 18 * GiB],
            [(1 * GiB, 1 * GiB), (0, 8 * GiB)],
        )
        assert all(
            kind == "value_error" and "cannot verify cgroup ancestor" in msg
            for kind, msg in res_bad
        )

        # Private cgroupns container (10 GiB cap): 4+4 passes, 6+6 rejects.
        assert _run_cg_budget(
            [snaps["priv"], snaps["priv"]],
            [10 * GiB, 10 * GiB],
            [(2 * GiB, 2 * GiB), (0, 4 * GiB)],
        ) == [("accepted", ""), ("accepted", "")]
        res_priv_over = _run_cg_budget(
            [snaps["priv"], snaps["priv"]],
            [10 * GiB, 10 * GiB],
            [(2 * GiB, 4 * GiB), (0, 6 * GiB)],
        )
        assert all(kind == "value_error" for kind, _ in res_priv_over)

        # Unverified cgroup peer credit isolation: rank 0's credit must not inflate rank 1.
        (lim0, _), (lim1, _) = _run_sizing(
            [snaps["priv"], snaps["priv"]], [10 * GiB, 10 * GiB], [2 * GiB, 0], [4 * GiB, 0]
        )
        assert lim0.mem_available == float(12 * GiB)
        assert lim1.mem_available == float(8 * GiB)

        # Multi-rank automatic host sizing with asymmetric debts: exact sum leaves 2 GiB -> 512 MiB/rank.
        (sz0, has_res0), (sz1, has_res1) = _run_sizing(
            [None, None], [12 * GiB, 12 * GiB], [2 * GiB, 8 * GiB], [0, 0]
        )
        assert has_res0 and has_res1
        for lim in (sz0, sz1):
            assert (
                kv2._compute_auto_host_tier_quota(
                    4 * GiB,
                    lim.local_ranks,
                    lim.mem_available,
                    lim.memlock_limit,
                    shares_device_memory=False,
                    pins_offloaded_history=False,
                    has_process_reservations=True,
                )
                == 512 * MiB
            )

        # An unreadable parent blocks write-behind, but ordinary sizing still uses
        # each visible leaf limit minus both ranks' reservations.
        for host_id in ("host-1", None):
            monkeypatch.setattr(kv2, "_verified_local_host_identity", lambda host=host_id: host)
            (a, _), (b, _) = _run_sizing(
                [snaps["a_bad"], snaps["b"]], [20 * GiB] * 2, [GiB, 2 * GiB], [0, 0]
            )
            assert (a.mem_available, b.mem_available) == (GiB, 15 * GiB)

    def test_sparse_host_history_donor_multi_rank_and_growth_registration(
        self, monkeypatch, tmp_path
    ):
        import threading
        from types import SimpleNamespace

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig, RemoteCacheConfig, RemoteDonorConfig

        MiB = 1 << 20
        tls = threading.local()
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        monkeypatch.setattr(kv2, "sparse_history_floor_bytes", lambda *a, **kw: 32 * MiB)
        monkeypatch.setattr(kv2, "sparse_history_bytes_per_block", lambda _layers: 1)
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(16 * GiB), memlock_limit=float("inf")
            ),
        )

        # Unstarted donor accounted in _plan_host_history_budget.
        sp_mgr = object.__new__(kv2.KVCacheManagerV2)
        sp_mgr.mapping = SimpleNamespace(world_size=1, rank=0, local_rank=0)
        sp_mgr._sparse_kv_offload = SimpleNamespace(host_history_size=None)
        sp_mgr._sparse_batch_staging_bytes = 128 * MiB
        sp_mgr._get_offload_sizing_config = lambda *a, **kw: SimpleNamespace(
            layers=[], constraints=[], tokens_per_block=32, max_util_for_resume=1.0
        )
        sp_mgr._get_host_tier_reserve_bytes = lambda *a, **kw: 0
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        donor9_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            disk_cache_size=16 * GiB,
            disk_cache_path=str(tmp_path),
            disk_io_threads=4,
            disk_write_behind_mib=4096,
            host_cache_size=1 * GiB,
            remote_cache_config=RemoteCacheConfig(
                directory=str(tmp_path), donor=RemoteDonorConfig(size=9 * GiB)
            ),
        )
        sp_mgr._plan_host_history_budget(donor9_cfg, tokens_per_block=32)
        assert sp_mgr._host_history_budget == 384 * MiB

        donor11_cfg = KvCacheConfig(
            use_kv_cache_manager_v2=True,
            disk_cache_size=16 * GiB,
            disk_cache_path=str(tmp_path),
            disk_io_threads=4,
            disk_write_behind_mib=4096,
            host_cache_size=1 * GiB,
            remote_cache_config=RemoteCacheConfig(
                directory=str(tmp_path), donor=RemoteDonorConfig(size=11 * GiB)
            ),
        )
        with pytest.raises(ValueError):
            sp_mgr._plan_host_history_budget(donor11_cfg, tokens_per_block=32)

        # Multi-rank sparse _plan_host_history_budget: 2 local ranks, 16 GiB free,
        # rank 0 debt = 8 GiB, rank 1 debt = 0 -> (16 - 8) / 2 * 0.5 = 2 GiB per rank.
        monkeypatch.setattr(kv2, "sparse_history_floor_bytes", lambda *a, **kw: 0)
        monkeypatch.setattr(kv2, "_verified_local_host_identity", lambda: "host-1")
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=2, mem_available=float(16 * GiB), memlock_limit=float("inf")
            ),
        )
        monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: tls))
        monkeypatch.setattr(
            kv2, "_disk_write_behind_snapshot", lambda: (tls.cap, int(tls.cap > 0), 0)
        )

        def _plan_worker(i):
            tls.cap = 8 * GiB if i == 0 else 0
            m = object.__new__(kv2.KVCacheManagerV2)
            m.mapping = SimpleNamespace(world_size=2, rank=i, local_rank=i)
            m._sparse_kv_offload = SimpleNamespace(host_history_size=None)
            m._sparse_batch_staging_bytes = 0
            m._get_offload_sizing_config = lambda *a, **kw: SimpleNamespace(
                layers=[], constraints=[], tokens_per_block=32, max_util_for_resume=1.0
            )
            m._get_host_tier_reserve_bytes = lambda *a, **kw: 0
            cfg_i = KvCacheConfig(
                use_kv_cache_manager_v2=True,
                host_cache_size=0,
                disk_cache_size=16 * GiB if i == 0 else None,
                disk_cache_path=str(tmp_path) if i == 0 else None,
                disk_io_threads=4 if i == 0 else 0,
                disk_write_behind_mib=8192 if i == 0 else 0,
            )
            m._plan_host_history_budget(cfg_i, tokens_per_block=32)
            return m._host_history_budget

        assert self._run_two_rank_comm(tls, _plan_worker) == [2 * GiB, 2 * GiB]

        # Growing cold host tier into unpinned sparse history must preserve sparse_host_quota
        # in the live host-tier registry so later sibling admission still sees hot-tier debt.
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(16 * GiB), memlock_limit=float("inf")
            ),
        )
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        quotas = {kv2.GPU_LEVEL: 4 * GiB, kv2.CACHE_LEVEL1: 2 * GiB}

        def _fake_resize(lvl, q):
            quotas[lvl] = int(q)
            return True

        grow_mgr = object.__new__(kv2.KVCacheManagerV2)
        grow_mgr.mapping = SimpleNamespace(world_size=1, rank=0, local_rank=0)
        grow_mgr._sparse_kv_offload = SimpleNamespace(host_history_size=None)
        grow_mgr._host_history_budget = 8 * GiB
        grow_mgr._host_pinnable_bytes = 10 * GiB
        grow_mgr._sparse_batch_staging_bytes = 0
        grow_mgr._get_host_backed_pool_bytes = lambda: 6 * GiB
        grow_mgr.kv_cache_manager_py_config = SimpleNamespace(cache_tiers=[object(), object()])
        grow_mgr.impl = SimpleNamespace(
            get_quota=lambda lvl: quotas[lvl],
            resize=_fake_resize,
            committed_bytes=lambda _lvl: 2 * GiB,
        )
        monkeypatch.setattr(
            kv2,
            "_introspection",
            SimpleNamespace(
                level_host_committed_bytes=lambda _impl, lvl: (
                    1 * GiB if lvl == kv2.GPU_LEVEL else 2 * GiB
                )
            ),
        )
        kv2._register_live_host_tier_quota(grow_mgr, 2 * GiB, sparse_host_quota=6 * GiB)
        try:
            assert kv2._uncommitted_live_host_tier_bytes() == 5 * GiB
            grow_mgr._grow_host_tier_into_unpinned_history()
            assert quotas[kv2.CACHE_LEVEL1] == 4 * GiB
            # Hot tier still has 6 GiB - 1 GiB = 5 GiB uncommitted; cold tier grew 2 -> 4 GiB (+2 GiB).
            assert kv2._uncommitted_live_host_tier_bytes() == 7 * GiB
        finally:
            kv2._unregister_live_host_tier_quota(grow_mgr)

    def test_cgroup_mounts_hard_headroom_and_release_epoch(self, monkeypatch, tmp_path):
        from types import SimpleNamespace

        from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
            cgroup_memory_snapshot,
        )
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        MiB = 1 << 20

        # 1. Cgroup multi-mount selection with swapped '..' mounts, tighter bind-mounted child,
        #    and hidden-root fail-closed regardless of mountinfo order (I1-B1/B2/B3/B13).
        root_dir = tmp_path / "cg_root"
        self._write_cgroup_node(root_dir, "/p", max_val=str(25 * GiB))
        self._write_cgroup_node(root_dir, "/p/child", max_val=str(1 * GiB))
        bind_dir = self._write_cgroup_node(tmp_path / "cg_bind", max_val=str(1 * GiB))

        proc_cg = tmp_path / "proc_cgroup"
        proc_cg.write_text("0::/p/child\n")
        mount_file = tmp_path / "proc_mountinfo"

        m_root = f"10 1 0:20 / {root_dir} ro - cgroup2 cgroup2 rw\n"
        m_bind = f"11 1 0:20 /p/child {bind_dir} ro - cgroup2 cgroup2 rw\n"
        m_dotdot = f"12 1 0:20 /.. {tmp_path / 'bad'} ro - cgroup2 cgroup2 rw\n"
        for mountinfo in (m_root + m_bind + m_dotdot, m_dotdot + m_bind + m_root):
            mount_file.write_text(mountinfo)
            snap = cgroup_memory_snapshot(
                mountinfo_path=mount_file,
                cgroup_proc_path=proc_cg,
                host_available=32 * GiB,
            )
            assert snap is not None
            assert snap.verified is True
            assert min(c.hard_available_bytes for c in snap.constraints) == 1 * GiB

        # Swapped hidden-root mounts (both without '/') must fail closed regardless of order.
        m_hidden_a = f"20 1 0:21 /p {root_dir / 'p'} ro - cgroup2 cgroup2 rw\n"
        m_hidden_b = f"21 1 0:21 /p/child {bind_dir} ro - cgroup2 cgroup2 rw\n"
        for mountinfo in (m_hidden_a + m_hidden_b, m_hidden_b + m_hidden_a):
            mount_file.write_text(mountinfo)
            snap = cgroup_memory_snapshot(
                mountinfo_path=mount_file,
                cgroup_proc_path=proc_cg,
                host_available=32 * GiB,
            )
            assert snap is not None and snap.verified is False

        # 2. Hard cgroup write-behind admission uses limit - current (ignoring clean file cache)
        #    while auto sizing still sees clean reclaimable file cache (I1-B5).
        (root_dir / "p" / "child" / "memory.max").write_text(f"{4 * GiB}\n")
        (root_dir / "p" / "child" / "memory.current").write_text(f"{3 * GiB}\n")
        (root_dir / "p" / "child" / "memory.stat").write_text(
            f"inactive_file {2 * GiB}\nactive_file 0\n"
        )
        mount_file.write_text(m_root)
        hard_snap = cgroup_memory_snapshot(
            mountinfo_path=mount_file,
            cgroup_proc_path=proc_cg,
            host_available=10 * GiB,
        )
        assert hard_snap is not None and hard_snap.verified is True
        leaf_constraint = next(c for c in hard_snap.constraints if c.key[1] == "/p/child")
        assert leaf_constraint.hard_available_bytes == 1 * GiB
        assert leaf_constraint.available_bytes == 3 * GiB

        single = SimpleNamespace(rank=0, world_size=1, local_rank=0)
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: hard_snap)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(10 * GiB), memlock_limit=float("inf")
            ),
        )
        with pytest.raises(ValueError, match=r"1\.00GiB is available"):
            kv2._check_disk_write_behind_host_budget(2 * GiB, 0, 0, single)
        assert kv2._check_disk_write_behind_host_budget(1 * GiB, 0, 0, single) == 1 * GiB

        # 3. Release-epoch invalidation during sampling catches concurrent host release (I1-B4):
        #    64 MiB resident drops to 8 MiB before OS mem_available is read; retry sees fresh
        #    8 MiB committed (56 MiB uncommitted) + 64 MiB new demand > 119 MiB free -> rejects.
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        resident = [64 * MiB]
        calls = [0]
        rel_sib = object.__new__(kv2.KVCacheManagerV2)
        rel_sib.impl = SimpleNamespace(committed_bytes=lambda _lvl: resident[0])
        kv2._register_live_host_tier_quota(rel_sib, 64 * MiB)

        def _releasing_limits(_m):
            calls[0] += 1
            if calls[0] == 1:
                with kv2._host_memory_release_scope():
                    resident[0] = 8 * MiB
            return kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(119 * MiB), memlock_limit=float("inf")
            )

        monkeypatch.setattr(kv2, "get_host_memory_limits", _releasing_limits)
        try:
            with pytest.raises(ValueError, match="exceeds available host memory"):
                kv2._check_disk_write_behind_host_budget(64 * MiB, 0, 0, single)
            assert calls[0] == 2
        finally:
            kv2._unregister_live_host_tier_quota(rel_sib)

    def test_startup_stage_a_gate_negative_host_auto_and_probe_exception_sync(self, monkeypatch):
        import threading
        from types import SimpleNamespace

        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        MiB = 1 << 20
        single = SimpleNamespace(rank=0, world_size=1, local_rank=0)
        real_read_cgroup_snapshot = kv2._read_cgroup_memory_snapshot
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)

        # 1. Stage A 3-state (0/1/2) MAX gate: single-rank pre-failure in _plan_host_history_budget
        #    with sparse disabled on peer aborts BOTH ranks cleanly without hanging (I2-B1/B2).
        tls = threading.local()
        monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: tls))
        monkeypatch.setattr(kv2, "_verified_local_host_identity", lambda: "node-0")
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=2, mem_available=float(32 * GiB), memlock_limit=float("inf")
            ),
        )
        for fail_rank in (0, 1):

            def _stage_a_worker(i, fr=fail_rank):
                m = object.__new__(kv2.KVCacheManagerV2)
                m.mapping = SimpleNamespace(rank=i, world_size=2, local_rank=i)
                m._sparse_kv_offload = SimpleNamespace(host_history_size=None) if i == fr else None
                m._host_history_budget = 0
                m._sparse_batch_staging_bytes = 0
                m._remote_donor = None
                m._get_offload_sizing_config = lambda *_a, **_kw: SimpleNamespace(
                    layers=[], constraints=[], tokens_per_block=32, max_util_for_resume=1.0
                )
                m._get_host_tier_reserve_bytes = lambda *_a, **_kw: 0
                cfg = SimpleNamespace(
                    host_cache_size=None,
                    disk_cache_size=(16 * GiB if i != fr else None),
                    disk_write_behind_mib=(1024 if i != fr else 0),
                    remote_cache_config=None,
                )
                try:
                    m._plan_host_history_budget(
                        cfg,
                        tokens_per_block=32,
                        offload_error=ValueError("sparse staging rank-local failure")
                        if i == fr
                        else None,
                    )
                    return "ok"
                except Exception as exc:
                    return f"err:{type(exc).__name__}:{exc}"

            res = self._run_two_rank_comm(tls, _stage_a_worker)
            assert all(r.startswith("err:") for r in res), res
            assert "sparse staging rank-local failure" in res[fail_rank]
            assert "another rank" in res[1 - fail_rank]

        # 5. Negative host_cache_size (-1) treated as auto while explicit 0 stays 0 (I1-B12),
        #    Fabric transport adds 0 disk transfer buffer, and unbounded custom cold_page_codec_provider
        #    with active write-behind is rejected fail-closed (I1-B9/B10).
        assert kv2._is_auto_host_cache_size(None) is True
        assert kv2._is_auto_host_cache_size(-1) is True
        assert kv2._is_auto_host_cache_size(0) is False
        assert kv2._is_auto_host_cache_size(64 * MiB) is False

        assert (
            kv2._external_tier_transfer_buffer_bytes(
                None,
                has_external_tier=True,
                direct_remote_fabric=True,
            )
            == 0
        )
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(32 * GiB), memlock_limit=float("inf")
            ),
        )
        with pytest.raises(ValueError, match="custom cold-page codec"):
            kv2._check_disk_write_behind_host_budget(
                64 * MiB,
                0,
                0,
                single,
                custom_codec_unbounded=True,
            )

        # 6. Single-rank probe exceptions between allgather #1 and #2 (e.g. MemoryError in
        #    cgroup_memory_snapshot or scalar limits failure) propagate through allgather #2
        #    so the failing rank re-raises its original exception and healthy peers abort
        #    symmetrically instead of hanging (I1-B6).
        from tensorrt_llm._torch.models.checkpoints.hf import rank_striped_read_ahead as rsra

        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", real_read_cgroup_snapshot)
        monkeypatch.setattr(kv2, "_verified_local_host_identity", lambda: "host:probe-fault")
        for fault_kind in ("cgroup_memerr", "limits_err", "page_table_err"):
            tls = threading.local()
            monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: tls))

            def _cg_probe():
                if fault_kind == "cgroup_memerr" and tls.rank == 1:
                    raise MemoryError("cgroup probe")
                return rsra.CgroupMemorySnapshot(
                    host_available=32 * GiB,
                    ancestors=(),
                    constraints=(),
                    verified=True,
                    unreadable_limit=False,
                )

            def _lim_probe(_m):
                if fault_kind == "limits_err" and tls.rank == 1:
                    raise RuntimeError("limits scalar probe")
                return kv2.HostMemoryLimits(
                    local_ranks=2, mem_available=float(32 * GiB), memlock_limit=float("inf")
                )

            monkeypatch.setattr(rsra, "cgroup_memory_snapshot", _cg_probe)
            monkeypatch.setattr(kv2, "get_host_memory_limits", _lim_probe)

            def _probe_worker(rank: int):
                tls.rank = rank
                try:

                    def page_table_bytes() -> tuple[int, int]:
                        if fault_kind == "page_table_err" and rank == 1:
                            raise ValueError("invalid page table setting")
                        return (64 * MiB, 0)

                    kv2._check_disk_write_behind_host_budget(
                        64 * MiB,
                        0,
                        0,
                        SimpleNamespace(rank=rank, world_size=2, local_rank=rank),
                        shares_device_memory=False,
                        initial_page_table_bytes=page_table_bytes,
                    )
                    return ("ok", None)
                except Exception as exc:
                    return (type(exc).__name__, str(exc))

            res = self._run_two_rank_comm(tls, _probe_worker)
            if fault_kind == "cgroup_memerr":
                assert res[1] == ("MemoryError", "cgroup probe")
            elif fault_kind == "page_table_err":
                assert res[1] == ("ValueError", "invalid page table setting")
            else:
                assert res[1] == ("RuntimeError", "limits scalar probe")
            assert res[0][0] == "RuntimeError" and "another rank" in res[0][1]

    def test_cgroup_aliases_v1_hierarchy_gpu_min_quota_and_mooncake_arena(
        self, monkeypatch, tmp_path
    ):
        from types import SimpleNamespace

        from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
            cgroup_memory_snapshot,
        )
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        MiB = 1 << 20
        single = SimpleNamespace(rank=0, world_size=1, local_rank=0)

        # 1. Order-independent multi-mount cgroup v2 alias selection (I1-B2): AB == BA across
        #    normal, missing memory.max, invalid memory.max, and missing memory.current aliases,
        #    plus legitimate v2 subtree without memory controller enabled.
        for case in ("ok", "missing", "invalid", "usage", "fallback"):
            case_dir = tmp_path / f"cg_alias_{case}"
            mp_a, mp_b = case_dir / "a", case_dir / "b"
            (mp_a / "team" / "x").mkdir(parents=True)
            (mp_b / "team").mkdir(parents=True)
            if case == "fallback":
                # Only the non-prefix alias exposes the limit. Both leaves share an inode.
                (mp_b / "team" / "x").symlink_to(mp_a / "team" / "x")
            else:
                (mp_b / "team" / "x").mkdir()
            (mp_b / "team" / "memory.max").write_text("8192\n")
            (mp_b / "team" / "memory.current").write_text("0\n")
            (mp_b / "team" / "memory.stat").write_text("active_file 0\ninactive_file 0\n")
            if case == "ok":
                (mp_a / "team" / "memory.max").write_text("8192\n")
                (mp_a / "team" / "memory.current").write_text("0\n")
                (mp_a / "team" / "memory.stat").write_text("active_file 0\ninactive_file 0\n")
            elif case == "invalid":
                (mp_a / "team" / "memory.max").write_text("corrupt\n")
                (mp_a / "team" / "memory.current").write_text("0\n")
            elif case == "usage":
                (mp_a / "team" / "memory.max").write_text("8192\n")
            proc_cg = case_dir / "cgroup"
            proc_cg.write_text("0::/team/x\n")
            line_a = f"10 1 0:20 / {mp_a} ro - cgroup2 cgroup2 rw\n"
            root_b = "/other" if case == "fallback" else "/"
            line_b = f"11 1 0:20 {root_b} {mp_b} ro - cgroup2 cgroup2 rw\n"
            snaps = []
            for lines in (line_a + line_b, line_b + line_a):
                mi = case_dir / "mountinfo"
                mi.write_text(lines)
                snaps.append(
                    cgroup_memory_snapshot(
                        mountinfo_path=mi, cgroup_proc_path=proc_cg, host_available=32 * GiB
                    )
                )
            assert snaps[0] == snaps[1], case
            assert snaps[0].verified is True and snaps[0].unreadable_limit is False
            assert [(c.key, c.hard_available_bytes) for c in snaps[0].constraints] == [
                (("v2", "/team"), 8192)
            ]

        # Legitimate v2 subtree with no memory.* files stays readable with empty constraints.
        no_mem = tmp_path / "cg_no_mem"
        (no_mem / "sub").mkdir(parents=True)
        (no_mem / "cg").write_text("0::/sub\n")
        (no_mem / "mi").write_text(f"10 1 0:20 / {no_mem} ro - cgroup2 cgroup2 rw\n")
        no_mem_snap = cgroup_memory_snapshot(
            mountinfo_path=no_mem / "mi", cgroup_proc_path=no_mem / "cg", host_available=32 * GiB
        )
        assert no_mem_snap.verified is True and no_mem_snap.unreadable_limit is False
        assert no_mem_snap.constraints == ()

        # 2. Missing leaf and cgroup v1 hidden ancestor hierarchical_memory_limit fail closed (I1-B3).
        miss = tmp_path / "cg_miss"
        miss.mkdir()
        (miss / "cg").write_text("0::/absent/leaf\n")
        (miss / "mi").write_text(f"10 1 0:20 / {miss} ro - cgroup2 cgroup2 rw\n")
        miss_snap = cgroup_memory_snapshot(
            mountinfo_path=miss / "mi", cgroup_proc_path=miss / "cg", host_available=32 * GiB
        )
        assert miss_snap.verified is False and miss_snap.unreadable_limit is True

        v1_dir = tmp_path / "cg_v1_hier"
        (v1_dir / "leaf").mkdir(parents=True)
        (v1_dir / "memory.limit_in_bytes").write_text(f"{1 << 62}\n")
        (v1_dir / "memory.stat").write_text(f"hierarchical_memory_limit {2 * GiB}\n")
        (v1_dir / "leaf" / "memory.limit_in_bytes").write_text(f"{8 * GiB}\n")
        (v1_dir / "leaf" / "memory.usage_in_bytes").write_text(f"{1 * GiB}\n")
        (v1_dir / "leaf" / "memory.stat").write_text(
            f"cache 0\nhierarchical_memory_limit {2 * GiB}\n"
        )
        (v1_dir / "cg").write_text("2:memory:/leaf\n")
        (v1_dir / "mi").write_text(f"12 1 0:21 / {v1_dir} ro - cgroup cgroup rw,memory\n")
        v1_snap = cgroup_memory_snapshot(
            mountinfo_path=v1_dir / "mi", cgroup_proc_path=v1_dir / "cg", host_available=32 * GiB
        )
        assert v1_snap.verified is False and v1_snap.unreadable_limit is True

        # 3. _effective_gpu_physical_bytes delegates to native hot_tier_min_quota_bytes (I1-B15).
        fake_cfg = object()
        seen_calls = []
        monkeypatch.setattr(
            kv2._introspection,
            "hot_tier_min_quota_bytes",
            lambda cfg, grain, nd: (seen_calls.append((cfg, grain, nd)), 96 * MiB)[1],
            raising=False,
        )
        assert (
            kv2._effective_gpu_physical_bytes(
                32 * MiB, granularity=2 * MiB, num_domains=2, config=fake_cfg
            )
            == 96 * MiB
        )
        assert seen_calls == [(fake_cfg, 2 * MiB, 2)]

        # 4. Integrated GPU extra_device_bytes charges sparse arenas + reserved bytes only on
        #    integrated devices (I1-P1).
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(6 * GiB), memlock_limit=float("inf")
            ),
        )
        assert (
            kv2._check_disk_write_behind_host_budget(
                2 * GiB,
                0,
                0,
                single,
                gpu_quota=2 * GiB,
                gpu_quota_is_physical=True,
                extra_device_bytes=3 * GiB,
                shares_device_memory=False,
            )
            == 2 * GiB
        )
        with pytest.raises(ValueError, match="exceeds available host memory"):
            kv2._check_disk_write_behind_host_budget(
                2 * GiB,
                0,
                0,
                single,
                gpu_quota=2 * GiB,
                gpu_quota_is_physical=True,
                extra_device_bytes=3 * GiB,
                shares_device_memory=True,
            )

        # 5. Mooncake worker actual staging + runtime codec arena reject over-budget write-behind
        #    BEFORE pinning any pool or arena, round per-pool torch/mmap buckets (3 MiB -> 4 MiB,
        #    6 MiB -> 8 MiB), and stay strictly local (no conditional world collective) (I1-B16).
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as mc_worker

        assert mc_worker.MooncakeStoreConnectorWorker._pinned_pool_upper_bound(3 * MiB) == 4 * MiB
        assert (
            mc_worker.MooncakeStoreConnectorWorker._pinned_pool_upper_bound(
                6 * MiB, huge_page_fallback=True
            )
            == 8 * MiB
        )
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (5 * GiB, 1, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(6 * GiB), memlock_limit=float("inf")
            ),
        )
        w = object.__new__(mc_worker.MooncakeStoreConnectorWorker)
        w._kv_cache_manager = None
        w._host_tier_chain = False
        w._attention_world_size = 1
        w._config = SimpleNamespace(
            role=SimpleNamespace(loads=True, saves=False),
            stage_through_host=True,
            staging_buffer_bytes=3 * MiB,
            transfer_batch_size=1,
            global_segment_size=0,
        )
        w._async_load = True
        w._async_workers = 2
        w._node_available_bytes = 64 * GiB
        w._rank = 0
        # Single-rank mapping must NOT call Distributed.get.
        import tensorrt_llm._torch.distributed as dist_mod

        monkeypatch.setattr(
            dist_mod,
            "Distributed",
            SimpleNamespace(
                get=lambda _m: (_ for _ in ()).throw(AssertionError("unexpected collective"))
            ),
        )
        monkeypatch.setattr(
            kv2,
            "Distributed",
            SimpleNamespace(
                get=lambda _m: (_ for _ in ()).throw(AssertionError("unexpected collective"))
            ),
        )
        single_layout = SimpleNamespace(mapping=SimpleNamespace(rank=0, world_size=1, local_rank=0))
        # 2 async workers * 1 GiB/page = 2 GiB actual > 1 GiB remaining beyond 5 GiB write-behind.
        with pytest.raises(ValueError, match="exceeds available host memory"):
            w._check_write_behind_registration_budget(single_layout, 2 * GiB, None)
        # 512 MiB fits within 1 GiB remaining without touching Distributed.
        w._check_write_behind_registration_budget(single_layout, 512 * MiB, None)

        # Real _register_layout path: raw (4 MiB), async (8 MiB), and bidirectional codec (16 MiB)
        # compute staging upper bounds from layout, reject 1 byte short BEFORE any pin, and reach
        # first pin at exact fit without invoking Distributed on single rank.
        class _PinReached(Exception):
            pass

        pin_calls: list[str] = []
        w._budgeted_staging = True
        w._open_staging = lambda _addr: (
            pin_calls.append("raw"),
            (_ for _ in ()).throw(_PinReached()),
        )
        w._open_encoded_staging = lambda _addr: (
            pin_calls.append("codec"),
            (_ for _ in ()).throw(_PinReached()),
        )
        monkeypatch.setattr(mc_worker, "validate_layout", lambda _l: None)
        monkeypatch.setattr(
            mc_worker,
            "PageAddressing",
            lambda _l: SimpleNamespace(layer_group_ids=(0,), bytes_per_page=lambda _g: 3 * MiB),
        )
        codec_stub = SimpleNamespace(page_bytes=lambda _g: 3 * MiB)
        for mode, async_load, role, budget_b, codec_obj, expected_upper in (
            ("raw", False, SimpleNamespace(loads=True, saves=False), 3 * MiB, None, 4 * MiB),
            ("raw", True, SimpleNamespace(loads=True, saves=False), 6 * MiB, None, 8 * MiB),
            (
                "codec",
                False,
                SimpleNamespace(loads=True, saves=True),
                16 * MiB,
                codec_stub,
                16 * MiB,
            ),
        ):
            w._async_load = async_load
            w._async_workers = 2 if async_load else 1
            w._config = SimpleNamespace(
                role=role,
                capacity_only=False,
                stage_through_host=True,
                staging_buffer_bytes=budget_b,
                transfer_batch_size=1,
                global_segment_size=0,
            )
            lay = SimpleNamespace(
                mapping=SimpleNamespace(rank=0, world_size=1, local_rank=0),
                page_codec=codec_obj,
            )
            pin_calls.clear()
            monkeypatch.setattr(
                kv2,
                "get_host_memory_limits",
                lambda _m, _avail=5 * GiB + expected_upper - 1: kv2.HostMemoryLimits(
                    local_ranks=1, mem_available=float(_avail), memlock_limit=float("inf")
                ),
            )
            with pytest.raises(ValueError, match="exceeds available host memory"):
                w._register_layout(lay)
            assert pin_calls == []
            monkeypatch.setattr(
                kv2,
                "get_host_memory_limits",
                lambda _m, _avail=5 * GiB + expected_upper: kv2.HostMemoryLimits(
                    local_ranks=1, mem_available=float(_avail), memlock_limit=float("inf")
                ),
            )
            with pytest.raises(_PinReached):
                w._register_layout(lay)
            assert pin_calls == [mode]
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(6 * GiB), memlock_limit=float("inf")
            ),
        )

        # Two-rank collective admission: rank 0 has 5 GiB live WB (only 1 GiB left) while rank 1
        # has no local WB; both submit 2 GiB planned pinned upper -> BOTH ranks reject consistently.
        import threading

        tls = threading.local()
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (tls.cap, tls.writers, 0))
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: None)
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(dist_mod, "Distributed", SimpleNamespace(get=lambda _m: tls))
        monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: tls))

        def _wb_reg_worker(i: int, *, rank1_local_err: BaseException | None):
            tls.cap = 5 * GiB if i == 0 else 0
            tls.writers = 1 if i == 0 else 0
            lay = SimpleNamespace(mapping=SimpleNamespace(rank=i, world_size=2, local_rank=i))
            try:
                w._check_write_behind_registration_budget(
                    lay, 2 * GiB, rank1_local_err if i == 1 else None
                )
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        res_wb = self._run_two_rank_comm(tls, lambda i: _wb_reg_worker(i, rank1_local_err=None))
        assert res_wb == [kv2._HostBudgetRejected.__name__] * 2
        res_err = self._run_two_rank_comm(
            tls, lambda i: _wb_reg_worker(i, rank1_local_err=ValueError("node reserve"))
        )
        assert res_err == ["RuntimeError", "ValueError"]

    def test_page_table_replacement_estimate_and_two_rank_stage_b_resize_sync(
        self, monkeypatch, tmp_path
    ):
        import threading
        from types import SimpleNamespace

        from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
            cgroup_memory_snapshot,
        )
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        MiB = 1 << 20

        # 1. _estimate_page_table_replacement_bytes covers widening, shrinking quota, tighter
        #    max_tokens, scale/offset tensors, and per-layer metadata while keeping (0, 0) when
        #    width is provably unchanged (I1-B17).
        pt_mgr = object.__new__(kv2.KVCacheManagerV2)
        pt_mgr._ledger_tokens_per_block = 32
        pt_mgr.max_seq_len = 1024
        pt_mgr.max_blocks_per_seq = 32
        pt_mgr.num_pools = 2
        pt_mgr._index_mapper_capacity = 64
        pt_mgr.max_beam_width = 1
        pt_mgr.max_copy_beam_width = 1
        pt_mgr._use_per_layer_page_tables = False
        pt_mgr.enable_swa_scratch_reuse = False
        pt_mgr._page_table_materializer = SimpleNamespace(uses_device_staging=False)
        pt_mgr._get_max_blocks_per_seq = lambda seq: (seq + 31) // 32
        scale_off = 2 * 2 * 4
        assert pt_mgr._estimate_page_table_replacement_bytes(
            1024, gpu_quota=4 * GiB, previous_gpu_quota=1 * GiB, max_tokens=None
        ) == (0, 0)
        wide_h, wide_d = pt_mgr._estimate_page_table_replacement_bytes(
            2048, gpu_quota=4 * GiB, previous_gpu_quota=1 * GiB, max_tokens=None
        )
        wide_tbl = 2 * 64 * 1 * 2 * 64 * 4
        assert wide_h == wide_tbl + scale_off and wide_d == 0
        pt_mgr._page_table_materializer = SimpleNamespace(uses_device_staging=True)
        wide_h_stg, wide_d_stg = pt_mgr._estimate_page_table_replacement_bytes(
            2048, gpu_quota=4 * GiB, previous_gpu_quota=1 * GiB, max_tokens=None
        )
        assert wide_h_stg == wide_tbl + scale_off and wide_d_stg == wide_tbl + 64 * 4 + scale_off
        pt_mgr._page_table_materializer = SimpleNamespace(uses_device_staging=False)
        shrink_h, _ = pt_mgr._estimate_page_table_replacement_bytes(
            1024, gpu_quota=512 * MiB, previous_gpu_quota=1 * GiB, max_tokens=None
        )
        assert shrink_h == 2 * 64 * 1 * 2 * 32 * 4 + scale_off
        tight_h, _ = pt_mgr._estimate_page_table_replacement_bytes(
            1024, gpu_quota=4 * GiB, previous_gpu_quota=1 * GiB, max_tokens=512
        )
        assert tight_h == 2 * 64 * 1 * 2 * 16 * 4 + scale_off
        pt_mgr._use_per_layer_page_tables = True
        pt_mgr.num_attention_op_pools = 3
        pl_h, pl_d = pt_mgr._estimate_page_table_replacement_bytes(
            2048, gpu_quota=4 * GiB, previous_gpu_quota=1 * GiB, max_tokens=None
        )
        pl_meta = 3 * 2 * (8 + 3 * 4)
        pl_scratch_beg_end = 2 * 64 * 4
        pl_scratch_slots = 2 * 64 * 64 * 4
        assert pl_h == wide_tbl + scale_off + pl_meta + 2 * pl_scratch_beg_end + pl_scratch_slots
        assert pl_d == (
            wide_tbl
            + 3 * 64 * 1 * 2 * 64 * 4
            + 4
            + pl_meta
            + 64 * 4
            + 2 * pl_scratch_beg_end
            + pl_scratch_slots
            + 64 * 8
        )

        # 6b. Cgroup v1 unlimited mount root stays unverified so two ranks in different namespaces
        #     seeing the same 8 GiB entity under different canonical paths (/tenant/job vs /job)
        #     still sum node demand (12 GiB > 8 GiB) and reject (I1-B3).
        v1_ns = tmp_path / "cg_v1_ns"
        (v1_ns / "tenant" / "job").mkdir(parents=True)
        for p, lim in (
            (v1_ns, 1 << 62),
            (v1_ns / "tenant", 1 << 62),
            (v1_ns / "tenant" / "job", 8 * GiB),
        ):
            (p / "memory.limit_in_bytes").write_text(f"{lim}\n")
            (p / "memory.usage_in_bytes").write_text("0\n")
            (p / "memory.stat").write_text(
                f"hierarchical_memory_limit {lim}\ntotal_inactive_file 0\ntotal_cache 0\n"
                "total_dirty 0\ntotal_writeback 0\ntotal_shmem 0\n"
            )
        (v1_ns / "cg_host").write_text("2:memory:/tenant/job\n")
        (v1_ns / "mi_host").write_text(f"12 1 0:21 / {v1_ns} ro - cgroup cgroup rw,memory\n")
        v1_ok_snap = cgroup_memory_snapshot(
            mountinfo_path=v1_ns / "mi_host",
            cgroup_proc_path=v1_ns / "cg_host",
            host_available=32 * GiB,
        )
        assert v1_ok_snap.verified is False and v1_ok_snap.unreadable_limit is False
        assert v1_ok_snap.constraints[0].hard_available_bytes == 8 * GiB

        # 7. Two-rank Stage B local_error propagation (I2-B2), _resize_tier_synced fatal poison
        #    propagation, and _grow_host_tier_into_unpinned_history unequal current quota (I4-B4).
        tls = threading.local()
        monkeypatch.setattr(kv2, "Distributed", SimpleNamespace(get=lambda _m: tls))
        monkeypatch.setattr(kv2, "poison_reason", lambda: None)

        def _stage_b_worker(i):
            try:
                kv2._resolve_host_memory_for_sizing(
                    SimpleNamespace(rank=i, world_size=2, local_rank=i),
                    local_debt=0,
                    local_error=RuntimeError("mamba layer mismatch on rank 1") if i == 1 else None,
                )
                return ("ok", "")
            except Exception as exc:
                return (type(exc).__name__, str(exc))

        sb_res = self._run_two_rank_comm(tls, _stage_b_worker)
        assert sb_res[1] == ("RuntimeError", "mamba layer mismatch on rank 1")
        assert sb_res[0][0] == "RuntimeError" and "another rank" in sb_res[0][1]

        def _resize_fatal_worker(i):
            def _bad_resize(_lvl, _q):
                if i == 1:
                    raise kv2.CorruptedError("shrink poisoned rank 1")
                return True

            impl = SimpleNamespace(resize=_bad_resize)
            try:
                kv2._resize_tier_synced(
                    impl, kv2.GPU_LEVEL, 4 * GiB, SimpleNamespace(rank=i, world_size=2)
                )
                return ("ok", "")
            except Exception as exc:
                return (type(exc).__name__, str(exc))

        rf_res = self._run_two_rank_comm(tls, _resize_fatal_worker)
        assert all(kind == "CorruptedError" for kind, _ in rf_res), rf_res

        # Unequal current host quotas across ranks (rank 0 at 8 GiB == target, rank 1 at 6 GiB)
        # must stay synchronized in both grow and rollback without deadlocking.
        for reject_rank1 in (False, True):
            resize_log: list[list[int]] = [[], []]

            def _unequal_grow_worker(i, rej=reject_rank1):
                cur = 8 * GiB if i == 0 else 6 * GiB
                q = [cur]

                def _rsz(_lvl, target):
                    resize_log[i].append(int(target))
                    if rej and i == 1 and target > cur:
                        return False
                    q[0] = int(target)
                    return True

                m = object.__new__(kv2.KVCacheManagerV2)
                m.mapping = SimpleNamespace(rank=i, world_size=2, local_rank=i)
                m._host_history_budget = 4 * GiB
                m._host_pinnable_bytes = 12 * GiB if i == 0 else 16 * GiB
                m._sparse_batch_staging_bytes = 0
                m._get_host_backed_pool_bytes = lambda: 4 * GiB
                m.impl = SimpleNamespace(
                    get_quota=lambda lvl: 16 * GiB if lvl == kv2.GPU_LEVEL else q[0],
                    resize=_rsz,
                )
                m._grow_host_tier_into_unpinned_history()
                return q[0]

            monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (0, 0, 0))
            monkeypatch.setattr(kv2, "_uncommitted_live_host_tier_bytes", lambda **_kw: 0)
            g_res = self._run_two_rank_comm(tls, _unequal_grow_worker)
            assert resize_log[0] == []
            if reject_rank1:
                assert g_res == [8 * GiB, 6 * GiB]
                assert resize_log[1] == [8 * GiB, 6 * GiB]
            else:
                assert g_res == [8 * GiB, 8 * GiB]
                assert resize_log[1] == [8 * GiB]

    def test_cgroup_parent_reconcile_startup_page_table_and_subclass_tiers(self, tmp_path):
        from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
            cgroup_memory_snapshot,
        )
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2

        MiB = 1 << 20

        # 1. Cgroup v2 narrow readable child bind mount cannot mask an unreadable parent (I1),
        #    and non-root v2 finite memory.high + memory.current with missing memory.max fails closed (I7).
        narrow = tmp_path / "cg_narrow"
        mp_wide, mp_narrow = narrow / "wide", narrow / "narrow"
        self._write_cgroup_node(mp_wide, "/team", max_val="corrupt", stat=None)
        self._write_cgroup_node(mp_wide, "/team/x", max_val=str(16 * GiB), stat=None)
        self._write_cgroup_node(mp_narrow, "/sub", max_val=str(16 * GiB), stat=None)
        (narrow / "cg").write_text("0::/team/x\n")
        line_wide = f"10 1 0:20 / {mp_wide} ro - cgroup2 cgroup2 rw\n"
        line_narrow = f"11 1 0:20 /team/x {mp_narrow}/sub ro - cgroup2 cgroup2 rw\n"
        narrow_snaps = []
        for lines in (line_wide + line_narrow, line_narrow + line_wide):
            mi = narrow / "mi"
            mi.write_text(lines)
            narrow_snaps.append(
                cgroup_memory_snapshot(
                    mountinfo_path=mi, cgroup_proc_path=narrow / "cg", host_available=32 * GiB
                )
            )
        assert narrow_snaps[0] == narrow_snaps[1]
        assert narrow_snaps[0].unreadable_limit is True and narrow_snaps[0].verified is False

        v2_high = tmp_path / "cg_v2_high_only"
        (v2_high / "team").mkdir(parents=True)
        (v2_high / "team" / "memory.high").write_text(f"{4 * GiB}\n")
        (v2_high / "team" / "memory.current").write_text(f"{1 * GiB}\n")
        (v2_high / "cg").write_text("0::/team\n")
        (v2_high / "mi").write_text(f"10 1 0:20 / {v2_high} ro - cgroup2 cgroup2 rw\n")
        v2_high_snap = cgroup_memory_snapshot(
            mountinfo_path=v2_high / "mi", cgroup_proc_path=v2_high / "cg", host_available=32 * GiB
        )
        assert v2_high_snap.unreadable_limit is True and v2_high_snap.verified is False

        # 2. Initial page-table estimate shares _page_table_bytes with replacement estimate (I3/I8).
        from types import SimpleNamespace

        pt_mgr = object.__new__(kv2.KVCacheManagerV2)
        pt_mgr._ledger_tokens_per_block = 32
        pt_mgr.max_seq_len = 2048
        pt_mgr.max_blocks_per_seq = 16
        pt_mgr.num_pools = 2
        pt_mgr._index_mapper_capacity = 64
        pt_mgr.max_beam_width = 1
        pt_mgr.max_copy_beam_width = 1
        pt_mgr._use_per_layer_page_tables = False
        pt_mgr.enable_swa_scratch_reuse = False
        pt_mgr._page_table_materializer = SimpleNamespace(uses_device_staging=False)
        pt_mgr.max_attention_window_vec = [2048, 512]
        pt_mgr._get_max_blocks_per_seq = lambda seq: (seq + 31) // 32
        init_h, init_d = pt_mgr._estimate_initial_page_table_bytes(max_tokens=None, config=None)
        repl_h, repl_d = pt_mgr._estimate_page_table_replacement_bytes(
            2048, gpu_quota=4 * GiB, previous_gpu_quota=1 * GiB, max_tokens=None
        )
        assert (init_h, init_d) == (repl_h, repl_d)
        assert init_h == 2 * 64 * 1 * 2 * 64 * 4 + 2 * 2 * 4

        # 3. Heterogeneous buffer sizes in the same lifecycle group select per-layer page tables.
        het_cfg = kv2.KVCacheManagerConfigPy(
            tokens_per_block=32,
            cache_tiers=[kv2.GpuCacheTierConfig(quota=1 * GiB)],
            layers=[
                kv2.AttentionLayerConfig(
                    layer_id=kv2.LayerId(0),
                    buffers=[kv2.BufferConfig(role=kv2.Role.KEY, size=128)],
                    sliding_window_size=None,
                    num_sink_tokens=None,
                ),
                kv2.AttentionLayerConfig(
                    layer_id=kv2.LayerId(1),
                    buffers=[kv2.BufferConfig(role=kv2.Role.KEY, size=256)],
                    sliding_window_size=None,
                    num_sink_tokens=None,
                ),
            ],
        )
        het_host, het_dev = pt_mgr._estimate_initial_page_table_bytes(None, config=het_cfg)
        # pt_mgr has max_batch_size=64 rows, max_blocks_per_seq=64, 1 lifecycle pool, 2 op pools.
        het_table = 64 * 64 * 2 * 4
        het_meta = 2 * 2 * (8 + 3 * 4)
        het_scratch_beg_end = 1 * 64 * 4
        het_scratch_slots = 1 * 64 * 64 * 4
        assert het_host == het_table + 8 + het_meta + 2 * het_scratch_beg_end + het_scratch_slots
        assert het_dev == (
            3 * het_table
            + 4
            + het_meta
            + 64 * 4
            + 2 * het_scratch_beg_end
            + het_scratch_slots
            + 64 * 8
        )

        # 4. Appending remote tiers via _append_cache_tiers preserves subclass-added cache_tiers (I9).
        base_gpu = kv2.GpuCacheTierConfig(quota=1 * GiB)
        subclass_extra = kv2.HostCacheTierConfig(quota=512 * MiB)
        remote_tier = kv2.HostCacheTierConfig(quota=256 * MiB)
        cfg_sub = kv2.KVCacheManagerConfigPy(
            tokens_per_block=32,
            cache_tiers=[base_gpu, subclass_extra],
            layers=[],
        )
        updated = kv2._append_cache_tiers(cfg_sub, [remote_tier])
        assert [(type(t), int(t.quota)) for t in updated.cache_tiers] == [
            (kv2.GpuCacheTierConfig, 1 * GiB),
            (kv2.HostCacheTierConfig, 512 * MiB),
            (kv2.HostCacheTierConfig, 256 * MiB),
        ]
        assert kv2._append_cache_tiers(cfg_sub, []) is cfg_sub

    def test_auto_host_expansion_clamps_to_hard_cgroup_cap_without_shrinking_explicit(
        self, monkeypatch
    ):
        from types import SimpleNamespace

        from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
            CgroupMemoryConstraint,
            CgroupMemorySnapshot,
        )
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig

        MiB = 1 << 20
        single = SimpleNamespace(rank=0, world_size=1, local_rank=0)

        # Auto host-tier expansion clamps to hard cgroup cap under active write-behind,
        # keeps existing exact-fit resident host tier without double-deduction, and still
        # rejects explicit host_cache_size that exceeds hard headroom (IO-J).
        monkeypatch.setattr(kv2, "_gpu_alloc_granularity", lambda _q: 2 * MiB)
        monkeypatch.setattr(kv2, "_host_alloc_granularity", lambda _q: 64 * MiB)
        monkeypatch.setattr(kv2, "is_device_integrated", lambda: False)
        monkeypatch.setattr(kv2, "_disk_write_behind_snapshot", lambda: (1 * GiB, 1, 0))
        monkeypatch.setattr(
            kv2,
            "get_host_memory_limits",
            lambda _m: kv2.HostMemoryLimits(
                local_ranks=1, mem_available=float(20 * GiB), memlock_limit=float("inf")
            ),
        )

        def _make_auto_exp_mgr(init_host: int, committed_host: int, final_gpu: int = 8 * GiB):
            return self._make_expansion_v2_manager(
                single,
                init_gpu=1 * GiB,
                final_gpu=final_gpu,
                init_host=init_host,
                committed_host=committed_host,
            )

        # Soft cgroup headroom = 20 GiB (reclaimable page cache), hard = 3 GiB.
        # Current host tier = 1 GiB (1 GiB committed), uncommitted WB = 1 GiB -> hard_cap = 3 GiB.
        hard_3g_snap = CgroupMemorySnapshot(
            host_available=20 * GiB,
            ancestors=(("v2", "/job"),),
            constraints=(
                CgroupMemoryConstraint(
                    key=("v2", "/job"), available_bytes=20 * GiB, hard_available_bytes=3 * GiB
                ),
            ),
            verified=True,
            unreadable_limit=False,
        )
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: hard_3g_snap)

        mgr_clamp, q_clamp, _ = _make_auto_exp_mgr(init_host=1 * GiB, committed_host=1 * GiB)
        kv2._register_live_host_tier_quota(mgr_clamp, 1 * GiB)
        try:
            auto_cfg = KvCacheConfig(use_kv_cache_manager_v2=True, max_gpu_total_bytes=8 * GiB)
            assert mgr_clamp.expand_from_estimation(auto_cfg, max_seq_len=512) is True
            # Clamped to 3 GiB (1 GiB resident + 2 GiB growth + 1 GiB WB == 3 GiB hard), NOT 8 GiB.
            assert q_clamp[kv2.CACHE_LEVEL1] == 3 * GiB
        finally:
            kv2._unregister_live_host_tier_quota(mgr_clamp)

        # Explicit host_cache_size=4 GiB under the same 3 GiB hard cap is NEVER silently shrunk.
        mgr_exp, q_exp, exp_resize = _make_auto_exp_mgr(init_host=1 * GiB, committed_host=1 * GiB)
        kv2._register_live_host_tier_quota(mgr_exp, 1 * GiB)
        try:
            exp_cfg = KvCacheConfig(
                use_kv_cache_manager_v2=True, max_gpu_total_bytes=8 * GiB, host_cache_size=4 * GiB
            )
            with pytest.raises(ValueError, match="exceeds available host memory"):
                mgr_exp.expand_from_estimation(exp_cfg, max_seq_len=512)
            exp_resize.assert_not_called()
            assert q_exp[kv2.CACHE_LEVEL1] == 1 * GiB
        finally:
            kv2._unregister_live_host_tier_quota(mgr_exp)

        # Exact-fit existing resident host tier (4 GiB committed) with 1 GiB hard == 1 GiB WB
        # succeeds at 4 GiB with zero double-deduction.
        hard_1g_snap = CgroupMemorySnapshot(
            host_available=20 * GiB,
            ancestors=(("v2", "/job"),),
            constraints=(
                CgroupMemoryConstraint(
                    key=("v2", "/job"), available_bytes=20 * GiB, hard_available_bytes=1 * GiB
                ),
            ),
            verified=True,
            unreadable_limit=False,
        )
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: hard_1g_snap)
        mgr_exact, q_exact, _ = _make_auto_exp_mgr(init_host=4 * GiB, committed_host=4 * GiB)
        kv2._register_live_host_tier_quota(mgr_exact, 4 * GiB)
        try:
            auto_cfg = KvCacheConfig(use_kv_cache_manager_v2=True, max_gpu_total_bytes=8 * GiB)
            assert mgr_exact.expand_from_estimation(auto_cfg, max_seq_len=512) is True
            assert q_exact[kv2.CACHE_LEVEL1] == 4 * GiB
        finally:
            kv2._unregister_live_host_tier_quota(mgr_exact)

        # _grow_host_tier_into_unpinned_history also clamps to hard cgroup cap under active WB.
        monkeypatch.setattr(kv2, "_read_cgroup_memory_snapshot", lambda: hard_3g_snap)
        grow_q = {kv2.GPU_LEVEL: 8 * GiB, kv2.CACHE_LEVEL1: 2 * GiB}
        grow_m = object.__new__(kv2.KVCacheManagerV2)
        grow_m.mapping = single
        grow_m._host_history_budget = 6 * GiB
        grow_m._host_pinnable_bytes = 12 * GiB
        grow_m._sparse_batch_staging_bytes = 0
        grow_m._get_host_backed_pool_bytes = lambda: 0
        grow_m.kv_cache_manager_py_config = kv2.KVCacheManagerConfigPy(
            tokens_per_block=32,
            cache_tiers=[
                kv2.GpuCacheTierConfig(quota=8 * GiB),
                kv2.HostCacheTierConfig(quota=2 * GiB),
            ],
            layers=[],
        )
        grow_m.impl = SimpleNamespace(
            get_quota=lambda lvl: grow_q[lvl],
            committed_bytes=lambda lvl: 2 * GiB if lvl == kv2.CACHE_LEVEL1 else 0,
            resize=lambda lvl, val: (grow_q.__setitem__(lvl, int(val)) or True),
        )
        kv2._register_live_host_tier_quota(grow_m, 2 * GiB)
        try:
            grow_m._grow_host_tier_into_unpinned_history()
            # 2 GiB committed + 2 GiB growth + 1 GiB WB == 3 GiB hard cap -> clamped to 4 GiB, NOT 8 GiB.
            assert grow_q[kv2.CACHE_LEVEL1] == 4 * GiB
        finally:
            kv2._unregister_live_host_tier_quota(grow_m)
