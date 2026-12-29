# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measured late donation on a fake node (meminfo, cgroup v2, driver files, clock)."""

import dataclasses
import fcntl
import json
import os
import select
import signal
import threading
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import store_host_donor as shd

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
#: Reference node: 1430 GiB, 4 GPUs, a job cgroup of 1278.8 GiB.
MEMTOTAL = 1430 * GIB
CGROUP = int(1278.8 * GIB)


class FakeNode:
    """One node: meminfo, job cgroup and GPU files under ``root``."""

    def __init__(self, root, *, limit=CGROUP, usage=0, job="77"):
        self.root, self.limit, self.usage, self.job = root, limit, usage, job
        (root / "gpus").mkdir(parents=True)
        for index in range(4):
            (root / "gpus" / f"0000:0{index}:00.0").mkdir()
        (root / "dev").mkdir()
        (root / "proc_cgroup").write_text(f"0::/job_{job}/step_0\n")
        self.cg = root / "cg" / f"job_{job}"
        (self.cg / "step_0").mkdir(parents=True)
        self.write()

    def write(self):
        free = MEMTOTAL - self.usage - 10 * GIB
        (self.root / "meminfo").write_text(
            f"MemTotal: {MEMTOTAL // 1024} kB\nMemFree: {free // 1024} kB\n"
            f"Buffers: 0 kB\nCached: {10 * GIB // 1024} kB\nShmem: {GIB // 1024} kB\n"
        )
        if self.limit is not None:
            (self.cg / "memory.max").write_text(f"{self.limit}\n")
        # 10 GiB of page cache, 1 GiB of it shared memory: nonfile == usage.
        (self.cg / "memory.current").write_text(f"{self.usage + 9 * GIB}\n")
        (self.cg / "memory.stat").write_text(f"anon {self.usage}\nfile {10 * GIB}\nshmem {GIB}\n")

    def grow(self, size):
        self.usage += size
        self.write()

    def job_memory(self):
        return shd.cgroup_memory(str(self.root / "proc_cgroup"), str(self.root / "cg"))

    def numa(self, _node):
        return {"MemFree": (MEMTOTAL - self.usage) // 2, "FilePages": 0, "SReclaimable": 0}


class FakeClock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class ChargingStore:
    """A Mooncake client whose segments charge the node, like pinned memory."""

    def __init__(self, node):
        self.node = node

    def setup(self, hostname, metadata, size, buffer, protocol, device, master):
        self.node.grow(size + buffer)
        return 0

    def get_hostname(self):
        return "10.0.0.2:12001"

    def allocate_and_mount_segment(self, size, protocol, location):
        self.node.grow(size)
        return {"ret": 0, "allocated_size": size, "segment_ids": [f"s{self.node.usage}"]}

    def unmount_and_free_segment(self, ids, grace):
        return 0

    def close(self):
        return 0


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.setattr(shd, "_ACTIVE", None)
    yield
    shd._ACTIVE = None


@pytest.fixture
def logs(monkeypatch):
    lines = []
    for level in ("info", "warning", "error"):
        monkeypatch.setattr(shd.logger, level, lambda msg: lines.append(msg))
    return lines


def records(lines, tag):
    prefix = f"{shd.LOG_TAG}_{tag} "
    return [json.loads(msg[len(prefix) :]) for msg in lines if msg.startswith(prefix)]


def donor_on(
    node,
    tmp_path,
    clock,
    *,
    rank=0,
    local_size=4,
    numa_nodes=(0, 1),
    late_delay_seconds=0.0,
    start=True,
    **measured,
):
    measured = shd.MeasuredAuto(**{"first_lend_needs_slope": False, **measured})
    donor = shd.StoreHostDonor(
        master="10.0.0.1:8700",
        shares=shd.plan_shares(0, 0, list(numa_nodes), rank, local_size),
        rank=rank,
        local_rank=rank,
        local_size=local_size,
        device_name="mlx5_0",
        local_hostname="10.0.0.2",
        numa_nodes=list(numa_nodes),
        measured=measured,
        probes=shd.MeasuredProbes(
            meminfo_path=str(node.root / "meminfo"),
            gpu_proc_dir=str(node.root / "gpus"),
            dev_dir=str(node.root / "dev"),
            registry_path=str(tmp_path / "registry.json"),
            environ={"SLURM_JOB_ID": node.job, "SLURM_JOB_END_TIME": str(int(clock() + 3600))},
            clock=clock,
            scontrol=lambda job: None,
        ),
        head_role=lambda master, hosts: (False, "test"),
        job_memory=node.job_memory,
        node_lock=str(tmp_path / "node.lock"),
        store_factory=lambda: ChargingStore(node),
        bind_thread=lambda numa: None,
        meminfo=node.numa,
        late_delay_seconds=late_delay_seconds,
    )
    if start:
        donor.start_startup()
        donor.wait_startup()
    return donor


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, (100 * GIB, "room")),
        ({"slope": None, "require_slope": True}, (0, "slope_unknown")),
        ({"slope": GIB / 30}, (0, "growth_guard")),
        ({"max_lent_per_node": 40 * GIB, "lent_unit": 20 * GIB}, (0, "max_lent")),
        # A late donor: the node's other donors already lent the whole cap.
        (
            {"max_lent_per_node": 100 * GIB, "lent_node": 100 * GIB, "usage": 800 * GIB},
            (0, "max_lent"),
        ),
        # A zero buffer lends while the usage holds still.
        ({"node_buffer": 0, "usage": 950 * GIB}, (25 * GIB, "room")),
        ({"usage": 899 * GIB}, (0, "no_room")),
        # A donor registered after a lend and raised the buffer past the room.
        ({"usage": 950 * GIB, "lent_node": 300 * GIB}, (0, "buffer_short")),
    ],
)
def test_measured_lend_rule(overrides, expected):
    terms = dict(
        node_budget=1000 * GIB,
        node_buffer=100 * GIB,
        usage=700 * GIB,
        lent_node=0,
        lent_unit=0,
        weight=2,
        active_gpus=4,
        max_lent_per_node=None,
        slope=0.0,
        seconds_left=3600,
        require_slope=False,
        granularity=GIB,
        min_segment=2 * GIB,
    )
    amount, reason, _ = shd.measured_lend(**{**terms, **overrides})
    # The node has 200 GiB of room; this donor stands for half its GPUs.
    assert (amount, reason) == expected


def test_slope_job_end_and_node_probes(tmp_path):
    samples = [(t, 100 * GIB + t * GIB // 60) for t in range(0, 601, 30)]
    assert shd.growth_slope(samples, 600, 900, 240) == pytest.approx(GIB / 60, rel=1e-6)
    assert shd.growth_slope(samples[:5], 120, 900, 240) is None
    assert shd.job_end_epoch({"SLURM_JOB_END_TIME": "2000"}) == (2000.0, "SLURM_JOB_END_TIME")
    assert shd.job_end_epoch({"SLURM_JOB_ID": "5"}, scontrol=lambda job: 3e3) == (3e3, "scontrol")
    assert shd.job_end_epoch({"SLURM_JOB_ID": "5"}, scontrol=lambda job: None)[1] == "unknown"
    node = FakeNode(tmp_path, usage=100 * GIB)
    assert shd.node_gpu_count(str(tmp_path / "gpus"), str(tmp_path / "dev")) == 4
    # Total - free - cache + shared memory == usage + 1 GiB of shared memory.
    assert shd.node_used_nonfile(str(tmp_path / "meminfo")) == 101 * GIB
    with open(tmp_path / "meminfo", "a") as handle:  # 8 GiB of the cache is mlocked
        handle.write(f"Unevictable: {8 * GIB // 1024} kB\n")
    assert shd.node_used_nonfile(str(tmp_path / "meminfo")) == 109 * GIB
    with open(tmp_path / "meminfo", "a") as handle:  # the file LRUs: 1 GiB is reclaimable
        handle.write(f"Active(file): {GIB // 1024} kB\nInactive(file): 0 kB\n")
    assert shd.node_used_nonfile(str(tmp_path / "meminfo")) == 109 * GIB
    with open(tmp_path / "meminfo", "a") as handle:  # 8 GiB of resident anon is mlocked
        handle.write(f"Unevictable: {16 * GIB // 1024} kB\n")
    assert shd.node_used_nonfile(str(tmp_path / "meminfo")) == 109 * GIB
    assert node.job_memory()["nonfile"] == 100 * GIB


def test_lend_never_exceeds_budget_and_buffer(tmp_path, logs):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=1077 * GIB)
    # One 4-GPU worker; ranks 0 and 2 own a NUMA node each.
    donors = [donor_on(node, tmp_path, clock, rank=r, min_segment=GIB) for r in (0, 2)]
    budget, buffer = CGROUP, 4 * 36 * GIB  # min(4 x 1430/4, 1278.8): the cgroup binds
    for _ in range(3):
        for donor in donors:
            donor._auto_pass()
            assert node.usage <= budget - buffer
        clock.now += 300
    lends = records(logs, "AUTO_LEND")
    assert lends and all(r["budget"] == budget and r["buffer"] == buffer for r in lends)
    # 1278.8 - 144 - 1079 (usage and two 1 GiB transfer buffers) leaves 55.8 GiB.
    assert sum(d._auto_lent for d in donors) == 54 * GIB
    assert budget - buffer - node.usage < 2 * GIB
    node.grow(-20 * GIB)  # the workload frees memory: with a flat slope, a pass tops up
    for _ in range(10):
        clock.now += 30
        for donor in donors:
            donor._auto_sample()
    assert sum(donor._auto_pass()["amount"] for donor in donors) >= 18 * GIB
    assert node.usage <= budget - buffer and sum(d._auto_lent for d in donors) >= 72 * GIB


def test_colocated_cgroups_count_the_whole_node(tmp_path, logs):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    assert donor._auto_pass()["usage_source"] == "job_cgroup_nonfile"
    # A donor of another job step's container registers on the same node: its
    # memory is outside this cgroup, so the node's larger usage counts.
    registry = shd.NodeRegistry(str(tmp_path / "registry.json"), node.job)
    registry.put("other", {"weight": 2, "lent": 0, "cgroup": "other-cgroup"})
    record = donor._auto_pass()
    assert record["foreign_cgroup_donors"] == 1 and record["active_gpus"] == 4
    assert record["usage_source"] == "node_meminfo_nonfile_colocated"
    assert record["usage"] == shd.node_used_nonfile(str(node.root / "meminfo")) > node.usage


def test_registry_keeps_other_live_jobs_and_close_leaves_it(tmp_path, logs):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    path = str(tmp_path / "registry.json")
    # A live donor of another job on the node, and an entry an earlier job left.
    shd.NodeRegistry(path, "other-job").put("live", {"weight": 4, "lent": 100 * GIB})
    with open(path) as handle:
        data = json.load(handle)
    data["units"]["gone"] = {"job": "earlier-job", "weight": 4, "lent": GIB, "ts": 0}
    with open(path, "w") as handle:
        json.dump(data, handle)
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    record = donor._auto_pass()
    # Other jobs' donors do not count against this job's budget.
    assert record["donors_on_node"] == 1 and record["active_gpus"] == 2
    assert record["reason"] == "room" and donor._auto_lent > 0
    assert donor.close()
    assert shd.NodeRegistry(path, node.job).units() == {}
    # The other job's live loan survives this job's writes; the stale one is dropped.
    assert list(shd.NodeRegistry(path, "other-job").units()) == ["live"]
    assert shd.NodeRegistry(path, "earlier-job").units() == {}


def test_an_unreadable_registry_is_never_overwritten(tmp_path):
    # A transient read failure must not let a write erase every other loan.
    path = tmp_path / "registry.json"
    path.write_text("{not json")
    with pytest.raises(ValueError):
        shd.NodeRegistry(str(path), "job").put("unit", {"weight": 1, "lent": 0})
    assert path.read_text() == "{not json"


def test_the_node_budget_never_exceeds_its_memory_and_a_new_scope_restarts_the_slope(
    tmp_path, logs
):
    # Co-located workers of the job count 8 GPUs on a 4-GPU node without a
    # cgroup limit: the budget stays at the node's memory.
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", limit=None, usage=600 * GIB)
    shd.NodeRegistry(str(tmp_path / "registry.json"), node.job).put(
        "other", {"weight": 6, "lent": 0}
    )
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    assert donor._auto_pass()["budget"] == MEMTOTAL
    # Samples of another usage scope do not continue the slope.
    donor._auto_sample()
    clock.now += 30
    donor._auto_sample()
    assert len(donor._auto_samples) == 2
    donor._auto_node = lambda: {"usage": 600 * GIB, "lent_node": 0, "usage_source": "other"}
    donor._auto_sample()
    assert len(donor._auto_samples) == 1
    donor.close()


def test_an_unusable_registry_refuses_startup(tmp_path, logs):
    # Without its registry entry a donor's uncharged segment could never be
    # published to the job's other servers: it refuses to start instead.
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    (tmp_path / "registry.json").write_text("{not json")
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,), start=False)
    with pytest.raises(RuntimeError, match="cannot use the node registry"):
        donor.start_startup()
    # Nothing was allocated, and the unreadable file was left alone.
    assert node.usage == 600 * GIB and donor._startup_thread is None
    assert (tmp_path / "registry.json").read_text() == "{not json"
    donor._probes.registry_path = None
    with pytest.raises(RuntimeError, match="needs the node registry"):
        donor.start_startup()


def test_a_rank_without_a_share_checks_the_registry_and_each_account_has_its_own(
    tmp_path, logs, monkeypatch
):
    # Ranks 0 and 2 own the two NUMA shares; rank 1 can still adopt its
    # connector's EGM segment, so it must be able to write the registry too.
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    donor = donor_on(node, tmp_path, clock, rank=1, start=False)
    assert donor.shares == []

    def read_only(registry, units):
        raise PermissionError("read-only registry")

    with monkeypatch.context() as patch:
        patch.setattr(shd.NodeRegistry, "_write", read_only)
        with pytest.raises(RuntimeError, match="cannot use the node registry"):
            donor.start_startup()
    # The lock directory is shared with other accounts: one registry per account.
    default = dataclasses.replace(donor._probes, registry_path="")
    other = shd.StoreHostDonor(
        master="10.0.0.1:8700",
        shares=[],
        rank=1,
        local_rank=1,
        local_size=4,
        device_name="mlx5_0",
        local_hostname="10.0.0.2",
        numa_nodes=[0, 1],
        measured=shd.MeasuredAuto(),
        probes=default,
        head_role=lambda master, hosts: (False, "test"),
        job_memory=node.job_memory,
        node_lock=str(tmp_path / "node.lock"),
        store_factory=lambda: ChargingStore(node),
        bind_thread=lambda numa: None,
        meminfo=node.numa,
    )
    assert other._probes.registry_path == str(tmp_path / f"measured-registry-{os.getuid()}.json")


def test_an_egm_lend_waits_for_a_writable_registry(tmp_path, logs, monkeypatch):
    # A late EGM segment can turn out uncharged, which the job's other
    # servers learn only through the registry: no lend while it takes no writes.
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    donor.egm = True
    lends = []
    monkeypatch.setattr(donor, "_auto_lend_locked", lambda amount: lends.append(amount))

    def full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(shd.NodeRegistry, "put", full)
    record = donor._auto_pass()
    assert record["reason"] == "registry_unwritable" and record["amount"] == 0
    assert lends == []
    monkeypatch.undo()
    donor.egm = False
    donor.close()


def test_a_registry_entry_outlives_its_owners_late_delay(tmp_path, logs):
    # A donor refreshes its entry only once its late delay and its wait for
    # traffic are over; another job keeps the entry that much longer.
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    delay = 3 * 24 * 3600.0
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,), late_delay_seconds=delay)
    path = str(tmp_path / "registry.json")
    with open(path) as handle:
        data = json.load(handle)
    (unit,) = data["units"].values()
    quiet = delay + shd.MeasuredAuto().traffic_timeout_seconds
    assert unit["quiet_s"] == quiet
    # Seen from another PID namespace, of another job or the same one, 2 days
    # later and past the lifetime: kept while the owner holds its liveness lock.
    for age, kept in ((2 * 24 * 3600.0, True), (quiet + shd.NodeRegistry.STALE_SECONDS + 1, True)):
        unit_at = dict(unit, ns="another-namespace", ts=unit["ts"] - age)
        with open(path, "w") as handle:
            json.dump({"units": {"owner": unit_at}}, handle)
        for job in ("other-job", node.job):
            assert ("owner" in shd.NodeRegistry(path, job)._all_live()) is kept
    donor.close()  # releases the lock: the stale entry is abandoned
    assert "owner" not in shd.NodeRegistry(path, node.job)._all_live()


def test_an_uncharged_egm_segment_of_another_server_stops_measured_lending(tmp_path, logs):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    path = str(tmp_path / "registry.json")
    # A co-located server of the same job found a segment its cgroup missed.
    shd.NodeRegistry(path, node.job).put(
        "other-server", {"weight": 2, "lent": 0, "egm_uncharged": True}
    )
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    record = donor._auto_pass()
    assert record["reason"] == "egm_uncharged" and record["amount"] == 0
    assert donor._auto_lent == 0
    donor.close()


def test_a_measured_pass_holds_until_a_fixed_donors_failed_stop_lands(tmp_path, logs, monkeypatch):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    source = donor_on(node, tmp_path, clock, rank=2, start=False)
    source.measured = None  # a fixed donor of the job, on the same lock and registry
    source._retry_fixed_uncharged = lambda: None  # the test runs the retry below
    write = shd.NodeRegistry._write
    monkeypatch.setattr(shd.NodeRegistry, "_write", lambda *a: (_ for _ in ()).throw(OSError()))
    with source._node_serialized():
        assert source._hold_pending_stop()  # before its EGM setup
        source._publish_fixed_uncharged(None)  # the segment is uncharged; the write fails
    monkeypatch.setattr(shd.NodeRegistry, "_write", write)  # writes recover before the retry
    peer, lends = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,)), []
    peer.egm = True  # an EGM peer, whose registry write check passes again
    monkeypatch.setattr(peer, "_auto_lend_locked", lambda amount: lends.append(amount))
    record = peer._auto_pass()
    assert record["reason"] == "egm_uncharged" and record["amount"] == 0 and lends == []
    source._publish_fixed_uncharged(None)  # the retry lands: the registry entry holds
    assert not os.path.exists(shd._pending_stop_path(source._auto_registry()))
    peer.egm = False
    peer.close()


def test_close_leaves_the_registry_while_another_donor_holds_the_lock(tmp_path, logs, monkeypatch):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    path = str(tmp_path / "registry.json")
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    assert donor._auto_pass()["reason"] == "room"
    # A co-located donor holds the node lock while this one closes: close waits for
    # it (a refused attempt reads the holder, os.pread) despite its own stop being set.
    fd = os.open(str(tmp_path / "node.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    attempting, pread, closed = threading.Event(), os.pread, []
    monkeypatch.setattr(os, "pread", lambda *a: (attempting.set(), pread(*a))[1])
    closer = threading.Thread(target=lambda: closed.append(donor.close()))
    closer.start()
    try:
        assert attempting.wait(30) and closed == []
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        closer.join(30)
        os.close(fd)
    assert closed == [True]
    assert shd.NodeRegistry(path, node.job).units() == {}


def test_growth_guard_holds_then_resamples_before_the_first_lend(tmp_path, logs):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", limit=1400 * GIB, usage=600 * GIB)
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,), min_segment=GIB)
    # 2.2 GiB/min over the hour left uses up the 72 GiB buffer.
    for _ in range(10):
        clock.now += 30
        node.grow(int(1.1 * GIB))
        donor._auto_sample()
    held = donor._auto_pass()
    assert held["reason"] == "growth_guard" and held["amount"] == 0
    assert held["end_source"] == "SLURM_JOB_END_TIME"
    m = donor.measured
    delays = [donor._auto_next_delay(False, held) for _ in range(m.guard_resamples + 1)]
    # Quick passes up to the cap, then the normal cadence; the count starts again.
    assert delays == [m.guard_resample_seconds] * m.guard_resamples + [m.topup_seconds]
    assert donor._auto_next_delay(False, held) == m.guard_resample_seconds
    # A lend that failed backs off, doubling, then falls back to the cadence.
    failed = [donor._auto_next_delay(True) for _ in range(m.lend_retries + 2)]
    # The quick passes start again after the normal-cadence one.
    assert failed == [30.0, 60.0, 120.0, m.topup_seconds, 30.0]
    donor._auto_lent = GIB  # after the first lend a hold waits for the cadence
    assert donor._auto_next_delay(False, held) == m.topup_seconds


def test_context_server_waits_for_its_first_request(tmp_path, logs, monkeypatch):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    monkeypatch.setattr(shd, "TRAFFIC_POLL_S", 0.0)
    seen = iter([False, False, True])
    donor.wait_traffic, donor.traffic_probe = True, lambda: next(seen)
    assert donor._auto_wait_traffic() and next(seen, None) is None
    # No request: it lends anyway once the wait times out.
    probes = []

    def idle():
        probes.append(clock())
        clock.now += 600
        return False

    donor.traffic_probe = idle
    assert donor._auto_wait_traffic() and len(probes) == 3
    # A closed donor stops waiting and does not lend.
    donor.close()
    assert not donor._auto_wait_traffic()


def test_measured_sizing_needs_a_shared_node_lock():
    # Co-located donors split one node budget through the registry beside the
    # lock; a private /dev/shm per container would give each its own registry.
    config = SimpleNamespace(late_size_per_node="auto", late_auto=None, late_measured=object())
    with pytest.raises(RuntimeError, match="late_measured"):
        shd.start_store_host_donor(config, rank=0, local_rank=0, local_size=4, environ={})


def test_late_sizing_from_config():
    measured = SimpleNamespace(
        buffer_per_gpu="8GiB",
        head_buffer_per_gpu="90GiB",
        budget_per_gpu="339.2GiB",
        max_lent_per_node=None,
        head_hosts=["h0"],
    )
    config = SimpleNamespace(late_size_per_node="auto", late_auto=None, late_measured=measured)
    auto, parsed, late = shd._late_sizing(config, {})
    assert auto is None and late == 0
    assert dataclasses.asdict(parsed) == {
        **dataclasses.asdict(shd.MeasuredAuto()),
        "buffer_per_gpu": 8 * GIB,
        "head_buffer_per_gpu": 90 * GIB,
        "budget_per_gpu": int(339.2 * GIB),
        "head_hosts": ("h0",),
    }
    with pytest.raises(ValueError, match="exactly one"):
        shd._late_sizing(SimpleNamespace(**{**config.__dict__, "late_auto": object()}), {})


def test_a_late_donor_that_breaks_the_buffer_holds_and_logs_the_shortfall_once(tmp_path, logs):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=1200 * GIB)
    # A donor of this job lent 528 GiB before this one registered and doubled the buffer.
    cgroup = shd.cgroup_identity(node.job_memory()["path"])
    registry = shd.NodeRegistry(str(tmp_path / "registry.json"), node.job)
    registry.put("early", {"weight": 2, "lent": 528 * GIB, "cgroup": cgroup})
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    first, second = donor._auto_pass(), donor._auto_pass()
    assert first["reason"] == second["reason"] == "buffer_short" and donor._auto_lent == 0
    assert first["node_room"] == CGROUP - 4 * 36 * GIB - node.usage < 0
    assert sum("AUTO_BUFFER_SHORT" in line for line in logs) == 1
    donor.close()


def test_a_registry_membership_change_restarts_the_slope(tmp_path, logs):
    # A charged donor leaves while its memory stays: the same usage minus fewer
    # lends would read as growth, so its samples start over.
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    cgroup = shd.cgroup_identity(node.job_memory()["path"])
    registry = shd.NodeRegistry(str(tmp_path / "registry.json"), node.job)
    registry.put("charged", {"weight": 2, "lent": 16 * GIB, "cgroup": cgroup})
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    for _ in range(2):
        donor._auto_sample()
        clock.now += 30
    registry.remove("charged")
    donor._auto_sample()
    assert [usage for _, usage in donor._auto_samples] == [node.usage]
    donor.close()


def test_a_measured_lend_needs_its_sockets_memory(tmp_path, logs):
    clock = FakeClock()
    node = FakeNode(tmp_path / "node", usage=600 * GIB)
    donor = donor_on(node, tmp_path, clock, local_size=2, numa_nodes=(0,))
    donor._meminfo, meminfo = (lambda _node: {}), donor._meminfo
    held = donor._auto_pass()  # a node budget is no room on the socket: retried
    assert held["amount"] == 0 and held["lend_failed"] and donor._auto_lent == 0
    readings = iter([meminfo(0)])  # the fit reads memory, the final check none
    donor._meminfo, usage = (lambda node: next(readings, {})), node.usage
    with donor._node_serialized():
        lent, (segment,) = donor._auto_lend_locked(64 * GIB)
    assert lent == segment["bytes"] == donor._auto_lent == 0 and node.usage == usage
    assert "unreadable" in segment["failures"][0]["error"] and not donor._measured_lending
    donor._meminfo = meminfo
    for _ in range(9):  # the first pass is over: a lend needs a slope again
        donor._auto_sample()
        clock.now += 30
    assert donor._auto_pass()["amount"] > 0
    donor.close()


def test_a_reused_pid_and_a_forked_child_do_not_keep_an_entry(tmp_path):
    path = str(tmp_path / "registry.json")
    registry = shd.NodeRegistry(path, "job")
    registry.put("owner", {"weight": 1, "lent": 0})
    unit = registry.units()["owner"]
    assert unit["start"] == shd.NodeRegistry._start_time(os.getpid()) is not None

    def rewrite(**fields):
        with open(path, "w") as handle:
            json.dump({"units": {"owner": dict(unit, **fields)}}, handle)

    rewrite(start="0")  # the PID now names another process
    assert "owner" not in registry.units()
    # Seen from another PID namespace past its lifetime: kept while the lock is held.
    rewrite(ns="another-namespace", ts=0)
    read_end, write_end = os.pipe()
    ready_read, ready_write = os.pipe()
    child = os.fork()
    if child == 0:  # holds no copy of the owner's lock once forked
        os.close(write_end)
        os.write(ready_write, b"1")
        os.read(read_end, 1)
        os._exit(0)
    try:
        os.close(read_end)
        os.close(ready_write)  # a child that exits early ends the read
        assert select.select([ready_read], [], [], 60)[0], "the child never got ready"
        assert os.read(ready_read, 1) == b"1"
        assert "owner" in registry.units()
        os.close(shd.NodeRegistry._held.pop(registry._live_path(unit["live"])))
        assert "owner" not in registry.units()  # while the child still runs
    finally:
        for fd in (write_end, ready_read):
            os.close(fd)
        os.kill(child, signal.SIGKILL)  # ends a child that hangs; reaped below either way
        os.waitpid(child, 0)
