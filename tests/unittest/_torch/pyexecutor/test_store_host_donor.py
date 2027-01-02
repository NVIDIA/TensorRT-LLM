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
"""Unit tests for the store host donor (host memory lent to a Mooncake pool).

Runs without Mooncake, without a GPU and without NUMA hardware: the store
client, the thread memory binding and the NUMA meminfo are injected.
"""

import contextlib
import inspect
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import store_host_donor as shd

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
MIB = 1 << 20


class FakeStore:
    """Records what a donor does with a Mooncake client."""

    instances = []

    def __init__(self, *, can_mount=True, setup_status=0, mount_result=None):
        self.calls = []
        self.setup_args = None
        self.setup_thread = None
        self.setup_status = setup_status
        self.mount_result = mount_result
        self.closed = False
        if not can_mount:
            self.allocate_and_mount_segment = None
        FakeStore.instances.append(self)

    def setup(self, *args):
        self.setup_args = args
        self.setup_thread = threading.current_thread().name
        self.calls.append(("setup", args[2]))
        return self.setup_status

    def get_hostname(self):
        return f"{self.setup_args[0]}:{12000 + len(FakeStore.instances)}"

    def allocate_and_mount_segment(self, size, protocol, location):
        self.calls.append(("mount", size, protocol, location))
        if self.mount_result is not None:
            return self.mount_result
        # Mooncake rounds a mount up to whole 16 MiB slabs.
        allocated = -(-size // shd.SLAB_BYTES) * shd.SLAB_BYTES
        return {"ret": 0, "allocated_size": allocated, "segment_ids": [f"seg-{location}-{size}"]}

    def unmount_and_free_segment(self, ids, grace):
        self.calls.append(("unmount", list(ids), grace))
        return 0

    def close(self):
        self.calls.append(("close",))
        self.closed = True
        return 0


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    FakeStore.instances = []
    monkeypatch.setattr(shd, "_ACTIVE", None)
    # No production node lock: a live donor on the test host must not block a test.
    monkeypatch.setattr(shd, "NODE_LOCK_PATH", None)
    # Tests size shares far beyond the test host: no real cgroup bound by default.
    monkeypatch.setattr(
        shd, "_default_job_memory", lambda: {"limit": None, "nonfile": None, "path": None}
    )
    monkeypatch.delenv(shd.DISABLE_ENV, raising=False)
    monkeypatch.delenv(shd.MASTER_ENV, raising=False)
    monkeypatch.delenv(shd.CONFIG_PATH_ENV, raising=False)
    # The EGM latch writes MC_* variables; setenv first, so teardown restores
    # keys the latch creates.
    for name in (*shd._EGM_ENV_SET, *shd._EGM_ENV_POP):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    yield
    shd._ACTIVE = None


@pytest.fixture
def logs(monkeypatch):
    lines = []
    for level in ("info", "warning", "error"):
        monkeypatch.setattr(
            shd.logger, level, lambda msg, _level=level: lines.append((_level, msg))
        )
    return lines


def records(lines, tag):
    prefix = f"{shd.LOG_TAG}_{tag} "
    return [
        json.loads(msg[len(prefix) :].split("; ")[0]) for _, msg in lines if msg.startswith(prefix)
    ]


def plenty(_node):
    return {"MemFree": 4096 * GIB, "FilePages": 0, "SReclaimable": 0}


def make_donor(shares, *, factory=None, bound=None, meminfo=plenty, **kwargs):
    bound = [] if bound is None else bound

    def bind(node):
        bound.append((node, threading.current_thread().name))

    return shd.StoreHostDonor(
        master="10.0.0.1:8700",
        shares=shares,
        rank=kwargs.pop("rank", 0),
        local_rank=0,
        local_size=4,
        device_name=kwargs.pop("device_name", "mlx5_0"),
        local_hostname="10.0.0.2",
        store_factory=factory or FakeStore,
        bind_thread=bind,
        meminfo=meminfo,
        **kwargs,
    )


# -- plan -------------------------------------------------------------------


def test_plan_four_ranks_two_sockets():
    owners = {rank: shd.plan_shares(512 * GIB, 64 * GIB, [0, 1], rank, 4) for rank in range(4)}
    assert owners[0] == [shd.DonorShare(0, 256 * GIB, 32 * GIB)]
    assert owners[2] == [shd.DonorShare(1, 256 * GIB, 32 * GIB)]
    assert owners[1] == [] and owners[3] == []


@pytest.mark.parametrize(
    "args",
    [
        (3, 0, [0, 1], 0, 4),
        (2, 1, [0, 1], 0, 4),
        (2, 2, [0, 0], 0, 4),
        (2, 2, [], 0, 4),
        (-2, 2, [0, 1], 0, 4),
        (2, 2, [0, 1], 4, 4),
    ],
)
def test_plan_rejects(args):
    with pytest.raises(ValueError):
        shd.plan_shares(*args)


# -- topology -----------------------------------------------------------------


def test_cpu_numa_nodes_skip_memory_only_and_disallowed(tmp_path):
    root = tmp_path / "node"
    for node, cpus in ((0, "0-71"), (1, "72-143"), (2, ""), (3, "\n"), (4, "144-150")):
        (root / f"node{node}").mkdir(parents=True)
        (root / f"node{node}" / "cpulist").write_text(cpus)
    (root / "possible").write_text("0-4")
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nMems_allowed_list:\t0-3\n")
    assert shd.cpu_numa_nodes(str(root), str(status)) == [0, 1]
    status.write_text("Name:\tpython\n")
    assert shd.cpu_numa_nodes(str(root), str(status)) == [0, 1, 4]


def test_host_used_counts_host_pages_only(tmp_path):
    root = tmp_path / "node"

    def node(n, cpus, **kb):
        (root / f"node{n}").mkdir(parents=True)
        (root / f"node{n}" / "cpulist").write_text(cpus)
        lines = "".join(f"Node {n} {key}: {value} kB\n" for key, value in kb.items())
        (root / f"node{n}" / "meminfo").write_text(lines)

    page_cache = dict(MemTotal=1000, MemFree=100, FilePages=500, Shmem=50, SReclaimable=20)
    node(0, "0-3", **page_cache)  # 1000 - (100 + (500 - 50) + 20) = 430
    node(63, "4-7", **page_cache)  # not filtered by Mems_allowed
    # A GPU memory node: the driver's device memory is not host use, host pages there are.
    node(4, "", MemTotal=9000, MemFree=10, AnonPages=7, Shmem=3)
    assert shd.host_used_bytes(str(root)) == (430 + 430 + 10) * 1024
    (root / "node4" / "meminfo").write_text("Node 4 MemFree: 10 kB\n")
    assert shd.host_used_bytes(str(root)) is None
    assert shd.host_used_bytes(str(tmp_path / "missing")) is None


def test_node_numa_disagreement():
    peers = [("a", [0, 1]), ("a", [0, 1]), ("b", [0]), ("a", None)]
    assert shd.node_numa_disagreement(peers, "a") is None
    reason = shd.node_numa_disagreement(peers + [("a", [1])], "a")
    assert reason is not None and reason.startswith("store_host_donor: ranks on a")


# -- master ---------------------------------------------------------------------


def test_resolve_master_order(tmp_path):
    config = tmp_path / "mooncake.json"
    config.write_text(json.dumps({"master_server_address": "10.0.0.9:50051"}))
    env = {shd.MASTER_ENV: "10.0.0.8:8700", shd.CONFIG_PATH_ENV: str(config)}
    assert shd.resolve_master("10.0.0.7:1", env) == "10.0.0.7:1"
    assert shd.resolve_master(None, env) == "10.0.0.8:8700"
    assert shd.resolve_master(None, {shd.CONFIG_PATH_ENV: str(config)}) == "10.0.0.9:50051"
    with pytest.raises(ValueError, match="needs the Mooncake master"):
        shd.resolve_master(None, {})
    with pytest.raises(ValueError, match="neither host:port"):
        shd.resolve_master("10.0.0.7", {})
    # A manifest supplies the pool's metadata server and protocol.
    manifest = SimpleNamespace(
        master_server_address="10.0.0.6:50051", metadata_server="etcd://m:2379", protocol="rdma"
    )
    waits = []
    pool = shd.resolve_pool_settings(
        "file:///run/pool.json",
        {},
        resolve_pool=lambda _p, t: waits.append(t) or manifest,
        timeout=5,
    )
    assert (pool.master, pool.metadata_server, waits) == ("10.0.0.6:50051", "etcd://m:2379", [5])

    def late(_path, _timeout):
        raise TimeoutError("Raise mooncake_store.master_timeout")

    with pytest.raises(TimeoutError, match="store_host_donor.master_timeout"):
        shd.resolve_pool_settings("file:///run/pool.json", {}, resolve_pool=late)
    config.write_text(json.dumps({"master_server_address": "10.0.0.9:50051", "protocol": "tcp"}))
    pool = shd.resolve_pool_settings(None, {shd.CONFIG_PATH_ENV: str(config)})
    assert pool.protocol == "tcp" and pool.metadata_server == "P2PHANDSHAKE"
    # A tcp pool is refused: its segments are committed only when written.
    with pytest.raises(ValueError, match="rdma pool"):
        shd._build_donor(
            SimpleNamespace(
                numa_nodes=[0],
                startup_size_per_node=GIB,
                late_size_per_node=0,
                master=None,
                protocol="rdma",
                device_name="mlx5_0",
                master_timeout=60.0,
            ),
            0,
            0,
            1,
            {shd.CONFIG_PATH_ENV: str(config)},
            None,
            {},
        )
    # The file is only a fallback: an override wins even when the file is not an object.
    config.write_text("[]")
    env = {shd.CONFIG_PATH_ENV: str(config)}
    assert shd.resolve_master("10.0.0.7:1", env) == "10.0.0.7:1"
    assert shd.resolve_master(None, {**env, shd.MASTER_ENV: "10.0.0.8:8700"}) == "10.0.0.8:8700"
    with pytest.raises(ValueError, match="needs the Mooncake master"):
        shd.resolve_master(None, env)


# -- lifecycle ------------------------------------------------------------------


def test_startup_then_late_same_client_then_retire(logs):
    bound = []
    donor = make_donor([shd.DonorShare(1, 256 * GIB, 32 * GIB)], bound=bound)
    donor.start_startup()
    donor.register_late()
    (store,) = FakeStore.instances
    assert store.setup_args == (
        "10.0.0.2",
        "P2PHANDSHAKE",
        256 * GIB,
        GIB,
        "rdma",
        "mlx5_0",
        "10.0.0.1:8700",
    )
    assert store.calls[1] == ("mount", 32 * GIB, "rdma", "cpu:1")
    # Every registration ran on its own thread bound to the share's node.
    assert [node for node, _ in bound] == [1, 1]
    assert store.setup_thread == bound[0][1] != threading.current_thread().name
    registered = records(logs, "REGISTERED")
    assert [(r["phase"], r["numa_node"], r["bytes"], r["client"]) for r in registered] == [
        ("startup", 1, 256 * GIB, "new"),
        ("late", 1, 32 * GIB, "same"),
    ]
    assert registered[1]["segment_ids"] == [f"seg-cpu:1-{32 * GIB}"]
    assert donor.summary()["registered_bytes"] == 288 * GIB

    assert donor.close()
    # Late segment unmounted before the client carrying it closes.
    assert store.calls[2:] == [("unmount", [f"seg-cpu:1-{32 * GIB}"], 0), ("close",)]
    assert [(r["phase"], r["ok"]) for r in records(logs, "RETIRED")] == [
        ("late", True),
        ("startup", True),
    ]
    assert donor.close()  # idempotent
    assert len(store.calls) == 4


def test_failed_late_unmount_keeps_parent_client_until_retry(logs):
    donor = make_donor([shd.DonorShare(0, 8 * GIB, 2 * GIB)])
    donor.start_startup()
    donor.wait_startup()
    (store,) = FakeStore.instances
    store.mount_result = {"ret": 0, "allocated_size": 2 * GIB, "segment_ids": ["a", "b"]}
    donor.register_late()
    results = iter([0, -1, 0])
    unmounted = []
    store.unmount_and_free_segment = lambda ids, grace: (unmounted.append(ids), next(results))[1]
    assert not donor.close()
    # Segment b failed to unmount, so the client carrying it stays open.
    assert not store.closed
    assert donor.summary()["registered_bytes"] == 10 * GIB
    (failed,) = records(logs, "RETIRE_FAILED")
    assert failed["phase"] == "late" and failed["pending_segment_ids"] == ["b"]
    # A later close retries only b, then closes the client.
    assert donor.close()
    assert unmounted == [["a"], ["b"], ["b"]]
    assert store.closed and donor.summary()["registered_bytes"] == 0


def test_rank_without_share_does_nothing():
    donor = make_donor([])
    donor.start_startup()
    donor.register_late()
    donor.schedule_late()
    assert FakeStore.instances == [] and donor.close()


@pytest.mark.parametrize("node", [0, 1])
def test_new_client_gets_the_full_device_list(node):
    devices = "mlx5_0,mlx5_1,mlx5_2,mlx5_3"
    donor = make_donor([shd.DonorShare(node, GIB, 0)], device_name=devices)
    donor.start_startup()
    donor.wait_startup()
    assert FakeStore.instances[0].setup_args[5] == devices
    assert donor.close()


def test_stalled_startup_times_out_and_stays_open():
    release = threading.Event()

    class Stalled(FakeStore):
        def setup(self, *args):
            release.wait(30)
            return super().setup(*args)

    assert (
        inspect.signature(shd.StoreHostDonor.wait_startup).parameters["timeout"].default
        == shd.STARTUP_TIMEOUT_S
    )
    donor = make_donor([shd.DonorShare(0, GIB, 0)], factory=Stalled)
    donor.start_startup()
    try:
        with pytest.raises(TimeoutError, match="still running"):
            donor.wait_startup(0.05)
        # Not released: the registration can still finish.
        assert not donor._closed
    finally:
        release.set()
        donor.wait_startup(30)
        assert donor.close() and FakeStore.instances[0].closed


def test_stalled_late_registration_times_out_and_stays_open(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    class Stalled(FakeStore):
        def allocate_and_mount_segment(self, *args):
            entered.set()
            release.wait(30)
            return super().allocate_and_mount_segment(*args)

    donor = make_donor([shd.DonorShare(0, GIB, GIB)], factory=Stalled)
    donor.start_startup()
    donor.wait_startup()
    monkeypatch.setattr(shd, "STARTUP_TIMEOUT_S", 0.05)
    try:
        with pytest.raises(TimeoutError, match="late registration still running"):
            donor.register_late()
        assert entered.wait(30) and not donor._closed
        # The stalled thread is never replaced, so close() still joins it.
        with pytest.raises(RuntimeError, match="a late registration is still running"):
            donor.register_late()
    finally:
        release.set()
        assert donor.close()
    (store,) = FakeStore.instances
    assert any(call[0] == "unmount" for call in store.calls) and store.closed


def test_setup_failure_surfaces_at_wait(logs):
    donor = make_donor([shd.DonorShare(0, 8 * GIB, 0)], factory=lambda: FakeStore(setup_status=-1))
    donor.start_startup()
    with pytest.raises(RuntimeError, match="startup registration failed"):
        donor.wait_startup()
    assert records(logs, "REGISTERED") == []
    # The failed client is closed by the setup path itself, not by donor.close().
    (store,) = FakeStore.instances
    assert store.closed
    assert donor.close()


def test_bad_mount_receipt_is_retired_and_raised(logs):
    bad = {"ret": 0, "allocated_size": 1, "segment_ids": ["seg-x"]}
    donor = make_donor(
        [shd.DonorShare(0, 8 * GIB, 2 * GIB)], factory=lambda: FakeStore(mount_result=bad)
    )
    donor.start_startup()
    with pytest.raises(RuntimeError, match="allocate_and_mount_segment failed"):
        donor.register_late()
    (store,) = FakeStore.instances
    assert ("unmount", ["seg-x"], 0) in store.calls
    assert donor.close() and store.closed


def test_mount_rounded_up_to_whole_slabs_is_accepted(logs):
    donor = make_donor([shd.DonorShare(0, GIB, 500 * MIB)])
    donor.start_startup()
    donor.register_late()
    (late,) = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert late["bytes"] == 512 * MIB
    assert donor.close()


def test_headroom_counts_the_client_transfer_buffer():
    def twelve(_node):
        return {"MemFree": 12 * GIB, "FilePages": 0, "SReclaimable": 0}

    # 8 GiB share + 16 GiB transfer buffer + 1 GiB headroom > 12 GiB on the node.
    donor = make_donor([shd.DonorShare(0, 8 * GIB, 0)], meminfo=twelve, local_buffer_size=16 * GIB)
    donor.start_startup()
    with pytest.raises(RuntimeError) as failure:
        donor.wait_startup()
    assert "transfer buffer" in str(failure.value.__cause__ or failure.value)
    assert FakeStore.instances == []


def test_cgroup_room_refuses_fixed_startup_before_allocating():
    job = {"limit": 10 * GIB, "nonfile": 3 * GIB, "path": "/job"}
    # 8 GiB share + 1 GiB local buffer > 7 GiB room, with ample NUMA memory.
    donor = make_donor([shd.DonorShare(0, 8 * GIB, 0)], job_memory=lambda: job)
    donor.start_startup()
    with pytest.raises(RuntimeError) as failure:
        donor.wait_startup()
    assert "memory cgroup" in str(failure.value.__cause__ or failure.value)
    assert FakeStore.instances == []
    job["nonfile"] = GIB // 2
    donor = make_donor([shd.DonorShare(0, 8 * GIB, 0)], job_memory=lambda: job)
    donor.start_startup()
    donor.wait_startup()
    assert len(FakeStore.instances) == 1 and donor.close()


def test_no_node_lock_refuses_before_allocating(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    blocked = tmp_path / "file" / "node.lock"  # its directory cannot be created
    donor = make_donor([shd.DonorShare(0, 2 * GIB, 0)], node_lock=str(blocked))
    donor.start_startup()
    with pytest.raises(RuntimeError) as failure:
        donor.wait_startup()
    assert "node-local lock" in str(failure.value.__cause__ or failure.value)
    assert FakeStore.instances == []


def test_an_unsafe_node_lock_directory_is_refused(tmp_path, monkeypatch):
    locks = tmp_path / "locks"
    locks.mkdir()
    # Writable by others without the sticky bit: the lock file could be swapped.
    locks.chmod(0o777)
    donor = make_donor([shd.DonorShare(0, 2 * GIB, 0)], node_lock=str(locks / "node.lock"))
    donor.start_startup()
    with pytest.raises(RuntimeError) as failure:
        donor.wait_startup()
    assert "sticky bit" in str(failure.value.__cause__ or failure.value)
    assert FakeStore.instances == []


def test_every_account_shares_the_default_node_lock(tmp_path, monkeypatch):
    monkeypatch.delenv(shd.NODE_LOCK_DIR_ENV, raising=False)
    lock = tmp_path / "trtllm-store-host-donor" / "node.lock"
    monkeypatch.setattr(shd, "NODE_LOCK_PATH", str(lock))
    # Even under a restrictive umask, no other account is sent to a private fallback.
    umask = os.umask(0o077)
    try:
        with shd.node_lock():
            pass
    finally:
        os.umask(umask)
    # Sticky like /tmp, and a lock file any account can open.
    assert lock.parent.stat().st_mode & 0o7777 == 0o1777
    assert lock.stat().st_mode & 0o777 == 0o666
    assert [p.name for p in lock.parent.iterdir()] == ["node.lock"]


def test_an_unusable_default_node_lock_refuses_before_allocating(tmp_path, monkeypatch):
    monkeypatch.delenv(shd.NODE_LOCK_DIR_ENV, raising=False)
    (tmp_path / "file").write_text("")
    # The default directory cannot be created: no other path is tried.
    monkeypatch.setattr(shd, "NODE_LOCK_PATH", str(tmp_path / "file" / "locks" / "node.lock"))
    donor = make_donor([shd.DonorShare(0, 2 * GIB, 0)])
    donor.start_startup()
    with pytest.raises(RuntimeError) as failure:
        donor.wait_startup()
    assert "node-local lock" in str(failure.value.__cause__ or failure.value)
    assert FakeStore.instances == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file"]


def test_a_named_lock_directory_is_used_and_never_falls_back(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    shared = tmp_path / "host-shared"
    shared.mkdir(mode=0o700)
    monkeypatch.setenv(shd.NODE_LOCK_DIR_ENV, str(shared))
    assert shd.node_lock_path() == (str(shared / "node.lock"), True)
    with shd.node_lock():
        with open(shared / "node.lock") as other:
            # Another donor opening the named directory finds it held.
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # A private fallback would not serialize the other containers' donors.
    monkeypatch.setenv(shd.NODE_LOCK_DIR_ENV, str(tmp_path / "not-mounted"))
    with pytest.raises(RuntimeError, match="node-local lock"):
        with shd.node_lock():
            pass
    assert not (tmp_path / "not-mounted").exists()


def test_node_lock_wait_is_bounded_per_holder(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    lock = tmp_path / "locks" / "node.lock"
    lock.parent.mkdir(mode=0o700)
    with open(lock, "w") as holder:
        # Another owner holds the lock and never lets go.
        fcntl.flock(holder, fcntl.LOCK_EX)
        holder.write("pid 1")
        holder.flush()
        monkeypatch.setattr(shd, "JOIN_TIMEOUT_S", 0.3)
        donor = make_donor([shd.DonorShare(0, 2 * GIB, 0)], node_lock=str(lock))
        donor.start_startup()
        with pytest.raises(RuntimeError) as failure:
            donor.wait_startup()
        assert "held by pid 1" in str(failure.value.__cause__)
        # close() during a wait ends it quietly.
        monkeypatch.setattr(shd, "JOIN_TIMEOUT_S", 60.0)
        donor = make_donor([shd.DonorShare(0, 2 * GIB, 0)], node_lock=str(lock))
        donor.start_startup()
        assert donor.close()
        donor.wait_startup()
    assert FakeStore.instances == []


def test_late_bound_does_not_count_the_wait_for_the_node_lock(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    lock = tmp_path / "locks" / "node.lock"
    lock.parent.mkdir(mode=0o700)
    donor = make_donor([shd.DonorShare(0, GIB, GIB)], node_lock=str(lock))
    donor.start_startup()
    donor.wait_startup()
    monkeypatch.setattr(shd, "STARTUP_TIMEOUT_S", 0.2)
    with open(lock, "w") as holder:
        # Another owner registers for 0.8 s, longer than this rank's bound.
        fcntl.flock(holder, fcntl.LOCK_EX)
        timer = threading.Timer(0.8, fcntl.flock, (holder, fcntl.LOCK_UN))
        timer.start()
        try:
            donor.register_late()
        finally:
            timer.join()
    (store,) = FakeStore.instances
    assert ("mount", GIB, "rdma", "cpu:0") in store.calls
    assert donor.close()


def test_bind_failure_never_reaches_mooncake():
    def broken_bind(_node):
        raise OSError(22, "Invalid argument")

    donor = shd.StoreHostDonor(
        master="h:1",
        shares=[shd.DonorShare(0, GIB, 0)],
        rank=0,
        local_rank=0,
        local_size=1,
        local_hostname="h",
        store_factory=FakeStore,
        bind_thread=broken_bind,
        meminfo=plenty,
    )
    donor.start_startup()
    with pytest.raises(RuntimeError):
        donor.wait_startup()
    assert FakeStore.instances == []


def test_delayed_late_registers_in_background():
    donor = make_donor([shd.DonorShare(0, GIB, GIB)], late_delay_seconds=0.05)
    try:
        donor.start_startup()
        donor.schedule_late()
        donor._late_thread.join(30)
        assert not donor._late_thread.is_alive()
        assert donor.summary()["registered_bytes"] == 2 * GIB
    finally:
        assert donor.close()


def test_failed_late_launch_keeps_startup_releasable(monkeypatch):
    donor = make_donor([shd.DonorShare(0, 8 * GIB, 2 * GIB)], late_delay_seconds=5)
    donor.start_startup()
    donor.wait_startup()

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patch:
        patch.setattr(shd.threading.Thread, "start", no_thread)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            donor.schedule_late()
    (store,) = FakeStore.instances
    assert donor.close() and store.closed


def test_close_during_delay_skips_late():
    donor = make_donor([shd.DonorShare(0, GIB, GIB)], late_delay_seconds=30)
    waiting = threading.Event()

    class SignallingStop(threading.Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    donor._stop = SignallingStop()
    donor.start_startup()
    donor.schedule_late()
    # Close only once the late worker is inside its delay.
    assert waiting.wait(30)
    started = time.monotonic()
    assert donor.close()
    assert time.monotonic() - started < 5
    (store,) = FakeStore.instances
    assert [c[0] for c in store.calls] == ["setup", "close"]


# -- process-wide entry point -----------------------------------------------------


def config(**fields):
    base = dict(
        master=None,
        protocol="rdma",
        device_name="mlx5_0",
        startup_size_per_node="512GiB",
        late_size_per_node="64GiB",
        numa_nodes=None,
        local_buffer_size="1GiB",
        local_hostname="10.0.0.2",
        late_mode="auto",
        late_delay_seconds=0.0,
        late_auto=None,
        master_timeout=60.0,
        hbm_lend_size_per_gpu=0,
    )
    base.update(fields)
    return SimpleNamespace(**base)


def test_start_entry_point(monkeypatch, logs):
    monkeypatch.setenv(shd.MASTER_ENV, "10.0.0.1:8700")
    donor = shd.start_store_host_donor(
        config(),
        rank=6,
        local_rank=2,
        local_size=4,
        numa_nodes=[0, 1],
        store_factory=FakeStore,
        bind_thread=lambda node: None,
        meminfo=plenty,
    )
    assert donor is not None and shd.active_donor() is donor
    assert donor.shares == [shd.DonorShare(1, 256 * GIB, 32 * GIB)]
    (plan,) = records(logs, "PLAN")
    assert plan["owned"][0]["numa_node"] == 1 and plan["master"] == "10.0.0.1:8700"
    assert plan["late_per_node"] == 64 * GIB and plan["late_auto"] is None
    donor.register_late()
    with pytest.raises(RuntimeError, match="already active"):
        shd.start_store_host_donor(config(), rank=6, local_rank=2, local_size=4, numa_nodes=[0, 1])
    assert shd.close_active_donor() and shd.active_donor() is None
    assert shd.close_active_donor()


def test_start_refuses_unbindable_threads_and_device_discovery(monkeypatch):
    def denied(_node):
        raise OSError(1, "Operation not permitted")

    kwargs = dict(rank=0, local_rank=0, local_size=1, numa_nodes=[0], store_factory=FakeStore)
    # Refused at start (before model load), naming the capability; the slot is released.
    with pytest.raises(PermissionError, match="SYS_NICE"):
        shd.start_store_host_donor(
            config(master="h:1"), bind_thread=denied, meminfo=plenty, **kwargs
        )
    assert shd._ACTIVE is None and FakeStore.instances == []
    # Mooncake's discovery can register over tcp: refused before any store opens.
    with pytest.raises(ValueError, match="store_host_donor.device_name"):
        shd.start_store_host_donor(
            config(master="h:1", device_name="auto-discovery"), bind_thread=lambda n: None, **kwargs
        )
    for name in ("MC_MS_AUTO_DISC", "MC_FORCE_TCP"):
        with monkeypatch.context() as patch:
            patch.setenv(name, "1")
            with pytest.raises(ValueError, match=name):
                shd.start_store_host_donor(
                    config(master="h:1"), bind_thread=lambda n: None, **kwargs
                )
    assert shd._ACTIVE is None and FakeStore.instances == []
    donor = shd.start_store_host_donor(
        config(master="h:1"), bind_thread=lambda n: None, meminfo=plenty, **kwargs
    )
    donor.wait_startup()
    assert FakeStore.instances[0].setup_args[4:6] == ("rdma", "mlx5_0")
    assert shd.close_active_donor()


def test_close_while_starting_fails_the_start(monkeypatch):
    start = shd.StoreHostDonor.start_startup

    def closed_meanwhile(self):
        # A concurrent close joins the running startup and retires what it registered.
        start(self)
        assert shd.close_active_donor()

    monkeypatch.setattr(shd.StoreHostDonor, "start_startup", closed_meanwhile)
    with pytest.raises(RuntimeError, match="closed while it started"):
        shd.start_store_host_donor(
            config(master="h:1"),
            rank=0,
            local_rank=0,
            local_size=1,
            numa_nodes=[0],
            store_factory=FakeStore,
            bind_thread=lambda node: None,
            meminfo=plenty,
        )
    assert shd._ACTIVE is None and all(store.closed for store in FakeStore.instances)


def test_failed_start_releases_the_slot(monkeypatch):
    with pytest.raises(ValueError, match="needs the Mooncake master"):
        shd.start_store_host_donor(config(), rank=0, local_rank=0, local_size=1, numa_nodes=[0])
    assert shd.active_donor() is None and shd._ACTIVE is None

    # The startup thread cannot be created: the slot is freed, so a later
    # start and close_active_donor() still work.
    def no_thread(self):
        raise RuntimeError("can't start new thread")

    kwargs = dict(
        rank=0,
        local_rank=0,
        local_size=1,
        numa_nodes=[0],
        store_factory=FakeStore,
        bind_thread=lambda node: None,
        meminfo=plenty,
    )
    with monkeypatch.context() as patch:
        patch.setattr(shd.threading.Thread, "start", no_thread)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            shd.start_store_host_donor(config(master="h:1"), **kwargs)
    assert shd._ACTIVE is None and shd.close_active_donor()
    donor = shd.start_store_host_donor(config(master="h:1"), **kwargs)
    assert donor is not None and shd.active_donor() is donor
    assert shd.close_active_donor()


def test_a_retired_donor_is_released_before_the_next_start(monkeypatch):
    kwargs = dict(
        rank=0,
        local_rank=0,
        local_size=1,
        numa_nodes=[0],
        store_factory=FakeStore,
        bind_thread=lambda node: None,
        meminfo=plenty,
    )
    retired = shd.start_store_host_donor(config(master="h:1"), **kwargs)
    retired.wait_startup()
    attempts = []
    release = retired._close_locked

    def unmount_fails_once():
        attempts.append(True)
        return False if len(attempts) == 1 else release()

    monkeypatch.setattr(retired, "_close_locked", unmount_fails_once)
    # The owner's shutdown fails to release it, then drops its reference
    # (as an outer LLM shutdown does); the donor still holds the slot.
    assert not shd.close_active_donor(retired)
    assert shd.active_donor() is retired
    # The next start retries that release first, then starts normally.
    donor = shd.start_store_host_donor(config(master="h:1"), **kwargs)
    assert len(attempts) == 2 and retired._closed
    assert shd.active_donor() is donor and donor is not retired
    assert shd.close_active_donor()


def test_a_donor_still_in_use_is_never_closed_by_a_new_start():
    kwargs = dict(
        rank=0,
        local_rank=0,
        local_size=1,
        numa_nodes=[0],
        store_factory=FakeStore,
        bind_thread=lambda node: None,
        meminfo=plenty,
    )
    live = shd.start_store_host_donor(config(master="h:1"), **kwargs)
    live.wait_startup()
    with pytest.raises(RuntimeError, match="already active"):
        shd.start_store_host_donor(config(master="h:1"), **kwargs)
    assert not live._closed and shd.active_donor() is live
    assert shd.close_active_donor()


def test_a_host_wide_job_limit_needs_a_shared_node_lock(tmp_path, monkeypatch):
    monkeypatch.delenv(shd.NODE_LOCK_DIR_ENV, raising=False)
    auto = SimpleNamespace(
        host_budget_per_gpu="256GiB",
        store_per_gpu="192GiB",
        process_peak_per_gpu="24GiB",
        head_process_peak_per_gpu="61GiB",
        margin_per_gpu="2560MiB",
        granularity="1GiB",
        head_hosts=None,
        job_memory_limit="1000GiB",
    )
    # The limit bounds memory other containers' donors count too, through
    # their own /dev/shm locks: refused before anything is planned.
    with pytest.raises(RuntimeError, match=shd.NODE_LOCK_DIR_ENV):
        shd.start_store_host_donor(
            config(master="h:1", late_size_per_node="auto", late_auto=auto),
            rank=0,
            local_rank=0,
            local_size=1,
            numa_nodes=[0],
            store_factory=FakeStore,
        )
    assert shd._ACTIVE is None and FakeStore.instances == []

    # Named in the environment the start was given, the shared directory is
    # the one the donor locks, whatever this process's own environment says.
    built = []

    def build(config, rank, local_rank, local_size, environ, numa_nodes, donor_kwargs):
        built.append(donor_kwargs)
        raise RuntimeError("built")

    monkeypatch.setattr(shd, "_build_donor", build)
    shared = str(tmp_path / "host-shared")
    with pytest.raises(RuntimeError, match="built"):
        shd.start_store_host_donor(
            config(master="h:1", late_size_per_node="auto", late_auto=auto),
            rank=0,
            local_rank=0,
            local_size=1,
            numa_nodes=[0],
            environ={shd.NODE_LOCK_DIR_ENV: shared},
        )
    assert built == [{"node_lock": os.path.join(shared, "node.lock")}]
    assert shd._ACTIVE is None


# -- late size from a planned host budget (late_size_per_node: auto) ---------------
#
# The budget below gives a GPU on a non-head node 256 - 192 - 24 - 2.5 =
# 37.5 GiB and a GPU on the head node 256 - 192 - 61 - 2.5 = 0.5 GiB.


def auto_budget(**fields):
    base = dict(
        host_budget_per_gpu=256 * GIB,
        store_per_gpu=192 * GIB,
        process_peak_per_gpu=24 * GIB,
        head_process_peak_per_gpu=61 * GIB,
        margin_per_gpu=2560 * MIB,
        granularity=GIB,
    )
    base.update(fields)
    return shd.LateAuto(**base)


AMPLE = {"limit": 2000 * GIB, "nonfile": 100 * GIB}


def auto_donor(
    head,
    job=None,
    local_rank=0,
    late_mode="auto",
    startup_per_node=0,
    meminfo=plenty,
    head_role=None,
    **auto_fields,
):
    nodes = [0, 1]
    shares = shd.plan_shares(0, 0, nodes, local_rank, 2)
    return shd.StoreHostDonor(
        master="10.0.0.1:8700",
        shares=shares,
        rank=local_rank,
        local_rank=local_rank,
        local_size=2,
        device_name="mlx5_0",
        local_hostname="10.0.0.2",
        late_auto=auto_budget(**auto_fields),
        numa_nodes=nodes,
        head_role=head_role or (lambda master, hosts: (head, "test")),
        job_memory=job if callable(job) else (lambda: AMPLE if job is None else job),
        late_mode=late_mode,
        startup_per_node=startup_per_node,
        store_factory=FakeStore,
        bind_thread=lambda node: None,
        meminfo=meminfo,
    )


def socket_one_has(gib):
    def meminfo(node):
        free = gib * GIB if node == 1 else 4096 * GIB
        return {"MemFree": free, "FilePages": 0, "SReclaimable": 0}

    return meminfo


def test_late_auto_per_gpu_formula():
    auto = auto_budget()
    assert shd.late_auto_per_gpu(auto, head=False) == 256 * GIB - 192 * GIB - 24 * GIB - 2560 * MIB
    assert shd.late_auto_per_gpu(auto, head=False) == int(37.5 * GIB)
    assert shd.late_auto_per_gpu(auto, head=True) == GIB // 2
    assert shd.late_auto_per_gpu(auto_budget(store_per_gpu=220 * GIB), head=True) == 0


def test_head_node_role():
    def route(_master):
        return "10.0.0.5"

    def resolve(host):
        return {
            "10.0.0.5": ["10.0.0.5"],
            "10.0.0.9": ["10.0.0.9"],
            "localhost": ["127.0.0.1"],
        }[host]

    assert shd.head_node_role("10.0.0.5:8700", route_to=route, resolve=resolve)[0] is True
    assert shd.head_node_role("10.0.0.9:8700", route_to=route, resolve=resolve)[0] is False
    assert shd.head_node_role("localhost:8700", route_to=route, resolve=resolve)[0] is True

    def broken(host):
        raise OSError("no route")

    head, basis = shd.head_node_role("10.0.0.9:8700", route_to=route, resolve=broken)
    assert head is True and "sized as head" in basis
    assert shd.head_node_role("10.0.0.9:8700", ["host-a"], hostname="host-a.example")[0] is True
    assert shd.head_node_role("10.0.0.9:8700", ["host-a.example"], hostname="host-b")[0] is False
    assert shd.head_node_role("10.0.0.9:8700", ["HOST-A"], hostname="host-a.example")[0] is True
    # The route probe is IPv4 only: an IPv6-only master is sized as head.
    head, basis = shd.head_node_role(
        "[fd00::1]:8700", route_to=route, resolve=lambda h: ["fd00::1"]
    )
    assert head is True and "no IPv4" in basis
    dual = {"m": ["10.0.0.9", "fd00::1"]}
    assert shd.head_node_role("m:8700", route_to=route, resolve=dual.get)[0] is False


def test_cgroup_memory_binding_limit(tmp_path):
    proc = tmp_path / "cgroup"
    proc.write_text("0::/jobs/job7/step0/task0\n")
    root = tmp_path / "fs"
    for rel, limit in (
        ("", None),
        ("jobs", "max"),
        ("jobs/job7", str(1000 * GIB)),
        ("jobs/job7/step0", str(2000 * GIB)),
        ("jobs/job7/step0/task0", "max"),
    ):
        d = root / rel
        d.mkdir(parents=True, exist_ok=True)
        if limit is not None:
            (d / "memory.max").write_text(limit + "\n")
    (root / "jobs/job7/memory.current").write_text(str(700 * GIB))
    (root / "jobs/job7/memory.stat").write_text(
        f"anon {500 * GIB}\nfile {200 * GIB}\nshmem {30 * GIB}\n"
    )
    (root / "jobs/job7/step0/memory.current").write_text(str(600 * GIB))
    (root / "jobs/job7/step0/memory.stat").write_text(f"file {200 * GIB}\nshmem 0\n")
    out = shd.cgroup_memory(str(proc), str(root))
    # shmem sits inside "file" but reclaim cannot free it: 700 - 200 + 30.
    assert out["limit"] == 1000 * GIB and out["nonfile"] == 530 * GIB
    assert out["path"].endswith("jobs/job7")
    assert shd.cgroup_memory(str(tmp_path / "missing"), str(root))["limit"] is None
    # A parent with a larger limit but less room left binds.
    (root / "jobs/memory.max").write_text(str(2000 * GIB))
    (root / "jobs/memory.current").write_text(str(1950 * GIB))
    (root / "jobs/memory.stat").write_text(f"file {100 * GIB}\nshmem {50 * GIB}\n")
    out = shd.cgroup_memory(str(proc), str(root))
    assert out["limit"] == 2000 * GIB and out["nonfile"] == 1900 * GIB
    assert out["path"].endswith("jobs")
    (root / "jobs/memory.max").write_text("max\n")
    # Usage unknown at any limited level: no room is assumed.
    (root / "jobs/job7/step0/memory.stat").write_text(f"file {200 * GIB}\n")
    out = shd.cgroup_memory(str(proc), str(root))
    assert out["limit"] == 1000 * GIB and out["nonfile"] is None
    (root / "jobs/job7/step0/memory.stat").write_text(f"file {200 * GIB}\nshmem 0\n")
    (root / "jobs/job7/memory.stat").write_text(f"anon {500 * GIB}\nfile {200 * GIB}\n")
    assert shd.cgroup_memory(str(proc), str(root))["nonfile"] is None
    (root / "jobs/job7/memory.max").write_text("max\n")
    (root / "jobs/job7/step0/memory.max").write_text("max\n")
    assert shd.cgroup_memory(str(proc), str(root))["limit"] is None
    # Unevictable (mlocked) file pages are not reclaimable either: 700 - (200 - 30 - 160).
    (root / "jobs/job7/memory.max").write_text(str(1000 * GIB))
    (root / "jobs/job7/memory.stat").write_text(
        f"anon {500 * GIB}\nfile {200 * GIB}\nshmem {30 * GIB}\nunevictable {160 * GIB}\n"
    )
    assert shd.cgroup_memory(str(proc), str(root))["nonfile"] == 690 * GIB


def test_auto_late_other_node_registers_per_gpu_share(logs):
    donor = auto_donor(head=False)
    assert donor.has_late
    donor.start_startup()
    donor.register_late()
    # 37.5 GiB per GPU x 2 GPUs = 75 GiB, rounded down to 2 x 1 GiB -> 37 GiB per socket.
    (rec,) = records(logs, "LATE_AUTO")
    assert rec["head"] is False and rec["worker_late"] == 74 * GIB
    assert rec["owned"] == {"0": 37 * GIB} and rec["capped_by_job_limit"] is False
    # The share mounts at cpu:0 on an empty client, so it cannot spill to socket 1.
    (store,) = FakeStore.instances
    assert store.setup_args[2] == 0
    assert [c for c in store.calls if c[0] == "mount"] == [("mount", 37 * GIB, "rdma", "cpu:0")]
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [(r["numa_node"], r["bytes"], r["client"]) for r in late] == [(0, 37 * GIB, "same")]
    assert donor.close()
    assert len(records(logs, "RETIRED")) == 2


def test_auto_late_leaves_room_for_the_startup_share(logs):
    # 37.5 GiB per GPU minus a 20 GiB node startup share over 2 GPUs = 27.5 GiB per GPU.
    donor = auto_donor(head=False, startup_per_node=20 * GIB)
    donor.register_late()
    (rec,) = records(logs, "LATE_AUTO")
    assert rec["startup_per_gpu"] == 10 * GIB
    assert rec["worker_late"] == 54 * GIB and rec["owned"] == {"0": 27 * GIB}
    assert donor.close()


def test_auto_late_capped_by_job_limit(logs):
    # 1200 GiB limit, 1130 GiB held: room = 70 - 2 x (24 + 2.5) = 17 GiB -> 16 GiB.
    job = {"limit": 1200 * GIB, "nonfile": 1130 * GIB}
    donor = auto_donor(head=False, job=job)
    donor.register_late()
    (rec,) = records(logs, "LATE_AUTO")
    assert rec["capped_by_job_limit"] is True and rec["worker_late"] == 16 * GIB
    assert rec["owned"] == {"0": 8 * GIB}
    logs.clear()
    auto_donor(head=False, job=AMPLE).register_late()
    assert records(logs, "LATE_AUTO")[0]["worker_late"] == 74 * GIB


def test_auto_late_shrinks_to_a_short_numa_node(logs):
    # The even split gives socket 1 37 GiB, but it holds only 20 GiB: lend
    # 20 - 1 (headroom) - 1 x 2.5 (margin of its one rank) = 16.5 -> 16 GiB
    # instead of refusing.
    donor = auto_donor(head=False, local_rank=1, meminfo=socket_one_has(20))
    donor.start_startup()
    donor.register_late()
    (rec,) = records(logs, "LATE_AUTO")
    assert rec["owned"] == {"1": 37 * GIB}
    (clamp,) = records(logs, "LATE_CLAMPED")
    assert (clamp["numa_node"], clamp["planned"], clamp["bytes"]) == (1, 37 * GIB, 16 * GIB)
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [(r["numa_node"], r["bytes"], r["client"]) for r in late] == [(1, 16 * GIB, "same")]
    (store,) = FakeStore.instances
    assert [c for c in store.calls if c[0] == "mount"] == [("mount", 16 * GIB, "rdma", "cpu:1")]
    assert donor.close()


def test_auto_late_shrinks_to_cgroup_room_at_registration(logs):
    # Room is ample when the size is resolved; others fill the host before this
    # rank registers. The configured 1000 GiB limit (against the host's usage)
    # binds below the observed 2000 GiB, and the peak reserve 2 x (24 + 2.5) GiB
    # stays held: 1000 - 915 - 53 = 32 GiB (the mount adds no transfer buffer).
    holder = []

    def job():
        if holder and holder[0].late_auto_record is not None:
            return {"limit": 2000 * GIB, "nonfile": 915 * GIB, "host_used": 915 * GIB}
        return dict(AMPLE, host_used=100 * GIB)

    donor = auto_donor(head=False, job=job, job_memory_limit=1000 * GIB)
    holder.append(donor)
    donor.start_startup()
    donor.register_late()
    (clamp,) = records(logs, "LATE_CLAMPED")
    assert (clamp["planned"], clamp["bytes"]) == (37 * GIB, 32 * GIB)
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [r["bytes"] for r in late] == [32 * GIB]
    assert donor.close()


@pytest.mark.parametrize("late_mode", ["auto", "same_client"])
def test_auto_late_opens_no_client_whose_buffer_cannot_fit(logs, late_mode):
    # 100 MiB is left under the job limit after the 2 x (24 + 2.5) GiB reserve:
    # no room for the 1 GiB transfer buffer, nor for a late share.
    job = {"limit": 1200 * GIB, "nonfile": 1200 * GIB - 53 * GIB - 100 * MIB}
    donor = auto_donor(head=False, job=job, late_mode=late_mode)
    assert donor.has_late
    donor.start_startup()
    donor.wait_startup()
    assert FakeStore.instances == []
    donor.register_late()
    assert records(logs, "LATE_AUTO")[0]["worker_late"] == 0
    assert FakeStore.instances == [] and donor.close()


@pytest.mark.parametrize("late_mode", ["auto", "same_client"])
def test_auto_late_gets_a_fitted_client_once_room_appears(logs, late_mode):
    # No room for the startup client; others free memory before the late call.
    job = {"limit": 1200 * GIB, "nonfile": 1200 * GIB - 53 * GIB - 100 * MIB}
    donor = auto_donor(head=False, job=lambda: job, late_mode=late_mode)
    donor.start_startup()
    donor.wait_startup()
    assert FakeStore.instances == []
    job["nonfile"] = 100 * GIB
    donor.register_late()
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [(r["numa_node"], r["bytes"], r["client"]) for r in late] == [(0, 37 * GIB, "new")]
    (store,) = FakeStore.instances
    assert donor.close() and store.closed


@pytest.mark.parametrize(
    "late_mode, short", [("auto", "socket"), ("same_client", "socket"), ("auto", "cgroup")]
)
def test_auto_late_defers_its_client_when_room_goes_before_setup(logs, late_mode, short):
    # The fit sees ample room, but model loading takes the socket's or the
    # job cgroup's room before the pre-allocation check.
    reads = {"socket": 0, "cgroup": 0}
    late = {"phase": False}

    def taken(kind):
        reads[kind] += 1
        return short == kind and not late["phase"] and reads[kind] > 1

    def meminfo(node):
        free = 1536 * MIB if node == 0 and taken("socket") else 4096 * GIB
        return {"MemFree": free, "FilePages": 0, "SReclaimable": 0}

    def job():
        return {"limit": 2000 * GIB, "nonfile": 2000 * GIB - GIB // 2} if taken("cgroup") else AMPLE

    donor = auto_donor(head=False, late_mode=late_mode, meminfo=meminfo, job=job)
    donor.start_startup()
    donor.wait_startup()
    assert reads[short] >= 2 and FakeStore.instances == []
    # The late phase re-reads the room once it returns.
    late["phase"] = True
    donor.register_late()
    registered = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [(r["numa_node"], r["bytes"], r["client"]) for r in registered] == [(0, 37 * GIB, "new")]
    assert donor.close()


@pytest.mark.parametrize("late_mode", ["auto", "new_client"])
@pytest.mark.parametrize("recovers", [True, False])
def test_auto_late_refits_when_room_drops_before_setup(logs, late_mode, recovers):
    # In the late phase each attempt reads socket 0 twice: the fit, then the
    # pre-allocation check. A short check sees 1.5 GiB, short of any share.
    # When room recovers, the first two checks are short and the third
    # (last permitted) attempt sees 24 GiB at both readings.
    late = {"phase": False, "reads": 0}

    def meminfo(node):
        free = 4096 * GIB
        if node == 0 and late["phase"]:
            late["reads"] += 1
            check = late["reads"] % 2 == 0
            if recovers and late["reads"] > 4:
                free = 24 * GIB
            elif check:
                free = 1536 * MIB
        return {"MemFree": free, "FilePages": 0, "SReclaimable": 0}

    donor = auto_donor(head=False, late_mode=late_mode, meminfo=meminfo)
    donor.start_startup()
    donor.wait_startup()
    late["phase"] = True
    donor.register_late()
    allocated = [
        c[-1] if c[0] == "setup" else c[1]
        for store in FakeStore.instances
        for c in store.calls
        if c[0] in ("setup", "mount")
    ]
    registered = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    # The size planned from the first reading never reaches the native call.
    assert 37 * GIB not in allocated
    calls = [c[0] for store in FakeStore.instances for c in store.calls]
    assert ("setup" if late_mode == "new_client" else "mount") in calls or not recovers
    if recovers:
        ((node, size),) = [(r["numa_node"], r["bytes"]) for r in registered]
        assert node == 0 and 0 < size < 24 * GIB and size in allocated
    else:
        assert registered == []
    assert donor.close()


@pytest.mark.parametrize("late_mode", ["auto", "new_client"])
def test_auto_late_final_check_enforces_the_configured_job_limit(logs, late_mode):
    # No cgroup limit, ample sockets: only late_auto.job_memory_limit bounds the
    # share. Host usage rises once the first late pre-allocation check starts,
    # leaving 73 GiB under the limit: the 53 GiB process reserve plus 20 GiB.
    limit, reserve = 1280 * GIB, 2 * (24 * GIB + 2560 * MIB)
    final_room = 73 * GIB
    used = {"now": 100 * GIB}
    donor = auto_donor(
        head=False,
        late_mode=late_mode,
        job=lambda: {"limit": None, "nonfile": None, "host_used": used["now"]},
        job_memory_limit=limit,
    )
    donor.start_startup()
    donor.wait_startup()
    check = donor._check_headroom

    def check_after_usage_rises(*args, **kwargs):
        used["now"] = limit - final_room
        return check(*args, **kwargs)

    donor._check_headroom = check_after_usage_rises
    donor.register_late()
    allocated = [
        c[-1] if c[0] == "setup" else c[1]
        for store in FakeStore.instances
        for c in store.calls
        if c[0] in ("setup", "mount")
    ]
    registered = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    # Nothing larger than the final configured room (less the reserve) is set up.
    assert registered and all(r["bytes"] <= final_room - reserve for r in registered)
    assert allocated and all(size <= final_room - reserve for size in allocated)
    assert donor.close()


@pytest.mark.parametrize("late_mode", ["auto", "same_client"])
@pytest.mark.parametrize("final_room", [512 * MIB, 1536 * MIB])
def test_auto_late_startup_client_final_check_enforces_the_configured_job_limit(
    logs, late_mode, final_room
):
    # No cgroup limit: only late_auto.job_memory_limit bounds the client opened
    # for the AUTO late share. Its fit sees 2 GiB beyond the process reserve,
    # enough for the 1 GiB transfer buffer and a granule; by the
    # pre-allocation check that is down to 512 MiB (short of the buffer) or
    # 1.5 GiB (the buffer, but not the granule left to lend).
    limit, reserve = 1280 * GIB, 2 * (24 * GIB + 2560 * MIB)
    used = {"now": limit - reserve - 2 * GIB}
    donor = auto_donor(
        head=False,
        late_mode=late_mode,
        job=lambda: {"limit": None, "nonfile": None, "host_used": used["now"]},
        job_memory_limit=limit,
    )
    check = donor._check_headroom

    def check_after_usage_rises(*args, **kwargs):
        used["now"] = limit - reserve - final_room
        return check(*args, **kwargs)

    donor._check_headroom = check_after_usage_rises
    donor.start_startup()
    donor.wait_startup()
    # The client is deferred before setup, not opened with a zero-byte segment.
    assert FakeStore.instances == []
    # Room returns before the late phase: the share gets a fitted client then.
    donor._check_headroom = check
    used["now"] = 100 * GIB
    donor.register_late()
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [(r["numa_node"], r["bytes"], r["client"]) for r in late] == [(0, 37 * GIB, "new")]
    assert donor.close()


@pytest.mark.parametrize("late_mode", ["auto", "same_client"])
@pytest.mark.parametrize("room_after_warmup", [False, True])
def test_auto_late_retires_an_idle_startup_client(logs, late_mode, room_after_warmup):
    # Startup has room, so a zero-byte client is opened for the AUTO late
    # share. After warmup the job has no room left: the late pass lends
    # nothing and must release that client and its transfer buffer.
    limit, reserve = 1280 * GIB, 2 * (24 * GIB + 2560 * MIB)
    used = {"now": 100 * GIB}
    donor = auto_donor(
        head=False,
        late_mode=late_mode,
        job=lambda: {"limit": None, "nonfile": None, "host_used": used["now"]},
        job_memory_limit=limit,
    )
    donor.start_startup()
    donor.wait_startup()
    [client] = FakeStore.instances
    assert client.calls == [("setup", 0)]
    if not room_after_warmup:
        used["now"] = limit - reserve
    donor.register_late()
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    if room_after_warmup:
        # The late share mounts on that client, which stays open until close().
        assert [(r["numa_node"], r["client"]) for r in late] == [(0, "same")]
        assert not client.closed
    else:
        assert late == []
        assert client.closed
        assert [(r["phase"], r["bytes"], r["ok"]) for r in records(logs, "RETIRED")] == [
            ("startup", 0, True)
        ]
        assert donor.summary()["registrations"] == []
    assert donor.close()
    assert client.calls.count(("close",)) == 1


@pytest.mark.parametrize("delayed", [False, True])
def test_auto_late_error_still_retires_an_idle_client_on_another_socket(logs, delayed):
    # One rank owns both sockets and opens a zero-byte startup client on each.
    # The AUTO late share lands on socket 0 only, and its mount fails: the idle
    # client on socket 1 is still released, while socket 0's client, whose
    # registration did not finish, stays open until close().
    donor = auto_donor(head=False)
    donor.shares = [shd.DonorShare(0, 0, 0), shd.DonorShare(1, 0, 0)]
    donor.late_delay_seconds = 0.0
    donor.start_startup()
    donor.wait_startup()
    socket0, socket1 = FakeStore.instances
    socket0.mount_result = {"ret": -1}
    if delayed:
        donor.schedule_late()
        donor._late_thread.join(30)
        assert isinstance(donor._late_error, RuntimeError)
    else:
        with pytest.raises(RuntimeError, match="allocate_and_mount_segment failed"):
            donor.register_late()
    assert socket1.closed and not socket0.closed
    assert [(r["numa_node"], r["bytes"]) for r in records(logs, "RETIRED")] == [(1, 0)]
    assert donor.close()
    assert socket0.closed


@pytest.mark.parametrize("late_mode", ["auto", "new_client"])
def test_auto_late_final_check_keeps_the_socket_margin(logs, late_mode):
    # One local rank per socket: socket 0 keeps 1 GiB headroom plus the
    # 2.5 GiB margin. The late fit reads 20 GiB there, the pre-allocation
    # check 18 GiB: the share is refitted to the lower reading.
    kept = shd.NODE_HEADROOM_BYTES + 2560 * MIB
    late = {"phase": False, "reads": 0}

    def meminfo(node):
        free = 4096 * GIB
        if node == 0 and late["phase"]:
            late["reads"] += 1
            free = 20 * GIB if late["reads"] == 1 else 18 * GIB
        return {"MemFree": free, "FilePages": 0, "SReclaimable": 0}

    donor = auto_donor(head=False, late_mode=late_mode, meminfo=meminfo)
    donor.start_startup()
    donor.wait_startup()
    late["phase"] = True
    donor.register_late()
    buffer = GIB if late_mode == "new_client" else 0
    allocated = [
        c[-1] if c[0] == "setup" else c[1]
        for store in FakeStore.instances
        for c in store.calls
        if c[0] in ("setup", "mount")
    ]
    registered = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    # 18 GiB less the 3.5 GiB kept (and a new client's buffer), in whole granules.
    lent = 13 * GIB if late_mode == "new_client" else 14 * GIB
    assert [(r["numa_node"], r["bytes"]) for r in registered] == [(0, lent)]
    assert allocated and all(size + buffer + kept <= 18 * GIB for size in allocated)
    assert donor.close()


@pytest.mark.parametrize("late_mode", ["auto", "same_client", "new_client"])
@pytest.mark.parametrize("unknown", ["startup", "fit", "check"])
def test_auto_late_defers_on_an_unreadable_socket(logs, late_mode, unknown):
    # Socket 0's MemFree cannot be read: at startup (the optional client),
    # at the late fit, or at the late pre-allocation check (the second of
    # each attempt's two readings). The job bound has ample room, but it
    # gives no per-socket headroom, so nothing is set up or mounted there.
    late = {"phase": False, "reads": 0}

    def meminfo(node):
        if node == 0:
            if not late["phase"]:
                if unknown == "startup":
                    return {}
            else:
                late["reads"] += 1
                check = late["reads"] % 2 == 0
                if unknown == "fit" or (unknown == "check" and check):
                    return {}
        return plenty(node)

    donor = auto_donor(head=False, late_mode=late_mode, meminfo=meminfo)
    donor.start_startup()
    donor.wait_startup()
    startup_clients = len(FakeStore.instances)
    assert startup_clients == (0 if unknown == "startup" or late_mode == "new_client" else 1)
    late["phase"] = True
    donor.register_late()
    registered = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    native = [c[0] for store in FakeStore.instances for c in store.calls if c[0] == "mount"]
    if unknown == "startup":
        # The deferred share is considered normally once the socket reads again.
        assert [(r["numa_node"], r["bytes"], r["client"]) for r in registered] == [
            (0, 37 * GIB, "new")
        ]
    else:
        assert registered == [] and native == []
        assert len(FakeStore.instances) == startup_clients
    assert donor.close()


@pytest.mark.parametrize("late_mode", ["auto", "same_client"])
def test_auto_late_opens_no_client_on_a_short_socket(logs, late_mode):
    # Ample job room, but socket 0 has 1.5 GiB: not enough for the 1 GiB
    # transfer buffer, the 1 GiB headroom and a granule.
    free = {0: 1536 * MIB}

    def meminfo(node):
        return {"MemFree": free.get(node, 4096 * GIB), "FilePages": 0, "SReclaimable": 0}

    donor = auto_donor(head=False, late_mode=late_mode, meminfo=meminfo)
    donor.start_startup()
    donor.wait_startup()
    assert FakeStore.instances == []
    # Room returns on the socket before the late phase.
    free[0] = 4096 * GIB
    donor.register_late()
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [(r["numa_node"], r["bytes"], r["client"]) for r in late] == [(0, 37 * GIB, "new")]
    assert donor.close()


def test_auto_late_plan_fits_the_per_gpu_budget_in_whole_slabs(logs):
    # 45 MiB per GPU of policy room and 20 MiB granules: 40 MiB a socket would
    # be charged 48 MiB, so each socket plans 20 MiB (32 MiB charged).
    donor = auto_donor(
        head=False,
        host_budget_per_gpu=(192 + 24) * GIB + 45 * MIB,
        margin_per_gpu=0,
        granularity=20 * MIB,
    )
    donor.start_startup()
    donor.register_late()
    (rec,) = records(logs, "LATE_AUTO")
    assert rec["worker_late"] == 40 * MIB and rec["owned"] == {"0": 20 * MIB}
    (store,) = FakeStore.instances
    mounts = [c for c in store.calls if c[0] == "mount"]
    assert mounts == [("mount", 20 * MIB, "rdma", "cpu:0")]
    assert shd.slab_rounded(20 * MIB) <= 45 * MIB
    assert donor.close()


def test_auto_late_new_client_fits_its_own_socket(logs):
    # The thread binding keeps a new client on socket 0: a full socket 1 does not shrink it.
    donor = auto_donor(head=False, late_mode="new_client", meminfo=socket_one_has(20))
    donor.start_startup()
    donor.register_late()
    assert records(logs, "LATE_CLAMPED") == []
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [(r["numa_node"], r["bytes"], r["client"]) for r in late] == [(0, 37 * GIB, "new")]
    assert donor.close()


def socket_zero_left(left):
    """Socket 0 holds a 1 GiB transfer buffer, the headroom and ``left`` more."""

    def meminfo(node):
        free = GIB + shd.NODE_HEADROOM_BYTES + left if node == 0 else 4096 * GIB
        return {"MemFree": free, "FilePages": 0, "SReclaimable": 0}

    return meminfo


@pytest.mark.parametrize(
    "left, granularity, lent",
    [(45 * MIB, 20 * MIB, 20 * MIB), (25 * MIB, 20 * MIB, 0), (16 * MIB, 10 * MIB, 0)],
)
def test_auto_late_share_is_fitted_by_its_slab_charge(logs, left, granularity, lent):
    # 40 MiB is two 20 MiB granules but a 48 MiB charge; 20 MiB costs 32 MiB.
    # With 25 MiB left even one granule does not fit, so nothing is set up.
    # A 10 MiB share fits 16 MiB, but setup refuses a segment under one slab.
    donor = auto_donor(
        head=False,
        late_mode="new_client",
        meminfo=socket_zero_left(left),
        granularity=granularity,
        margin_per_gpu=0,
    )
    donor.start_startup()
    donor.wait_startup()
    assert FakeStore.instances == []
    donor.register_late()
    (clamp,) = records(logs, "LATE_CLAMPED")
    assert clamp["bytes"] == lent
    late = [r for r in records(logs, "REGISTERED") if r["phase"] == "late"]
    assert [r["bytes"] for r in late] == ([lent] if lent else [])
    assert len(FakeStore.instances) == (1 if lent else 0)
    assert donor.close()


def test_largest_granule_multiple_counts_whole_slabs():
    assert shd.largest_granule_multiple(45 * MIB, 20 * MIB) == 20 * MIB
    assert shd.largest_granule_multiple(25 * MIB, 20 * MIB) == 0
    assert shd.largest_granule_multiple(48 * MIB, 20 * MIB) == 40 * MIB
    assert shd.largest_granule_multiple(-1, 20 * MIB) == 0
    assert shd.largest_granule_multiple(16 * GIB + MIB, GIB) == 16 * GIB
    # Setup refuses a positive segment under one slab.
    assert shd.largest_granule_multiple(16 * MIB, 10 * MIB) == 0
    assert shd.largest_granule_multiple(32 * MIB, 10 * MIB) == 30 * MIB
    assert shd.smallest_share(10 * MIB) == 32 * MIB
    assert shd.smallest_share(GIB) == GIB


def test_a_share_under_one_slab_is_refused():
    with pytest.raises(ValueError, match="at least 16777216 bytes"):
        shd.plan_shares(16 * MIB, 0, [0, 1], 0, 2)
    assert shd.plan_shares(0, 32 * MIB, [0, 1], 0, 2)[0].late_bytes == 16 * MIB


@pytest.mark.parametrize(
    "job",
    [
        {"limit": None, "nonfile": None},
        {"limit": 2000 * GIB, "nonfile": None},
        {"limit": None, "nonfile": 100 * GIB},
    ],
)
def test_auto_late_unknown_job_bound_lends_nothing(logs, job):
    donor = auto_donor(head=False, job=job)
    donor.register_late()
    (rec,) = records(logs, "LATE_AUTO")
    assert (
        rec["job_bound_known"] is False and rec["worker_late"] == 0 and rec["capped_by_job_limit"]
    )
    assert records(logs, "REGISTERED") == []


def test_auto_late_explicit_job_limit_checks_host_usage(logs):
    # No cgroup is limited (or only a per-task one): the configured limit is
    # checked against the host's usage, not this rank's own cgroup.
    job = {"limit": None, "nonfile": None, "host_used": 100 * GIB}
    auto_donor(head=False, job=job, job_memory_limit=1280 * GIB).register_late()
    rec = records(logs, "LATE_AUTO")[0]
    assert rec["job_bound_known"] is True and rec["job_limit_configured"] == 1280 * GIB
    assert rec["worker_late"] > 0
    assert len(records(logs, "REGISTERED")) == 1
    logs.clear()
    # A small task cgroup does not hide the other ranks' memory on the host.
    task = {"limit": 2000 * GIB, "nonfile": 10 * GIB, "host_used": 1250 * GIB}
    auto_donor(head=False, job=task, job_memory_limit=1280 * GIB).register_late()
    assert records(logs, "LATE_AUTO")[0]["worker_late"] == 0
    assert records(logs, "REGISTERED") == []
    logs.clear()
    # Usage grows between sizing and registration: the share is rechecked and
    # nothing is registered.
    FakeStore.instances = []
    readings = iter([100 * GIB, 1250 * GIB])
    donor = auto_donor(
        head=False,
        job=lambda: {"limit": None, "nonfile": None, "host_used": next(readings, 1250 * GIB)},
        job_memory_limit=1280 * GIB,
    )
    donor.register_late()
    assert records(logs, "LATE_AUTO")[0]["worker_late"] > 0
    assert records(logs, "REGISTERED") == [] and FakeStore.instances == []


def auto_config(**fields):
    base = dict(
        host_budget_per_gpu="256GiB",
        store_per_gpu="192GiB",
        process_peak_per_gpu="24GiB",
        head_process_peak_per_gpu="61GiB",
        margin_per_gpu="2560MiB",
        granularity="1GiB",
        head_hosts=None,
        job_memory_limit=None,
    )
    base.update(fields)
    return SimpleNamespace(**base)


def test_start_entry_point_auto(monkeypatch, tmp_path, logs):
    monkeypatch.setenv(shd.MASTER_ENV, "10.0.0.1:8700")
    cfg = config(startup_size_per_node=0, late_size_per_node="auto", late_auto=auto_config())
    kwargs = dict(
        rank=0,
        local_rank=0,
        local_size=2,
        numa_nodes=[0, 1],
        store_factory=FakeStore,
        bind_thread=lambda node: None,
        meminfo=plenty,
        head_role=lambda master, hosts: (False, "test"),
        job_memory=lambda: AMPLE,
    )
    path = tmp_path / "mooncake.json"
    path.write_text(
        json.dumps({"master_server_address": "10.0.0.1:8700", "global_segment_size": 200 * GIB})
    )
    monkeypatch.setenv(shd.CONFIG_PATH_ENV, str(path))
    with pytest.raises(ValueError, match="would not hold"):
        shd.start_store_host_donor(cfg, **kwargs)
    # A malformed optional file is ignored, not fatal.
    path.write_text("[]")
    assert shd.start_store_host_donor(cfg, **kwargs) is not None
    assert shd.close_active_donor()
    logs.clear()
    path.write_text(json.dumps({"global_segment_size": 192 * GIB}))
    # AUTO with no memory bound at all is refused at start, not silently zero.
    with pytest.raises(ValueError, match="job_memory_limit"):
        shd.start_store_host_donor(
            cfg, **dict(kwargs, job_memory=lambda: {"limit": None, "nonfile": None})
        )
    assert shd._ACTIVE is None
    logs.clear()
    donor = shd.start_store_host_donor(cfg, **kwargs)
    (plan,) = records(logs, "PLAN")
    assert plan["late_per_node"] == "auto" and plan["late_auto"]["store_per_gpu"] == 192 * GIB
    assert donor is not None and donor.shares == [shd.DonorShare(0, 0, 0)]
    donor.register_late()
    assert donor.shares == [shd.DonorShare(0, 0, 37 * GIB)]
    assert shd.close_active_donor()


# -- LLM args (need the full package) ------------------------------------------------

LATE_AUTO = dict(
    host_budget_per_gpu="256GiB",
    store_per_gpu="192GiB",
    process_peak_per_gpu="24GiB",
    head_process_peak_per_gpu="61GiB",
)


def test_llm_args_config():
    from tensorrt_llm.llmapi.llm_args import StoreHostDonorConfig

    parsed = StoreHostDonorConfig(
        startup_size_per_node="512GiB", late_size_per_node=64 * GIB, late_delay_seconds=30
    )
    assert parsed.protocol == "rdma" and parsed.late_mode == "auto"
    for bad in (
        dict(),
        dict(startup_size_per_node="512GB"),
        dict(startup_size_per_node="1GiB", numa_nodes=[0, 0]),
        dict(startup_size_per_node="1GiB", numa_nodes=[]),
        dict(startup_size_per_node="1GiB", local_buffer_size=0),
        dict(startup_size_per_node="1GiB", late_mode="other"),
        dict(startup_size_per_node="1GiB", late_delay_seconds=-1),
        dict(startup_size_per_node="1GiB", unknown=1),
    ):
        with pytest.raises(ValueError):
            StoreHostDonorConfig(**bad)
    auto = dict(startup_size_per_node="1GiB", late_size_per_node="auto")
    budget = dict(
        host_budget_per_gpu="256GiB",
        store_per_gpu="192GiB",
        process_peak_per_gpu="24GiB",
        head_process_peak_per_gpu="61GiB",
    )
    padded = StoreHostDonorConfig(**auto, late_auto=dict(budget, head_hosts=[" head-a "]))
    assert padded.late_auto.head_hosts == ["head-a"]
    for hosts in ([], [" "]):
        with pytest.raises(ValueError, match="head_hosts"):
            StoreHostDonorConfig(**auto, late_auto=dict(budget, head_hosts=hosts))


def test_torch_llm_args_field():
    from tensorrt_llm.llmapi.llm_args import StoreHostDonorConfig, TorchLlmArgs

    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        store_host_donor={"startup_size_per_node": "512GiB", "late_size_per_node": "64GiB"},
    )
    assert isinstance(args.store_host_donor, StoreHostDonorConfig)
    assert TorchLlmArgs(model="/tmp/dummy_model").store_host_donor is None
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        store_host_donor={"late_size_per_node": "auto", "late_auto": LATE_AUTO},
    )
    donor_config = args.store_host_donor
    assert donor_config is not None and donor_config.late_auto is not None
    assert donor_config.late_auto.store_per_gpu == "192GiB"
    # The encoder executor never starts a donor: the combination is rejected.
    with pytest.raises(ValueError, match="not supported with encode_only"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            encode_only=True,
            store_host_donor={"startup_size_per_node": "512GiB"},
        )


# -- executor creation and shutdown hooks (need the full package) --------------------


class FakeDist:
    def __init__(self, rank, others):
        self.rank = rank
        self.others = others

    def allgather(self, obj):
        return [obj, *self.others]


class ScriptedDist:
    """allgather answers from a script, one entry per call (this rank's slot is replaced)."""

    def __init__(self, answers):
        self.rank = 0
        self.answers = list(answers)

    def allgather(self, obj):
        return [obj, *self.answers.pop(0)[1:]]


def _creator():
    from tensorrt_llm._torch.pyexecutor import py_executor_creator

    return py_executor_creator


def test_late_registration_waits_for_traffic_only_on_a_disaggregated_context_server(monkeypatch):
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    for backend, role, measured, waits in (
        ("NIXL", "context", object(), True),
        ("NIXL", None, object(), True),  # a context server without a role hint
        ("NIXL", "generation", object(), False),
        (None, "context", object(), False),
        ("NIXL", "context", None, None),  # a fixed or AUTO donor: no gate
    ):
        donor = SimpleNamespace(
            measured=measured, wait_startup=lambda: None, late_delay_seconds=5.0
        )
        llm_args = SimpleNamespace(
            cache_transceiver_config=SimpleNamespace(backend=backend),
            env_overrides={"TRTLLM_DISAGG_ROLE": role},
        )
        executor = SimpleNamespace(llm_args=llm_args, num_fetch_requests=0)
        _creator()._register_store_host_donor_late(executor, donor, FakeDist(0, [None]))
        if waits is None:
            assert not hasattr(donor, "wait_traffic") and not hasattr(donor, "traffic_probe")
            continue
        assert donor.wait_traffic is waits and donor.traffic_probe() is False
        executor.num_fetch_requests = 1
        assert donor.traffic_probe() is True


def _construction_creator(monkeypatch):
    """The creator module with the GPU memory monitor stubbed out.

    These tests drive ``create_py_executor`` with no real arguments, so the
    monitor's registration, startup scope and post-construction hooks become
    no-ops; the donor rollback is what they check.
    """
    creator = _creator()
    monkeypatch.setattr(
        creator, "_begin_monitor", lambda llm_args: SimpleNamespace(monitored=False)
    )
    monkeypatch.setattr(
        creator, "_monitor_startup_scope", lambda monitored: contextlib.nullcontext()
    )
    monkeypatch.setattr(creator.monitor_providers, "end_executor", lambda token: None)
    monkeypatch.setattr(creator.monitor_startup, "set_sizing_pass", lambda value: None)
    monkeypatch.setattr(creator.monitor_pools, "prime", lambda: None)
    return creator


def test_fleet_vote_and_late_phase():
    creator = _creator()
    calls = []
    donor = SimpleNamespace(
        wait_startup=lambda: calls.append("wait"),
        register_late=lambda: calls.append("late"),
        late_delay_seconds=0.0,
    )
    executor = SimpleNamespace()
    creator._register_store_host_donor_late(executor, donor, FakeDist(0, [None]))
    assert calls == ["wait", "late"] and executor.store_host_donor is donor

    calls.clear()
    donor.late_delay_seconds = 5.0
    creator._register_store_host_donor_late(executor, donor, FakeDist(0, [None]))
    assert calls == ["wait"]

    # Over EGM, a peer on this node whose segment the job cgroup missed stops
    # lending here too, before the late shares; a peer elsewhere does not.
    import platform

    # The node's first rank names the marker scope on every rank there.
    stopped = []
    for host, expect in ((platform.node(), ["egm_uncharged"]), ("other-host", [])):
        calls.clear()
        stopped.clear()
        scopes = []
        donor = SimpleNamespace(
            wait_startup=lambda: calls.append("wait"),
            register_late=lambda: calls.append("late"),
            late_delay_seconds=0.0,
            egm=True,
            egm_stop=None,
            egm_scope_token="mine",
            set_egm_scope=scopes.append,
            stop_lending=stopped.append,
        )
        votes = ScriptedDist(
            [
                [None, None],
                [None, (host, "egm_uncharged", "peer")],
                [None, None],
            ]
        )
        creator._register_store_host_donor_late(executor, donor, votes)
        assert stopped == expect and calls == ["wait", "late"] and votes.answers == []
        assert scopes == ["mine"]

    # A follower adopts the token of an earlier rank on its node, not its own.
    scopes = []
    follower = SimpleNamespace(
        egm=True,
        egm_stop=None,
        egm_scope_token="mine",
        set_egm_scope=scopes.append,
        stop_lending=stopped.append,
    )

    class FollowerDist:
        def allgather(self, obj):
            return [("other-host", None, "far"), (platform.node(), None, "first"), obj]

    creator._share_egm_stop(follower, FollowerDist())
    assert scopes == ["first"]

    # A measured donor also shares an unmeasured stop, which it publishes alike.
    class UnmeasuredDist:
        def allgather(self, obj):
            return [(platform.node(), "egm_unmeasured", "first"), obj]

    stopped.clear()
    creator._share_egm_stop(follower, UnmeasuredDist())
    assert stopped == []
    follower.measured = object()
    creator._share_egm_stop(follower, UnmeasuredDist())
    assert stopped == ["egm_uncharged"]

    with pytest.raises(RuntimeError, match="other ranks"):
        creator._fleet_vote(FakeDist(0, ["rank 3: boom"]), lambda: None)

    def fail():
        raise ValueError("mine")

    with pytest.raises(ValueError, match="mine"):
        creator._fleet_vote(FakeDist(0, [None]), fail)

    gathered = []

    class RecordingDist:
        rank = 0

        def allgather(self, obj):
            gathered.append(obj)
            return [obj]

    def interrupted():
        raise KeyboardInterrupt

    # An interrupted rank still takes part in the vote, then re-raises.
    with pytest.raises(KeyboardInterrupt):
        creator._fleet_vote(RecordingDist(), interrupted)
    assert len(gathered) == 1 and gathered[0].startswith("rank 0:")


def test_the_donor_reads_the_client_config_an_external_launcher_provisioned(monkeypatch, tmp_path):
    """A rank without MOONCAKE_CONFIG_PATH finds the connector's config in run_dir."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import config as store_config

    creator = _creator()
    run_dir = tmp_path
    rendered = run_dir / store_config.CLIENT_CONFIG_NAME
    rendered.write_text("{}")
    llm_args = SimpleNamespace(
        kv_connector_config=SimpleNamespace(mooncake_store=SimpleNamespace(run_dir=str(run_dir)))
    )
    monkeypatch.delenv(store_config.CONFIG_PATH_ENV, raising=False)
    environ = creator._donor_environ(llm_args)
    assert environ[store_config.CONFIG_PATH_ENV] == str(rendered)
    # An inherited config wins, and a server without the block changes nothing.
    monkeypatch.setenv(store_config.CONFIG_PATH_ENV, "/elsewhere.json")
    assert creator._donor_environ(llm_args) is None
    monkeypatch.delenv(store_config.CONFIG_PATH_ENV)
    assert creator._donor_environ(SimpleNamespace(kv_connector_config=None)) is None
    assert creator._connector_protocol(SimpleNamespace(kv_connector_config=None)) is None


@pytest.mark.parametrize(
    "protocol, refused",
    [(None, True), ("rdma", True), ("nvlink", False)],
    ids=["omitted", "rdma", "nvlink"],
)
def test_an_nvlink_donor_refuses_its_connectors_protocol_before_registering(
    monkeypatch, tmp_path, protocol, refused
):
    """The connector's protocol is resolved as the connector resolves it.

    A client config in MOONCAKE_CONFIG_PATH alone, without a mooncake_store
    block, means rdma when it names no protocol, so an NVLink donor beside it
    is refused before it registers anything.
    """
    from tensorrt_llm._torch.pyexecutor.connectors import registry
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import config as store_config

    creator = _creator()
    document = {
        "master_server_address": "10.0.0.1:8700",
        "metadata_server": "P2PHANDSHAKE",
        "device_name": "",
        "global_segment_size": "1GiB",
        "local_buffer_size": "256MiB",
        "model_key": "m",
    }
    if protocol is not None:
        document["protocol"] = protocol
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps(document))
    monkeypatch.setenv(store_config.CONFIG_PATH_ENV, str(path))
    module = registry.CONNECTOR_REGISTRY["mooncake-store"]["connector_module"]
    llm_args = SimpleNamespace(
        kv_connector_config=SimpleNamespace(connector_module=module, mooncake_store=None)
    )
    connector_protocol = creator._connector_protocol(llm_args)
    assert connector_protocol == (protocol or "rdma")

    def registered():
        raise AssertionError("registered")

    monkeypatch.setattr(shd, "_reserve_active_slot", registered)
    config = SimpleNamespace(protocol="nvlink", late_size_per_node=0, late_auto=None)
    expected = (
        (ValueError, "KV connector uses 'rdma'") if refused else (AssertionError, "registered")
    )
    with pytest.raises(expected[0], match=expected[1]):
        shd.start_store_host_donor(
            config,
            rank=0,
            local_rank=0,
            local_size=1,
            environ={},
            connector_protocol=connector_protocol,
        )


def test_start_vote_fails_every_rank_before_model_load(monkeypatch):
    creator = _creator()
    monkeypatch.setattr(creator, "mpi_disabled", lambda: False)
    started = []
    monkeypatch.setattr(
        creator, "start_store_host_donor", lambda config, **kw: started.append(kw) or "donor"
    )
    monkeypatch.setattr(creator, "cpu_numa_nodes", lambda: [0, 1])
    # The local rank helpers divide by the GPU count; CPU-only runners have none.
    monkeypatch.setattr(creator, "local_mpi_size", lambda: 1)
    host = creator.platform.node()
    fixed = SimpleNamespace(numa_nodes=[0, 1])
    detect = SimpleNamespace(numa_nodes=None)
    assert creator._start_store_host_donor(None, FakeDist(0, ["unused"]), 0) is None
    assert started == []
    ok = ScriptedDist([[None, (host, None, False)], [None, None]])
    assert creator._start_store_host_donor(fixed, ok, 0) == "donor"
    # Another rank failed to start: this rank fails too instead of loading the model.
    other = ScriptedDist([[None, (host, None, False)], [None, "rank 3: no NUMA node"]])
    with pytest.raises(RuntimeError, match="other ranks"):
        creator._start_store_host_donor(fixed, other, 0)

    # Detected sockets: ranks on one host must agree before any rank plans.
    started.clear()
    agree = ScriptedDist([[None, (host, [0, 1], False), ("other", [0], False)], [None, None, None]])
    assert creator._start_store_host_donor(detect, agree, 0) == "donor"
    assert started[0]["numa_nodes"] == [0, 1]
    split = ScriptedDist([[None, (host, [1], False)], [None, None]])
    with pytest.raises(ValueError, match="different CPU NUMA nodes"):
        creator._start_store_host_donor(detect, split, 0)
    assert split.answers == []  # the refusal was voted on, not raised before the vote

    # The node communicator split is a collective: every rank takes it before
    # the vote, even one whose socket detection fails.
    order = []

    def size():
        order.append("split")
        return 1

    def no_sockets():
        raise OSError("no sysfs")

    monkeypatch.setattr(creator, "local_mpi_size", size)
    monkeypatch.setattr(creator, "cpu_numa_nodes", no_sockets)

    class OrderedDist(ScriptedDist):
        def allgather(self, obj):
            order.append("allgather")
            return super().allgather(obj)

    broken = OrderedDist([[None, (host, None, False)], [None, None]])
    with pytest.raises(OSError, match="no sysfs"):
        creator._start_store_host_donor(detect, broken, 0)
    assert order == ["split", "allgather", "allgather"] and broken.answers == []
    monkeypatch.setattr(creator, "cpu_numa_nodes", lambda: [0, 1])

    # More ranks than GPUs on a node: rank and size come from one communicator.
    started.clear()
    monkeypatch.setattr(creator, "local_mpi_size", lambda: 8)
    monkeypatch.setattr(creator, "local_mpi_comm", lambda: SimpleNamespace(Get_rank=lambda: 5))
    ok = ScriptedDist([[None, (host, None, False)], [None, None]])
    assert creator._start_store_host_donor(fixed, ok, 5) == "donor"
    assert (started[0]["local_rank"], started[0]["local_size"]) == (5, 8)


def test_mpi_disabled_rank_refuses_before_planning(monkeypatch):
    creator = _creator()
    started = []
    monkeypatch.setattr(creator, "start_store_host_donor", lambda config, **kw: started.append(kw))
    monkeypatch.setattr(creator, "mpi_disabled", lambda: True)
    host = creator.platform.node()
    fixed = SimpleNamespace(numa_nodes=[0, 1])
    # Node-local rank and size are not consistent without MPI: refuse before planning.
    dist = ScriptedDist([[None, (host, None, False)], [None, None]])
    with pytest.raises(ValueError, match="TLLM_DISABLE_MPI"):
        creator._start_store_host_donor(fixed, dist, 0)
    assert started == []


def test_kill_switch_must_agree_across_ranks(monkeypatch):
    creator = _creator()
    monkeypatch.setattr(creator, "mpi_disabled", lambda: False)
    started, splits = [], []
    monkeypatch.setattr(creator, "start_store_host_donor", lambda config, **kw: started.append(kw))
    monkeypatch.setattr(creator, "local_mpi_size", lambda: splits.append(1) or 1)
    fixed = SimpleNamespace(numa_nodes=[0, 1])
    host = creator.platform.node()
    # This rank is enabled, another is disabled: every rank fails, none starts.
    mixed = ScriptedDist([[None, (host, None, True)], [None, None]])
    with pytest.raises(ValueError, match="differs across ranks"):
        creator._start_store_host_donor(fixed, mixed, 0)
    assert mixed.answers == []
    # Disabled everywhere: every rank skips the donor, with no vote.
    monkeypatch.setenv(shd.DISABLE_ENV, "1")
    off = ScriptedDist([[None, (host, None, True)]])
    assert creator._start_store_host_donor(fixed, off, 0) is None
    assert off.answers == []
    # The node split is collective, so a disabled rank takes it too; nothing started.
    assert splits == [1, 1] and started == []


def test_failed_donor_launch_starts_no_worker(monkeypatch):
    # A delayed donor thread that cannot launch fails construction before the
    # executor loop starts, so a retry in the same process does not inherit a
    # running worker that nothing can shut down.
    creator = _creator()
    timer = SimpleNamespace(phase=lambda *args, **kwargs: contextlib.nullcontext())
    order = []
    executor = SimpleNamespace(start_worker=lambda: order.append("worker"))
    donor = make_donor([shd.DonorShare(0, 8 * GIB, 2 * GIB)], late_delay_seconds=5)
    donor.start_startup()
    donor.wait_startup()

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patch:
        patch.setattr(shd.threading.Thread, "start", no_thread)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            creator._start_worker(executor, donor, timer, {})
    assert order == []
    assert donor.close()

    # The retry launches the donor thread, then starts exactly one worker.
    retry = make_donor([shd.DonorShare(0, 8 * GIB, 2 * GIB)], late_delay_seconds=5)
    retry.start_startup()
    retry.wait_startup()
    creator._start_worker(executor, retry, timer, {})
    assert order == ["worker"] and retry._late_thread.is_alive()
    assert retry.close()
    # Without a delay the late share was registered before the loop starts.
    creator._start_worker(executor, None, timer, {})
    assert order == ["worker", "worker"]


def test_failed_construction_keeps_another_executors_donor(monkeypatch):
    creator = _construction_creator(monkeypatch)
    existing = SimpleNamespace(close=lambda: True)
    monkeypatch.setattr(shd, "_ACTIVE", existing)

    def rejected(**kwargs):
        raise RuntimeError("store_host_donor already active")

    monkeypatch.setattr(creator, "_create_py_executor_impl", rejected)
    with pytest.raises(RuntimeError, match="already active"):
        creator.create_py_executor(llm_args=None)
    assert shd.active_donor() is existing

    closed = []
    started = SimpleNamespace(close=lambda: closed.append(True) or True)

    def starts_then_fails(**kwargs):
        shd._ACTIVE = started
        creator._construction_donors.donors.append(started)
        raise RuntimeError("model load failed")

    monkeypatch.setattr(shd, "_ACTIVE", None)
    monkeypatch.setattr(creator, "_create_py_executor_impl", starts_then_fails)
    with pytest.raises(RuntimeError, match="model load failed"):
        creator.create_py_executor(llm_args=None)
    assert closed == [True] and shd.active_donor() is None


def _shutdown_double(pe, order, donor):
    """A PyExecutor stand-in with just what its shutdown path touches."""

    def event():
        return SimpleNamespace(set=lambda: None, wait=lambda: None)

    class _ExecutorDouble:
        def __init__(self, **attrs: object) -> None:
            self.__dict__.update(attrs)

        def _retire_store_host_donor(self) -> None:
            pe.PyExecutor._retire_store_host_donor(self)

        # No model engine owns graphs here, so skip the MoE workspace release
        # (it needs the compiled custom ops).
        def _release_execution_resources(self, **_kwargs: object) -> bool:
            return pe.PyExecutor._release_execution_resources(self)

    return _ExecutorDouble(
        _openengine_node_server=None,
        executor_request_queue=SimpleNamespace(enqueue_shutdown_request=lambda: None),
        shutdown_event=event(),
        enable_attention_dp=False,
        kv_connector_manager=None,
        _kv_connector_failed=False,
        _profile_manager=SimpleNamespace(cleanup=lambda: None),
        hang_detector=SimpleNamespace(detected=lambda: False),
        _pp_mpi_progress_stop=event(),
        worker_thread=SimpleNamespace(join=lambda: order.append("join")),
        store_host_donor=donor,
        dist=SimpleNamespace(pp_size=1),
        _shutdown_sleep_wakeup_listeners=lambda: None,
        sampler=object(),
        worker_started=True,
        model_engine=None,
        draft_model_engine=None,
        kv_cache_transceiver=None,
        resource_manager=SimpleNamespace(resource_managers={}),
        _release_execution_pools=lambda: True,
        _release_memory_monitor=lambda: None,
        _shutdown_resource_managers=lambda managers: None,
        _torch_mem_fraction=pe.PyExecutor._torch_mem_fraction,
    )


def test_executor_shutdown_retires_donor_after_worker_join(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    order = []
    donor = object()
    executor = _shutdown_double(pe, order, donor)
    results = iter([False, True])
    monkeypatch.setattr(
        shd,
        "close_active_donor",
        lambda expected: (expected is donor and order.append("donor")) or next(results),
    )
    monkeypatch.setattr(pe.torch.cuda, "is_available", lambda: False)
    assert pe.PyExecutor._release_execution_resources(executor)
    assert order == ["join", "donor"]
    # A donor that could not be retired stays referenced, still registered.
    assert executor.store_host_donor is donor
    # A later cleanup call, after the runtime shut down, retries it.
    executor._shutdown_runtime_complete = True
    assert pe.PyExecutor._release_execution_resources(executor)
    assert order == ["join", "donor", "donor"] and executor.store_host_donor is None


def test_public_shutdown_retries_a_failed_donor_retirement(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    order = []
    donor = object()
    executor = _shutdown_double(pe, order, donor)
    executor._closed = False
    executor._resources_released = False
    executor._terminal_model_engines = ()
    results = iter([False, True])
    monkeypatch.setattr(
        shd,
        "close_active_donor",
        lambda expected: (expected is donor and order.append("donor")) or next(results),
    )
    monkeypatch.setattr(pe.torch.cuda, "is_available", lambda: False)
    pe.PyExecutor.shutdown(executor)
    assert executor._closed and executor.store_host_donor is donor
    # A second public shutdown of the closed executor retries only the donor.
    pe.PyExecutor.shutdown(executor)
    assert order == ["join", "donor", "donor"] and executor.store_host_donor is None


def test_a_retried_retirement_never_closes_a_newer_donor():
    old, new = make_donor([]), make_donor([])
    shd._ACTIVE = new
    try:
        # The old executor's retry closes its own donor only.
        assert shd.close_active_donor(old)
        assert old._closed and not new._closed and shd.active_donor() is new
    finally:
        assert shd.close_active_donor() and shd._ACTIVE is None
