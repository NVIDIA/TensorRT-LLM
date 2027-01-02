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
"""Unit tests for the store over NVLink with EGM segments (protocol: nvlink).

Runs without Mooncake, a GPU or NUMA hardware: the client is a fake whose
dictionary setup charges a simulated job cgroup, as EGM does.
"""

import contextlib
import dataclasses
import json
import os
import time
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import store_host_donor as shd
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import config as store_config

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
MIB = 1 << 20
MASTER = "10.0.0.1:8700"
POOL = (MASTER, shd.METADATA_SERVER)


class Node:
    """A job cgroup and its NUMA nodes; an EGM setup grows the cgroup."""

    def __init__(self, usage=100 * GIB, limit=10**15, numa_free=2000 * GIB):
        self.usage, self.limit, self.numa_free = usage, limit, numa_free
        self.path = "/job"

    def grow(self, size):
        self.usage += size
        self.numa_free -= size

    def job_memory(self):
        return {"limit": self.limit, "nonfile": self.usage, "path": self.path}

    def numa(self, _node):
        return {"MemFree": self.numa_free, "FilePages": 0, "SReclaimable": 0}


class Driver:
    """HOST_NUMA allocation on a fragmented node.

    Each NUMA node has ``usable`` bytes in blocks EGM can use. An allocation
    takes this process's kept memory first, then usable blocks; one that does
    not fit fails after taking the usable blocks, which stay kept (charged to
    the job) for the next allocation on that node. ``refuse`` makes that many
    allocations per node fail the same way even when the memory is there.
    ``charge`` is the share of a successful allocation the job cgroup sees.
    """

    def __init__(self, node, usable, refuse=None, charge=1.0):
        self.node = node
        self.usable = dict(usable)
        self.kept = {numa: 0 for numa in usable}
        self.refuse = dict(refuse or {})
        self.charge = charge
        self.calls = []
        self.stores = []

    def allocate(self, numa, size):
        self.calls.append((numa, size))
        refused = self.refuse.get(numa, 0) > 0
        if refused:
            self.refuse[numa] -= 1
        if refused or self.kept[numa] + self.usable[numa] < size:
            taken = min(self.usable[numa], max(0, size - self.kept[numa]))
            self.usable[numa] -= taken
            self.kept[numa] += taken
            self.node.grow(taken)
            return -1
        reuse = min(self.kept[numa], size)
        self.kept[numa] -= reuse
        self.usable[numa] -= size - reuse
        charged = int((size - reuse) * self.charge)
        self.node.grow(charged)
        self.node.numa_free -= size - reuse - charged
        return 0

    def factory(self):
        driver = self

        class Store:
            def __init__(self):
                self.config, self.closed = None, False
                driver.stores.append(self)

            def setup(self, config):
                """setup(config) -> int; keys include enable_egm_store_pool, egm_numa_nodes and
                ssd_egm_capacity_bytes."""
                self.config = config
                return driver.allocate(
                    int(config["egm_numa_nodes"]), int(config["global_segment_size"])
                )

            def batch_get_into_multi_buffers(self, keys, addresses, sizes, grouped=False):
                """batch_get_into_multi_buffers(self: S, k: list, p: list, s: list, g: bool) -> list"""

            def get_hostname(self):
                return f"10.0.0.2:{13000 + len(driver.stores)}"

            def close(self):
                self.closed = True
                return 0

        return Store


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.setattr(shd, "_ACTIVE", None)
    monkeypatch.setattr(shd, "NODE_LOCK_PATH", None)
    monkeypatch.setitem(shd._EGM_STATE, "clients", 0)
    for name in (shd.DISABLE_ENV, *shd._EGM_ENV_SET, *shd._EGM_ENV_POP):
        # setenv first, so teardown restores keys the latch creates.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    yield
    shd._ACTIVE = None


@pytest.fixture
def logs(monkeypatch):
    lines = []
    for level in ("info", "warning", "error"):
        monkeypatch.setattr(shd.logger, level, lambda msg: lines.append(msg))
    return lines


def records(lines, tag):
    prefix = f"{tag} "
    return [json.loads(msg[len(prefix) :]) for msg in lines if msg.startswith(prefix)]


def make_donor(shares, node, driver=None, *, egm=True, local_rank=0, local_size=4, **kwargs):
    driver = driver or Driver(node, {0: 10**15, 1: 10**15})
    return shd.StoreHostDonor(
        master=MASTER,
        shares=shares,
        rank=local_rank,
        local_rank=local_rank,
        local_size=local_size,
        device_name="mlx5_0",
        local_hostname="10.0.0.2",
        numa_nodes=[0, 1],
        store_factory=kwargs.pop("factory", None) or driver.factory(),
        bind_thread=lambda numa: None,
        meminfo=node.numa,
        job_memory=node.job_memory,
        node_lock=kwargs.pop("node_lock", None),
        egm=egm,
        **kwargs,
    )


# -- environment ---------------------------------------------------------------


def test_environment_latch_sets_pops_and_refuses_after_a_client(logs):
    environ = {"MC_USE_TENT": "1", "MC_USE_NVLINK_IPC": "1", "KEEP": "x"}
    changed = shd.latch_egm_environment(environ)
    # Values the deployment set are overridden for every Mooncake client: warned.
    (warning,) = [line for line in logs if "overrides" in line]
    assert "MC_USE_TENT" in warning and "MC_USE_NVLINK_IPC" in warning
    logs.clear()
    assert {k: environ[k] for k in shd._EGM_ENV_SET} == shd._EGM_ENV_SET
    assert "MC_USE_NVLINK_IPC" not in environ and environ["KEEP"] == "x"
    assert changed["set"]["MC_USE_TENT"] == ["1", "0"] and changed["popped"] == [
        "MC_USE_NVLINK_IPC"
    ]
    shd._EGM_STATE["clients"] = 1
    assert shd.latch_egm_environment(environ) == {"set": {}, "popped": []}
    assert logs == []
    environ["MC_MS_AUTO_DISC"] = "1"
    with pytest.raises(RuntimeError, match="before the first client"):
        shd.latch_egm_environment(environ)


def test_wheel_without_egm_is_refused():
    class Old:
        def setup(self, config):
            """setup(config) -> int"""

    with pytest.raises(RuntimeError, match="no RDMA fallback"):
        make_donor([], Node(), factory=Old)


def test_wheel_whose_loads_cannot_group_is_refused():
    class Ungrouped:
        def setup(self, config):
            """setup(config) -> int; keys include enable_egm_store_pool and egm_numa_nodes."""

        def batch_get_into_multi_buffers(self, keys, addresses, sizes):
            """batch_get_into_multi_buffers(self: S, k: list[str], p: list[int], s: list[int]) -> list[int]"""

    with pytest.raises(RuntimeError, match="grouping argument"):
        make_donor([], Node(), factory=Ungrouped)

    class PositionalOnly(Ungrouped):
        def batch_get_into_multi_buffers(self, keys, addresses, sizes):
            """batch_get_into_multi_buffers(self: S, k: list, p: list, s: list, /) -> list"""

    with pytest.raises(RuntimeError, match="grouping argument"):
        make_donor([], Node(), factory=PositionalOnly)

    class Missing:
        def setup(self, config):
            """setup(config) -> int; keys include enable_egm_store_pool and egm_numa_nodes."""

    with pytest.raises(RuntimeError, match="grouping argument"):
        make_donor([], Node(), factory=Missing)

    class Grouped(Ungrouped):
        def batch_get_into_multi_buffers(self, keys, addresses, sizes, grouped=False):
            """batch_get_into_multi_buffers(self: S, k: list[str], p: list[int], s: list[int], g: bool) -> list[int]"""

    make_donor([], Node(), factory=Grouped)


# -- donor ------------------------------------------------------------------------


def test_each_share_is_its_own_egm_client_rounded_to_a_gib(logs):
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    shares = [shd.DonorShare(0, 512 * GIB + 5 * MIB, 3 * GIB + 7), shd.DonorShare(1, 512 * GIB, 0)]
    donor = make_donor(shares, node, driver)
    assert (donor.protocol, donor.local_buffer_size, donor.late_mode) == ("nvlink", 0, "new_client")
    donor.start_startup()
    donor.wait_startup()
    donor.register_late()
    assert driver.calls == [(0, 512 * GIB), (1, 512 * GIB), (0, 3 * GIB)]
    assert driver.stores[0].config == shd.egm_setup_config(
        hostname="10.0.0.2", master=MASTER, size=512 * GIB, numa_node=0
    )
    registered = records(logs, f"{shd.LOG_TAG}_REGISTERED")
    assert [r["kind"] for r in registered] == ["startup", "startup", "late"]
    assert all(r["memory"] == "egm" and r["cgroup_delta"] == r["bytes"] for r in registered)
    assert shd.os.environ["MC_USE_TENT"] == "0"
    base = donor._registrations[0]
    with pytest.raises(RuntimeError, match="own client"):
        donor._mount_on_locked(base, shd._Registration("late", base.share, GIB))
    assert donor.close() and all(store.closed for store in driver.stores)


def test_measured_lend_counts_each_egm_segment(tmp_path):
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    donor = make_donor(
        shd.plan_shares(0, 0, [0, 1], 0, 4), node, measured=shd.MeasuredAuto(), probes=probes
    )
    segments = []
    donor._meminfo, meminfo = (lambda _node: {}), donor._meminfo
    assert donor._auto_lend_egm_locked(0, 10 * GIB, segments) == 0  # no socket room: no setup
    assert "memory is unreadable" in segments[0]["failures"][0]["error"]
    assert not donor._registrations
    donor._meminfo, segments = meminfo, []
    assert donor._auto_lend_egm_locked(0, 10 * GIB, segments) == 10 * GIB
    assert donor._auto_lent == 10 * GIB and segments[0]["bytes"] == 10 * GIB
    assert donor._auto_lend_egm_locked(0, 3 * GIB, segments) == 3 * GIB
    (unit,) = shd.NodeRegistry(probes.registry_path, "nojob").units().values()
    assert donor._auto_lent == unit["lent"] == 13 * GIB and unit["weight"] == 2


@pytest.fixture
def ssd_root(tmp_path, monkeypatch):
    monkeypatch.setattr(shd.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**15))
    monkeypatch.setenv(shd.SSD_STAGING_ENV, str(4 * GIB))
    return shd.SsdTier(root=str(tmp_path), node_capacity=6400 * GIB, dram_per_node=800 * GIB)


def test_ssd_tier_is_reserved_per_owner_in_proportion_to_its_segment(ssd_root, logs):
    node = Node(numa_free=105 * GIB)
    driver = Driver(node, {0: 10**15, 1: 10**15})
    donor = make_donor([], node, driver, ssd_tier=ssd_root)
    # The 4 GiB staging buffer is checked with the segment: 100 + 4 GiB plus
    # the 1 GiB headroom fits the socket, 101 + 4 GiB does not, and the late
    # sizing asks for the largest segment the room check accepts.
    assert donor._egm_room(0, auto=False) == 100 * GIB
    with pytest.raises(shd._NoRoom):
        donor._open_egm_client_locked(shd._Registration("late", shd.DonorShare(0, 0, 0), 101 * GIB))
    donor._open_egm_client_locked(shd._Registration("late", shd.DonorShare(0, 0, 0), 100 * GIB))
    config = driver.stores[-1].config
    assert config["enable_ssd_offload"] == "true"
    assert config["ssd_egm_capacity_bytes"] == str(800 * GIB)  # 6400 x 100 / 800
    ledger = ssd_root.root + "/" + shd.SSD_LEDGER_NAME
    assert open(ledger).read().split()[0] == str(800 * GIB)
    assert config["ssd_offload_path"].startswith(ssd_root.root)


def test_owner_without_ssd_room_fails_startup_and_skips_a_late_lend(ssd_root, logs):
    with open(f"{ssd_root.root}/{shd.SSD_LEDGER_NAME}", "w") as ledger:
        ledger.write(f"{6396 * GIB} earlier\n")
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    donor = make_donor([], node, driver, ssd_tier=ssd_root)
    with pytest.raises(RuntimeError, match="gets no SSD tier"):
        donor._open_egm_client_locked(
            shd._Registration("startup", shd.DonorShare(0, 64 * GIB, 0), 64 * GIB)
        )
    late = shd._Registration("late", shd.DonorShare(0, 0, 0), 64 * GIB)
    donor._open_egm_client_locked(late)
    assert late not in donor._registrations and driver.calls == []
    missing = records(logs, f"{shd.EGM_TAG}_SSD_OWNER_MISSING")
    assert [m["action"] for m in missing] == ["fail", "skip"] and missing[0]["available"] == 4 * GIB


def test_measured_ssd_lend_across_sockets_pays_staging_per_segment(ssd_root, tmp_path):
    # Socket 0 takes 10 GiB, the rest spills to socket 1: each owner's own
    # 4 GiB staging comes out of the plan, so the job grows by the plan only.
    node = Node(numa_free=10**15)
    driver = Driver(node, {0: 10 * GIB, 1: 10**15})
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    donor = make_donor(
        shd.plan_shares(0, 0, [0, 1], 0, 4),
        node,
        driver,
        ssd_tier=ssd_root,
        measured=shd.MeasuredAuto(),
        probes=probes,
    )
    donor._egm_room = lambda numa, auto: driver.usable[0] if numa == 0 else 10**15
    # The measured entry point pays the first owner's staging too: 24 GiB decided.
    try:
        lent, segments = donor._auto_lend_locked(24 * GIB)
    finally:
        donor.close()  # releases its registry entry
    owners = [seg["bytes"] for seg in segments if seg["bytes"]]
    assert owners == [10 * GIB, 6 * GIB]
    assert lent + 4 * GIB * len(owners) <= 24 * GIB


def test_a_charged_ssd_staging_buffer_does_not_hide_an_uncharged_segment(ssd_root, logs):
    node = Node()
    driver = Driver(node, {0: 10**15}, charge=0.0)
    allocate = driver.allocate  # setup also takes the 4 GiB staging, charged to the job
    driver.allocate = lambda numa, size: node.grow(4 * GIB) or allocate(numa, size)
    donor = make_donor([], node, driver, ssd_tier=ssd_root, late_auto=_late_auto())
    donor._open_egm_client_locked(shd._Registration("late", shd.DonorShare(0, 0, 0), 2 * GIB))
    assert donor._egm_stop == "egm_uncharged"


def test_ssd_staging_defaults_to_mooncake_s_buffer(monkeypatch):
    monkeypatch.delenv(shd.SSD_STAGING_ENV, raising=False)
    assert shd.ssd_staging_bytes() == 1280 * 1024**2
    assert shd.ssd_staging_bytes({shd.SSD_STAGING_ENV: str(GIB)}) == GIB
    assert shd.ssd_staging_bytes({shd.SSD_STAGING_ENV: f" +{GIB} "}) == GIB


def test_ssd_tier_needs_a_wheel_that_takes_the_reservation():
    class Store:
        def setup(self, config):
            """setup(config); keys include enable_egm_store_pool and egm_numa_nodes."""

        def batch_get_into_multi_buffers(self, keys, addresses, sizes, grouped=False):
            """batch_get_into_multi_buffers(self: S, k: list, p: list, s: list, g: bool) -> list"""

    shd.egm_wheel_check(Store)
    with pytest.raises(RuntimeError, match="ssd_egm_capacity_bytes"):
        shd.egm_wheel_check(Store, ssd_tier=True)
    # An SSD tier needs EGM.
    with pytest.raises(ValueError, match="SSD tier"):
        make_donor([], Node(), egm=False, ssd_tier=shd.SsdTier("/ssd", GIB, GIB))


def test_measured_lend_reports_a_failed_egm_setup_and_stops(tmp_path):
    # The node backs only 3 GiB of the 10 GiB asked: the setup fails, the
    # measured pass records the failure, and EGM lending ends for the rank.
    node = Node()
    driver = Driver(node, {0: 3 * GIB, 1: 300 * GIB})
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    donor = make_donor(
        shd.plan_shares(0, 0, [0, 1], 0, 4),
        node,
        driver,
        measured=shd.MeasuredAuto(),
        probes=probes,
    )
    segments = []
    assert donor._auto_lend_egm_locked(0, 10 * GIB, segments) == 0
    (short,) = segments
    assert short["short"] == 10 * GIB and short["failures"][0]["bytes"] == 10 * GIB
    assert donor._egm_stop == "egm_setup_failed" and donor._auto_lent == 0
    segments = []
    assert donor._auto_lend_egm_locked(1, 10 * GIB, segments) == 0
    assert driver.calls == [(0, 10 * GIB)]
    (unit,) = shd.NodeRegistry(probes.registry_path, "nojob").units().values()
    assert unit["egm_uncharged"] is True  # what the failed setup kept stops the node too


def _late_auto(margin_per_gpu=0, job_memory_limit=None):
    return shd.LateAuto(
        host_budget_per_gpu=0,
        store_per_gpu=0,
        process_peak_per_gpu=0,
        head_process_peak_per_gpu=0,
        margin_per_gpu=margin_per_gpu,
        granularity=GIB,
        head_hosts=["head"],
        job_memory_limit=job_memory_limit,
    )


def test_auto_lend_shrinks_to_the_job_bound(logs):
    # The plan fit once; by the late lend the job has only 50 GiB of room
    # left under its configured limit, so a 100 GiB AUTO lend shrinks to fit.
    node = Node(usage=200 * GIB, limit=None)
    node.job_memory = lambda: {"limit": None, "nonfile": node.usage, "host_used": node.usage}
    donor = make_donor([], node, late_auto=_late_auto(job_memory_limit=250 * GIB))
    summary = donor._lend_egm_locked("late", 0, 100 * GIB, auto=True)
    assert not summary["refused"] and 0 < summary["lent"] <= 50 * GIB
    assert node.usage + donor.local_buffer_size <= 250 * GIB


@pytest.mark.parametrize("granularity", [3 * GIB // 2, 10**9], ids=["1.5GiB", "1e9"])
def test_auto_lend_segments_are_whole_gib_whatever_the_granularity(logs, granularity):
    # The AUTO split already keeps whole granules; each segment only rounds
    # down to whole 1 GiB, so 4 GiB of room lends one 4 GiB segment.
    node = Node(numa_free=5 * GIB)
    auto = dataclasses.replace(_late_auto(job_memory_limit=10**15), granularity=granularity)
    node.job_memory = lambda: {"limit": None, "nonfile": node.usage, "host_used": node.usage}
    donor = make_donor([], node, late_auto=auto)
    summary = donor._lend_egm_locked("late", 0, 6 * GIB, auto=True)
    assert [segment["bytes"] for segment in summary["segments"]] == [4 * GIB]


def test_auto_lend_keeps_the_socket_margin(logs):
    # Only 40 GiB is free: an AUTO lend sized to it would be refused for the
    # socket margin, so it shrinks to keep the margin and the headroom instead.
    node = Node(numa_free=40 * GIB)
    driver = Driver(node, {0: 10**15, 1: 0})
    donor = make_donor([], node, driver, late_auto=_late_auto(margin_per_gpu=2 * GIB))
    summary = donor._lend_egm_locked("late", 0, 100 * GIB, auto=True)
    assert not summary["refused"] and summary["lent"] > 0
    assert node.numa_free >= shd.NODE_HEADROOM_BYTES + donor._socket_margin()


def test_a_failed_late_setup_ends_the_ranks_lending(logs):
    # The node backs only 3 GiB of the 8 GiB share: the setup fails, and all
    # EGM lending of the rank ends for the run. Its other share is not set
    # up, and nothing is retried. The job grows by what the failure took,
    # within the plan.
    node = Node()
    driver = Driver(node, {0: 3 * GIB, 1: 300 * GIB})
    shares = [shd.DonorShare(0, 0, 8 * GIB), shd.DonorShare(1, 0, 8 * GIB)]
    donor = make_donor(shares, node, driver)
    donor.register_late()
    # The late pass runs once: a second call says so instead of lending again.
    with pytest.raises(RuntimeError, match="already ran"):
        donor.register_late()
    late_thread = donor._late_thread
    donor.schedule_late()  # nor schedules another pass that close() could miss
    assert donor._late_thread is late_thread
    assert driver.calls == [(0, 8 * GIB)]
    (summary,) = records(logs, f"{shd.EGM_TAG}_LATE_LEND")
    assert summary["lent"] == 0 and summary["failed"]["bytes"] == 8 * GIB
    assert summary["egm_stop"] == donor._egm_stop == "egm_setup_failed"
    assert node.usage - 100 * GIB <= 8 * GIB
    assert donor.close() and donor._registrations == []


def test_a_late_share_skips_a_node_it_cannot_bind_to(ssd_root, logs):
    # Home node 1 is outside the rank's cpuset: it is refused before any
    # setup, so the one SSD share left still goes to node 0's owner.
    import errno

    with open(f"{ssd_root.root}/{shd.SSD_LEDGER_NAME}", "w") as ledger:
        ledger.write(f"{6392 * GIB} earlier\n")
    node = Node(numa_free=40 * GIB)
    driver = Driver(node, {0: 300 * GIB, 1: 300 * GIB})
    donor = make_donor([], node, driver, ssd_tier=ssd_root)
    free = {"MemFree": 100 * GIB, "FilePages": 0, "SReclaimable": 0}
    donor._meminfo = lambda numa: node.numa(numa) if numa == 0 else free

    def bind(numa):
        if numa == 1:
            raise OSError(errno.EINVAL, "Invalid argument")

    donor._bind_thread = bind
    summary = donor._lend_egm_locked("late", 1, 50 * GIB)
    assert summary["lent"] == 35 * GIB and summary["failed"] is None
    assert [r["numa_node"] for r in summary["refused"]] == [1]
    assert donor._egm_stop is None
    assert driver.stores[-1].config["ssd_egm_capacity_bytes"] == str(8 * GIB)
    lines = open(f"{ssd_root.root}/{shd.SSD_LEDGER_NAME}").read().splitlines()
    assert [line.split()[0] for line in lines] == [str(6392 * GIB), str(8 * GIB)]


def test_a_late_share_lends_what_its_node_has_room_for(logs):
    # Only 5 GiB fits beside the 1 GiB headroom: that much is lent, without
    # a failed setup, and the rest stays short.
    node = Node(numa_free=6 * GIB)
    driver = Driver(node, {0: 300 * GIB, 1: 300 * GIB})
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 8 * GIB)
    assert driver.calls == [(0, 5 * GIB)]
    assert summary["lent"] == 5 * GIB and summary["short"] == 3 * GIB and summary["failed"] is None


def test_a_segment_that_raises_after_registering_counts_as_lent(logs, monkeypatch):
    # An error after the segment registered still counts it, so the share
    # cannot lend the same bytes again; the error ends the rank's lending.
    node = Node()
    driver = Driver(node, {0: 300 * GIB, 1: 300 * GIB})
    donor = make_donor([], node, driver)

    def broken_log(*args, **kwargs):
        raise RuntimeError("log sink gone")

    monkeypatch.setattr(donor, "_log_registered", broken_log)
    summary = donor._lend_egm_locked("late", 0, 8 * GIB)
    assert driver.calls == [(0, 8 * GIB)] and summary["lent"] == 8 * GIB
    assert summary["failed"]["error"] == "log sink gone"
    assert donor._egm_stop == "egm_setup_failed"


def test_uncharged_segments_warn_and_a_fixed_late_size_is_lent_in_full(logs, tmp_path):
    # The job cgroup sees a quarter of each segment, as on a platform where EGM
    # is not charged to it. Both sockets' fixed late shares are still lent in
    # full, and no permit is issued that could stop the server's other ranks.
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15}, charge=0.25)
    shares = [shd.DonorShare(0, 8 * GIB, 50 * GIB), shd.DonorShare(1, 8 * GIB, 50 * GIB)]
    donor = make_donor(shares, node, driver, node_lock=str(tmp_path / "node.lock"))
    donor.set_egm_scope("server")
    donor.start_startup()
    donor.wait_startup()
    donor.register_late()
    assert donor._egm_stop is None
    assert driver.calls == [(0, 8 * GIB), (1, 8 * GIB), (0, 50 * GIB), (1, 50 * GIB)]
    first, second = records(logs, f"{shd.EGM_TAG}_LATE_LEND")
    assert first["lent"] == second["lent"] == 50 * GIB and first["short"] == second["short"] == 0
    uncharged = records(logs, f"{shd.EGM_TAG}_UNCHARGED")
    assert [record["phase"] for record in uncharged] == ["startup", "startup", "late", "late"]
    assert not list(tmp_path.glob("egm-*"))
    assert donor.close() and all(store.closed for store in driver.stores)


def test_uncharged_segment_stops_an_auto_late_lend(logs):
    # An AUTO late share is sized from the job cgroup, which misses that memory.
    node = Node()
    share = shd.DonorShare(0, 8 * GIB, 0)
    driver = Driver(node, {0: 10**15}, charge=0.25)
    donor = make_donor([share], node, driver, late_auto=_late_auto())
    donor.start_startup()
    donor.wait_startup()
    assert donor._egm_stop == "egm_uncharged"
    (record,) = records(logs, f"{shd.EGM_TAG}_UNCHARGED")
    assert record["cgroup_delta"] == 2 * GIB
    # Lending stops; startup does not fail, and no late setup runs.
    setups = len(driver.calls)
    assert not donor._open_egm_late(shd._Registration("late", share, 2 * GIB), fit=True)
    assert len(driver.calls) == setups
    assert any("lending stopped (egm_uncharged)" in line for line in logs)


def test_uncharged_startup_segment_of_a_measured_donor_reaches_the_registry(logs, tmp_path):
    # Measured sizing reads the job cgroup too: an uncharged startup segment
    # stops this donor and is published for the job's other servers on the node.
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    driver = Driver(node, {0: 10**15, 1: 10**15}, charge=0.25)
    shares = [shd.DonorShare(0, 8 * GIB, 0), shd.DonorShare(1, 8 * GIB, 0)]
    donor = make_donor(shares, node, driver, measured=shd.MeasuredAuto(), probes=probes)
    donor.start_startup()
    donor.wait_startup()
    assert donor._egm_stop == "egm_uncharged"
    units = shd.NodeRegistry(probes.registry_path, "nojob").units().values()
    assert any(unit.get("egm_uncharged") is True for unit in units)
    assert donor.close()  # its EGM memory stays until exit, and so does the published stop
    units = shd.NodeRegistry(probes.registry_path, "nojob").units().values()
    assert any(unit.get("egm_uncharged") is True for unit in units)


def test_a_measured_donor_allocates_no_egm_after_a_published_stop(logs, tmp_path):
    # Another server of the job published a segment its cgroup missed: this
    # donor's reading of the cgroup is too low, so it allocates nothing.
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    shd.NodeRegistry(probes.registry_path, "nojob").put("other-server", {"egm_uncharged": True})
    driver = Driver(node, {0: 10**15})
    donor = make_donor(
        [shd.DonorShare(0, 8 * GIB, 0)], node, driver, measured=shd.MeasuredAuto(), probes=probes
    )
    donor.start_startup()
    # Seen at registration, before the connector budgets its segment.
    assert donor.egm_stop == "egm_uncharged"
    donor.wait_startup()
    assert driver.calls == []
    assert donor.close()  # it holds no EGM: closing leaves only the owner's stop
    assert list(shd.NodeRegistry(probes.registry_path, "nojob").units()) == ["other-server"]


def test_the_connector_budget_check_takes_up_a_stop_published_later(logs, tmp_path, monkeypatch):
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    donor = make_donor([], node, measured=shd.MeasuredAuto(), probes=probes)
    donor.start_startup()
    monkeypatch.setattr(shd, "_ACTIVE", donor)
    assert not shd.egm_lending_stopped()
    shd.NodeRegistry(probes.registry_path, "nojob").put("other", {"egm_uncharged": True})
    assert shd.egm_lending_stopped() and donor.egm_stop == "egm_uncharged"
    assert donor.close()


def test_an_unmeasured_startup_segment_reaches_the_registry(logs, tmp_path):
    # The job cgroup changed during the setup: the segment's charge is
    # unknown, which the job's other servers on the node must learn too.
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    driver = Driver(node, {0: 10**15})
    allocate = driver.allocate

    def moving(numa, size):
        node.path = "/job/step_1"
        return allocate(numa, size)

    driver.allocate = moving
    donor = make_donor(
        [shd.DonorShare(0, 8 * GIB, 0)], node, driver, measured=shd.MeasuredAuto(), probes=probes
    )
    donor.start_startup()
    donor.wait_startup()
    assert donor._egm_stop == "egm_unmeasured"
    units = shd.NodeRegistry(probes.registry_path, "nojob").units().values()
    assert any(unit.get("egm_uncharged") is True for unit in units)
    assert donor.close()


def test_an_uncharged_startup_segment_that_cannot_be_published_fails_startup(
    logs, tmp_path, monkeypatch
):
    # The job's other servers would lend into memory their cgroup misses.
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    driver = Driver(node, {0: 10**15}, charge=0.25)
    donor = make_donor(
        [shd.DonorShare(0, 8 * GIB, 0)], node, driver, measured=shd.MeasuredAuto(), probes=probes
    )
    put, calls = shd.NodeRegistry.put, []

    def failing_put(registry, key, unit):
        calls.append(key)
        if len(calls) > 1:
            raise OSError("read-only file system")
        return put(registry, key, unit)

    monkeypatch.setattr(shd.NodeRegistry, "put", failing_put)
    donor.start_startup()
    with pytest.raises(RuntimeError, match="startup registration failed") as error:
        donor.wait_startup()
    assert "cannot publish an uncharged EGM segment" in str(error.value.__cause__)
    assert donor._egm_stop == "egm_uncharged"
    donor.close()


def test_an_uncharged_segment_stops_the_late_shares_of_the_servers_other_ranks(logs, tmp_path):
    # The ranks of one server share the node lock and the scope they agreed
    # on; one finds its segment uncharged under an AUTO late size, so the
    # other's late pass, whenever it runs, lends nothing.
    lock = str(tmp_path / "node.lock")
    node = Node()
    auto = _late_auto()
    uncharged = Driver(node, {0: 10**15}, charge=0.25)
    first = make_donor([], node, uncharged, node_lock=lock, late_auto=auto)
    share = shd.DonorShare(0, 0, 4 * GIB)
    driver = Driver(node, {0: 10**15, 1: 10**15})
    peer = make_donor([share], node, driver, local_rank=1, node_lock=lock, late_auto=auto)
    # Every rank takes the scope at startup, before any rank lends.
    first.set_egm_scope("server")
    peer.set_egm_scope("server")
    first._lend_egm_locked("late", 0, 8 * GIB)
    assert first._egm_stop == "egm_uncharged"
    # The late pass would size this zero-budget AUTO share to nothing, so the
    # share's late lend is driven directly.
    assert not peer._open_egm_late(shd._Registration("late", share, 4 * GIB), fit=True)
    assert driver.calls == [] and peer._egm_stop == "egm_uncharged"
    # Another server on the node has its own scope, so it still lends.
    other_driver = Driver(node, {0: 10**15, 1: 10**15})
    other = make_donor([share], node, other_driver, local_rank=2, node_lock=lock, late_auto=auto)
    other.set_egm_scope("another server")
    assert other._open_egm_late(shd._Registration("late", share, 4 * GIB), fit=True)
    assert other_driver.calls == [(0, 4 * GIB)] and other._egm_stop is None


def test_a_revocation_stops_the_servers_measured_donors(tmp_path):
    # Measured donors size from the job cgroup too, so they take the permit:
    # one rank's revocation stops the server's other measured donors on the
    # node, even if the registry write that would carry the stop fails, and
    # so does the permit's removal when a rank shuts down.
    lock = str(tmp_path / "node.lock")
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    first, peer, other = (
        make_donor(
            [], node, local_rank=r, node_lock=lock, measured=shd.MeasuredAuto(), probes=probes
        )
        for r in range(3)
    )
    for donor, scope in ((first, "server"), (peer, "server"), (other, "another server")):
        donor.set_egm_scope(scope)
    with first._node_serialized():
        assert not peer._uncharged_marked()
        first._mark_uncharged()
        assert peer._uncharged_marked() and not other._uncharged_marked()
    # Shutdown removes the permit files under the node lock; the peer stays stopped.
    first._release_permit()
    assert not any(os.path.lexists(path) for path in first._lend_permit())
    with peer._node_serialized():
        assert peer._uncharged_marked()


def test_an_uncharged_adoption_stops_the_adoption_of_the_servers_other_ranks(logs, tmp_path):
    # Under an AUTO late size, rank 0's adopted segment is found uncharged and
    # marks the node; rank 1's adoption then makes no setup and lends nothing.
    lock = str(tmp_path / "node.lock")
    node = Node()
    auto = _late_auto()
    uncharged = Driver(node, {0: 10**15, 1: 10**15}, charge=0.25)
    first = make_donor([], node, uncharged, node_lock=lock, late_auto=auto, local_size=2)
    driver = Driver(node, {0: 10**15, 1: 10**15})
    peer = make_donor([], node, driver, node_lock=lock, late_auto=auto, local_rank=1, local_size=2)
    first.set_egm_scope("server")
    peer.set_egm_scope("server")
    assert first.adopt_store_segment(8 * GIB, *POOL) == 8 * GIB
    assert first._egm_stop == "egm_uncharged"
    # A later call never issues the permit again.
    peer.set_egm_scope("server")
    assert peer.adopt_store_segment(8 * GIB, *POOL) == 0
    assert driver.calls == [] and peer._egm_stop == "egm_uncharged"
    assert any("startup_adopted share" in line and "is not lent" in line for line in logs)


@pytest.mark.parametrize("failure", ["create", "lookup"])
def test_an_unusable_lending_permit_stops_auto_lending(logs, tmp_path, monkeypatch, failure):
    # The permit cannot be written (ENOSPC) or read (EIO): the rank fails
    # closed, so its AUTO setups, adopted or late, run no setup.
    import errno

    lock = str(tmp_path / "node.lock")
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    donor = make_donor([], node, driver, node_lock=lock, late_auto=_late_auto(), local_size=2)
    real_open, real_lstat = shd.os.open, shd.os.lstat
    if failure == "create":
        # A peer issued the permit; this rank could not, and still stops.
        peer = make_donor(
            [], node, Driver(node, {0: 10**15}), node_lock=lock, late_auto=_late_auto()
        )
        peer.set_egm_scope("server")

        def no_space(path, *args, **kwargs):
            if "egm-permit-" in str(path):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(shd.os, "open", no_space)
        donor.set_egm_scope("server")
        monkeypatch.setattr(shd.os, "open", real_open)
    else:
        donor.set_egm_scope("server")

        def io_error(path, *args, **kwargs):
            if "egm-permit-" in str(path):
                raise OSError(errno.EIO, "Input/output error")
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(shd.os, "lstat", io_error)
    assert donor.adopt_store_segment(4 * GIB, *POOL) == 0
    share = shd.DonorShare(0, 0, 4 * GIB)
    assert not donor._open_egm_late(shd._Registration("late", share, 4 * GIB), fit=True)
    assert driver.calls == [] and donor._egm_stop == "egm_uncharged"


def test_a_revocation_stops_peers_when_the_permit_cannot_be_removed(logs, tmp_path, monkeypatch):
    import errno

    lock = str(tmp_path / "node.lock")
    node = Node()
    auto = _late_auto()
    first = make_donor(
        [], node, Driver(node, {0: 10**15, 1: 10**15}), node_lock=lock, late_auto=auto
    )
    driver = Driver(node, {0: 10**15, 1: 10**15})
    peer = make_donor([], node, driver, node_lock=lock, late_auto=auto, local_rank=1, local_size=2)
    first.set_egm_scope("server")
    peer.set_egm_scope("server")

    def busy(path, *args, **kwargs):
        raise OSError(errno.EBUSY, "Device or resource busy")

    real_unlink = shd.os.unlink
    monkeypatch.setattr(shd.os, "unlink", busy)
    first._mark_uncharged()
    monkeypatch.setattr(shd.os, "unlink", real_unlink)
    assert list(tmp_path.glob("egm-permit-*")) and list(tmp_path.glob("egm-revoked-*"))
    assert peer.adopt_store_segment(4 * GIB, *POOL) == 0 and driver.calls == []
    # A clean shutdown removes the server's permit files.
    assert first.close() and not list(tmp_path.glob("egm-*"))


def test_shutdown_removes_the_permit_files_under_the_node_lock(tmp_path, monkeypatch):
    import errno

    lock = str(tmp_path / "node.lock")
    node = Node()
    auto = _late_auto()
    first = make_donor(
        [], node, Driver(node, {0: 10**15, 1: 10**15}), node_lock=lock, late_auto=auto
    )
    first.set_egm_scope("server")

    def busy(path, *args, **kwargs):
        raise OSError(errno.EBUSY, "Device or resource busy")

    real_unlink = shd.os.unlink
    monkeypatch.setattr(shd.os, "unlink", busy)
    first._mark_uncharged()
    monkeypatch.setattr(shd.os, "unlink", real_unlink)

    holds, current = [], []
    real_lock = shd.node_lock

    @contextlib.contextmanager
    def tracked(lock_path="", stop=None):
        with real_lock(lock_path, stop):
            holds.append((lock_path, []))
            current.append(holds[-1][1])
            try:
                yield
            finally:
                current.pop()

    def unlink(path, *args, **kwargs):
        if os.path.basename(str(path)).startswith("egm-"):
            assert current, "permit files removed without the node lock"
            current[-1].append(os.path.basename(str(path)))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(shd, "node_lock", tracked)
    monkeypatch.setattr(shd.os, "unlink", unlink)
    assert first.close() and not list(tmp_path.glob("egm-*"))
    # Both files go in one hold of the donor's own node lock.
    removed = [(path, names) for path, names in holds if names]
    assert len(removed) == 1 and removed[0][0] == lock
    # The permit goes first, so a failure in between leaves the revocation.
    assert [n.split("-")[1] for n in removed[0][1]] == ["permit", "revoked"]


def test_shutdown_leaves_the_permit_files_when_the_node_lock_is_unusable(tmp_path, monkeypatch):
    lock = str(tmp_path / "node.lock")
    node = Node()
    first = make_donor(
        [], node, Driver(node, {0: 10**15, 1: 10**15}), node_lock=lock, late_auto=_late_auto()
    )
    first.set_egm_scope("server")
    permit, revoked = first._lend_permit()
    open(revoked, "w").close()

    @contextlib.contextmanager
    def broken(*args, **kwargs):
        raise OSError(37, "No locks available")
        yield

    monkeypatch.setattr(shd, "node_lock", broken)
    assert first.close()
    assert os.path.exists(permit) and os.path.exists(revoked)


def test_shutdown_gives_up_on_a_busy_node_lock(tmp_path, monkeypatch):
    import fcntl

    lock = str(tmp_path / "node.lock")
    node = Node()
    first = make_donor(
        [], node, Driver(node, {0: 10**15, 1: 10**15}), node_lock=lock, late_auto=_late_auto()
    )
    first.set_egm_scope("server")
    monkeypatch.setattr(shd, "_PERMIT_RELEASE_WAIT_S", 0.3)
    fd = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        started = time.monotonic()
        assert first.close()
        assert 0.25 <= time.monotonic() - started < 5
    finally:
        os.close(fd)
    assert list(tmp_path.glob("egm-permit-*"))


def test_client_cap_stops_late_lends(monkeypatch):
    monkeypatch.setattr(shd, "EGM_MAX_CLIENTS", 1)
    node = Node()
    donor = make_donor([], node)
    donor.adopt_store_segment(4 * GIB, *POOL)
    summary = donor._lend_egm_locked("late", 0, 8 * GIB)
    assert summary["lent"] == 0 and donor._egm_stop == "egm_client_cap"


def test_adoption_lands_on_the_ranks_socket(logs):
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    with pytest.raises(RuntimeError, match=f"runs none.*{shd.DISABLE_ENV}"):
        shd.adopt_store_segment(GIB, *POOL)
    # A connector on an NVLink pool beside a donor on RDMA is refused.
    shd._ACTIVE = make_donor([], node, Driver(node, {0: 10**15, 1: 10**15}), egm=False)
    with pytest.raises(RuntimeError, match="segment adoption needs protocol 'nvlink'"):
        shd.adopt_store_segment(GIB, *POOL)
    donor = make_donor([], node, driver, local_rank=1, local_size=2)
    shd._ACTIVE = donor
    assert shd.adopt_store_segment(210 * GIB + 3 * MIB, *POOL) == 210 * GIB
    assert driver.calls == [(1, 210 * GIB)]
    (registered,) = records(logs, f"{shd.LOG_TAG}_REGISTERED")
    assert registered["kind"] == "startup_adopted"
    with pytest.raises(RuntimeError, match="rounds to nothing"):
        donor.adopt_store_segment(GIB - 1, *POOL)
    with pytest.raises(RuntimeError, match="donor serves"):
        donor.adopt_store_segment(GIB, "10.0.0.9:50051", POOL[1])
    # The master's host compares without case; the port and the metadata
    # server must still match.
    donor.master = "pool.example:8700"
    assert donor.adopt_store_segment(GIB, "POOL.example:8700", POOL[1]) == GIB
    with pytest.raises(RuntimeError, match="donor serves"):
        donor.adopt_store_segment(GIB, "POOL.example:8701", POOL[1])
    with pytest.raises(RuntimeError, match="donor serves"):
        donor.adopt_store_segment(GIB, "POOL.example:8700", "etcd://other:2379")


def test_a_zero_byte_connector_must_use_the_nvlink_donors_pool():
    # A connector that lends no segment still reads and writes the pool, so
    # its pool is checked against the donor's whatever its size.
    node = Node()
    shd.check_store_pool("10.0.0.9:50051", POOL[1])  # no donor: nothing to compare
    shd._ACTIVE = make_donor([], node, Driver(node, {0: 10**15, 1: 10**15}))
    shd.check_store_pool(*POOL)
    with pytest.raises(RuntimeError, match="donor serves"):
        shd.check_store_pool("10.0.0.9:50051", POOL[1])
    with pytest.raises(RuntimeError, match="donor serves"):
        shd.check_store_pool(POOL[0], "etcd://other:2379")


def test_start_from_config_over_nvlink(logs):
    config = SimpleNamespace(
        numa_nodes=[0, 1],
        startup_size_per_node="2GiB",
        late_size_per_node=0,
        late_auto=None,
        master=MASTER,
        master_timeout=1.0,
        device_name=None,
        protocol="nvlink",
        local_buffer_size="1GiB",
        local_hostname="10.0.0.2",
        late_mode="auto",
        late_delay_seconds=0.0,
        hbm_lend_size_per_gpu=0,
    )
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    donor = shd.start_store_host_donor(
        config,
        rank=0,
        local_rank=0,
        local_size=2,
        environ={},
        store_factory=driver.factory(),
        bind_thread=lambda numa: None,
        meminfo=node.numa,
        job_memory=node.job_memory,
        node_lock=None,
    )
    donor.wait_startup()
    assert donor.egm and donor.device_name == "" and driver.calls == [(0, GIB)]
    (plan,) = records(logs, f"{shd.LOG_TAG}_PLAN")
    assert plan["memory"] == "egm" and plan["late_mode"] == "new_client"
    assert donor.close()


@pytest.mark.parametrize(
    "document, refused",
    [
        ({"protocol": "rdma"}, True),
        ({"protocol": "nvlink"}, False),
        ({}, False),
        # The KV connector rendered it from a pool that named no protocol.
        ({"protocol": "rdma", "protocol_declared": False}, False),
    ],
    ids=["declares_rdma", "declares_nvlink", "names_none", "rendered_default"],
)
def test_an_egm_donor_refuses_a_pool_that_declares_another_protocol(
    logs, monkeypatch, tmp_path, document, refused
):
    # A donor without a KV connector checks the pool itself: a pool whose
    # config says rdma is refused, and one that names no protocol is joined.
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps({"master_server_address": MASTER, **document}))
    config = SimpleNamespace(
        numa_nodes=[0, 1],
        startup_size_per_node="2GiB",
        late_size_per_node=0,
        late_auto=None,
        master=None,
        master_timeout=1.0,
        device_name=None,
        protocol="nvlink",
        local_buffer_size="1GiB",
        local_hostname="10.0.0.2",
        late_mode="auto",
        late_delay_seconds=0.0,
        hbm_lend_size_per_gpu=0,
    )
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})

    def start():
        return shd.start_store_host_donor(
            config,
            rank=0,
            local_rank=0,
            local_size=2,
            environ={shd.CONFIG_PATH_ENV: str(path)},
            store_factory=driver.factory(),
            bind_thread=lambda numa: None,
            meminfo=node.numa,
            job_memory=node.job_memory,
            node_lock=None,
        )

    if refused:
        with pytest.raises(ValueError, match="declares protocol 'rdma' for the pool"):
            start()
        # The pool's own source counts even when a second read finds nothing.
        monkeypatch.setattr(shd, "pool_declarations", lambda *args: [])
        with pytest.raises(ValueError, match="declares protocol 'rdma' for the pool"):
            start()
        assert driver.calls == []
        return
    donor = start()
    donor.wait_startup()
    assert donor.egm
    assert donor.close()


def test_pool_protocol_declarations_survive_rendering_and_referral(tmp_path):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import master

    # A bare master address names no protocol, and the rendered client
    # config says that its protocol is the default.
    bare = master.resolve_pool("10.0.0.6:50051", 1.0)
    assert not bare.protocol_declared
    from tensorrt_llm.llmapi.llm_args import MooncakeStoreConfig

    pool_config = MooncakeStoreConfig(pool="h:1", model_key="m")
    rendered = master._client_config(pool_config, bare, "")
    assert rendered["protocol"] == "rdma" and rendered["protocol_declared"] is False
    declared = master.PoolManifest(master_server_address="h:1")
    assert "protocol_declared" not in master._client_config(pool_config, declared, "")
    assert (
        master.PoolManifest.from_json({"master_server_address": "h:1"}).protocol_declared is False
    )
    assert master.PoolManifest.from_json(
        {"master_server_address": "h:1", "protocol": "rdma"}
    ).protocol_declared
    # A config file that names a manifest declares the protocol the
    # manifest left out.
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps({"master_server_address": "file:///p", "protocol": "rdma"}))
    manifest = SimpleNamespace(
        master_server_address="h:1",
        metadata_server="P2PHANDSHAKE",
        protocol="rdma",
        protocol_declared=False,
    )
    pool = shd.resolve_pool_settings(
        None, {shd.CONFIG_PATH_ENV: str(path)}, resolve_pool=lambda _p, _t: manifest
    )
    assert pool.declared_protocols == (("rdma", str(path)),) and pool.protocol == "rdma"
    # Both declare, and they disagree: both are kept, so the conflict shows.
    manifest.protocol, manifest.protocol_declared = "nvlink", True
    pool = shd.resolve_pool_settings(
        None, {shd.CONFIG_PATH_ENV: str(path)}, resolve_pool=lambda _p, _t: manifest
    )
    assert pool.declared_protocols == (("nvlink", "file:///p"), ("rdma", str(path)))


def test_a_donor_refuses_a_protocol_its_connector_does_not_use(logs):
    # The connector would refuse the pair only after the model loaded.
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    config = SimpleNamespace(
        numa_nodes=[0, 1],
        startup_size_per_node="2GiB",
        late_size_per_node=0,
        late_auto=None,
        master=MASTER,
        master_timeout=1.0,
        device_name=None,
        protocol="nvlink",
        local_buffer_size="1GiB",
        local_hostname="10.0.0.2",
        late_mode="auto",
        late_delay_seconds=0.0,
        hbm_lend_size_per_gpu=0,
    )
    with pytest.raises(ValueError, match="KV connector uses 'rdma'"):
        shd.start_store_host_donor(
            config,
            rank=0,
            local_rank=0,
            local_size=2,
            environ={},
            connector_protocol="rdma",
            store_factory=driver.factory(),
            bind_thread=lambda numa: None,
            meminfo=node.numa,
            job_memory=node.job_memory,
            node_lock=None,
        )
    assert driver.calls == [] and shd.active_donor() is None


def test_same_master_compares_hosts_by_address():
    assert shd._same_master("Node:50051", "node:50051")
    assert shd._same_master("localhost:50051", "127.0.0.1:50051")
    assert not shd._same_master("localhost:50051", "127.0.0.1:50052")
    assert not shd._same_master("no-such-host.invalid:1", "other.invalid:1")


def test_an_rdma_donor_refuses_a_pool_its_client_config_declares_nvlink(logs, tmp_path):
    # The donor registers while the model loads, before any connector could
    # notice the pool speaks NVLink.
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps({"master_server_address": MASTER, "protocol": "nvlink"}))
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    config = SimpleNamespace(
        numa_nodes=[0, 1],
        startup_size_per_node="2GiB",
        late_size_per_node=0,
        late_auto=None,
        master=MASTER,
        master_timeout=1.0,
        device_name="mlx5_0",
        protocol="rdma",
        local_buffer_size="1GiB",
        local_hostname="10.0.0.2",
        late_mode="auto",
        late_delay_seconds=0.0,
        hbm_lend_size_per_gpu=0,
    )
    with pytest.raises(ValueError, match="declares protocol 'nvlink' for the pool"):
        shd.start_store_host_donor(
            config,
            rank=0,
            local_rank=0,
            local_size=2,
            environ={shd.CONFIG_PATH_ENV: str(path)},
            store_factory=driver.factory(),
            bind_thread=lambda numa: None,
            meminfo=node.numa,
            job_memory=node.job_memory,
            node_lock=None,
        )
    assert driver.calls == []


def test_an_egm_donor_reads_the_client_config_behind_a_master_address(logs, tmp_path):
    # The address takes precedence, but this server's KV connector reads the
    # client config for the same pool, so its declaration still counts.
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps({"master_server_address": MASTER, "protocol": "rdma"}))
    environ = {shd.CONFIG_PATH_ENV: str(path)}
    assert shd.pool_declarations(MASTER, environ, MASTER) == [("rdma", str(path))]
    assert shd.pool_declarations(MASTER, environ, "other:1") == []
    # A file:// reference is resolved before the pools are compared, and the
    # manifest is named as the one that declares.
    manifest = tmp_path / "pool.json"
    manifest.write_text(json.dumps({"master_server_address": MASTER, "protocol": "rdma"}))
    path.write_text(json.dumps({"master_server_address": f"file://{manifest}"}))
    assert shd.pool_declarations(MASTER, environ, MASTER) == [("rdma", f"file://{manifest}")]
    # So is a manifest in MOONCAKE_MASTER behind a configured address.
    bare = {shd.MASTER_ENV: f"file://{manifest}"}
    assert shd.pool_declarations(MASTER, bare, MASTER) == [("rdma", f"file://{manifest}")]
    # An invalid marker raises even behind an address.
    marked = tmp_path / "marked.json"
    marked.write_text(json.dumps({"master_server_address": MASTER, "protocol_declared": "false"}))
    with pytest.raises(ValueError, match="protocol_declared"):
        shd.pool_declarations(MASTER, {shd.CONFIG_PATH_ENV: str(marked)}, MASTER)
    # Another pool's config, even an invalid one, is never checked.
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(
        json.dumps(
            {"master_server_address": "10.9.9.9:1", "protocol": "rdma", "protocol_declared": "x"}
        )
    )
    assert shd.pool_declarations(MASTER, {shd.CONFIG_PATH_ENV: str(elsewhere)}, MASTER) == []
    # A manifest that is not there yet is skipped at once, without waiting.
    started = time.monotonic()
    missing = {shd.MASTER_ENV: f"file://{tmp_path / 'not-yet.json'}"}
    assert shd.pool_declarations(MASTER, missing, MASTER) == []
    assert time.monotonic() - started < 1.0
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    config = SimpleNamespace(
        numa_nodes=[0, 1],
        startup_size_per_node="2GiB",
        late_size_per_node=0,
        late_auto=None,
        master=MASTER,
        master_timeout=1.0,
        device_name=None,
        protocol="nvlink",
        local_buffer_size="1GiB",
        local_hostname="10.0.0.2",
        late_mode="auto",
        late_delay_seconds=0.0,
        hbm_lend_size_per_gpu=0,
    )
    with pytest.raises(ValueError, match="declares protocol 'rdma' for the pool"):
        shd.start_store_host_donor(
            config,
            rank=0,
            local_rank=0,
            local_size=2,
            environ=environ,
            store_factory=driver.factory(),
            bind_thread=lambda numa: None,
            meminfo=node.numa,
            job_memory=node.job_memory,
            node_lock=None,
        )
    # The marker covers only the rendered default, and must be a boolean.
    path.write_text(
        json.dumps({"master_server_address": "h:1", "protocol": "tcp", "protocol_declared": False})
    )
    assert shd.resolve_pool_settings(None, {shd.CONFIG_PATH_ENV: str(path)}).declared_protocols == (
        ("tcp", str(path)),
    )
    path.write_text(json.dumps({"master_server_address": "h:1", "protocol_declared": "no"}))
    with pytest.raises(ValueError, match="protocol_declared"):
        shd.resolve_pool_settings(None, {shd.CONFIG_PATH_ENV: str(path)})


# -- connector config and executor creation ---------------------------------------


def connector_config(**fields):
    base = dict(
        master_server_address=MASTER,
        protocol="rdma",
        device_name="mlx5_0",
        global_segment_size=210 * GIB,
        stage_through_host=True,
        role=store_config.StoreRole.BOTH,
    )
    return store_config.MooncakeStoreConnectorConfig(**{**base, **fields})


def test_connector_transport():
    config = connector_config()
    assert config.with_store_transport(0, environ={}) == (config, 210 * GIB)
    # A connector off NVLink beside a donor on it would mix protocols in one store.
    shd._ACTIVE = SimpleNamespace(egm=True)
    with pytest.raises(ValueError, match="names protocol .rdma."):
        config.with_store_transport(0, environ={})
    shd._ACTIVE = SimpleNamespace(egm=False, protocol="rdma")
    assert config.with_store_transport(0, environ={}) == (config, 210 * GIB)
    # The other way round too, even for a connector that lends nothing.
    for segment in (210 * GIB, 0):
        with pytest.raises(ValueError, match="lends over 'rdma'"):
            connector_config(protocol="nvlink", global_segment_size=segment).with_store_transport(
                0, environ={}
            )
    shd._ACTIVE = None
    egm, store_bytes = connector_config(protocol="nvlink").with_store_transport(3, environ={})
    assert store_bytes == 210 * GIB
    assert (egm.protocol, egm.device_name, egm.global_segment_size) == ("nvlink", "", 0)
    assert not egm.stage_through_host and egm.local_buffer_size == config.local_buffer_size
    # The donor's clients carry no tenant, so a tenant-scoped connector is
    # refused, including one that contributes no segment.
    for segment in (210 * GIB, 0):
        with pytest.raises(ValueError, match="tenant_id"):
            connector_config(
                protocol="nvlink", tenant_id="team-a", global_segment_size=segment
            ).with_store_transport(0, environ={})


def test_an_error_after_a_measured_segment_registers_publishes_the_stop_with_it(
    logs, tmp_path, monkeypatch
):
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    donor = make_donor([], node, measured=shd.MeasuredAuto(), probes=probes)
    monkeypatch.setattr(donor, "_log_registered", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert donor._auto_lend_egm_locked(0, 8 * GIB, []) == 8 * GIB
    # Published by the lend itself, before any sample refreshes the entry.
    (unit,) = shd.NodeRegistry(probes.registry_path, "nojob").units().values()
    assert unit["lent"] == 8 * GIB and unit["egm_uncharged"] is True


@pytest.mark.parametrize(
    ("failed_writes", "auto", "early"),
    [(0, False, False), (1, False, False), (0, True, False), (1, False, True), (1, True, True)],
)
def test_a_fixed_donors_uncharged_segment_stops_a_measured_donor_of_the_job(
    logs, tmp_path, monkeypatch, failed_writes, auto, early
):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    # A publication the registry refuses is retried until it lands; ``early``:
    # the peer passes after writes recover, before the retry.
    monkeypatch.setattr(shd, "FIXED_PUBLISH_RETRY_S", 0.01)
    write, fails = shd.NodeRegistry._write, [failed_writes]

    def flaky_write(registry, units):
        if fails[0]:
            fails[0] -= 1
            raise OSError("no space left")
        write(registry, units)

    monkeypatch.setattr(shd.NodeRegistry, "_write", flaky_write)
    node = Node()
    owner_driver = Driver(node, {0: 10**15, 1: 10**15}, charge=0.25)
    owner = make_donor(
        [shd.DonorShare(0, 8 * GIB, 0)],
        node,
        owner_driver,
        node_lock=str(tmp_path / "node.lock"),
        **({"late_auto": _late_auto()} if auto else {}),
    )
    if early:
        owner._retry_fixed_uncharged = lambda: None  # the test runs the retry below
    owner.start_startup()
    owner.wait_startup()
    # A fixed donor lends on; an AUTO one stops and publishes alike.
    assert owner._egm_stop == ("egm_uncharged" if auto else None)
    path = str(tmp_path / shd.REGISTRY_NAME.format(uid=os.getuid()))
    for _ in range(0 if early else 500):
        if owner._fixed_unpublished is None:
            break
        time.sleep(0.01)
    if not early:
        (unit,) = shd.NodeRegistry(path, "nojob").units().values()
        assert unit["egm_uncharged"] is True and unit["weight"] == unit["lent"] == 0
    driver = Driver(node, {0: 10**15, 1: 10**15})
    probes = shd.MeasuredProbes(registry_path=path, environ={})
    observer = make_donor([], node, driver, measured=shd.MeasuredAuto(), probes=probes)
    assert observer._auto_lend_egm_locked(0, 8 * GIB, []) == 0 and driver.calls == []
    assert observer.egm_stop == "egm_uncharged"
    if early:  # the stop lands; an AUTO donor's own stop keeps the pending file too
        owner._publish_fixed_uncharged(*owner._fixed_unpublished)
        pending = shd._pending_stop_path(shd.NodeRegistry(path, "nojob"))
        assert os.path.exists(pending) is auto
