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
"""Unit tests for the store over NVLink with EGM segments (TLLM_MOONCAKE_STORE_EGM).

Runs without Mooncake, a GPU or NUMA hardware: the client is a fake whose
dictionary setup charges a simulated job cgroup, as EGM does.
"""

import json
import threading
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

    def grow(self, size):
        self.usage += size
        self.numa_free -= size

    def job_memory(self):
        return {"limit": self.limit, "nonfile": self.usage, "path": "/job"}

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
                """setup(config) -> int; keys include enable_egm_store_pool and egm_numa_nodes."""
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
    monkeypatch.setattr(shd, "EGM_SETTLE_SECONDS", 0.0)
    for name in (shd.STORE_EGM_ENV, shd.DISABLE_ENV, *shd._EGM_ENV_SET, *shd._EGM_ENV_POP):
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
        node_lock=None,
        egm=egm,
        egm_usable=driver.usable.get,
        **kwargs,
    )


# -- switch and environment ---------------------------------------------------


def test_switch_values():
    assert not shd.store_egm_enabled({}) and not shd.store_egm_enabled({shd.STORE_EGM_ENV: "0"})
    assert shd.store_egm_enabled({shd.STORE_EGM_ENV: "1"})
    with pytest.raises(ValueError, match=shd.STORE_EGM_ENV):
        shd.store_egm_enabled({shd.STORE_EGM_ENV: "egm"})


def test_environment_latch_sets_pops_and_refuses_after_a_client():
    environ = {"MC_USE_TENT": "1", "MC_USE_NVLINK_IPC": "1", "KEEP": "x"}
    changed = shd.latch_egm_environment(environ)
    assert {k: environ[k] for k in shd._EGM_ENV_SET} == shd._EGM_ENV_SET
    assert "MC_USE_NVLINK_IPC" not in environ and environ["KEEP"] == "x"
    assert changed["set"]["MC_USE_TENT"] == ["1", "0"] and changed["popped"] == [
        "MC_USE_NVLINK_IPC"
    ]
    shd._EGM_STATE["clients"] = 1
    assert shd.latch_egm_environment(environ) == {"set": {}, "popped": []}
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


def test_usable_bytes_count_only_blocks_an_egm_allocation_can_use(tmp_path):
    path = tmp_path / "buddyinfo"
    path.write_text(
        "Node 0, zone   Normal   1180  16528  25762  20012  16262  13330   8795\n"
        "Node 1, zone   Normal  21330  17368  13329  10672   6767   6492   4565\n"
    )
    page = 64 << 10  # 2 MiB blocks are order 5 and up
    assert shd.node_egm_usable_bytes(0, str(path), page) == (13330 * 32 + 8795 * 64) * page
    assert shd.node_egm_usable_bytes(0, str(path), 4096) == 0  # order 9, beyond these columns
    assert shd.node_egm_usable_bytes(2, str(path), page) is None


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


def test_failed_lend_is_retried_from_the_kept_memory_then_spilled(logs):
    # The home socket can back only 110 GiB of the 123 GiB asked.
    node = Node()
    driver = Driver(node, {0: 110 * GIB, 1: 300 * GIB})
    donor = make_donor([], node, driver)
    summary = donor._lend_egm_locked("late", 0, 123 * GIB)
    assert driver.calls == [(0, 123 * GIB), (0, 110 * GIB), (1, 13 * GIB)]
    assert summary["lent"] == 123 * GIB == summary["cgroup_growth"] and summary["short"] == 0
    assert driver.kept == {0: 0, 1: 0} and donor._egm_stop is None
    (retry,) = records(logs, f"{shd.EGM_TAG}_LEND_RETRY")
    assert retry["kept"] == 110 * GIB and retry["kept_basis"] == "job_cgroup"


def test_home_that_keeps_failing_does_not_let_spill_exceed_the_plan(logs):
    # Home keeps 60 GiB on its first failure and fails every retry: the spill
    # may only add what keeps the job within the 100 GiB plan.
    node = Node()
    driver = Driver(node, {0: 60 * GIB, 1: 300 * GIB}, refuse={0: 99})
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 100 * GIB)
    assert node.usage - 100 * GIB == 100 * GIB == summary["cgroup_growth"]
    assert summary["lent"] == 40 * GIB and summary["kept"] == {"0": 60 * GIB}
    assert [numa for numa, _ in driver.calls].count(0) == shd.EGM_LEND_FAILS_PER_NODE
    assert records(logs, f"{shd.EGM_TAG}_KEPT")


def _tight_cgroup(room_after_failure, kept=117 * GIB):
    """A job cgroup with ``room_after_failure`` left once a setup kept ``kept`` on socket 0."""
    usage = 1000 * GIB
    return Node(usage=usage, limit=usage + kept + room_after_failure)


def test_reuse_in_a_tight_cgroup_leaves_a_margin(logs):
    # The failed 123 GiB setup kept 117 GiB and left 38 GiB of cgroup room:
    # each reuse segment fits that room less the margin, as if it were fresh.
    node = _tight_cgroup(38 * GIB)
    driver = Driver(node, {0: 117 * GIB, 1: 300 * GIB})
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 123 * GIB)
    chunks = [(0, 36 * GIB)] * 3 + [(0, 9 * GIB)]
    assert driver.calls == [(0, 123 * GIB), *chunks, (1, 6 * GIB)]
    assert summary["lent"] == 123 * GIB == summary["cgroup_growth"]
    assert summary["reuse"] == {"seen": {"0": True}, "cuts": 3} and driver.kept[0] == 0
    assert records(logs, f"{shd.EGM_TAG}_REUSE_MISS") == []


def test_reuse_that_the_driver_misses_stops_reuse_on_its_node(logs):
    # A driver that backs the reuse segment with fresh memory: reuse stops,
    # the kept memory stays counted, and the cgroup keeps the margin.
    node = _tight_cgroup(38 * GIB)
    driver = Driver(node, {0: 117 * GIB, 1: 300 * GIB})
    failing = driver.allocate

    def fresh(numa, size):
        if not driver.calls:
            return failing(numa, size)
        driver.calls.append((numa, size))
        node.grow(size)
        return 0

    driver.allocate = fresh
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 123 * GIB)
    (miss,) = records(logs, f"{shd.EGM_TAG}_REUSE_MISS")
    assert miss["cgroup_delta"] == 36 * GIB and summary["reuse"]["seen"] == {"0": False}
    assert driver.calls == [(0, 123 * GIB), (0, 36 * GIB)] and summary["lent"] == 36 * GIB
    assert summary["kept"] == {"0": 117 * GIB} and node.limit - node.usage == 2 * GIB


def test_cgroup_room_too_small_to_reuse_is_refused_without_a_setup(logs):
    node = _tight_cgroup(3 * GIB)
    driver = Driver(node, {0: 117 * GIB, 1: 300 * GIB})
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 118 * GIB)
    assert [call for call in driver.calls if call[0] == 0] == [(0, 118 * GIB)]
    assert "cgroup room too small" in summary["refused"][0]["error"]


def test_measured_lend_counts_each_egm_segment(tmp_path):
    node = Node()
    probes = shd.MeasuredProbes(registry_path=str(tmp_path / "registry.json"), environ={})
    donor = make_donor(
        shd.plan_shares(0, 0, [0, 1], 0, 4), node, measured=shd.MeasuredAuto(), probes=probes
    )
    segments = []
    assert donor._auto_lend_egm_locked(0, 10 * GIB, segments) == 10 * GIB
    assert donor._auto_lent == 10 * GIB and segments[0]["bytes"] == 10 * GIB
    (unit,) = shd.NodeRegistry(probes.registry_path, "nojob").units().values()
    assert unit["lent"] == 10 * GIB and unit["weight"] == 2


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
    # the 1 GiB headroom fits the socket, 101 + 4 GiB does not.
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


def test_ssd_tier_needs_egm():
    with pytest.raises(ValueError, match="SSD tier"):
        make_donor([], Node(), egm=False, ssd_tier=shd.SsdTier("/ssd", GIB, GIB))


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
    # The plan fit once; by the (retried) lend the job has only 50 GiB of room
    # left under its configured limit, so a 100 GiB AUTO lend shrinks to fit.
    node = Node(usage=200 * GIB, limit=None)
    node.job_memory = lambda: {"limit": None, "nonfile": node.usage, "host_used": node.usage}
    donor = make_donor([], node, late_auto=_late_auto(job_memory_limit=250 * GIB))
    summary = donor._lend_egm_locked("late_retry1", 0, 100 * GIB, auto=True)
    assert not summary["refused"] and 0 < summary["lent"] <= 50 * GIB
    assert node.usage + donor.local_buffer_size <= 250 * GIB


def test_auto_lend_keeps_the_socket_margin(logs):
    # Only 40 GiB is free: an AUTO lend sized to it would be refused for the
    # socket margin, so it shrinks to keep the margin and the headroom instead.
    node = Node(numa_free=40 * GIB)
    driver = Driver(node, {0: 10**15, 1: 0})
    donor = make_donor([], node, driver, late_auto=_late_auto(margin_per_gpu=2 * GIB))
    summary = donor._lend_egm_locked("late", 0, 100 * GIB, auto=True)
    assert not summary["refused"] and summary["lent"] > 0
    assert node.numa_free >= shd.NODE_HEADROOM_BYTES + donor._socket_margin()


def test_a_raising_setup_counts_as_a_failed_setup(logs):
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    real, raised = driver.allocate, []

    def allocate(numa, size):
        if not raised:
            raised.append(size)
            raise RuntimeError("transport lost")
        return real(numa, size)

    driver.allocate = allocate
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 8 * GIB)
    assert summary["failures"] == 1 and summary["lent"] == 8 * GIB


def test_a_changed_binding_cgroup_leaves_a_failure_unmeasured(logs):
    # Usage read from two cgroups is not comparable: lending stops rather than
    # count a retry's growth against the wrong reading.
    node = Node()
    node.path = "/job"
    node.job_memory = lambda: {"limit": node.limit, "nonfile": node.usage, "path": node.path}
    driver = Driver(node, {0: 10**15, 1: 10**15}, refuse={0: 1})
    real = driver.allocate

    def allocate(numa, size):
        node.path = "/job/child"
        return real(numa, size)

    driver.allocate = allocate
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 8 * GIB)
    assert summary["lent"] == 0 and summary["egm_stop"] == "egm_unmeasured"


def test_uncharged_segment_stops_lending(logs):
    node = Node()
    driver = Driver(node, {0: 10**15}, charge=0.25)
    donor = make_donor([shd.DonorShare(0, 8 * GIB, 0)], node, driver)
    donor.start_startup()
    donor.wait_startup()
    assert donor._egm_stop == "egm_uncharged"
    (record,) = records(logs, f"{shd.EGM_TAG}_UNCHARGED")
    assert record["cgroup_delta"] == 2 * GIB
    # Lending stops; startup does not fail, and no late setup runs.
    donor.shares = [shd.DonorShare(0, 8 * GIB, 2 * GIB)]
    setups = len(driver.calls)
    donor.register_late()
    assert len(driver.calls) == setups
    assert any("lending stopped (egm_uncharged)" in line for line in logs)


def test_client_cap_stops_late_lends(monkeypatch):
    monkeypatch.setattr(shd, "EGM_MAX_CLIENTS", 1)
    node = Node()
    donor = make_donor([], node)
    donor.adopt_store_segment(4 * GIB, *POOL)
    summary = donor._lend_egm_locked("late", 0, 8 * GIB)
    assert summary["lent"] == 0 and donor._egm_stop == "egm_client_cap"


def test_late_share_left_short_is_retried_and_close_waits_for_the_retry(logs, monkeypatch):
    # Five failed setups leave 100 GiB kept and nothing lent; the background
    # retry reuses the kept memory and grows the job by the plan only. A close
    # that begins while the retry setup runs waits for it and releases it.
    monkeypatch.setattr(shd, "EGM_LATE_RETRY_SECONDS", 0.0)
    node = Node()
    driver = Driver(node, {0: 100 * GIB, 1: 0}, refuse={0: 5})
    in_retry, release = threading.Event(), threading.Event()
    real = driver.allocate

    def allocate(numa, size):
        if len(driver.calls) >= 5:
            in_retry.set()
            assert release.wait(10)
        return real(numa, size)

    driver.allocate = allocate
    donor = make_donor([shd.DonorShare(0, 0, 100 * GIB)], node, driver)
    closing = threading.Event()
    closer = threading.Thread(target=lambda: closing.set() or donor.close())
    try:
        donor.register_late()
        assert in_retry.wait(10)
        closer.start()
        assert closing.wait(10)
        closer.join(0.3)
        assert closer.is_alive()  # waits for the setup in flight
    finally:
        # Released and joined even when an assertion above failed.
        release.set()
        if closer.ident is not None:
            closer.join(10)
        retry_thread = donor._egm_late_retry_thread
        if retry_thread is not None and retry_thread.ident is not None:
            retry_thread.join(10)
    assert not closer.is_alive()
    first, retry = records(logs, f"{shd.EGM_TAG}_LATE_LEND")
    assert first["lent"] == 0 and first["kept"] == {"0": 100 * GIB}
    assert retry["phase"] == "late_retry1" and retry["lent"] == 100 * GIB
    assert node.usage - 100 * GIB == 100 * GIB
    assert donor._closed and donor._registrations == []
    assert all(store.closed for store in driver.stores)


def test_adoption_lands_on_the_ranks_socket(logs):
    node = Node()
    driver = Driver(node, {0: 10**15, 1: 10**15})
    with pytest.raises(RuntimeError, match="runs none"):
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


def test_start_from_config_with_the_switch(logs):
    config = SimpleNamespace(
        numa_nodes=[0, 1],
        startup_size_per_node="2GiB",
        late_size_per_node=0,
        late_auto=None,
        master=MASTER,
        master_timeout=1.0,
        device_name=None,
        protocol="rdma",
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
        environ={shd.STORE_EGM_ENV: "1"},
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
    with pytest.raises(ValueError, match="set both or neither"):
        connector_config(protocol="nvlink").with_store_transport(0, environ={})
    egm, store_bytes = config.with_store_transport(3, environ={shd.STORE_EGM_ENV: "1"})
    assert store_bytes == 210 * GIB
    assert (egm.protocol, egm.device_name, egm.global_segment_size) == ("nvlink", "", 0)
    assert not egm.stage_through_host and egm.local_buffer_size == config.local_buffer_size
    # The donor's clients carry no tenant, so a tenant-scoped connector is
    # refused, including one that contributes no segment.
    for segment in (210 * GIB, 0):
        with pytest.raises(ValueError, match="tenant_id"):
            connector_config(tenant_id="team-a", global_segment_size=segment).with_store_transport(
                0, environ={shd.STORE_EGM_ENV: "1"}
            )


def test_ranks_must_agree_on_the_transport(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import py_executor_creator as creator

    class Dist:
        rank = 0

        def __init__(self, answers):
            self.answers = list(answers)
            self.sent = []

        def allgather(self, obj):
            self.sent.append(obj)
            return [obj, *self.answers.pop(0)[1:]]

    monkeypatch.setattr(creator, "start_store_host_donor", lambda config, **kw: "donor")
    monkeypatch.setattr(creator, "mpi_disabled", lambda: False)
    monkeypatch.setattr(creator, "local_mpi_size", lambda: 1)
    fixed = SimpleNamespace(numa_nodes=[0, 1])
    host = creator.platform.node()
    monkeypatch.setenv(shd.STORE_EGM_ENV, "1")
    agree = Dist([[None, (host, None, False, True)], [None, None]])
    assert creator._start_store_host_donor(fixed, agree, 0) == "donor"
    mixed = Dist([[None, (host, None, False, False)], [None, None]])
    with pytest.raises(ValueError, match=f"{shd.STORE_EGM_ENV} differs across ranks"):
        creator._start_store_host_donor(fixed, mixed, 0)
    # An unreadable switch fails inside the vote, not as EGM off.
    monkeypatch.setenv(shd.STORE_EGM_ENV, "egm")
    invalid = Dist([[None, (host, None, False, False)], [None, None]])
    with pytest.raises(ValueError, match="must be 1/on or 0/off"):
        creator._start_store_host_donor(fixed, invalid, 0)
    # The rank still voted, and its failure reached the peers.
    assert invalid.answers == [] and "must be 1/on or 0/off" in str(invalid.sent[1])
    monkeypatch.setenv(shd.STORE_EGM_ENV, "1")
    monkeypatch.setenv(shd.DISABLE_ENV, "1")
    with pytest.raises(ValueError, match="without memory"):
        creator._start_store_host_donor(fixed, Dist([[None, (host, None, True, True)]]), 0)
