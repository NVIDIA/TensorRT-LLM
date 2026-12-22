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


def _with_side_effect(driver, effect):
    """Run ``effect(node, call index)`` right after each driver allocation."""
    real = driver.allocate

    def allocate(numa, size):
        status = real(numa, size)
        effect(len(driver.calls))
        return status

    driver.allocate = allocate


@pytest.mark.parametrize(
    "case",
    ["job_grows_elsewhere", "node_activity_outside_the_job", "no_cgroup_reading"],
)
def test_a_failure_keeps_only_what_left_its_node(logs, case):
    # The failed 8 GiB setup keeps 1 GiB on node 0. Another process grows the
    # job by 3 GiB elsewhere, or takes 300 MiB of node 0 outside the job, or no
    # cgroup limit is readable. Only the donor's 1 GiB counts as kept: the
    # retry reuses it, node 1 takes the other 7 GiB, and lending goes on.
    node = Node()
    if case == "no_cgroup_reading":
        node.job_memory = lambda: {"limit": None, "nonfile": None, "path": None}
    driver = Driver(node, {0: GIB, 1: 300 * GIB})

    def effect(call):
        if call == 1 and case == "job_grows_elsewhere":
            node.usage += 3 * GIB
        if call == 1 and case == "node_activity_outside_the_job":
            node.numa_free -= 300 * MIB

    _with_side_effect(driver, effect)
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 8 * GIB)
    assert driver.calls == [(0, 8 * GIB), (0, GIB), (1, 7 * GIB)]
    assert summary["lent"] == 8 * GIB and summary["egm_stop"] is None
    (retry,) = records(logs, f"{shd.EGM_TAG}_LEND_RETRY")
    assert retry["kept"] == GIB


def test_kept_memory_is_reused_in_one_segment_on_a_full_node(logs):
    # 110 GiB on a node with 115 GiB free and 100 GiB of large blocks: the
    # failed setup keeps 100 GiB, which the retry reuses in one segment, since
    # the node's room test credits it; node 1 takes the last 10 GiB.
    node = Node(numa_free=115 * GIB)
    driver = Driver(node, {0: 100 * GIB, 1: 300 * GIB})
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 110 * GIB)
    assert driver.calls == [(0, 110 * GIB), (0, 100 * GIB), (1, 10 * GIB)]
    assert summary["lent"] == 110 * GIB and len(summary["segments"]) == 2


def test_a_retry_carries_no_growth_of_other_processes(logs):
    # Another process grows the job by 2 GiB during the first failure and
    # frees it later. Only the donor's kept memory is carried, so the retry
    # for the short part lends it in full.
    node = Node()
    driver = Driver(node, {0: 4 * GIB, 1: 0}, refuse={1: 99})
    _with_side_effect(
        driver, lambda call: setattr(node, "usage", node.usage + 2 * GIB * (call == 1))
    )
    donor = make_donor([], node, driver)
    first = donor._lend_egm_locked("late", 0, 8 * GIB)
    assert first["lent"] == 4 * GIB and first["kept"] == {}
    node.usage -= 2 * GIB
    driver.usable[0] += 4 * GIB
    retry = donor._lend_egm_locked("late_retry1", 0, first["short"])
    assert retry["lent"] == 4 * GIB


def test_kept_memory_is_one_ledger_across_shares(logs):
    # Share A keeps 8 GiB on node 0 and lends nothing. Share B, homed on node
    # 1, spills onto node 0: its room test credits A's kept memory (only 4 GiB
    # is free there), so it reuses all 8 GiB. A's retry then knows the memory
    # is gone and lends on node 1: the job grows by the two plans.
    fails = shd.EGM_LEND_FAILS_PER_NODE
    node = Node(numa_free=12 * GIB)
    driver = Driver(node, {0: 8 * GIB, 1: 0}, refuse={0: fails})
    donor = make_donor([], node, driver)
    a = donor._lend_egm_locked("late", 0, 8 * GIB)
    assert a["lent"] == 0 and a["kept"] == {"0": 8 * GIB}
    first_of_b = len(driver.calls)
    b = donor._lend_egm_locked("late", 1, 8 * GIB)
    assert b["lent"] == 8 * GIB and b["kept"] == {}
    assert (0, 8 * GIB) in driver.calls[first_of_b:]
    node.numa_free += 8 * GIB
    driver.usable[1] = 8 * GIB
    retry = donor._lend_egm_locked("late_retry1", 0, a["short"])
    assert retry["lent"] == 8 * GIB and node.usage - 100 * GIB == 16 * GIB


def test_a_lost_usage_reading_ends_the_lend_without_stopping_lending(logs):
    # A cgroup limit whose usage cannot be read after a failed setup: the
    # lend ends with its shortfall for a later retry; lending is not stopped.
    node = Node()
    driver = Driver(node, {0: GIB, 1: 300 * GIB})
    reads = {"missing": False}
    node.job_memory = lambda: {
        "limit": node.limit,
        "nonfile": None if reads["missing"] else node.usage,
        "path": "/job",
    }
    _with_side_effect(driver, lambda call: reads.update(missing=call == 1))
    summary = make_donor([], node, driver)._lend_egm_locked("late", 0, 8 * GIB)
    assert driver.calls == [(0, 8 * GIB)] and summary["lent"] == 0
    # Nothing is credited without the usage reading; the room checks read again.
    assert summary["unmeasured"] and summary["egm_stop"] is None and summary["kept"] == {}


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


@pytest.mark.parametrize("start, changed", [("/job", "/job/child"), (None, "/job")])
def test_a_changed_binding_cgroup_leaves_a_failure_unmeasured(logs, start, changed):
    # Usage read from two cgroups, or from one that appeared, is not
    # comparable: lending stops rather than count the failure's memory wrongly.
    node = Node()
    node.path = start

    def job_memory():
        # As the cgroup reader reports it: no limit, no usage and no path
        # until a binding cgroup appears.
        if node.path is None:
            return {"limit": None, "nonfile": None, "path": None}
        return {"limit": node.limit, "nonfile": node.usage, "path": node.path}

    node.job_memory = job_memory
    driver = Driver(node, {0: 10**15, 1: 10**15}, refuse={0: 1})
    real = driver.allocate

    def allocate(numa, size):
        node.path = changed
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
