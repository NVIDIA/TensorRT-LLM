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
"""Unit tests for the store host donor on an NVLink pool (EGM segments, GPU lend).

Runs without Mooncake, without a GPU and without NUMA hardware: the store
client, the thread memory binding, the NUMA meminfo and the job cgroup are
injected, and a small model of the node decides which EGM setups succeed.
"""

import json
import threading
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import store_host_donor as shd
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import nvlink

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30


class Node:
    """A host with per-NUMA-node free memory and a job cgroup that EGM setups change."""

    def __init__(self, free, *, nonfile=100 * GIB, limit=None, max_segment=None, charged=True):
        self.free = dict(free)
        self.nonfile = nonfile
        self.limit = limit
        #: Largest segment a setup on each node can back (None: anything that fits).
        self.max_segment = dict(max_segment or {})
        self.charged = charged
        self.stores = []

    def meminfo(self, node):
        return {"MemFree": self.free[node], "FilePages": 0, "SReclaimable": 0}

    def job(self):
        return {"limit": self.limit, "nonfile": self.nonfile, "path": "/job"}

    def usable(self, node):
        return self.max_segment.get(node)

    def factory(self):
        store = EgmStore(self)
        self.stores.append(store)
        return store


class EgmStore:
    """A Mooncake client that takes the dictionary form of setup."""

    def __init__(self, node):
        self.node = node
        self.config = None
        self.thread = None
        self.closed = False

    def setup(self, config):
        self.config = config
        self.thread = threading.current_thread().name
        numa, size = int(config["egm_numa_nodes"]), int(config["global_segment_size"])
        cap = self.node.max_segment.get(numa)
        if size > self.node.free[numa] or (cap is not None and size > cap):
            return -1
        self.node.free[numa] -= size
        if self.node.charged:
            self.node.nonfile += size
        return 0

    def get_hostname(self):
        return f"{self.config['local_hostname']}:{13000 + len(self.node.stores)}"

    def close(self):
        self.closed = True
        return 0


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.setattr(shd, "_ACTIVE", None)
    monkeypatch.setattr(shd, "EGM_SETTLE_INTERVAL", 0)
    monkeypatch.setattr(nvlink, "_STATE", {"clients": 0})
    monkeypatch.delenv(shd.DISABLE_ENV, raising=False)
    monkeypatch.delenv(shd.MASTER_ENV, raising=False)
    monkeypatch.delenv(shd.CONFIG_PATH_ENV, raising=False)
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
    decoder = json.JSONDecoder()
    return [decoder.raw_decode(msg[len(prefix) :])[0] for _, msg in lines if msg.startswith(prefix)]


def make_donor(host, shares, *, bound=None, **kwargs):
    bound = [] if bound is None else bound
    return shd.StoreHostDonor(
        master="10.0.0.1:8700",
        shares=shares,
        rank=0,
        local_rank=0,
        local_size=4,
        protocol="nvlink",
        device_name="mlx5_0",
        local_hostname="10.0.0.2",
        numa_nodes=kwargs.pop("numa_nodes", [0, 1]),
        node_lock=None,
        store_factory=host.factory,
        bind_thread=lambda node: bound.append((node, threading.current_thread().name)),
        meminfo=host.meminfo,
        job_memory=host.job,
        egm_usable=host.usable,
        egm_reclaim=kwargs.pop("egm_reclaim", None),
        **kwargs,
    )


def lent(host):
    return [
        (int(s.config["egm_numa_nodes"]), int(s.config["global_segment_size"]) // GIB)
        for s in host.stores
        if s.config is not None and not s.closed
    ]


# -- configuration ------------------------------------------------------------------


def test_egm_setup_config_names_the_numa_node_and_no_buffer():
    config = nvlink.egm_setup_config(
        hostname="h", master="m:1", metadata_server="P2PHANDSHAKE", size=4 * GIB, numa_node=1
    )
    assert config["protocol"] == "nvlink" and config["rdma_devices"] == ""
    assert config["enable_egm_store_pool"] == "true" and config["egm_numa_nodes"] == "1"
    assert config["global_segment_size"] == str(4 * GIB) and config["local_buffer_size"] == "0"


def test_latch_sets_the_classic_nvlink_transport_once():
    environ = {"MC_MS_AUTO_DISC": "1", "MC_FORCE_MNNVL": "1"}
    changed = nvlink.latch_nvlink_environment(environ)
    assert environ["MC_MS_AUTO_DISC"] == "0" and environ["MC_ENABLE_PARALLEL_REG_MR"] == "0"
    assert "MC_FORCE_MNNVL" not in environ and changed["popped"] == ["MC_FORCE_MNNVL"]
    nvlink.note_nvlink_client()
    # Unchanged after a client: fine. Changed after a client: refused.
    assert nvlink.latch_nvlink_environment(environ) == {"set": {}, "popped": []}
    environ["MC_USE_TENT"] = "1"
    with pytest.raises(RuntimeError, match="after a client was set up"):
        nvlink.latch_nvlink_environment(environ)


def test_wheel_without_the_egm_store_pool_is_refused():
    class Old:
        def setup(self):
            """setup(local_hostname, metadata_server, ...)"""

    class New:
        def setup(self):
            """setup(config): keys enable_egm_store_pool, egm_numa_nodes, ..."""

    with pytest.raises(RuntimeError, match="cannot allocate EGM"):
        nvlink.require_egm_store_pool(Old)
    nvlink.require_egm_store_pool(New)


def test_nvlink_donor_refuses_auto_and_same_client():
    host = Node({0: 512 * GIB, 1: 512 * GIB})
    with pytest.raises(ValueError, match="fixed late size"):
        make_donor(
            host,
            [],
            late_auto=shd.LateAuto(GIB, 0, 0, 0, 0, GIB),
        )
    with pytest.raises(ValueError, match="cannot mount a late segment"):
        make_donor(host, [], late_mode="same_client")
    donor = make_donor(host, [])
    assert (donor.late_mode, donor.local_buffer_size, donor.device_name) == ("new_client", 0, "")
    with pytest.raises(ValueError, match="gpu_lend needs an nvlink pool"):
        shd.StoreHostDonor(
            master="m:1", shares=[], rank=0, local_rank=0, local_size=1, gpu_lend=object()
        )


# -- startup --------------------------------------------------------------------------


def test_startup_share_is_one_egm_client_bound_to_its_node(logs):
    host = Node({0: 512 * GIB, 1: 512 * GIB})
    bound = []
    donor = make_donor(host, [shd.DonorShare(1, 250 * GIB, 0)], bound=bound)
    donor.start_startup()
    donor.wait_startup()
    (store,) = host.stores
    assert store.config["egm_numa_nodes"] == "1" and store.config["protocol"] == "nvlink"
    assert bound == [(1, store.thread)]
    (registered,) = records(logs, "REGISTERED")
    assert registered["memory"] == "egm" and registered["bytes"] == 250 * GIB
    assert donor.close() and store.closed


def test_failed_startup_setup_fails_the_server(logs):
    host = Node({0: 100 * GIB, 1: 100 * GIB})
    donor = make_donor(host, [shd.DonorShare(0, 64 * GIB, 0)])
    host.max_segment[0] = 32 * GIB
    donor.start_startup()
    with pytest.raises(RuntimeError, match="startup registration failed"):
        donor.wait_startup()
    assert host.stores[0].closed


# -- late lending -----------------------------------------------------------------------


def test_late_share_is_lent_in_pieces_a_fragmented_node_can_back(logs):
    host = Node({0: 512 * GIB, 1: 512 * GIB}, max_segment={0: 62 * GIB})
    donor = make_donor(host, [shd.DonorShare(0, 0, 94 * GIB)])
    donor.register_late()
    # The full share fails; the next setup asks for the free large blocks less
    # the margin (60 GiB), and the rest follows in a second segment.
    assert lent(host) == [(0, 60), (0, 34)]
    (summary,) = records(logs, "EGM_LATE_LEND")
    assert summary["lent"] == 94 * GIB and summary["failures"] == 1 and summary["short"] == 0
    assert len(records(logs, "EGM_LEND_RETRY")) == 1
    assert donor._egm_late_retry_thread is None
    assert donor.close()


def test_late_share_spills_to_the_other_numa_node(logs):
    # Node 0 keeps the 24 GiB floor free, so it backs only 51 GiB of the share.
    host = Node({0: 75 * GIB, 1: 512 * GIB})
    donor = make_donor(host, [shd.DonorShare(0, 0, 94 * GIB)])
    donor.register_late()
    assert lent(host) == [(0, 51), (1, 43)]
    assert donor.close()


def test_late_share_that_stays_short_is_retried_in_the_background(logs, monkeypatch):
    host = Node({0: 512 * GIB, 1: 512 * GIB}, max_segment={0: 0, 1: 0})
    started = []
    monkeypatch.setattr(
        shd.StoreHostDonor, "_egm_start_late_retry", lambda self: started.append(True)
    )
    donor = make_donor(host, [shd.DonorShare(0, 0, 20 * GIB)])
    donor.register_late()
    assert lent(host) == [] and started == [True]
    assert donor._egm_late_short[0][:3] == ["late", 0, 20 * GIB]
    # Room appears; one retry pass lends what is still short.
    host.max_segment = {}
    donor._egm_late_retry_loop(interval=0, passes=1)
    assert lent(host) == [(0, 20)] and donor._egm_late_short[0][2] == 0
    assert records(logs, "EGM_LATE_COMPLETE")
    assert donor.close()


def test_client_cap_stops_lending_for_good(logs, monkeypatch):
    monkeypatch.setattr(shd, "EGM_MAX_CLIENTS", 2)
    host = Node({0: 512 * GIB, 1: 512 * GIB}, max_segment={0: 12 * GIB, 1: 12 * GIB})
    donor = make_donor(host, [shd.DonorShare(0, 8 * GIB, 40 * GIB)])
    donor.start_startup()
    donor.register_late()
    # The startup client and one 10 GiB late segment reach the cap.
    assert lent(host) == [(0, 8), (0, 10)]
    assert donor._egm_stop == "egm_client_cap" and donor._egm_late_short == []
    assert donor.close()


def test_uncharged_segment_is_reported_and_lending_goes_on(logs):
    host = Node({0: 512 * GIB, 1: 512 * GIB}, charged=False)
    donor = make_donor(host, [shd.DonorShare(0, 0, 16 * GIB)])
    donor.register_late()
    assert lent(host) == [(0, 16)]
    (uncharged,) = records(logs, "EGM_UNCHARGED")
    assert uncharged["cgroup_delta"] == 0 and uncharged["node_taken"] == 16 * GIB
    assert donor.close()


def test_page_cache_is_reclaimed_on_the_node_first(logs):
    host = Node({0: 30 * GIB, 1: 512 * GIB})
    cache = {0: 200 * GIB}
    host.meminfo = lambda node: {
        "MemFree": host.free[node],
        "FilePages": cache.get(node, 0),
        "SReclaimable": 0,
    }
    reclaimed = []

    def reclaim(node, nbytes):
        reclaimed.append((node, nbytes))
        cache[node] -= nbytes
        host.free[node] += nbytes

    bound = []
    donor = make_donor(host, [shd.DonorShare(0, 0, 64 * GIB)], egm_reclaim=reclaim, bound=bound)
    donor.register_late()
    assert reclaimed == [(0, 34 * GIB)] and (0, "store-host-donor-reclaim-n0") in bound
    assert lent(host) == [(0, 64)]
    assert donor.close()


def test_next_size_after_a_failure():
    next_size = shd.StoreHostDonor._egm_next_size
    assert next_size(94 * GIB, 0, None, None) == 94 * GIB
    # Kept memory plus the free large blocks, less the margin, rounded up.
    assert next_size(94 * GIB, 4 * GIB, 30 * GIB, 94 * GIB) == 32 * GIB
    # Nothing known: halve.
    assert next_size(94 * GIB, 0, None, 94 * GIB) == 47 * GIB


def test_reuse_cap_cuts_a_retry_to_the_cgroup_room():
    host = Node({0: 512 * GIB}, nonfile=90 * GIB, limit=100 * GIB)
    donor = make_donor(host, [], numa_nodes=[0])
    assert donor._egm_reuse_cap(8 * GIB) == (8 * GIB, False)
    assert donor._egm_reuse_cap(40 * GIB) == (8 * GIB, True)


# -- GPU lend ---------------------------------------------------------------------------


class FakeLend:
    def __init__(self, plan, events, close_ok=True, **kwargs):
        self.plan, self.kwargs, self.events, self.close_ok = plan, kwargs, events, close_ok
        self.bytes = plan.size

    def mount(self):
        self.events.append("mount")

    def close(self):
        self.events.append("lend_close")
        return self.close_ok


@pytest.mark.parametrize("close_ok", [True, False])
def test_gpu_lend_mounts_on_this_device_and_retires_before_the_host_shares(logs, close_ok):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.gpu_lend import GpuLendPlan

    host = Node({0: 512 * GIB, 1: 512 * GIB})
    events = []
    plan = GpuLendPlan(96 * GIB, 64 * GIB, 8 * GIB, 2 * GIB, "/bridge.so")
    donor = make_donor(
        host,
        [shd.DonorShare(0, 8 * GIB, 0)],
        gpu_lend=plan,
        gpu_lend_factory=lambda p, **kw: FakeLend(p, events, close_ok, **kw),
        current_device=lambda: 3,
    )
    donor.start_startup()
    donor.register_late()
    donor.register_gpu_lend()
    donor.register_gpu_lend()
    assert events == ["mount"]
    lend = donor._gpu_lend
    assert lend.kwargs["device"] == 3 and lend.kwargs["master"] == "10.0.0.1:8700"
    assert donor.summary()["gpu_lend_bytes"] == 96 * GIB
    assert donor.close() is close_ok
    assert events == ["mount", "lend_close"]
    # The host shares are retired either way.
    assert host.stores[0].closed


def test_build_donor_latches_the_environment_and_plans_the_gpu_lend(logs, tmp_path):
    environ = {shd.MASTER_ENV: "10.0.0.1:8700"}
    host = Node({0: 512 * GIB, 1: 512 * GIB})
    config = SimpleNamespace(
        master=None,
        protocol="nvlink",
        device_name=None,
        startup_size_per_node="500GiB",
        late_size_per_node="188GiB",
        numa_nodes=[0, 1],
        local_buffer_size="1GiB",
        local_hostname="10.0.0.2",
        late_mode="auto",
        late_delay_seconds=0.0,
        late_auto=None,
        master_timeout=60.0,
        gpu_lend=SimpleNamespace(
            size_per_gpu="112GiB",
            min_size_per_gpu="64GiB",
            reserve="8GiB",
            margin="2GiB",
            bridge_path="/bridge.so",
            allocator_path=None,
        ),
    )
    donor = shd._build_donor(
        config, 0, 0, 4, environ, None, {"store_factory": host.factory, "node_lock": None}
    )
    assert environ["MC_MS_AUTO_DISC"] == "0" and environ["MC_ENABLE_PARALLEL_REG_MR"] == "0"
    assert donor.egm and donor.late_mode == "new_client"
    assert donor.shares == [shd.DonorShare(0, 250 * GIB, 94 * GIB)]
    assert donor.gpu_lend_plan.size == 112 * GIB and donor.gpu_lend_plan.min_size == 64 * GIB
    (plan,) = records(logs, "PLAN")
    assert plan["protocol"] == "nvlink" and plan["late_mode"] == "new_client"
    # A pool that says rdma does not take an nvlink donation.
    pool = tmp_path / "mooncake.json"
    pool.write_text(json.dumps({"master_server_address": "10.0.0.9:50051", "protocol": "rdma"}))
    with pytest.raises(ValueError, match="must agree"):
        shd._build_donor(
            config, 0, 0, 4, {shd.CONFIG_PATH_ENV: str(pool)}, None, {"node_lock": None}
        )


# -- configuration model (needs the full package) ---------------------------------------


def test_llm_args_nvlink_config():
    from tensorrt_llm.llmapi.llm_args import StoreHostDonorConfig

    lend = dict(size_per_gpu="112GiB", min_size_per_gpu="64GiB", bridge_path="/b.so")
    parsed = StoreHostDonorConfig(
        protocol="nvlink",
        numa_nodes=[0, 1],
        startup_size_per_node="500GiB",
        late_size_per_node="188GiB",
        gpu_lend=lend,
    )
    assert parsed.gpu_lend.reserve == "8GiB" and parsed.gpu_lend.margin == "2GiB"
    # A GPU lend alone lends something.
    StoreHostDonorConfig(protocol="nvlink", gpu_lend=lend)
    for bad in (
        dict(startup_size_per_node="1GiB", gpu_lend=lend),
        dict(protocol="nvlink", startup_size_per_node="1GiB", late_mode="same_client"),
        dict(protocol="tcp", startup_size_per_node="1GiB"),
        dict(protocol="nvlink", gpu_lend={**lend, "min_size_per_gpu": "128GiB"}),
        dict(protocol="nvlink", gpu_lend={**lend, "size_per_gpu": "512MiB"}),
        dict(protocol="nvlink", gpu_lend={**lend, "reserve": "8GB"}),
        dict(protocol="nvlink", gpu_lend={"size_per_gpu": "96GiB"}),
    ):
        with pytest.raises(ValueError):
            StoreHostDonorConfig(**bad)
    with pytest.raises(ValueError, match="fixed"):
        StoreHostDonorConfig(
            protocol="nvlink",
            late_size_per_node="auto",
            late_auto=dict(
                host_budget_per_gpu="256GiB",
                store_per_gpu="192GiB",
                process_peak_per_gpu="24GiB",
                head_process_peak_per_gpu="61GiB",
            ),
        )
