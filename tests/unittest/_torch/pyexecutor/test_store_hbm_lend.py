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
"""Unit tests for the GPU memory (HBM) lend of the store host donor."""

import functools
import json
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import store_hbm_lend as lend_mod
from tensorrt_llm._torch.pyexecutor import store_host_donor as shd
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import gpudirect

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
MASTER = "10.0.0.1:8700"
POINTER = 0x7F0000000000


class LendStore:
    """A Mooncake client that can mount caller memory; records every call."""

    instances = []

    def __init__(self, *, mount_ret=0, journal=None):
        self.calls = [] if journal is None else journal
        self.mount_ret = mount_ret
        self.unmount_status = 0
        LendStore.instances.append(self)

    def setup(self, *args):
        self.calls.append(("setup", *args))
        return 0

    def get_hostname(self):
        return "10.0.0.2:12345"

    def mount_buffer(self, pointer, size, protocol="tcp", location="*"):
        self.calls.append(("mount_buffer", pointer, size, protocol, location))
        return {"ret": self.mount_ret, "segment_ids": [] if self.mount_ret else ["seg-a"]}

    def unmount_segment(self, ids, grace):
        self.calls.append(("unmount_segment", list(ids), grace))
        return self.unmount_status

    def close(self):
        self.calls.append(("close",))
        return 0


class Buffer:
    def __init__(self, size, device, protocol, journal):
        self.pointer, self.journal = POINTER, journal
        journal.append(("allocate", size, device, protocol))

    def free(self):
        self.journal.append(("free", self.pointer))
        self.pointer = 0


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    LendStore.instances = []
    monkeypatch.setattr(shd, "_ACTIVE", None)
    monkeypatch.setattr(shd, "NODE_LOCK_PATH", None)
    monkeypatch.setattr(
        shd, "_default_job_memory", lambda: {"limit": None, "nonfile": None, "path": None}
    )
    for name in (shd.DISABLE_ENV, shd.MASTER_ENV, shd.CONFIG_PATH_ENV, shd.STORE_EGM_ENV):
        monkeypatch.delenv(name, raising=False)
    yield
    shd._ACTIVE = None


@pytest.fixture
def logs(monkeypatch):
    lines = []
    for level in ("info", "warning", "error"):
        monkeypatch.setattr(lend_mod.logger, level, lambda msg: lines.append(msg))
    return lines


def tagged(lines, tag):
    prefix = f"{lend_mod.LOG_TAG}_{tag} "
    decode = json.JSONDecoder().raw_decode
    return [decode(msg[len(prefix) :])[0] for msg in lines if msg.startswith(prefix)]


def make_lend(journal, *, store=None, free=80 * GIB):
    return lend_mod.StoreHbmLend(
        size=16 * GIB,
        master=MASTER,
        protocol="rdma",
        device_name="mlx5_0",
        metadata_server="P2PHANDSHAKE",
        rank=3,
        store_factory=store or functools.partial(LendStore, journal=journal),
        allocate=lambda s, d, p: Buffer(s, d, p, journal),
        free_memory=lambda device: free,
        device=lambda: 1,
    )


def test_mount_then_retire_in_order(logs):
    journal = []
    lend = make_lend(journal)
    assert lend.mount("10.0.0.2")
    assert journal == [
        ("setup", "10.0.0.2", "P2PHANDSHAKE", 0, 0, "rdma", "mlx5_0", MASTER),
        ("allocate", 16 * GIB, 1, "rdma"),
        ("mount_buffer", POINTER, 16 * GIB, "rdma", "*"),
    ]
    (record,) = tagged(logs, "MOUNTED")
    assert record["bytes"] == 16 * GIB and record["segment"] == "10.0.0.2:12345"
    # A failed unmount keeps the buffer and the client; a later close retires them.
    store = lend.store
    store.unmount_status = -1
    journal.clear()
    assert not lend.close() and lend.buffer is not None and tagged(logs, "RETIRE_FAILED")
    store.unmount_status = 0
    assert lend.close()
    # The segment goes before the memory behind it, the client last.
    assert journal[1:] == [("unmount_segment", ["seg-a"], 0), ("free", POINTER), ("close",)]
    assert lend.close()


def test_a_release_without_mount_buffer_lends_nothing(logs):
    journal = []

    class Old:
        def setup(self, *args):
            raise AssertionError("no client may be set up")

    lend = make_lend(journal, store=Old)
    assert lend.mount("10.0.0.2") is False and journal == []
    (record,) = tagged(logs, "UNSUPPORTED")
    assert "mount_buffer" in record["reason"]


def test_the_protocol_picks_the_buffer_kind(monkeypatch):
    # nvlink needs a FABRIC allocation; rdma registers a plain device allocation.
    built = []
    for name in ("FabricBuffer", "CudaBuffer"):
        monkeypatch.setattr(lend_mod, name, lambda size, device, name=name: built.append(name))
    lend_mod._default_allocate(GIB, 0, "nvlink")
    lend_mod._default_allocate(GIB, 0, "rdma")
    assert built == ["FabricBuffer", "CudaBuffer"]


def test_failures_take_nothing_or_release_what_they_took():
    journal = []
    with pytest.raises(RuntimeError, match="free_gpu_memory_fraction"):
        make_lend(journal, free=20 * GIB).mount("10.0.0.2")
    assert journal == []
    store = functools.partial(LendStore, mount_ret=-600, journal=journal)
    lend = make_lend(journal, store=store)
    with pytest.raises(RuntimeError, match="status -600"):
        lend.mount("10.0.0.2")
    assert journal[-2:] == [("free", POINTER), ("close",)]
    assert lend.store is None and lend.buffer is None


def config(**fields):
    base = dict(
        master=MASTER,
        master_timeout=1.0,
        protocol="rdma",
        device_name="mlx5_0",
        startup_size_per_node=0,
        late_size_per_node=0,
        numa_nodes=None,
        local_buffer_size="1GiB",
        local_hostname="10.0.0.2",
        late_mode="auto",
        late_delay_seconds=0.0,
        late_auto=None,
        hbm_lend_size_per_gpu="16GiB",
    )
    return SimpleNamespace(**{**base, **fields})


@pytest.mark.parametrize("egm", [False, True])
def test_the_donor_lends_and_retires_the_gpu_memory(monkeypatch, egm):
    journal = []

    def lend(**kwargs):
        return lend_mod.StoreHbmLend(
            **kwargs,
            allocate=lambda s, d, p: Buffer(s, d, p, journal),
            free_memory=lambda device: 80 * GIB,
            device=lambda: 0,
        )

    monkeypatch.setattr(shd, "StoreHbmLend", lend)
    monkeypatch.setattr(shd, "egm_wheel_check", lambda store_type: None)
    monkeypatch.setattr(shd, "latch_egm_environment", lambda: {})
    selected = []
    monkeypatch.setattr(
        gpudirect, "select_registration_path", lambda *a, **kw: selected.append((a, kw))
    )
    environ = {shd.STORE_EGM_ENV: "1"} if egm else {}
    donor = shd.start_store_host_donor(
        config(),
        rank=0,
        local_rank=0,
        local_size=4,
        environ=environ,
        numa_nodes=[0, 1],
        store_factory=LendStore,
        bind_thread=lambda node: None,
    )
    donor.register_late()
    donor.lend_hbm()
    (store,) = LendStore.instances
    protocol, devices = ("nvlink", "") if egm else ("rdma", "mlx5_0")
    assert store.calls[0] == ("setup", "10.0.0.2", "P2PHANDSHAKE", 0, 0, protocol, devices, MASTER)
    assert journal == [("allocate", 16 * GIB, 0, protocol)]
    # An RDMA lend fixes the GPUDirect registration path before any client.
    assert selected == ([] if egm else [(("rdma",), {"registers_device_memory": True})])
    # A retained GPU lend keeps the donor active until it can be retired.
    store.unmount_status = -1
    assert not shd.close_active_donor() and shd.active_donor() is donor
    store.unmount_status = 0
    assert shd.close_active_donor() and journal[-1] == ("free", POINTER)
