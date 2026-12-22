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

    def __init__(self, *, mount_ret=0, mount_ids=None, setup_ret=0, journal=None):
        self.calls = [] if journal is None else journal
        self.mount_ret, self.mount_ids, self.setup_ret = mount_ret, mount_ids, setup_ret
        self.unmount_status = 0
        LendStore.instances.append(self)

    def setup(self, *args):
        self.calls.append(("setup", *args))
        return self.setup_ret

    def get_hostname(self):
        return "10.0.0.2:12345"

    def mount_segment(self, buffer_ptr, size, protocol="tcp", location=""):
        """mount_segment(self: Store, buffer_ptr: int, size: int, protocol: str = 'tcp', location: str = '') -> dict"""
        self.calls.append(("mount_segment", buffer_ptr, size, protocol))
        if self.mount_ret == "raise":
            raise RuntimeError("transport error")
        ids = (
            self.mount_ids if self.mount_ids is not None else ([] if self.mount_ret else ["seg-a"])
        )
        return {"ret": self.mount_ret, "segment_ids": ids}

    def unmount_segment(self, segment_ids, grace_period_seconds=0):
        """unmount_segment(self: Store, segment_ids: list[str], grace_period_seconds: int = 0) -> int"""
        self.calls.append(("unmount_segment", list(segment_ids), grace_period_seconds))
        return self.unmount_status

    def close(self):
        self.calls.append(("close",))
        return 0


class _Returning(LendStore):
    """A client whose mount returns ``result`` as is."""

    def __init__(self, result, journal):
        super().__init__(journal=journal)
        self.result = result

    def mount_segment(self, buffer_ptr, size, protocol="tcp", location=""):
        """mount_segment(self: Store, buffer_ptr: int, size: int) -> dict"""
        self.calls.append(("mount_segment", buffer_ptr, size, protocol))
        return self.result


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
    lend.mount("10.0.0.2")
    assert journal == [
        ("setup", "10.0.0.2", "P2PHANDSHAKE", 0, 0, "rdma", "mlx5_0", MASTER),
        ("allocate", 16 * GIB, 1, "rdma"),
        ("mount_segment", POINTER, 16 * GIB, "rdma"),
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


def test_a_binding_that_cannot_mount_caller_memory_is_refused_at_start(monkeypatch):
    class Old:
        def mount_segment(self, size, protocol="tcp"):
            """mount_segment(self: Store, size: int, protocol: str = 'tcp') -> int"""

    monkeypatch.setattr(gpudirect, "select_registration_path", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="hbm_lend_size_per_gpu"):
        shd.start_store_host_donor(
            config(),
            rank=0,
            local_rank=0,
            local_size=4,
            environ={},
            numa_nodes=[0, 1],
            store_factory=Old,
            bind_thread=lambda node: None,
        )
    with pytest.raises(ValueError, match="buffer_ptr"):
        lend_mod.hbm_lend_binding_check(Old)
    lend_mod.hbm_lend_binding_check(LendStore)

    class NoGrace(LendStore):
        def unmount_segment(self, segment_ids):
            """unmount_segment(self: Store, segment_ids: list[str]) -> int"""

    with pytest.raises(ValueError, match="grace_period_seconds"):
        lend_mod.hbm_lend_binding_check(NoGrace)


def test_a_store_factory_is_checked_by_the_class_it_makes():
    # A class or a partial of one names its class; a function or lambda
    # makes one store, which is not set up, to show its type.
    assert shd._store_type(shd._default_store_factory) is None
    assert shd._store_type(LendStore) is LendStore
    assert shd._store_type(functools.partial(LendStore, journal=[])) is LendStore
    journal = []
    assert shd._store_type(lambda: LendStore(journal=journal)) is LendStore
    assert journal == []


def test_a_lend_that_leaves_the_device_below_its_reserve_is_given_back():
    journal = []
    frees = iter([30 * GIB, 7 * GIB])
    lend = lend_mod.StoreHbmLend(
        size=16 * GIB,
        master=MASTER,
        protocol="rdma",
        device_name="mlx5_0",
        metadata_server="P2PHANDSHAKE",
        rank=3,
        store_factory=functools.partial(LendStore, journal=journal),
        allocate=lambda s, d, p: Buffer(s, d, p, journal),
        free_memory=lambda device: next(frees),
        device=lambda: 1,
    )
    with pytest.raises(RuntimeError, match="released"):
        lend.mount("10.0.0.2")
    assert journal[-3:] == [("unmount_segment", ["seg-a"], 0), ("free", POINTER), ("close",)]


def test_a_buffer_that_cannot_be_freed_fails_retirement():
    journal = []
    lend = make_lend(journal)
    lend.mount("10.0.0.2")
    lend.buffer.free = lambda: False
    assert not lend.close() and lend.buffer is not None and lend.store is not None


def test_a_failed_cuda_free_keeps_the_pointer():
    statuses, freed = ["failed", "ok"], []
    runtime = SimpleNamespace(
        cudaError_t=SimpleNamespace(cudaSuccess="ok"),
        cudaSetDevice=lambda device: ("ok",),
        cudaFree=lambda pointer: freed.append(pointer) or (statuses.pop(0),),
    )
    buffer = object.__new__(lend_mod.CudaBuffer)
    buffer._cudart, buffer._device, buffer.pointer = runtime, 0, POINTER
    assert buffer.free() is False and buffer.pointer == POINTER
    assert buffer.free() is True and buffer.pointer == 0
    assert freed == [POINTER, POINTER]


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
    # A failed mount that names no segments may still have some mounted, so
    # nothing is freed or closed.
    with pytest.raises(RuntimeError, match="status -600 without naming its segments"):
        lend.mount("10.0.0.2")
    assert ("free", POINTER) not in journal and ("close",) not in journal
    assert lend.store is not None and lend.buffer is not None
    assert lend.close() is False

    # A failed setup closes its client and allocates nothing.
    journal.clear()
    lend = make_lend(journal, store=functools.partial(LendStore, setup_ret=-1, journal=journal))
    with pytest.raises(RuntimeError, match="setup failed"):
        lend.mount("10.0.0.2")
    assert [call[0] for call in journal] == ["setup", "close"] and lend.store is None

    # A failed mount that still returned segments unmounts them before freeing.
    journal.clear()
    store = functools.partial(LendStore, mount_ret=-1, mount_ids=["seg-b"], journal=journal)
    lend = make_lend(journal, store=store)
    with pytest.raises(RuntimeError, match="status -1"):
        lend.mount("10.0.0.2")
    assert journal[-3:] == [("unmount_segment", ["seg-b"], 0), ("free", POINTER), ("close",)]

    # A success without segment ids cannot be unmounted: the buffer is kept.
    journal.clear()
    store = functools.partial(LendStore, mount_ret=0, mount_ids=[], journal=journal)
    lend = make_lend(journal, store=store)
    with pytest.raises(RuntimeError, match="without segment ids"):
        lend.mount("10.0.0.2")
    assert not lend.close() and ("free", POINTER) not in journal

    # Segments unmount one at a time; a retry names only those still mounted.
    journal.clear()
    store = functools.partial(LendStore, mount_ids=["a", "b"], journal=journal)
    lend = make_lend(journal, store=store)
    lend.mount("10.0.0.2")
    failing = lend.store
    real = failing.unmount_segment
    failing.unmount_segment = lambda ids, grace_period_seconds: (
        -1 if ids == ["b"] else real(ids, grace_period_seconds)
    )
    assert not lend.close() and lend.segment_ids == ["b"]
    failing.unmount_segment = real
    assert lend.close()
    unmounts = [call[1] for call in journal if call[0] == "unmount_segment"]
    assert unmounts == [["a"], ["b"]]

    # A result that is not a status and a list of ids keeps the buffer.
    for bad in ({"ret": "0", "segment_ids": None}, {"ret": 0, "segment_ids": "abc"}, None):
        journal.clear()
        store = functools.partial(LendStore, journal=journal)
        lend = make_lend(journal, store=store)
        lend._store_factory = lambda bad=bad: _Returning(bad, journal)
        with pytest.raises(RuntimeError, match="not a status"):
            lend.mount("10.0.0.2")
        assert not lend.close() and ("free", POINTER) not in journal

    # A mount that raised may have mounted the buffer: it is kept.
    journal.clear()
    lend = make_lend(
        journal, store=functools.partial(LendStore, mount_ret="raise", journal=journal)
    )
    with pytest.raises(RuntimeError, match="transport error"):
        lend.mount("10.0.0.2")
    assert not lend.close() and lend.buffer is not None and ("free", POINTER) not in journal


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
