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
import hashlib
import json
import sys
import types
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import store_hbm_lend as lend_mod
from tensorrt_llm._torch.pyexecutor import store_host_donor as shd
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import gpudirect

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
MASTER = "10.0.0.1:8700"
POINTER = 0x7F0000000000
BRIDGE = "/opt/mooncake_gpu_lend/mooncake_gpu_lend_bridge.so"
SEGMENT_ID = (7, 9)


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


class BridgeStore(LendStore):
    """A client whose binding cannot mount caller memory, as in Mooncake 0.3.14."""

    def mount_segment(self, size, protocol="tcp"):
        """mount_segment(self: Store, size: int, protocol: str = 'tcp') -> int"""
        raise AssertionError("the bridge mounts the buffer")

    def unmount_segment(self, ids, grace):
        raise AssertionError("the bridge retires the buffer")

    def _get_pyclient_capsule(self):
        return "capsule"


class Bridge:
    """The native bridge: mounts and retires through the client's capsule.

    A segment retired with a grace period is released after ``release_after``
    polls (None: never), as Mooncake's client deregisters it once the master
    removed it. ``on_poll`` runs at each poll, so a test can finish a peer read.
    """

    def __init__(self, journal, *, mount_status=0, release_after=1, on_poll=None):
        self.journal, self.mount_status, self.retire_status = journal, mount_status, 0
        self.release_after, self.on_poll, self.polls = release_after, on_poll, 0

    def gpu_lend_mount(self, capsule, pointer, size, protocol, high, low, error, length):
        assert capsule == "capsule"
        self.journal.append(("mount", pointer, size, protocol))
        high._obj.value, low._obj.value = SEGMENT_ID
        error.value = b"refused" if self.mount_status else b""
        return self.mount_status

    def gpu_lend_retire(self, capsule, high, low, grace_ms, error, length):
        assert capsule == "capsule"
        self.journal.append(("retire", high, low, grace_ms))
        error.value = b"busy" if self.retire_status else b""
        return self.retire_status

    def gpu_lend_released(self, high, low):
        self.polls += 1
        if self.on_poll is not None:
            self.on_poll()
        if self.release_after is None or self.polls < self.release_after:
            return 0
        self.journal.append(("released", high, low))
        return 1


class Buffer:
    def __init__(self, size, device, protocol, journal):
        self.pointer, self.journal = POINTER, journal
        journal.append(("allocate", size, device, protocol))

    def free(self):
        self.journal.append(("free", self.pointer))
        self.pointer = 0


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.setattr(lend_mod, "_RELEASE_POLL_S", 0)
    LendStore.instances = []
    monkeypatch.setattr(shd, "_ACTIVE", None)
    monkeypatch.setattr(shd, "NODE_LOCK_PATH", None)
    monkeypatch.setattr(
        shd, "_default_job_memory", lambda: {"limit": None, "nonfile": None, "path": None}
    )
    for name in (shd.DISABLE_ENV, shd.MASTER_ENV, shd.CONFIG_PATH_ENV):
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


def make_lend(journal, *, store=None, free=80 * GIB, **kwargs):
    return lend_mod.StoreHbmLend(
        size=16 * GIB,
        master=MASTER,
        protocol="rdma",
        device_name="mlx5_0",
        metadata_server="P2PHANDSHAKE",
        rank=3,
        store_factory=store or functools.partial(LendStore, journal=journal),
        allocate=lambda s, d, p: Buffer(s, d, p, journal),
        free_memory=free if callable(free) else (lambda device: free),
        device=lambda: 1,
        **kwargs,
    )


def make_bridged_lend(journal, bridge, **kwargs):
    def load(path, store):
        journal.append(("bridge", path))
        return bridge

    return make_lend(
        journal,
        store=functools.partial(BridgeStore, journal=journal),
        bridge_path=BRIDGE,
        bridge_loader=load,
        **kwargs,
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


def test_a_bridge_mounts_and_retires_in_order(logs):
    journal = []
    bridge = Bridge(journal)
    lend = make_bridged_lend(journal, bridge)
    lend.mount("10.0.0.2")
    # The bridge is checked before the client exists, the buffer mounted last.
    assert journal == [
        ("bridge", BRIDGE),
        ("setup", "10.0.0.2", "P2PHANDSHAKE", 0, 0, "rdma", "mlx5_0", MASTER),
        ("allocate", 16 * GIB, 1, "rdma"),
        ("mount", POINTER, 16 * GIB, b"rdma"),
    ]
    (record,) = tagged(logs, "MOUNTED")
    assert record["bytes"] == 16 * GIB and record["segment_ids"] == ["7-9"]
    journal.clear()
    # A failed retire keeps the buffer and the client; a later close retires them.
    bridge.retire_status = -2
    assert not lend.close() and lend.buffer is not None
    (failed,) = tagged(logs, "RETIRE_FAILED")
    assert failed["status"] == "-2: busy" and failed["segment_ids"] == ["7-9"]
    bridge.retire_status = 0
    assert lend.close()
    # The segment retires with a grace period, and the client closes once
    # the release came; the buffer is kept, unused, until the process exits.
    grace_ms = lend_mod.RETIRE_GRACE_S * 1000
    assert journal[1:] == [("retire", *SEGMENT_ID, grace_ms), ("released", *SEGMENT_ID), ("close",)]
    assert lend._kept_buffer is not None
    assert lend.close()


def test_a_gen_shutdown_keeps_the_buffer_until_a_ctx_read_in_flight_ends(logs, monkeypatch):
    # A CTX peer is reading the lent segment when this GEN server shuts down.
    # Its read ends during the grace period; the memory is released after it,
    # and only then freed.
    journal = []
    reads = []

    def peer_read_ends():
        if reads == ["read started"]:
            assert ("free", POINTER) not in journal
            reads.append("read ended")
            journal.append(("peer read ended",))

    bridge = Bridge(journal, release_after=3, on_poll=peer_read_ends)
    lend = make_bridged_lend(journal, bridge)
    lend.mount("10.0.0.2")
    reads.append("read started")
    journal.clear()
    assert lend.close()
    assert [entry[0] for entry in journal] == ["retire", "peer read ended", "released", "close"]
    # Memory the client does not release in time is kept until the process
    # exits, rather than freed under a read that may still be running.
    monkeypatch.setattr(lend_mod, "RELEASE_TIMEOUT_S", -lend_mod.RETIRE_GRACE_S - 1)
    journal.clear()
    stuck = make_bridged_lend(journal, Bridge(journal, release_after=None))
    stuck.mount("10.0.0.2")
    assert not stuck.close() and stuck.buffer is not None and ("free", POINTER) not in journal
    assert any("not released in time" in line for line in logs)
    # A failed mount served no reads, so it retires at once; a published one
    # retires gracefully even if what follows the mount raises.
    journal.clear()
    failed = make_bridged_lend(journal, Bridge(journal, mount_status=-2))
    with pytest.raises(RuntimeError):
        failed.mount("10.0.0.2")
    assert failed._grace_seconds() == 0
    readings = iter([80 * GIB])

    def memory(device):
        return next(readings)  # the reading after the mount raises

    raising = make_bridged_lend(journal, Bridge(journal), free=memory)
    with pytest.raises(StopIteration):
        raising.mount("10.0.0.2")
    assert raising.record is None and raising._grace_seconds() == lend_mod.RETIRE_GRACE_S


def test_a_refused_bridge_takes_nothing_and_a_failed_bridge_mount_keeps_the_buffer(logs):
    journal = []

    def refuse(path, store):
        raise RuntimeError("built for another Mooncake")

    lend = make_lend(
        journal,
        store=functools.partial(BridgeStore, journal=journal),
        bridge_path=BRIDGE,
        bridge_loader=refuse,
    )
    with pytest.raises(RuntimeError, match="another Mooncake"):
        lend.mount("10.0.0.2")
    assert journal == [] and lend.store is None
    # A failed bridge mount names no segment to retire, as a failed mount of the
    # binding's own may: the buffer and the client are kept.
    lend = make_bridged_lend(journal, Bridge(journal, mount_status=-2))
    with pytest.raises(RuntimeError, match="status -2 without naming its segments"):
        lend.mount("10.0.0.2")
    assert ("free", POINTER) not in journal and ("close",) not in journal
    assert lend.store is not None and lend.buffer is not None and lend.segment_ids == []
    assert any("status -2: refused" in line for line in logs)
    assert lend.close() is False


def test_a_bad_bridge_is_refused_before_the_model_loads(tmp_path, monkeypatch):
    # The donor checks the bridge's build record and the binding's capsule
    # accessor at start; the lend checks them again when it loads the bridge.
    library = tmp_path / "_store.so"
    library.write_bytes(b"mooncake store")
    module = types.ModuleType("fake_mooncake_store_early")
    module.__file__ = str(library)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    store_type = type("MooncakeDistributedStore", (BridgeStore,), {"__module__": module.__name__})
    bridge = str(tmp_path / "bridge.so")
    record = tmp_path / ("bridge.so" + lend_mod.STORE_RECORD_SUFFIX)
    with pytest.raises(ValueError, match="hbm_lend_bridge_path.*bridge.so is missing"):
        lend_mod.hbm_lend_binding_check(store_type, bridge=True, bridge_path=bridge)
    (tmp_path / "bridge.so").write_bytes(b"bridge")
    with pytest.raises(ValueError, match="hbm_lend_bridge_path.*sha256 is missing"):
        lend_mod.hbm_lend_binding_check(store_type, bridge=True, bridge_path=bridge)
    record.write_text(f"{'0' * 64}  {library}\n")
    with pytest.raises(ValueError, match="hbm_lend_bridge_path.*was built for"):
        lend_mod.hbm_lend_binding_check(store_type, bridge=True, bridge_path=bridge)
    record.write_text(f"{hashlib.sha256(b'mooncake store').hexdigest()}  {library}\n")
    lend_mod.hbm_lend_binding_check(store_type, bridge=True, bridge_path=bridge)
    no_capsule = type(
        "MooncakeDistributedStore",
        (),
        {"__module__": module.__name__, "mount_segment": BridgeStore.mount_segment},
    )
    with pytest.raises(ValueError, match="_get_pyclient_capsule"):
        lend_mod.hbm_lend_binding_check(no_capsule, bridge=True, bridge_path=bridge)


def test_the_bridge_must_be_built_for_the_loaded_store(tmp_path, monkeypatch):
    library = tmp_path / "_store.so"
    library.write_bytes(b"mooncake store")
    module = types.ModuleType("fake_mooncake_store")
    module.__file__ = str(library)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    store = type("MooncakeDistributedStore", (), {"__module__": module.__name__})()
    bridge = str(tmp_path / "bridge.so")
    (tmp_path / "bridge.so").write_bytes(b"bridge")
    record = tmp_path / ("bridge.so" + lend_mod.STORE_RECORD_SUFFIX)
    with pytest.raises(RuntimeError, match="is missing"):
        lend_mod.load_bridge(bridge, store)
    record.write_text(f"{'0' * 64}  {library}\n")
    with pytest.raises(RuntimeError, match="was built for"):
        lend_mod.load_bridge(bridge, store)
    loaded = []

    def pydll(path):
        loaded.append(path)
        return SimpleNamespace(
            gpu_lend_mount=SimpleNamespace(),
            gpu_lend_retire=SimpleNamespace(),
            gpu_lend_released=SimpleNamespace(),
            gpu_lend_endpoint=SimpleNamespace(),
        )

    monkeypatch.setattr(lend_mod.ctypes, "PyDLL", pydll)
    record.write_text(f"{hashlib.sha256(b'mooncake store').hexdigest()}  {library}\n")
    assert lend_mod.load_bridge(bridge, store).gpu_lend_mount.restype is lend_mod.ctypes.c_int
    assert loaded == [bridge]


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
    # A bridge mounts and retires what the binding cannot.
    lend_mod.hbm_lend_binding_check(Old, bridge=True)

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
        hbm_lend_bridge_path=None,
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
    monkeypatch.setattr(shd, "egm_wheel_check", lambda store_type, ssd_tier=False: None)
    monkeypatch.setattr(shd, "latch_egm_environment", lambda: {})
    selected = []
    monkeypatch.setattr(
        gpudirect, "select_registration_path", lambda *a, **kw: selected.append((a, kw))
    )
    donor = shd.start_store_host_donor(
        config(protocol="nvlink" if egm else "rdma"),
        rank=0,
        local_rank=0,
        local_size=4,
        environ={},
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


@pytest.mark.parametrize("egm", [False, True])
def test_the_donor_lends_through_the_bridge(monkeypatch, egm):
    journal = []
    bridge = Bridge(journal)
    loads = []

    def lend(**kwargs):
        return lend_mod.StoreHbmLend(
            **kwargs,
            bridge_loader=lambda path, store: loads.append(path) or bridge,
            allocate=lambda s, d, p: Buffer(s, d, p, journal),
            free_memory=lambda device: 80 * GIB,
            device=lambda: 0,
        )

    monkeypatch.setattr(shd, "StoreHbmLend", lend)
    # The bridge's record is checked before the model loads; it names this store.
    early = []
    monkeypatch.setattr(
        lend_mod, "check_bridge_record", lambda path, store_type: early.append(path) or path
    )
    monkeypatch.setattr(shd, "egm_wheel_check", lambda store_type, ssd_tier=False: None)
    monkeypatch.setattr(shd, "latch_egm_environment", lambda: {})
    monkeypatch.setattr(gpudirect, "select_registration_path", lambda *a, **kw: None)
    # The binding cannot mount caller memory: startup accepts it only with a bridge.
    donor = shd.start_store_host_donor(
        config(protocol="nvlink" if egm else "rdma", hbm_lend_bridge_path=BRIDGE),
        rank=0,
        local_rank=0,
        local_size=4,
        environ={},
        numa_nodes=[0, 1],
        store_factory=BridgeStore,
        bind_thread=lambda node: None,
    )
    donor.register_late()
    donor.lend_hbm()
    protocol = "nvlink" if egm else "rdma"
    assert early == [BRIDGE] and loads == [BRIDGE]
    assert journal == [
        ("allocate", 16 * GIB, 0, protocol),
        ("mount", POINTER, 16 * GIB, protocol.encode()),
    ]
    assert shd.close_active_donor()
    assert journal[-2:] == [
        ("retire", *SEGMENT_ID, lend_mod.RETIRE_GRACE_S * 1000),
        ("released", *SEGMENT_ID),
    ]
    assert ("free", POINTER) not in journal
