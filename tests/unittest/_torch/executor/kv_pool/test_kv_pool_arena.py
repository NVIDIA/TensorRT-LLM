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
"""kv_pool/arena.py on CPU: the anonymous backend for real, the cuMem backend over a memfd-backed driver stand-in (its
imports alias the owner's bytes), the Mooncake backend over a transfer-engine stand-in; grain addressing, export /
import round trips, and the start-up selftest (including a copy engine whose writes wrap)."""

__extra_import_path__ = ["."]

import copy
import ctypes
import os
from types import SimpleNamespace

import pytest
from dataplane_fakes import FakeCuMemDriver, FakeTransferEngine, load_kv_pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

MIB = 1 << 20
SEG = 4 * MIB  # 8 grains per segment here (16 GiB in service)
FAB_FD = ka.HANDLE_FABRIC | ka.HANDLE_POSIX_FD
SMALL = dict(
    offsets=(MIB, 2 * MIB, 4 * MIB), window=64 << 10, wrap=MIB
)  # the selftest scaled to these arenas


def memmove_copy(dsts, srcs, sizes):
    for d, s, n in zip(dsts, srcs, sizes):
        ctypes.memmove(d, s, n)


def cumem(drv, **kw):
    return ka.CuMemArena.create(
        "m0",
        {0: 2 * SEG, 1: 3 * SEG},
        devices_by_numa={0: [0, 1], 1: [2, 3]},
        segment_bytes=SEG,
        driver=drv,
        **kw,
    )


def received(export):
    """The export as an engine of this machine gets it from the mover: every FD duplicated (SCM_RIGHTS)."""
    out = copy.deepcopy(export)
    for rows in out["numa"].values():
        for r in rows:
            if r["fd"] is not None:
                r["fd"] = os.dup(r["fd"])
    return out


def test_grains_address_whole_runs_inside_one_segment():
    a = ka.AnonArena.create("m0", {0: 3 * SEG + MIB}, segment_bytes=SEG, lock=False)
    try:
        assert a.numa_nodes == (0,) and a.segments(0) == 3 and a.grains_per_segment == 8
        assert a.nbytes() == 3 * SEG  # a partial segment is not allocated
        base = a.base(0, 0)
        assert a.address(Grains("m0", 0, 1, 3, 2)) == base + SEG + 3 * GRAIN_BYTES
        assert a.spans([Grains("m0", 0, 0, 0, 2), Grains("m0", 0, 2, 6, 1)]) == [
            (base, 2 * GRAIN_BYTES),
            (base + 2 * SEG + 6 * GRAIN_BYTES, GRAIN_BYTES),
        ]
        for bad in (
            Grains("m1", 0, 0, 0, 1),
            Grains("m0", 1, 0, 0, 1),
            Grains("m0", 0, 3, 0, 1),
            Grains("m0", 0, 0, 7, 2),
            Grains("m0", 0, 0, 0, 0),
            Grains("m0", 0, 0, -1, 1),
        ):
            with pytest.raises(ka.ArenaError):
                a.address(bad)
        g = Grains("m0", 0, 2, 1, 1)
        a.view(g)[:4] = b"abcd"
        assert ctypes.string_at(a.address(g), 4) == b"abcd"
        assert a.forward_device(0, 0) == -1
    finally:
        a.close()
    with pytest.raises(ka.ArenaError):
        a.address(Grains("m0", 0, 0, 0, 1))
    with pytest.raises(ka.ArenaError):
        ka.AnonArena.create("m0", {0: SEG}, segment_bytes=GRAIN_BYTES + 1)


def test_cumem_create_allocates_host_numa_segments_for_the_cpu_without_a_cuda_context():
    """The mover's arena (no context is needed to allocate, export, map and open CPU access)."""
    drv = FakeCuMemDriver(gran=MIB)
    a = cumem(drv)
    try:
        creates = [c for c in drv.calls if c[0] == "create"]
        assert [(c[2], c[3]) for c in creates] == [(0, FAB_FD)] * 2 + [(1, FAB_FD)] * 3
        assert not [c for c in drv.calls if c[0] == "use"] and {c[4] for c in creates} == {
            None
        }  # no context
        assert [a.forward_device(0, s) for s in range(2)] == [
            0,
            1,
        ]  # each node's segments name its GPUs in turn
        assert [a.forward_device(1, s) for s in range(3)] == [2, 3, 2]
        assert (
            a.base(0, 1) == a.base(0, 0) + SEG and a.base(1, 2) == a.base(1, 0) + 2 * SEG
        )  # back to back
        assert sorted((acc[1], acc[2], acc[3]) for acc in drv.access) == [
            (2 * SEG, (), 0),
            (3 * SEG, (), 1),
        ]
        assert (
            a.owner
            and a.cpu_access
            and not a.device_access
            and a.posix_fd
            and a.context_device is None
        )
        assert a.selftest_copier() == (
            None,
            0,
        )  # no copy engine without a context: an engine runs that half
        g = Grains("m0", 1, 1, 7, 1)
        a.view(g)[-3:] = b"xyz"
        assert ctypes.string_at(a.address(g) + GRAIN_BYTES - 3, 3) == b"xyz"
        exp = a.export()
        assert exp["kind"] == "cumem" and exp["machine"] == "m0" and exp["segment_bytes"] == SEG
        assert exp["align"] == MIB and exp["posix_fd"] and exp["pid"] == os.getpid()
        assert [len(exp["numa"][k]) for k in ("0", "1")] == [2, 3]
        assert all(
            isinstance(r["fd"], int) and len(bytes.fromhex(r["fabric"])) == 16
            for r in exp["numa"]["1"]
        )
        assert [r["forward"] for r in exp["numa"]["1"]] == [2, 3, 2]
    finally:
        a.close()
    assert drv.live() == {"handles": 0, "maps": 0, "vas": 0, "device_buffers": 0}


def test_cumem_create_with_device_access_maps_it_for_every_gpu_in_their_contexts():
    drv = FakeCuMemDriver()
    a = cumem(drv, device_access=True)
    try:
        assert [c[4] for c in drv.calls if c[0] == "create"] == [
            0,
            1,
            2,
            3,
            2,
        ]  # each card's context in turn
        assert sorted((acc[2], acc[3]) for acc in drv.access) == [
            ((0, 1, 2, 3), 0),
            ((0, 1, 2, 3), 1),
        ]
        assert a.device_access and a.selftest_copier()[0] is not None
    finally:
        a.close()
    assert drv.live()["device_buffers"] == 0


def test_a_driver_that_wants_a_context_gets_the_node_first_gpu_once():
    class NeedsContext(FakeCuMemDriver):
        def create(self, size, numa, handle_types):
            if self.current is None:
                raise ka.ArenaError("cuMemCreate(HOST_NUMA 0) failed: CUDA_ERROR_INVALID_CONTEXT")
            return super().create(size, numa, handle_types)

    drv = NeedsContext()
    a = cumem(drv)
    try:
        assert a.context_device == 0 and [c for c in drv.calls if c[0] == "use"] == [("use", 0)]
        assert a.segments(0) == 2 and a.segments(1) == 3 and not a.device_access
    finally:
        a.close()


def test_cumem_import_by_posix_fd_aliases_the_owner_bytes_and_closes_the_received_fds():
    owner = cumem(FakeCuMemDriver())
    try:
        got = received(owner.export())
        fds = [r["fd"] for rows in got["numa"].values() for r in rows]
        drv = FakeCuMemDriver()
        eng = ka.import_export(got, device=2, driver=drv)
        try:
            for fd in fds:
                with pytest.raises(OSError):
                    os.fstat(fd)
            assert (
                isinstance(eng, ka.CuMemArena)
                and not eng.owner
                and eng.device_access
                and not eng.cpu_access
            )
            assert eng.import_handle_kind == "posix_fd"
            assert [c for c in drv.calls if c[0] == "import"] == [("import", "posix_fd")] * 5
            assert [(acc[1], acc[2], acc[3]) for acc in drv.access] == [
                (2 * SEG, (2,), None),
                (3 * SEG, (2,), None),
            ]
            assert eng.forward_device(1, 1) == 3
            g = Grains("m0", 1, 2, 5, 1)
            owner.view(g)[:8] = b"12345678"
            assert (
                ctypes.string_at(eng.address(g), 8) == b"12345678"
            )  # the engine's copy engine sees the owner's
            ctypes.memmove(eng.address(g) + 8, b"ABCDEFGH", 8)
            assert (
                bytes(owner.view(g)[8:16]) == b"ABCDEFGH"
            )  # and the mover's CPU sees what the engine wrote
            with pytest.raises(ka.ArenaError):
                eng.view(g)  # device access only
            with pytest.raises(ka.ArenaError):
                eng.export()  # only the owner exports
        finally:
            eng.close()
        assert drv.live()["handles"] == 0 and drv.live()["vas"] == 0
    finally:
        owner.close()


def test_cumem_import_by_fabric_from_another_machine():
    owner = cumem(FakeCuMemDriver())
    try:
        exp = (
            owner.export()
        )  # through the directory: the FDs in it mean nothing there and are not used
        drv = FakeCuMemDriver()
        remote = ka.import_export(exp, handle="fabric", device=7, driver=drv)
        try:
            assert remote.import_handle_kind == "fabric" and remote.machine == "m0"
            assert [c for c in drv.calls if c[0] == "import"] == [("import", "fabric")] * 5
            g = Grains("m0", 0, 1, 2, 2)
            owner.view(g)[100:104] = b"nvl!"
            assert ctypes.string_at(remote.address(g) + 100, 4) == b"nvl!"
        finally:
            remote.close()
        for r in exp["numa"]["0"]:
            os.fstat(
                r["fd"]
            )  # the owner's FDs stay open (it sends them to every engine that connects)
    finally:
        owner.close()


def test_cumem_without_posix_fd_support_exports_fabric_only_and_this_machine_imports_that():
    owner = cumem(FakeCuMemDriver(refuse_posix_fd=True))
    try:
        exp = owner.export()
        assert not exp["posix_fd"] and all(
            r["fd"] is None for rows in exp["numa"].values() for r in rows
        )
        drv = FakeCuMemDriver()
        eng = ka.import_export(received(exp), device=0, driver=drv, cpu_access=True)
        try:
            assert eng.import_handle_kind == "fabric" and eng.cpu_access
            assert {acc[3] for acc in drv.access} == {
                0,
                1,
            }  # CPU access asked: HOST_NUMA of each node
            g = Grains("m0", 0, 0, 0, 1)
            eng.view(g)[:2] = b"ok"
            assert bytes(owner.view(g)[:2]) == b"ok"
        finally:
            eng.close()
    finally:
        owner.close()


def test_cumem_refusals_and_a_failure_part_way_release_everything():
    with pytest.raises(ka.ArenaError):
        ka.CuMemArena.import_export({"kind": "anon"})
    owner = cumem(FakeCuMemDriver())
    try:
        with pytest.raises(ka.ArenaError):
            ka.import_export(
                received(owner.export()), driver=FakeCuMemDriver()
            )  # neither a device nor the CPU
    finally:
        owner.close()
    with pytest.raises(ka.ArenaError):
        ka.CuMemArena.create(
            "m0", {0: SEG}, devices_by_numa={}, segment_bytes=SEG, driver=FakeCuMemDriver()
        )
    with pytest.raises(ka.ArenaError, match="neither"):
        cumem(FakeCuMemDriver(), cpu_access=False)

    class FailingMap(FakeCuMemDriver):
        def map(self, va, size, handle):
            if len(self.maps) == 3:
                raise ka.ArenaError("cuMemMap failed: CUDA_ERROR_OUT_OF_MEMORY")
            super().map(va, size, handle)

    drv = FailingMap()
    with pytest.raises(ka.ArenaError, match="OUT_OF_MEMORY"):
        cumem(drv)
    assert drv.live() == {"handles": 0, "maps": 0, "vas": 0, "device_buffers": 0}


def test_selftest_reads_and_writes_by_cpu_and_copy_engine_and_skips_offsets_past_the_arena():
    a = ka.AnonArena.create("m0", {0: 3 * SEG}, segment_bytes=SEG, lock=False)
    try:
        report = a.selftest(
            memmove_copy,
            offsets=SMALL["offsets"] + (64 * MIB,),
            window=SMALL["window"],
            wrap=SMALL["wrap"],
        )
        assert report["ok"] and report["copy_engine"]
        assert [p["offset"] for p in report["probes"]] == [
            MIB,
            2 * MIB,
            4 * MIB,
        ]  # 4 MiB: across segments 0 / 1
        assert all(
            p["cpu"] and p["copy_read"] and p["copy_write"] and p["wrap"] for p in report["probes"]
        )
        assert report["skipped"] == [
            {"numa": 0, "offset": 64 * MIB, "why": f"arena of {3 * SEG} B"}
        ]
        assert ctypes.string_at(a.address(Grains("m0", 0, 0, 1, 2)), 2 * GRAIN_BYTES) == bytes(
            2 * GRAIN_BYTES
        )
        cpu_only = a.selftest(
            **SMALL
        )  # no copy engine reaches anonymous memory here: CPU probes only
        assert cpu_only["ok"] and not cpu_only["copy_engine"]
        assert all(p["cpu"] and p["copy_read"] is None for p in cpu_only["probes"])
    finally:
        a.close()
    assert ka.SELFTEST_OFFSETS == (1 << 32, 1 << 33, 1 << 34) and ka.SELFTEST_WRAP == 1 << 32


def test_selftest_of_a_cumem_arena_by_an_engine_uses_its_copy_engine_and_catches_a_wrapping_copy():
    """The mover (no context) runs the CPU half; an engine that imported the arena with its GPU and the CPU runs the
    copy-engine half through its own mapping."""
    owner = cumem(FakeCuMemDriver())
    drv = FakeCuMemDriver()
    eng = ka.import_export(received(owner.export()), device=0, cpu_access=True, driver=drv)
    try:
        mover_half = owner.selftest(**SMALL)
        assert mover_half["ok"] and not mover_half["copy_engine"]
        report = eng.selftest(**SMALL)
        assert report["ok"] and report["copy_engine"] and drv.copies > 0
        assert [(p["numa"], p["offset"]) for p in report["probes"]] == [
            (n, o) for n in (0, 1) for o in SMALL["offsets"]
        ]
        drv.wrap = (eng.base(0, 0), MIB, 2 * SEG)  # node 0's copy-engine path wraps every MiB
        bad = eng.selftest(strict=False, **SMALL)
        assert not bad["ok"]
        node0 = [p for p in bad["probes"] if p["numa"] == 0]
        assert len(node0) == 3 and all(
            p["cpu"] for p in node0
        )  # the CPU path is fine: only the copy engine wraps
        assert all(p["copy_read"] is False and p["copy_write"] is False for p in node0)
        assert all(
            p["wrap"] is False for p in node0
        )  # the wrapped writes landed at the offset modulo the wrap
        assert all(
            p["copy_read"] and p["copy_write"] and p["wrap"]
            for p in bad["probes"]
            if p["numa"] == 1
        )
        with pytest.raises(ka.ArenaError, match="selftest failed"):
            eng.selftest(**SMALL)
    finally:
        eng.close()
        owner.close()
    assert drv.live()["device_buffers"] == 0  # the selftest's device scratch went with the mapping


def test_mooncake_backend_allocates_each_segment_from_the_transfer_engine(monkeypatch):
    monkeypatch.delenv("MC_MAX_MR_SIZE", raising=False)
    te = FakeTransferEngine(port=4242)
    a = ka.create_arena(
        "m0", {0: 2 * SEG}, kind="mooncake", segment_bytes=SEG, engine=te, hostname="node7"
    )
    try:
        assert isinstance(a, ka.MooncakeArena) and a.segments(0) == 2 and len(te.buffers) == 2
        assert sorted(a.base(0, s) for s in range(2)) == sorted(te.buffers)
        assert os.environ["MC_MAX_MR_SIZE"] == str(2 << 30)
        exp = a.export()
        assert exp["kind"] == "mooncake" and exp["segment_name"] == "node7:4242"
        assert exp["numa"]["0"] == [[a.base(0, 0), SEG], [a.base(0, 1), SEG]]
        g = Grains("m0", 0, 1, 3, 1)
        a.view(g)[:3] = b"moo"
        assert ctypes.string_at(a.address(g), 3) == b"moo"
        assert a.selftest(memmove_copy, **SMALL)["ok"]
        bases = [r[0] for r in exp["numa"]["0"]]
    finally:
        a.close()
    assert sorted(te.freed) == sorted((b, SEG) for b in bases)
    monkeypatch.setenv("MC_MAX_MR_SIZE", str(4 << 30))
    with pytest.raises(ka.ArenaError, match="MC_MAX_MR_SIZE"):
        ka.MooncakeArena.create("m0", {0: SEG}, segment_bytes=SEG, engine=FakeTransferEngine())
    monkeypatch.setenv("MC_MAX_MR_SIZE", str(1 << 30))

    class Exhausted(FakeTransferEngine):
        def allocate_managed_buffer(self, length):
            return 0 if self.buffers else super().allocate_managed_buffer(length)

    te = Exhausted()
    with pytest.raises(ka.ArenaError, match="allocate_managed_buffer"):
        ka.MooncakeArena.create("m0", {0: 2 * SEG}, segment_bytes=SEG, engine=te)
    assert len(te.freed) == 1 and not te.buffers  # the first segment is given back


@pytest.mark.parametrize("kind", ["anon", "mooncake"])
def test_private_arenas_are_reached_by_process_vm_copies_through_their_export(kind):
    if kind == "anon":
        a = ka.AnonArena.create("m0", {0: 2 * SEG}, segment_bytes=SEG, lock=False)
    else:
        a = ka.MooncakeArena.create(
            "m0", {0: 2 * SEG}, segment_bytes=SEG, engine=FakeTransferEngine()
        )
    try:
        assert isinstance(a.allow_readers(), bool)
        view = ka.import_export(a.export())
        assert (
            isinstance(view, ka.ProcessArenaView) and view.kind == kind and view.pid == os.getpid()
        )
        assert not (view.cpu_access or view.device_access or view.owner)
        g = Grains("m0", 0, 1, 4, 2)
        with pytest.raises(ka.ArenaError, match="not mapped"):
            view.address(g)
        assert view.peer_address(g) == a.address(g)
        a.view(g)[:5] = b"hello"
        buf = (ctypes.c_ubyte * (2 * GRAIN_BYTES))()
        view.read(g, ctypes.addressof(buf))
        assert bytes(buf[:5]) == b"hello"
        src = ctypes.create_string_buffer(b"world", 5)
        view.write(g, ctypes.addressof(src), 5)
        assert bytes(a.view(g)[:5]) == b"world"
    finally:
        a.close()


def test_create_arena_takes_the_backend_from_the_switch(monkeypatch):
    monkeypatch.setenv("TRTLLM_KV_POOL_ARENA", "anon")
    a = ka.create_arena("m0", {0: SEG}, segment_bytes=SEG, lock=False)
    try:
        assert isinstance(a, ka.AnonArena)
    finally:
        a.close()
    monkeypatch.setenv("TRTLLM_KV_POOL_ARENA", "cumem")
    drv = FakeCuMemDriver()
    a = ka.create_arena("m0", {0: SEG}, segment_bytes=SEG, devices_by_numa={0: [0]}, driver=drv)
    try:
        assert isinstance(a, ka.CuMemArena)
    finally:
        a.close()
    with pytest.raises(ka.ArenaError):
        ka.create_arena("m0", {0: SEG}, kind="shm")
    monkeypatch.setenv("TRTLLM_KV_POOL_ARENA", "shm")
    with pytest.raises(ValueError):
        ka.create_arena("m0", {0: SEG})


@pytest.mark.parametrize(
    "refused, devices, want",
    [
        ((), (0,), [("dev", "numa")]),
        ((("dev", "numa"),), (0,), [("dev", "numa"), ("dev",), ("numa",)]),
        ((("dev", "numa"), ("numa",)), (0,), [("dev", "numa"), ("dev",), ("numa",), ("host",)]),
        ((("numa",),), (), [("numa",), ("host",)]),
    ],
)
def test_the_driver_wrapper_grants_cpu_access_apart_when_a_driver_refuses_it_with_the_devices(
    refused, devices, want
):
    calls = []

    def set_access(va, size, descs, n):
        kinds = tuple(d.location.type for d in descs)
        calls.append(kinds)
        return (1 if kinds in refused else 0,)

    fake = SimpleNamespace(
        CUresult=SimpleNamespace(CUDA_SUCCESS=0),
        cuGetErrorName=lambda err: (0, b"CUDA_ERROR_INVALID_VALUE"),
        CUmemLocationType=SimpleNamespace(
            CU_MEM_LOCATION_TYPE_DEVICE="dev",
            CU_MEM_LOCATION_TYPE_HOST_NUMA="numa",
            CU_MEM_LOCATION_TYPE_HOST="host",
        ),
        CUmemLocation=SimpleNamespace,
        CUmemAccessDesc=SimpleNamespace,
        CUmemAccess_flags=SimpleNamespace(CU_MEM_ACCESS_FLAGS_PROT_READWRITE=3),
        cuMemSetAccess=set_access,
    )
    drv = object.__new__(ka.CuMemDriver)  # the real wrapper's logic over a stand-in for cuda-python
    drv.cu = fake
    drv.set_access(0x1000, 1 << 20, devices, 1)
    assert calls == want
    calls.clear()
    refused = (("dev", "numa"), ("numa",), ("host",))
    with pytest.raises(ka.ArenaError, match="CPU access refused"):
        drv.set_access(0x1000, 1 << 20, (0,), 1)


# ---------------------------------------------------------------------------------------------------------------
# device arenas: a rank's spare HBM in the pool


def test_a_device_arena_is_its_gpus_memory_with_a_fabric_handle_made_in_the_owners_context():
    drv = FakeCuMemDriver(gran=2 * MIB)
    loc = ka.device_location(3)
    a = ka.CuMemDeviceArena.create("m0", 3, 24 * MIB + 12345, driver=drv, owner_name="ctx:i0:3")
    try:
        assert drv.calls[0] == ("use", 3)  # the owner's own context: no second one on the GPU
        assert [c for c in drv.calls if c[0] == "create_device"] == [
            ("create_device", 24 * MIB, 3, ka.HANDLE_FABRIC, 3)
        ]  # one segment, rounded down to 2 MiB
        assert a.numa_nodes == (loc,) and a.segments(loc) == 1 and a.grains_per_segment == 48
        assert [(acc[1], acc[2], acc[3]) for acc in drv.access] == [
            (24 * MIB, (3,), None)
        ]  # this GPU only
        assert a.device_access and not a.cpu_access and a.forward_device(loc, 0) == 3
        g = Grains("m0", loc, 0, 5, 2)
        assert a.address(g) == a.base(loc, 0) + 5 * GRAIN_BYTES
        with pytest.raises(ka.ArenaError):
            a.view(g)  # no CPU access to HBM
        with pytest.raises(ka.ArenaError, match="read-back"):
            a.selftest()
        exp = a.export()
        assert exp["kind"] == "cumem_device" and exp["device"] == 3 and exp["location"] == loc
        assert (
            exp["owner"] == "ctx:i0:3"
            and exp["posix_fd"] is False
            and exp["segment_bytes"] == 24 * MIB
        )
        assert list(exp["numa"]) == [str(loc)] and exp["numa"][str(loc)][0]["fd"] is None
        assert (
            exp["numa"][str(loc)][0]["forward"] == 3
            and len(bytes.fromhex(exp["numa"][str(loc)][0]["fabric"])) == 16
        )
    finally:
        a.close()
    assert drv.live() == {"handles": 0, "maps": 0, "vas": 0, "device_buffers": 0}
    b = ka.CuMemDeviceArena.create(
        "m0", 1, 24 * MIB, segment_bytes=8 * MIB, driver=FakeCuMemDriver(gran=2 * MIB)
    )
    try:
        assert (
            b.segments(ka.device_location(1)) == 3
            and b.base(ka.device_location(1), 2) == b.base(ka.device_location(1), 0) + 16 * MIB
        )
    finally:
        b.close()
    with pytest.raises(ka.ArenaError):
        ka.CuMemDeviceArena.create(
            "m0", 1, 24 * MIB, segment_bytes=3 * MIB, driver=FakeCuMemDriver(gran=2 * MIB)
        )
    with pytest.raises(ka.ArenaError):
        ka.CuMemDeviceArena.create("m0", 1, 1 * MIB, driver=FakeCuMemDriver(gran=2 * MIB))


def test_a_reader_maps_a_device_arena_by_fabric_and_sees_the_owners_bytes():
    owner = ka.CuMemDeviceArena.create("m0", 2, 16 * MIB, driver=FakeCuMemDriver(gran=2 * MIB))
    try:
        loc = ka.device_location(2)
        g = Grains("m0", loc, 0, 9, 1)
        ctypes.memmove(owner.address(g), b"hbm!", 4)  # what the owner's copy engine wrote
        drv = FakeCuMemDriver()
        reader = ka.import_export(
            owner.export(), handle="posix_fd", device=5, driver=drv
        )  # FABRIC regardless
        try:
            assert isinstance(reader, ka.CuMemDeviceArena) and reader.import_handle_kind == "fabric"
            assert (
                reader.device == 2
                and reader.location == loc
                and not reader.owner
                and not reader.cpu_access
            )
            assert [(acc[1], acc[2], acc[3]) for acc in drv.access] == [(16 * MIB, (5,), None)]
            assert (
                ctypes.string_at(reader.address(g), 4) == b"hbm!"
            )  # the reader's copy engine reads them
            assert reader.forward_device(loc, 0) == 2
            with pytest.raises(ka.ArenaError):
                reader.export()
        finally:
            reader.close()
    finally:
        owner.close()


def test_device_arenas_are_sized_by_the_lenders_rule_from_free_memory_after_warmup():
    gib = 1 << 30
    size, why = ka.plan_device_bytes(
        int(10.93 * gib), 8 * gib
    )  # a ctx GPU after CUDA graph capture
    assert size == int(2.93 * gib) // (2 * MIB) * (2 * MIB) and why == ""
    assert ka.plan_device_bytes(40 * gib, 8 * gib, cap_bytes=16 * gib)[0] == 16 * gib
    size, why = ka.plan_device_bytes(int(8.5 * gib), 8 * gib)
    assert size == 0 and "minimum" in why
    drv = FakeCuMemDriver(gran=2 * MIB)
    drv.free_bytes = 20 * MIB
    arena, why = ka.create_device_arena("m0", 0, reserve_bytes=4 * MIB, min_bytes=MIB, driver=drv)
    try:
        assert (
            why == ""
            and arena.segments(ka.device_location(0)) == 1
            and arena.segment_bytes == 16 * MIB
        )
    finally:
        arena.close()
    drv.free_bytes = 4 * MIB
    assert (
        ka.create_device_arena("m0", 0, reserve_bytes=4 * MIB, min_bytes=MIB, driver=drv)[0] is None
    )
    assert ka.device_location(2) == ka.DEVICE_LOCATION_BASE + 2 and ka.is_device_location(
        ka.device_location(0)
    )
    assert not ka.is_device_location(1) and ka.location_device(ka.device_location(7)) == 7
    with pytest.raises(ka.ArenaError):
        ka.location_device(1)


def test_an_anonymous_arena_that_cannot_be_pre_faulted_is_refused_whole_never_shrunk(monkeypatch):
    real = ka._libc.madvise

    def madvise(address, length, advice):
        if advice == ka.MADV_POPULATE_WRITE:
            ctypes.set_errno(12)  # ENOMEM: the node has no room for it
            return -1
        return real(address, length, advice)

    monkeypatch.setattr(ka._libc, "madvise", madvise)
    with pytest.raises(ka.ArenaError, match="pre-faulting .* failed: Cannot allocate memory"):
        ka.AnonArena.create("m0", {0: 2 * SEG}, segment_bytes=SEG, lock=False)


def close_fds(export):
    for rows in export["numa"].values():
        for r in rows:
            if r.get("fd") is not None:
                os.close(r["fd"])


def test_engine_slices_assemble_into_one_arena_each_segment_forwarded_by_the_gpu_that_made_it():
    """An allocation made without a CUDA context is forwarded over NVLink by its NUMA node's first
    GPU only. So each engine makes its slice in its own GPU's context and the mover assembles them into one arena."""
    drivers = {d: FakeCuMemDriver() for d in (0, 1, 2)}  # one per engine process
    slices = {
        d: ka.allocate_slice(
            "m0", d // 2, (2 if d < 2 else 3) * SEG, device=d, segment_bytes=SEG, driver=drv
        )
        for d, drv in drivers.items()
    }
    mover_drv = FakeCuMemDriver()
    arena = None
    try:
        for d, drv in drivers.items():  # made in the engine's own GPU context, on that GPU's node
            assert {(c[2], c[4]) for c in drv.calls if c[0] == "create"} == {(d // 2, d)}
        arena = ka.CuMemArena.assemble(
            "m0",
            [received(slices[d].export()) for d in (0, 1, 2)],
            forward=[0, 1, None],
            driver=mover_drv,
        )
        assert arena.numa_nodes == (0, 1) and arena.segments(0) == 4 and arena.segments(1) == 3
        assert arena.describe()["forward"] == {
            0: [0, 0, 1, 1],
            1: [2, 2, 2],
        }  # None: the slice's own card
        assert arena.owner and arena.cpu_access and arena.describe()["slices"] == 3
        assert not [
            c for c in mover_drv.calls if c[0] in ("use", "create")
        ]  # mapped without a CUDA context
        # a byte written through the assembled arena is in engine 1's slice (node 0's segment 2 is its first)
        ctypes.memmove(arena.address(Grains("m0", 0, 2, 1, 1)), b"\xab" * 7, 7)
        assert ctypes.string_at(slices[1].address(Grains("m0", 0, 0, 1, 1)), 7) == b"\xab" * 7
        assert arena.selftest(**dict(SMALL, offsets=(MIB, 2 * SEG, 3 * SEG)))[
            "ok"
        ]  # across the slices' seams
        eng = ka.CuMemArena.import_export(
            received(arena.export()), cpu_access=True, driver=FakeCuMemDriver()
        )
        try:  # exported again: another engine maps every slice as one arena
            assert ctypes.string_at(eng.address(Grains("m0", 0, 2, 1, 1)), 7) == b"\xab" * 7
            assert eng.describe()["forward"] == {0: [0, 0, 1, 1], 1: [2, 2, 2]}
        finally:
            eng.close()
        for sl in slices.values():  # the engines may go: the mover's imports hold the memory
            sl.close()
        assert ctypes.string_at(arena.address(Grains("m0", 0, 2, 1, 1)), 7) == b"\xab" * 7
    finally:
        if arena is not None:
            arena.close()
        for sl in slices.values():
            sl.close()


def test_slices_that_cannot_be_one_arena_are_refused():
    drv = FakeCuMemDriver()
    a = ka.allocate_slice("m0", 0, 2 * SEG, device=0, segment_bytes=SEG, driver=drv)
    b = ka.allocate_slice("m0", 0, 4 * SEG, device=1, segment_bytes=2 * SEG, driver=drv)
    exports = [received(a.export()), received(b.export()), received(a.export())]
    try:
        with pytest.raises(ka.ArenaError, match="segments of"):
            ka.CuMemArena.assemble("m0", exports[:2], driver=FakeCuMemDriver())
        fd = exports[2]["numa"]["0"][0]["fd"]
        exports[2]["numa"]["0"][0]["fd"] = None
        os.close(fd)
        with pytest.raises(ka.ArenaError, match="POSIX FD"):
            ka.CuMemArena.assemble("m0", exports[2:], driver=FakeCuMemDriver())
        with pytest.raises(ka.ArenaError, match="no slices"):
            ka.CuMemArena.assemble("m0", [], driver=FakeCuMemDriver())
    finally:
        for export in exports:
            close_fds(export)
        a.close()
        b.close()
