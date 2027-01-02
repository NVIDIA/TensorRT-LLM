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
"""Communication buffers outside the PyTorch allocator.

Multicast buffers need several GPUs to create, so the providers' reading of
the owning objects is checked against stand-ins shaped like them.
"""

import threading

import pytest
import torch
from memory_monitor_test_utils import MB

from tensorrt_llm._torch.memory.monitor import tagging
from tensorrt_llm._torch.memory.monitor.providers import default_providers
from tensorrt_llm._torch.memory.monitor.providers.comm import (
    EncoderStagingProvider,
    IpcMemoryProvider,
    McastAllReduceProvider,
    NixlBounceProvider,
    SymmMemProvider,
)
from tensorrt_llm._torch.memory.monitor.schema import Basis, Category
from tensorrt_llm._torch.memory.monitor.summary import GROUP_OF, Group


@pytest.fixture(autouse=True)
def _monitor_on(monkeypatch):
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    tagging.clear_claims()
    yield
    tagging.clear_claims()


@pytest.mark.cpu_only
def test_symm_mem_counts_registered_shared_buffers_once(monkeypatch):
    from types import SimpleNamespace

    from tensorrt_llm._torch.distributed import symm_mem_allreduce as symm
    from tensorrt_llm._torch.memory.monitor import providers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.setattr(symm.torch_symm_mem, "enable_symm_mem_for_group", lambda group: None)
    monkeypatch.setattr(
        symm.torch_symm_mem, "rendezvous", lambda *args: SimpleNamespace(multicast_ptr=1)
    )
    buffers = [torch.empty(8 * MB, dtype=torch.uint8), torch.empty(2 * MB, dtype=torch.uint8)]
    # A smaller view at offset 0 of buffers[0] must not overwrite the 8 MiB size.
    allocations = [buffers[0], buffers[0][: 1 * MB], buffers[1]]
    monkeypatch.setattr(symm.torch_symm_mem, "empty", lambda *args, **kwargs: allocations.pop(0))
    token = providers.begin_executor()
    modules = [
        symm.SymmetricMemoryAllReduce(
            SimpleNamespace(tp_size=6, tp_rank=0), group=SimpleNamespace(group_name="test")
        )
        for _ in range(3)
    ]
    provider = next(p for p in default_providers() if isinstance(p, SymmMemProvider))
    (entry,) = provider.collect()
    assert entry.size_bytes == 10 * MB and entry.basis is Basis.REQUESTED
    assert entry.category is Category.COMM_SYMM_MEM
    other = providers.begin_executor()
    ignored = torch.empty(MB, dtype=torch.uint8)
    providers.register_component(SymmMemProvider, ignored, 0)
    assert provider.collect()[0].size_bytes == 10 * MB
    providers.end_executor(other)
    del modules, buffers
    assert provider.collect() == []
    providers.end_executor(token)
    assert all(not isinstance(p, SymmMemProvider) for p in default_providers())

    # MegaMoE symmetric memory allocation, cache-hit re-registration, and
    # process-cached re-registration across executors (even without cache hits).
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as megamoe

    if hasattr(megamoe, "MegaMoeSymmMemProvider"):
        with monkeypatch.context() as m:
            m.setattr(megamoe.dist, "is_available", lambda: True)
            m.setattr(megamoe.dist, "is_initialized", lambda: True)
            m.setattr(megamoe.torch.cuda, "current_device", lambda: 0)
            m.setattr(megamoe.torch_symm_mem, "enable_symm_mem_for_group", lambda _g: None)
            megamoe_allocs = [
                torch.empty(4 * MB, dtype=torch.uint8),
                torch.empty(2 * MB, dtype=torch.uint8),
            ]
            m.setattr(
                megamoe.torch_symm_mem,
                "empty",
                lambda nbytes, **kw: megamoe_allocs.pop(0),
            )
            m.setattr(
                megamoe.torch_symm_mem,
                "rendezvous",
                lambda buf, _g: SimpleNamespace(buffer_ptrs=[buf.data_ptr(), buf.data_ptr()]),
            )
            m.setattr(megamoe, "_MEGAMOE_SYMM_PROVIDER_CACHE", {})
            m.setattr(megamoe, "_MEGAMOE_PROFILING_SCRATCH_CACHE", {})
            consensus_groups = []
            m.setattr(
                megamoe,
                "_verify_megamoe_barrier_protocol_consensus",
                lambda dist_mod, world_size, barrier_protocol, *, device=None, group=None: (
                    consensus_groups.append(group)
                ),
            )
            pg = SimpleNamespace(group_name="ep_test")
            exec1 = providers.begin_executor()
            try:
                kw = dict(
                    process_group=pg,
                    world_size=2,
                    rank=0,
                    hidden_size=128,
                    max_tokens_per_rank=4,
                    num_topk=2,
                    output_dtype=torch.bfloat16,
                    combine_format="bf16",
                    shared_workspace_bytes=1024,
                )
                p1 = megamoe.get_megamoe_symm_provider(**kw)
                s1 = megamoe.get_megamoe_profiling_scratch(**kw)
                assert consensus_groups and all(g is pg for g in consensus_groups)
                symm_p = next(p for p in default_providers() if isinstance(p, SymmMemProvider))
                assert symm_p.collect()[0].size_bytes == 6 * MB
            finally:
                providers.end_executor(exec1)
            # A subsequent monitored executor inherits live process-cached MegaMoE buffers
            # immediately via begin_executor() even before hitting those cache keys.
            exec2 = providers.begin_executor()
            try:
                symm_p2 = next(p for p in default_providers() if isinstance(p, SymmMemProvider))
                assert symm_p2.collect()[0].size_bytes == 6 * MB
                # Explicit cache-hit paths also re-register if a buffer was discarded.
                symm_p2.discard(p1._buf)
                symm_p2.discard(s1._buf)
                assert symm_p2.collect() == []
                assert megamoe.get_megamoe_symm_provider(**kw) is p1
                assert megamoe.get_megamoe_profiling_scratch(**kw) is s1
                symm_p3 = next(p for p in default_providers() if isinstance(p, SymmMemProvider))
                assert symm_p3.collect()[0].size_bytes == 6 * MB
            finally:
                providers.end_executor(exec2)


def _workspace(nbytes):
    return {"uc_buffer": torch.empty(nbytes // 4, dtype=torch.float32), "buffer_size_bytes": 0}


@pytest.mark.cpu_only
def test_mcast_allreduce_counts_active_and_retired_workspaces(monkeypatch):
    from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

    kinds = {type(p) for p in default_providers()}
    assert {McastAllReduceProvider, IpcMemoryProvider} <= kinds

    def workspaces(active, retired):
        monkeypatch.setattr(MNNVLAllReduce, "allreduce_mnnvl_workspaces", active)
        monkeypatch.setattr(MNNVLAllReduce, "allreduce_mnnvl_retired_workspaces", retired)
        return McastAllReduceProvider().collect()

    assert workspaces({}, {}) == [], "no workspace exists"

    # Retired by a resize but kept alive for captured graphs: still held.
    entries = workspaces({"tp0": _workspace(12 * MB)}, {"tp0": [_workspace(6 * MB)]})
    assert entries[0].size_bytes == 18 * MB
    assert entries[0].category is Category.COMM_NVLS
    assert entries[0].basis is Basis.REQUESTED

    # The view spans every Lamport buffer; reading buffer_size_bytes
    # alone would count one of three.
    ws = _workspace(12 * MB)
    ws["buffer_size_bytes"] = 4 * MB
    assert workspaces({"tp0": ws}, {})[0].size_bytes == 12 * MB

    # The executor thread retires another mapping's workspace while a report
    # reads the dict; the report must not see the dict change size under it.
    retired = {}

    class _RetiredWhileRead(list):
        def __iter__(self):
            retired.setdefault("tp1", []).append(_workspace(MB))
            return super().__iter__()

    retired["tp0"] = _RetiredWhileRead([_workspace(6 * MB)])
    assert workspaces({}, retired)[0].size_bytes == 6 * MB

    # Fused residual-RMSNorm _SlotWorkspace multicast buffers held in fused_norm_kernels
    # are counted alongside active/retired Lamport workspaces.
    from types import SimpleNamespace

    slot_uc = torch.empty((8 * MB) // 4, dtype=torch.float32)
    slot_kernel = SimpleNamespace(slot=SimpleNamespace(_buffers=(slot_uc, slot_uc)))
    monkeypatch.setattr(MNNVLAllReduce, "fused_norm_kernels", {("tp0", 4096): (slot_kernel, None)})
    fused_entries = workspaces({"tp0": _workspace(12 * MB)}, {})
    assert fused_entries[0].size_bytes == 20 * MB

    # SymmMemProvider also counts SymmetricMemoryAllGather _SymmetricMemory handles
    # (via buffer_ptrs[rank] / buffer_size) and deduplicates by base pointer.
    class _WeakSymmHandle:
        def __init__(self, rank: int, buffer_ptrs: list[int], buffer_size: int) -> None:
            self.rank = rank
            self.buffer_ptrs = buffer_ptrs
            self.buffer_size = buffer_size

    handle = _WeakSymmHandle(rank=1, buffer_ptrs=[0x1000, 0x2000], buffer_size=64 * MB)
    dup_handle = _WeakSymmHandle(rank=1, buffer_ptrs=[0x1000, 0x2000], buffer_size=64 * MB)
    other_handle = _WeakSymmHandle(rank=0, buffer_ptrs=[0x1000, 0x2000], buffer_size=16 * MB)
    symm_provider = SymmMemProvider(0)
    symm_provider.add(handle)
    symm_provider.add(dup_handle)
    symm_provider.add(other_handle)
    (symm_entry,) = symm_provider.collect()
    assert symm_entry.size_bytes == 80 * MB


@pytest.mark.cpu_only
def test_nccl_window_counts_pooled_buffers_whether_or_not_checked_out(monkeypatch):
    from tensorrt_llm._torch.memory.monitor.providers.comm import NcclWindowProvider

    def collect(usage):
        monkeypatch.setattr(NcclWindowProvider, "_op", staticmethod(lambda: lambda _d: usage))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        return NcclWindowProvider().collect()

    (entry,) = collect([3, 96 * MB, 32 * MB])
    assert entry.size_bytes == 96 * MB
    assert GROUP_OF[entry.category] is Group.COMMUNICATION
    assert collect([0, 0, 0]) == [], "no buffers, no row"


def _ipc_stand_in(label, device, nbytes):
    from tensorrt_llm._ipc_utils import IpcMemory

    ipc = object.__new__(IpcMemory)
    ipc.label, ipc.device, ipc.nbytes, ipc.open_ipc = label, device, nbytes, False
    return ipc


@pytest.mark.cpu_only
def test_a_relabelled_ipc_buffer_is_counted_under_its_new_name(monkeypatch):
    """The custom allreduce Lamport buffer is created without a label and named afterwards."""
    from tensorrt_llm._ipc_utils import IpcMemory

    monkeypatch.setattr(IpcMemory, "_live", {})
    ipc = _ipc_stand_in("IPC peer buffers", 0, 6 * MB)
    ipc._track()
    ipc.relabel("custom allreduce workspace")
    assert IpcMemory.live_allocations(0) == {"custom allreduce workspace": (1, 6 * MB)}


@pytest.mark.cpu_only
def test_ipc_buffers_are_counted_by_purpose_on_this_device(monkeypatch):
    from tensorrt_llm._ipc_utils import IpcMemory

    monkeypatch.setattr(IpcMemory, "_live", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    held = [
        _ipc_stand_in("custom allreduce workspace", 0, 64 * MB),
        _ipc_stand_in("custom allreduce workspace", 0, 2 * MB),
        _ipc_stand_in("TP peer exchange buffers", 0, 4 * MB),
        # Another rank's GPU in the same process is not this device's memory.
        _ipc_stand_in("custom allreduce workspace", 1, 64 * MB),
    ]
    for ipc in held:
        ipc._track()
    entries = {e.owner: e for e in IpcMemoryProvider().collect()}
    assert entries["custom allreduce workspace"].size_bytes == 66 * MB
    assert entries["TP peer exchange buffers"].size_bytes == 4 * MB
    assert GROUP_OF[entries["TP peer exchange buffers"].category] is Group.COMMUNICATION
    assert entries["TP peer exchange buffers"].basis is Basis.PHYSICAL_BACKING
    held.clear()
    assert IpcMemoryProvider().collect() == [], "freed buffers leave the report"


@pytest.mark.cpu_only
def test_ipc_buffers_can_be_read_while_other_threads_create_and_free_them(monkeypatch):
    """Reports read the live buffers on their own threads while the executor creates and frees them."""
    from tensorrt_llm._ipc_utils import IpcMemory

    monkeypatch.setattr(IpcMemory, "_live", {})
    stop = threading.Event()

    def churn():
        while not stop.is_set():
            held = [_ipc_stand_in("churn", 0, MB) for _ in range(64)]
            for ipc in held:
                ipc._track()
            held.clear()

    writer = threading.Thread(target=churn)
    writer.start()
    try:
        for _ in range(20000):
            count, nbytes = IpcMemory.live_allocations(0).get("churn", (0, 0))
            assert nbytes == count * MB
    finally:
        stop.set()
        writer.join()


class _Cudart:
    """The CUDA runtime calls ``PeerBuffers`` makes, on device 3, with no GPU."""

    cudaIpcMemLazyEnablePeerAccess = 1

    def __init__(self):
        self.freed = []
        self.closed = []

    def cudaMalloc(self, size):
        return 0, 0x1000

    def cudaMemset(self, ptr, value, size):
        return (0,)

    def cudaIpcGetMemHandle(self, ptr):
        return 0, object()

    def cudaIpcOpenMemHandle(self, handle, flags):
        return 0, 0x2000

    def cudaGetDevice(self):
        return 0, 3

    def cudaFree(self, ptr):
        self.freed.append(ptr)
        return (0,)

    def cudaIpcCloseMemHandle(self, ptr):
        self.closed.append(ptr)
        return (0,)


class _TpGroup:
    def tp_allgather(self, value):
        return [value, value]

    def tp_barrier(self):
        pass


@pytest.mark.cpu_only
def test_peer_buffers_list_the_buffer_they_allocate_themselves(monkeypatch):
    """``PeerBuffers`` allocates its local buffer itself, outside ``open_ipc_memory``."""
    from types import SimpleNamespace

    import tensorrt_llm._ipc_utils as ipc_utils
    from tensorrt_llm._ipc_utils import IpcMemory
    from tensorrt_llm._torch.distributed import communicator
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    cudart = _Cudart()
    monkeypatch.setattr(IpcMemory, "_live", {})
    monkeypatch.setattr(ipc_utils, "cudart", cudart)
    monkeypatch.setattr(ipc_utils, "_raise_if_error", lambda error: None)
    monkeypatch.setattr(ipc_utils, "_ipc_mem_handle_to_bytes", lambda handle: b"h")
    monkeypatch.setattr(ipc_utils, "_ipc_mem_handle_from_bytes", lambda data: data)
    monkeypatch.setattr(communicator.Distributed, "get", lambda mapping: _TpGroup())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    mapping = SimpleNamespace(tp_size=2, gpus_per_node=8, tp_rank=0)

    buffers = PeerBuffers.create(mapping, 3 * MB, PeerTransport.IPC)

    assert buffers.peer_ptrs == [0x1000, 0x2000]
    # Rounded up to the 2 MiB IPC alignment, on the device that allocated it.
    assert IpcMemory.live_allocations(3) == {"TP peer buffers": (1, 4 * MB)}
    del buffers
    assert IpcMemory.live_allocations(3) == {}
    assert (cudart.freed, cudart.closed) == ([0x1000], [0x2000])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_ipc_memory_records_the_size_it_allocated():
    from tensorrt_llm._ipc_utils import IpcMemory
    from tensorrt_llm._torch.memory.monitor.capability import nvml_process_usage
    from tensorrt_llm.mapping import Mapping

    device = torch.cuda.current_device()
    before = IpcMemory.live_allocations(device).get("unit", (0, 0))
    # This process's usage, which other processes on the GPU cannot change.
    used_before = nvml_process_usage(device)[0]
    ipc = IpcMemory(Mapping(world_size=1, rank=0, tp_size=1), 3 * MB, True, "unit")
    assert ipc.open_ipc
    count, nbytes = IpcMemory.live_allocations(device)["unit"]
    # Rounded up to the 2 MiB IPC alignment ...
    assert (count, nbytes) == (before[0] + 1, before[1] + 4 * MB)
    used_after = nvml_process_usage(device)[0]
    if used_before is not None and used_after is not None:
        # ... and at least as much as this process now holds more.
        assert used_after - used_before >= 4 * MB
    del ipc
    assert IpcMemory.live_allocations(device).get("unit", (0, 0)) == before


@pytest.mark.cpu_only
def test_nixl_bounce_provider_reports_registered_records():
    from dataclasses import dataclass

    from tensorrt_llm._torch.memory.monitor import providers

    @dataclass(frozen=True)
    class _BounceRecord:
        arena_bytes: int
        exec_device_bytes: int
        device_id: int

    # Provider-only contract stays runnable without importing the native NIXL binding.
    token = providers.begin_executor()
    try:
        rec0 = _BounceRecord(arena_bytes=300 * MB, exec_device_bytes=16 * MB, device_id=0)
        rec1 = _BounceRecord(arena_bytes=140 * MB, exec_device_bytes=0, device_id=1)
        providers.register_component(NixlBounceProvider, rec0, 0)
        providers.register_component(NixlBounceProvider, rec1, 1)

        entries_dev0 = [
            e
            for e in providers.collect_all(device_index=0)
            if e.category is Category.COMM_NIXL and e.owner == "NIXL bounce buffer"
        ]
        assert len(entries_dev0) == 1
        assert entries_dev0[0].size_bytes == (300 + 16) * MB
        assert entries_dev0[0].basis is Basis.REQUESTED
        assert GROUP_OF[entries_dev0[0].category] is Group.COMMUNICATION
        assert "16.0 MiB ExecPool scratch" in (entries_dev0[0].note or "")

        entries_dev1 = [
            e
            for e in providers.collect_all(device_index=1)
            if e.category is Category.COMM_NIXL and e.owner == "NIXL bounce buffer"
        ]
        assert len(entries_dev1) == 1
        assert entries_dev1[0].size_bytes == 140 * MB

        providers.unregister_providers_of(rec0)
        providers.unregister_providers_of(rec1)
        assert all(not isinstance(p, NixlBounceProvider) for p in default_providers())
    finally:
        providers.end_executor(token)


@pytest.mark.cpu_only
def test_nixl_bounce_provider_tracks_agent_arena_and_exec_scratch(monkeypatch):
    from types import SimpleNamespace

    from tensorrt_llm._torch.memory.monitor import providers

    try:
        from tensorrt_llm._torch.disaggregation.nixl import _agent_cpp as agent_cpp
    except ImportError:
        pytest.skip("native NIXL transfer-agent binding unavailable")

    class _FakeCppAgent:
        def __init__(self, *, enabled=True, arena=0, exec_bytes=0, dev=0, raise_on_shutdown=False):
            self.bounce_enabled = enabled
            self.bounce_arena_bytes = arena
            self.bounce_exec_device_bytes = exec_bytes
            self.bounce_device_id = dev
            self.numa_node = None
            self.shutdown_calls = 0
            self._raise_on_shutdown = raise_on_shutdown

        def shutdown(self):
            self.shutdown_calls += 1
            self.bounce_enabled = False
            self.bounce_arena_bytes = 0
            self.bounce_exec_device_bytes = 0
            self.bounce_device_id = -1
            if self._raise_on_shutdown:
                raise RuntimeError("injected native shutdown failure")

    fake_agents = [
        # Use a fabric-aligned arena size (300 MiB) distinct from agent_buffer_size_mb (256)
        # to prove NixlBounceProvider reports the native allocatedBytes() value.
        _FakeCppAgent(enabled=True, arena=300 * MB, exec_bytes=16 * MB, dev=0),
        _FakeCppAgent(enabled=True, arena=140 * MB, exec_bytes=0, dev=1, raise_on_shutdown=True),
        _FakeCppAgent(enabled=False, arena=0, exec_bytes=0, dev=-1),
    ]
    monkeypatch.setattr(agent_cpp, "BaseAgentConfig", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(agent_cpp, "CppNixlTransferAgent", lambda _cfg: fake_agents.pop(0))

    token = providers.begin_executor()
    try:
        a0 = agent_cpp.BindingsNixlTransferAgent("ctx-0", agent_buffer_size_mb=256)
        a1 = agent_cpp.BindingsNixlTransferAgent("ctx-1", agent_buffer_size_mb=128)
        a_off = agent_cpp.BindingsNixlTransferAgent("ctx-off", agent_buffer_size_mb=0)

        entries_dev0 = [
            e
            for e in providers.collect_all(device_index=0)
            if e.category is Category.COMM_NIXL and e.owner == "NIXL bounce buffer"
        ]
        assert len(entries_dev0) == 1
        assert entries_dev0[0].size_bytes == (300 + 16) * MB
        assert entries_dev0[0].basis is Basis.REQUESTED
        assert GROUP_OF[entries_dev0[0].category] is Group.COMMUNICATION
        assert "16.0 MiB ExecPool scratch" in (entries_dev0[0].note or "")

        entries_dev1 = [
            e
            for e in providers.collect_all(device_index=1)
            if e.category is Category.COMM_NIXL and e.owner == "NIXL bounce buffer"
        ]
        assert len(entries_dev1) == 1
        assert entries_dev1[0].size_bytes == 140 * MB

        def _registered_bounce_devices() -> set[int]:
            return {
                p.device_index for p in default_providers() if isinstance(p, NixlBounceProvider)
            }

        assert _registered_bounce_devices() == {0, 1}

        # shutdown() must unregister the provider group immediately, while the executor is active.
        a0.shutdown()
        assert _registered_bounce_devices() == {1}
        assert not [
            e
            for e in providers.collect_all(device_index=0)
            if e.category is Category.COMM_NIXL and e.owner == "NIXL bounce buffer"
        ]
        assert a0.bounce_arena_bytes == 0 and a0.bounce_exec_device_bytes == 0

        # Even if native shutdown() raises, the provider group must still be unregistered.
        with pytest.raises(RuntimeError, match="injected native shutdown failure"):
            a1.shutdown()
        assert _registered_bounce_devices() == set()
        a_off.shutdown()
    finally:
        providers.end_executor(token)

    assert all(not isinstance(p, NixlBounceProvider) for p in default_providers())


@pytest.mark.cpu_only
def test_encoder_staging_provider_tracks_live_and_quarantined_buffers(monkeypatch):
    import gc
    import sys
    import types

    from tensorrt_llm._torch.disaggregation import encoder_nixl as transport

    assert any(isinstance(p, EncoderStagingProvider) for p in default_providers())

    monkeypatch.setattr(transport, "_LIVE_STAGING", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class _FakeDeviceCtx:
        def __init__(self, _device):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "device", _FakeDeviceCtx)

    next_ptr = [0x10000]
    freed: list[int] = []

    def fake_malloc(size):
        ptr = next_ptr[0]
        next_ptr[0] += max(size, 0x1000)
        return 0, ptr

    def fake_free(ptr):
        freed.append(ptr)
        return (0,)

    fake_runtime = types.SimpleNamespace(cudaMalloc=fake_malloc, cudaFree=fake_free)
    monkeypatch.setitem(sys.modules, "cuda", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "cuda.bindings", types.SimpleNamespace(runtime=fake_runtime))
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", fake_runtime)

    buf0 = transport._CudaStagingBuffer(8 * MB, torch.device("cuda:0"))
    buf1 = transport._CudaStagingBuffer(4 * MB, torch.device("cuda:1"))
    assert transport.live_staging_allocations(0) == (1, 8 * MB, 0, 0)
    assert transport.live_staging_allocations(1) == (1, 4 * MB, 0, 0)

    (entry,) = EncoderStagingProvider().collect()
    assert entry.category is Category.COMM_NIXL
    assert GROUP_OF[entry.category] is Group.COMMUNICATION
    assert entry.size_bytes == 8 * MB
    assert entry.owner == "NIXL encoder staging"
    assert "quarantined" not in (entry.note or "")

    # collect_all(device_index=1) must report GPU 1's staging buffers even while GPU 0 is current.
    from tensorrt_llm._torch.memory.monitor import providers

    dev1_entries = [
        e
        for e in providers.collect_all([EncoderStagingProvider()], device_index=1)
        if e.category is Category.COMM_NIXL and e.owner == "NIXL encoder staging"
    ]
    assert len(dev1_entries) == 1
    assert dev1_entries[0].size_bytes == 4 * MB
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    dev1_entries_after_switch = [
        e
        for e in providers.collect_all([EncoderStagingProvider()], device_index=1)
        if e.category is Category.COMM_NIXL and e.owner == "NIXL encoder staging"
    ]
    assert [e.size_bytes for e in dev1_entries_after_switch] == [4 * MB]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # Mark buf0 as quarantined via _record_quarantined_tensors and verify the note surfaces it.
    ptr0 = buf0.__cuda_array_interface__["data"][0]

    class _FakeCudaTensor(torch.Tensor):
        is_cuda = True

        @property
        def device(self):
            return torch.device("cuda:0")

        def data_ptr(self):
            return ptr0

        def numel(self):
            return 8 * MB

        def element_size(self):
            return 1

    fake_q_tensor = _FakeCudaTensor()
    transport._record_quarantined_tensors([fake_q_tensor])
    (q_entry,) = EncoderStagingProvider().collect()
    assert q_entry.size_bytes == 8 * MB
    assert "1 of them quarantined (8.0 MiB); requested size" in (q_entry.note or "")

    del buf0, buf1
    gc.collect()
    assert len(freed) == 2
    assert EncoderStagingProvider().collect() == []
    assert transport.live_staging_allocations(0) == (0, 0, 0, 0)
    assert transport.live_staging_allocations(1) == (0, 0, 0, 0)

    # Pop-before-cudaFree prevents an old finalizer from clobbering a replacement allocated
    # at the same address during cudaFree, and a failed cudaFree preserves the record and
    # its quarantine bit.
    reused_ptr = 0x50000
    transport._LIVE_STAGING[(0, reused_ptr)] = (2 * MB, False)

    def _free_with_concurrent_reuse(ptr):
        transport._LIVE_STAGING[(0, ptr)] = (6 * MB, True)
        return (0,)

    reuse_rt = types.SimpleNamespace(cudaFree=_free_with_concurrent_reuse)
    transport._free_staging(reuse_rt, reused_ptr, 0)
    assert transport.live_staging_allocations(0) == (1, 6 * MB, 1, 6 * MB)

    failing_rt = types.SimpleNamespace(cudaFree=lambda _ptr: (1,))
    transport._free_staging(failing_rt, reused_ptr, 0)
    assert transport.live_staging_allocations(0) == (1, 6 * MB, 1, 6 * MB)
    transport._LIVE_STAGING.pop((0, reused_ptr), None)
    assert transport.live_staging_allocations(0) == (0, 0, 0, 0)

    # Re-entrant GC finalizing a cyclic _CudaStagingBuffer inside live_staging_allocations()
    # must run deterministically without deadlocking (lock-free flat dict).
    gc_error: list[BaseException] = []
    finalized_during_snapshot: list[bool] = []

    class _ReenteringLedger(dict):
        def copy(self):
            before = len(freed)
            gc.collect()
            finalized_during_snapshot.append(len(freed) == before + 1)
            return dict.copy(self)

    reenter_ledger = _ReenteringLedger()
    monkeypatch.setattr(transport, "_LIVE_STAGING", reenter_ledger)

    def _run_gc_reentrancy():
        try:
            cyc = transport._CudaStagingBuffer(2 * MB, torch.device("cuda:0"))
            # Use a list cycle instead of dynamic attributes on _CudaStagingBuffer.
            cycle_holder = [cyc]
            cycle_holder.append(cycle_holder)
            del cyc, cycle_holder
            assert transport.live_staging_allocations(0) == (0, 0, 0, 0)
        except BaseException as exc:
            gc_error.append(exc)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        worker = threading.Thread(target=_run_gc_reentrancy, daemon=True)
        worker.start()
        worker.join(timeout=5.0)
        assert not worker.is_alive(), "GC finalizer deadlocked inside live_staging_allocations"
        assert not gc_error, gc_error
        assert finalized_during_snapshot == [True]
        assert transport.live_staging_allocations(0) == (0, 0, 0, 0)
    finally:
        if was_enabled:
            gc.enable()
