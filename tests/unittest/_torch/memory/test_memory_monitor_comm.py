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
from unittest.mock import Mock

import pytest
import torch
from memory_monitor_test_utils import MB

from tensorrt_llm._torch.memory.monitor import tagging
from tensorrt_llm._torch.memory.monitor.providers import default_providers
from tensorrt_llm._torch.memory.monitor.providers.comm import (
    IpcMemoryProvider,
    McastAllReduceProvider,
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


@pytest.fixture
def _ipc_stand_in(monkeypatch):
    from types import SimpleNamespace

    from tensorrt_llm import _ipc_utils as ipc

    monkeypatch.setattr(ipc.IpcMemory, "_live", {})
    monkeypatch.setattr(ipc.cudart, "cudaFree", lambda ptr: (0,))

    def allocate(label, device, nbytes):
        mapping = SimpleNamespace(tp_rank=0, tp_size=1)
        owner = ipc.IpcMemory(mapping, nbytes, False, label)
        owner.device, owner.nbytes, owner.local_ptr, owner.open_ipc = device, nbytes, 1, True
        return owner

    return allocate


@pytest.mark.cpu_only
def test_a_relabelled_ipc_buffer_is_counted_under_its_new_name(_ipc_stand_in):
    """The custom allreduce Lamport buffer is created without a label and named afterwards."""
    from tensorrt_llm._ipc_utils import IpcMemory

    ipc = _ipc_stand_in("IPC peer buffers", 0, 6 * MB)
    ipc._track()
    ipc.relabel("custom allreduce workspace")
    assert IpcMemory.live_allocations(0) == {"custom allreduce workspace": (1, 6 * MB)}


@pytest.mark.cpu_only
def test_ipc_buffers_are_counted_by_purpose_on_this_device(monkeypatch, _ipc_stand_in):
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
def test_ipc_buffers_can_be_read_while_other_threads_create_and_free_them(_ipc_stand_in):
    """Reports read the live buffers on their own threads while the executor creates and frees them."""
    from tensorrt_llm._ipc_utils import IpcMemory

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


@pytest.mark.cpu_only
@pytest.mark.parametrize("size", [256, 512])
def test_peer_vote_reads_committed_status_without_numpy_scalars(monkeypatch, size):
    import numpy as np

    from tensorrt_llm._torch.distributed import peer_buffers

    class NoScalars(np.ndarray):
        def __getitem__(self, key):
            raise MemoryError("cannot box status")

    slot = np.empty(1, dtype=np.int32).view(NoScalars)
    comm = Mock()
    comm.Get_rank.return_value, comm.Get_size.return_value = 0, size
    monkeypatch.setattr(np, "empty", lambda *args, **kwargs: slot)
    vote = peer_buffers._PeerVote(comm)
    if size > 256:
        assert vote.decide(257) == 257
    decoder = Mock()
    decoder.from_bytes.side_effect = MemoryError
    monkeypatch.setattr(peer_buffers, "int", decoder, raising=False)
    for status in (peer_buffers._READY, peer_buffers._UNSAFE, 1):
        assert vote.decide(status) == status
    decoder.from_bytes.assert_not_called()
    assert vote.decide(0) == 0


@pytest.mark.cpu_only
def test_peer_vote_gather_needs_no_python_mode_restore_after_collective(monkeypatch):
    from contextlib import contextmanager

    from torch.utils._python_dispatch import TorchDispatchMode

    from tensorrt_llm._torch.distributed import mnnvl_memory, peer_buffers

    class RejectDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, *args, **kwargs):
            raise AssertionError("host gather reached a dispatch mode")

    gather = Mock(side_effect=lambda dst, src, group: dst.copy_(src.expand_as(dst)))
    reduce = Mock()
    disable = peer_buffers._disable_current_modes

    @contextmanager
    def fail_restore_after_gather():
        with disable():
            yield
        if gather.called:
            raise MemoryError("restore")

    comm = mnnvl_memory.ProcessGroupComm(Mock())
    monkeypatch.setattr(comm, "Get_rank", lambda: 0)
    monkeypatch.setattr(comm, "Get_size", lambda: 2)
    monkeypatch.setattr(peer_buffers, "_disable_current_modes", fail_restore_after_gather)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    with RejectDispatch():
        assert peer_buffers._PeerVote(comm).agree((1,), None)
    gather.assert_called_once()
    assert reduce.call_count == 3  # Vote storage, gather storage and final agreement.


@pytest.mark.cpu_only
@pytest.mark.parametrize("group", [False, True], ids=["key", "group"])
@pytest.mark.parametrize("rank", [0, 1])
def test_peer_cache_reservation_precedes_transport_refusal(monkeypatch, group, rank):
    from types import SimpleNamespace

    from tensorrt_llm import _utils
    from tensorrt_llm._errors import RuntimeInitError
    from tensorrt_llm._torch.distributed import ll_exchange, mnnvl_memory
    from tensorrt_llm.mapping import Mapping

    error = MemoryError("reserve")

    class FullCache(dict):
        def __setitem__(self, key, value):
            raise error

    def lookup(mapping):
        if group:
            return ll_exchange.get_tp_group_exchange(mapping, 2, 4096, 1, 1)
        return ll_exchange.create_tp_key_exchange(mapping, 64)

    def reduce(send, status, *, op):
        if comm.Allgather.called and rank == 0:
            status[0] = -1  # Rank one could not reserve its entry.

    comm = SimpleNamespace(
        Get_rank=lambda: rank,
        Get_size=lambda: 2,
        Allreduce=Mock(side_effect=reduce),
        Allgather=Mock(side_effect=lambda fields, rows: rows.fill(0)),
    )
    monkeypatch.setattr(_utils, "mpi_disabled", lambda: False)
    device = Mock(return_value=0)
    monkeypatch.setattr(torch.cuda, "current_device", device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mnnvl_memory.TpMnnvlMemory, "get_comm", lambda _: comm)
    monkeypatch.setattr(mnnvl_memory.MnnvlMemory, "supports_mnnvl", lambda: False)
    cache = FullCache() if rank else {}
    monkeypatch.setattr(ll_exchange, "_GROUP_EXCHANGES" if group else "_EXCHANGES", cache)
    args = dict(world_size=2, rank=rank, tp_size=2, moe_ep_size=2, gpus_per_node=1)
    assert lookup(Mapping(**args, enable_attention_dp=True)) is None
    device.assert_not_called()
    assert not cache

    mapping = Mapping(**args)
    if rank:
        exchange = ll_exchange.TPGroupExchange if group else ll_exchange.TPKeyExchange
        monkeypatch.setattr(exchange, "buffer_bytes", Mock(side_effect=MemoryError("size")))
        monkeypatch.setattr(ll_exchange.triton, "next_power_of_2", Mock(side_effect=MemoryError))
    with pytest.raises(RuntimeInitError) as exc:
        lookup(mapping)
    comm.Allgather.assert_called_once()
    if rank:
        assert exc.value.__cause__ is error
        assert tuple(comm.Allgather.call_args.args[0]) == (0, 1, 0, 255 if group else 0)
    assert comm.Allreduce.call_args.args[1][0] == -1
    assert not cache


@pytest.mark.cpu_only
def test_peer_cache_keeps_workspace_on_return_interrupt(monkeypatch):
    import gc
    import weakref

    from tensorrt_llm._torch.distributed import ll_exchange

    def interrupt_read(self, name):
        assert name == "value"
        raise KeyboardInterrupt

    cache = {}
    workspace = Mock()
    ref = weakref.ref(workspace)
    with monkeypatch.context() as patch:
        patch.setattr(ll_exchange._CacheEntry, "__getattribute__", interrupt_read)
        with pytest.raises(KeyboardInterrupt):
            ll_exchange._cached_workspace(cache, 0, ref)
    del workspace
    gc.collect()
    assert ref() is not None
    assert ll_exchange._cached_workspace(cache, 0, lambda: pytest.fail("cold miss")) is ref()


class _Cudart:
    """The CUDA runtime calls ``PeerBuffers`` makes, on device 3, with no GPU."""

    cudaIpcMemLazyEnablePeerAccess = 1

    def __init__(self):
        self.freed = []
        self.closed = []
        self.gathered = False

    def cudaMalloc(self, size):
        return 0, 0x1000

    def cudaMemset(self, ptr, value, size):
        return (0,)

    def cudaIpcGetMemHandle(self, ptr):
        return 0, object()

    def cudaIpcOpenMemHandle(self, handle, flags):
        self.handle = handle
        return 0, 0x2000

    def cudaGetDevice(self):
        return 0, 3

    def cudaFree(self, ptr):
        self.closed_at_free = self.closed.copy()
        self.freed.append(ptr)
        return (0,)

    def cudaIpcCloseMemHandle(self, ptr):
        self.closed.append(ptr)
        return (0,)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "failure",
    [
        None,
        "device",
        "size",
        "vote",
        "import",
        "build",
        "peer_import",
        "unknown",
        "peer_unknown",
        "retain_oom",
        "rollback",
        "free",
        "sync",
        "peer_sync",
        "interrupt",
    ],
)
def test_peer_buffers_track_and_release_ipc_allocations(monkeypatch, failure):
    """A failed import must close all mappings before any rank frees its export."""
    from types import SimpleNamespace

    import tensorrt_llm._ipc_utils as ipc_utils
    from tensorrt_llm._ipc_utils import IpcMemory
    from tensorrt_llm._torch.distributed import communicator, peer_buffers
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    cudart = _Cudart()
    monkeypatch.setattr(IpcMemory, "_live", {})
    monkeypatch.setattr(ipc_utils, "cudart", cudart)
    monkeypatch.setattr(ipc_utils, "_raise_if_error", lambda error: None)
    handle = bytes(range(192, 256))
    monkeypatch.setattr(ipc_utils, "_ipc_mem_handle_to_bytes", lambda _: handle)
    monkeypatch.setattr(ipc_utils, "_ipc_mem_handle_from_bytes", lambda data: data)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    mapping = SimpleNamespace(tp_size=3 if failure else 2, gpus_per_node=8, tp_rank=0)

    opened = False

    def gather(fields, rows):
        assert fields.dtype.name == "int64"
        cudart.gathered = True
        rows[:] = fields
        if failure == "vote":
            raise MemoryError("vote")
        if failure == "size":
            rows[1, 0] = MB

    def decide(send, status, *, op):
        nonlocal opened
        from mpi4py import MPI

        assert send is MPI.IN_PLACE and op == MPI.MIN
        if failure == "peer_sync" and cudart.freed == [] and cudart.gathered:
            status[0] = -1
        if (
            hasattr(cudart, "handle")
            if failure != "peer_import"
            else cudart.cudaIpcOpenMemHandle.call_count == 2
        ) and not opened:
            opened = True
            if failure == "peer_import":
                status[0] = 1
            elif failure == "peer_unknown":
                status[0] = -1

    group = SimpleNamespace(
        Allgather=gather, Allreduce=decide, Get_rank=lambda: 0, Get_size=lambda: mapping.tp_size
    )
    monkeypatch.setattr(
        communicator.Distributed, "get", lambda mapping: SimpleNamespace(tp_comm=group)
    )
    if failure == "device":
        cudart.cudaGetDevice = Mock(side_effect=RuntimeError("device"))
    elif failure == "build":

        class BuildError(RuntimeError):
            def __bool__(self):
                return False

        monkeypatch.setattr(PeerBuffers, "__init__", Mock(side_effect=BuildError()))
        cudart.cudaIpcOpenMemHandle = Mock(side_effect=[(0, 0x2000), (0, 0x3000)])
    elif failure in ("import", "rollback", "free"):
        cudart.cudaIpcOpenMemHandle = Mock(side_effect=[(0, 0x2000), (1, 0)])

        def check(status):
            if status:
                raise RuntimeError("open")

        monkeypatch.setattr(ipc_utils, "_raise_if_error", check)
    elif failure == "unknown":
        cudart.cudaIpcOpenMemHandle = Mock(side_effect=MemoryError("open"))
    elif failure == "interrupt":
        # Interrupt after the second open returns and before its pointer is recorded.
        second_open = object()
        cudart.cudaIpcOpenMemHandle = Mock(side_effect=[(0, 0x2000), (second_open, 0x3000)])

        def interrupt_after_open(error):
            if error is second_open:
                raise KeyboardInterrupt

        monkeypatch.setattr(ipc_utils, "_raise_if_error", interrupt_after_open)

        def failed_close(ptr):
            cudart.closed.append(ptr)
            raise RuntimeError("close")

        cudart.cudaIpcCloseMemHandle = failed_close
    elif failure == "sync":
        monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=RuntimeError("sync")))
    retained = []
    monkeypatch.setattr(peer_buffers, "_retained_allocations", retained)
    if failure == "peer_import":
        from tensorrt_llm import _utils
        from tensorrt_llm._torch.distributed import ll_exchange, mnnvl_memory

        mapping.is_multi_node = lambda: False
        monkeypatch.setattr(_utils, "mpi_disabled", lambda: False)
        monkeypatch.setattr(ipc_utils, "can_access_peer", lambda _: True)
        # Another instance can have the same PP and CP ranks on the parent communicator.
        parent = SimpleNamespace(
            Get_rank=group.Get_rank, Get_size=lambda: 6, Allgather=gather, Allreduce=decide
        )
        monkeypatch.setattr(mnnvl_memory.TpMnnvlMemory, "get_comm", lambda _: parent)
        cudart.cudaMemset = Mock(return_value=(0,))
        cudart.handle = handle
        cudart.cudaIpcOpenMemHandle = Mock(side_effect=[(0, 0x2000), (0, 0x3000)])
        assert ll_exchange._PeerBuffers.create(mapping, 3 * MB, fill=0xFF) is None
        assert cudart.cudaMemset.call_args.args[1] == 0xFF
        assert sorted(cudart.closed_at_free) == [0x2000, 0x3000]
        assert cudart.freed == [0x1000]
        assert opened
        return
    if failure in ("sync", "peer_sync"):
        with pytest.raises(RuntimeError, match="synchronization"):
            PeerBuffers.create(mapping, 3 * MB, PeerTransport.IPC)
        assert not hasattr(cudart, "handle")
        assert cudart.freed == ([] if failure == "sync" else [0x1000])
        assert len(retained) == (1 if failure == "sync" else 0)
        return
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt) as exc:
            PeerBuffers.create(mapping, 3 * MB, PeerTransport.IPC)
        assert str(exc.value.__cause__) == "close"
        assert cudart.closed == [0x2000] and not cudart.freed
        assert len(retained) == 1 and not retained[0].open_ipc
        return
    if failure == "vote":
        with pytest.raises(RuntimeError, match="gather") as exc:
            PeerBuffers.create(mapping, 3 * MB, PeerTransport.IPC)
        assert isinstance(exc.value.__cause__, MemoryError)
        assert cudart.freed == [0x1000] and not hasattr(cudart, "handle")
        return
    if failure == "retain_oom":
        import gc
        import weakref

        def full(owner):
            raise MemoryError

        monkeypatch.setattr(peer_buffers, "_retained_allocations", SimpleNamespace(append=full))
        buffers = PeerBuffers.create(mapping, 3 * MB, PeerTransport.IPC)
        owner = weakref.ref(buffers._keepalive)
        assert owner().open_ipc
        monkeypatch.setattr(peer_buffers, "_synchronize", lambda: RuntimeError("sync"))
        with pytest.raises(RuntimeError, match="synchronization"):
            buffers.confirm(None)
        del buffers
        gc.collect()
        assert owner() is None and not cudart.freed
        assert IpcMemory.live_allocations(3) == {"TP peer buffers": (1, 4 * MB)}
        return
    if failure == "free":
        import gc
        import weakref

        def failed_free(ptr):
            cudart.freed.append(ptr)
            raise RuntimeError("uncertain free")

        cudart.cudaFree = failed_free
        with pytest.raises(RuntimeError, match="IPC release failed"):
            PeerBuffers.create(mapping, 3 * MB, PeerTransport.IPC)
        assert cudart.closed == [0x2000]
        assert len(retained) == 1 and retained[0].local_ptr == 0x1000
        assert not retained[0].open_ipc
        owner = weakref.ref(retained.pop())
        gc.collect()
        assert owner() is None and cudart.freed == [0x1000]
        assert IpcMemory.live_allocations(3) == {"TP peer buffers": (1, 4 * MB)}
        return
    if failure in ("unknown", "peer_unknown", "rollback"):
        if failure == "rollback":
            cudart.cudaIpcCloseMemHandle = Mock(side_effect=RuntimeError("close"))
        with pytest.raises(RuntimeError, match="rollback"):
            PeerBuffers.create(mapping, 3 * MB, PeerTransport.IPC)
        assert not cudart.freed and retained[0].local_ptr == 0x1000
        assert not retained[0].open_ipc
        return

    buffers = PeerBuffers.create(mapping, 3 * MB, PeerTransport.IPC)
    if failure:
        assert buffers is None
        expected = {"import": [0x2000], "build": [0x2000, 0x3000]}
        assert sorted(cudart.closed_at_free) == expected.get(failure, [])
        if failure == "size":
            assert not hasattr(cudart, "handle")
        assert cudart.freed == [0x1000] and not IpcMemory.live_allocations(3)
        return

    assert buffers is not None
    assert opened
    assert buffers.peer_ptrs == [0x1000, 0x2000] and cudart.handle == handle
    # Rounded up to the 2 MiB IPC alignment, on the device that allocated it.
    assert IpcMemory.live_allocations(3) == {"TP peer buffers": (1, 4 * MB)}
    del buffers
    assert IpcMemory.live_allocations(3) == {}
    assert (cudart.freed, cudart.closed) == ([0x1000], [0x2000])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("mpi", "failure"),
    [
        (False, None),
        (False, "sync"),
        (False, "peer"),
        (False, "close"),
        (True, None),
        (True, "peer"),
        (True, "peer_sync"),
    ],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_peer_buffers_finish_zeroing_before_fallback(
    monkeypatch: pytest.MonkeyPatch, mpi: bool, failure: str | None, rank: int
) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.distributed import mnnvl_memory, peer_buffers
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    retained = []
    monkeypatch.setattr(peer_buffers, "_retained_allocations", retained)
    owner = Mock(ptr=1024, rank_stride=8)
    rows = torch.full((2, 8), 0xA5, dtype=torch.uint8)
    owner.as_torch_strided_tensor.return_value = rows
    snapshots = []

    def synchronize():
        snapshots.append(rows.tolist())
        if failure == "sync":
            raise RuntimeError("sync")

    sync = Mock(side_effect=synchronize)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    if failure == "close":

        def fail_close() -> None:
            # The terminal result must outlive a second allocation failure.
            monkeypatch.setattr(
                mnnvl_memory.MnnvlRollbackError, "__init__", Mock(side_effect=MemoryError)
            )
            raise RuntimeError("close")

        owner.close.side_effect = fail_close

    def reduce_status(flags):
        if not sync.called:
            return
        sync.assert_called_once()
        if owner.close.called:
            return
        if failure in ("peer", "close"):
            flags[0] = 1 - rank
        elif failure == "peer_sync":
            flags[0] = -1

    if mpi:
        from mpi4py import MPI

        def reduce_flags(send, flags, *, op):
            assert send is MPI.IN_PLACE and op == MPI.MIN
            reduce_status(flags)

        comm = SimpleNamespace(Get_rank=lambda: rank, Get_size=lambda: 2, Allreduce=reduce_flags)
    else:
        comm = mnnvl_memory.ProcessGroupComm(Mock())
        monkeypatch.setattr(comm, "Get_rank", lambda: rank)
        monkeypatch.setattr(comm, "Get_size", lambda: 2)
        monkeypatch.setattr(
            torch.distributed, "all_reduce", lambda flags, **kw: reduce_status(flags)
        )
    allocator = Mock(return_value=owner)
    allocator.get_comm.return_value = comm
    monkeypatch.setattr(mnnvl_memory, "TpMnnvlMemory", allocator)
    mapping = SimpleNamespace(tp_size=2, tp_rank=rank)
    if failure is None:
        buffers = PeerBuffers.create(mapping, 8, PeerTransport.MNNVL)
        assert buffers is not None and buffers.peer_ptrs == [1024, 1032]
        sync.assert_called_once()
        owner.close.assert_not_called()
        assert not retained
    elif failure == "peer":
        assert PeerBuffers.create(mapping, 8, PeerTransport.MNNVL) is None
        owner.close.assert_called_once_with()
        assert not retained
    else:
        with pytest.raises(
            RuntimeError, match="rollback" if failure == "close" else "synchronization"
        ):
            PeerBuffers.create(mapping, 8, PeerTransport.MNNVL)
        assert retained == [owner]
    assert len(snapshots) == 1
    assert snapshots[0][rank] == [0] * 8
    assert snapshots[0][1 - rank] == [0xA5] * 8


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
