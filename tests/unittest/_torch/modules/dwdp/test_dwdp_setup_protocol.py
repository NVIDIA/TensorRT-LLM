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
"""``setup_dwdp`` on one thread per DWDP rank, over ``StoreDwdpGroup`` on one ``HashStore``.

``_FakeDevice`` runs the transport's VMM calls on host memory; the weight buffer, edge-byte fill
and weight manager are stand-ins.  A rank that skips a collective times out instead of hanging.
"""

import math
import re
import threading
from collections import Counter
from collections.abc import Sequence
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.distributed import HashStore

from tensorrt_llm._torch.modules.dwdp import setup as dwdp_setup
from tensorrt_llm._torch.modules.dwdp import transport
from tensorrt_llm._torch.modules.dwdp.rendezvous import StoreDwdpGroup
from tensorrt_llm._torch.modules.dwdp.specs import ExpertPartition
from tensorrt_llm._torch.modules.dwdp.weight_buffer import PrefetchRingMemoryError

pytestmark = pytest.mark.cpu_only

GRANULARITY = 4096
LAYER = 1
#: int32 columns per expert: 160 and 384 bytes, so most ranges start and end inside a page.
WEIGHTS = {"w2_weight": 40, "w3_w1_weight": 96}
ALL_COLLECTIVES = ["transport", "handshake", "export", "export", "import status", "vote"]
_REAL_WEIGHT_BUFFER_CREATE = dwdp_setup.WeightBuffer.create

_RANK = threading.local()


def _rows(start: int, end: int, width: int) -> torch.Tensor:
    """Experts ``[start, end)`` of a toy weight: each row holds its expert's id."""
    return torch.arange(start, end, dtype=torch.int32)[:, None].repeat(1, width)


def _pages(start: int, end: int, expert_bytes: int) -> int:
    """Bytes of the pages experts ``[start, end)`` of one weight touch: that rank's handle size."""
    page_end = -(-end * expert_bytes // GRANULARITY) * GRANULARITY
    return page_end - start * expert_bytes // GRANULARITY * GRANULARITY


class _Experts(nn.Module):
    """A rank's MoE backend after loading: the rows of experts ``[start, end)``."""

    def __init__(
        self, num_experts: int, start: int, end: int, weights: dict[str, torch.Tensor]
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        for name, width in WEIGHTS.items():
            rows = weights.get(name, _rows(start, end, width))
            setattr(self, name, nn.Parameter(rows, requires_grad=False))
        alpha = torch.arange(start, end, dtype=torch.float32)
        self.fc31_alpha = nn.Parameter(alpha, requires_grad=False)
        self.fc31_input_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)


class _Group(StoreDwdpGroup):
    """A rank's DWDP group on the test's store; it logs which collective each allgather is."""

    def __init__(self, store: HashStore, rank: int, size: int) -> None:
        super().__init__(rank, size, "unused", timeout_s=20, store=store)
        self.log = []

    def allgather(self, obj: object) -> list[object]:
        if isinstance(obj, dict) and obj.get("tag") == "transport":
            self.log.append("transport")
        elif not isinstance(obj, tuple):
            self.log.append("import status")
        elif len(obj) == 6:
            self.log.append("handshake")
        else:  # (status, payload) of an export, (status, small parameters) of the vote
            self.log.append("vote" if isinstance(obj[1], dict) else "export")
        return super().allgather(obj)


class _WeightManager:
    """Stands in for ``DWDPWeightManager``: records its arguments, releases buffer and transport."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self._transport = None

    def release(self) -> None:
        weight_buffer = self.kwargs.get("weight_buffer")
        if weight_buffer is not None:
            weight_buffer.release()
        self._transport.release()


class _FakeDevice:
    """The transport's VMM calls over host memory: a handle is a ``uint8`` tensor, a VA a number.

    As on the device, a handle maps only whole.  ``fault = (rank, step)``: that rank raises
    ``injected`` at its second handle (``create``), at the access grant of its first imported
    handle (``import``) or at its prefetch ring (``ring``).
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.fault = self.injected = None
        self.handles, self.va_ranges, self.mappings = {}, {}, {}
        self.imported = set()
        self.handle_types: list[object] = []
        self.calls = Counter()  # by step and by (rank, step)
        self._lock = threading.Lock()
        self._next_id = GRANULARITY
        fabric = transport.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        fakes = {
            "get_allocation_granularity": (
                lambda device_id, use_cache=True, handle_type=None: GRANULARITY
            ),
            "peer_handle_type": lambda device_id=None: fabric,
            "create_fabric_handle": self.create,
            "_export_handle": lambda handle, htype: handle,
            "_import_handle": self.import_handle,
            "reserve_va": lambda size, alignment: self._add(self.va_ranges, size, size + alignment),
            "map_handle": self.map,
            "set_access": self.set_access,
            "tensor_from_ptr": self.view,
            "unmap_va": lambda va, size: self._drop(self.mappings, va),
            "free_va": lambda va, size: self._drop(self.va_ranges, va),
            "release_handle": lambda handle: self._drop(self.handles, handle),
        }
        for name, fake in fakes.items():
            monkeypatch.setattr(transport, name, fake)
        monkeypatch.setattr(
            dwdp_setup, "get_allocation_granularity", fakes["get_allocation_granularity"]
        )
        monkeypatch.setattr(dwdp_setup.WeightBuffer, "create", self.create_weight_buffer)
        monkeypatch.setattr(dwdp_setup, "fill_edge_bytes", lambda **_kwargs: None)
        monkeypatch.setattr(dwdp_setup, "DWDPWeightManager", _WeightManager)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1 << 40, 1 << 41))

    def _step(self, step: str, failing_call: int = 1) -> None:
        with self._lock:
            self.calls[step] += 1
            self.calls[_RANK.value, step] += 1
            count = self.calls[_RANK.value, step]
        if self.fault == (_RANK.value, step) and count == failing_call:
            raise self.injected

    def _add(self, table: dict, value: object, span: int = 1) -> int:
        with self._lock:
            key = self._next_id
            self._next_id += span
            table[key] = value
        return key

    def _drop(self, table: dict, key: int) -> None:
        with self._lock:
            del table[key]

    def create(self, size: int, device_id: int, handle_type: object = None) -> int:
        self._step("create", failing_call=2)
        with self._lock:
            self.handle_types.append(handle_type)
        return self._add(self.handles, torch.zeros(size, dtype=torch.uint8))

    def import_handle(self, payload: int, htype: object) -> int:
        handle = self._add(self.handles, self.handles[payload])
        self.imported.add(handle)
        return handle

    def map(self, va: int, size: int, handle: int, offset: int = 0) -> None:
        if offset or size != self.handles[handle].numel():
            raise RuntimeError("CUDA_ERROR_NOT_SUPPORTED: a handle maps only whole")
        with self._lock:
            self.mappings[va] = handle

    def set_access(self, va: int, size: int, device_id: int) -> None:
        if self.mappings[va] in self.imported:
            self._step("import")

    def view(
        self, ptr: int, shape: tuple[int, ...], dtype: torch.dtype, device_id: int
    ) -> torch.Tensor:
        with self._lock:
            va = max(mapped for mapped in self.mappings if mapped <= ptr)
            memory = self.handles[self.mappings[va]]
        start, nbytes = ptr - va, math.prod(shape) * dtype.itemsize
        assert start + nbytes <= memory.numel(), "a view past the end of its mapping"
        return memory[start : start + nbytes].view(dtype).reshape(shape)

    def create_weight_buffer(self, **kwargs: object) -> SimpleNamespace:
        self._step("ring")
        return SimpleNamespace(release=lambda: None, kwargs=kwargs)


@pytest.fixture
def device(monkeypatch: pytest.MonkeyPatch) -> _FakeDevice:
    return _FakeDevice(monkeypatch)


def _run_setup(
    num_experts: int,
    configs: list[tuple[int, int]],
    loaded: Sequence[tuple[int, int]],
    weights: dict[int, dict[str, torch.Tensor]] | None = None,
    group_cls: type[_Group] = _Group,
) -> list[SimpleNamespace]:
    """Rank ``r`` runs ``setup_dwdp`` with ``configs[r]`` (size, stride) on experts ``loaded[r]``.

    ``weights[r]`` replaces some of rank ``r``'s toy weights.  Returns each rank's outcome.
    """
    store, size = HashStore(), len(configs)
    outcomes = [SimpleNamespace(result=None, error=None, log=None, model=None) for _ in configs]

    def run(rank: int) -> None:
        _RANK.value = rank
        outcome = outcomes[rank]
        group = group_cls(store, rank, size)
        outcome.log = group.log
        outcome.model = nn.Module()
        outcome.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        experts = _Experts(num_experts, *loaded[rank], (weights or {}).get(rank, {}))
        outcome.model.layers[LAYER].mlp = experts
        try:
            outcome.result = dwdp_setup.setup_dwdp(
                model=outcome.model,
                mapping=SimpleNamespace(dwdp_enabled=True, dwdp_rank=rank, dwdp_size=size),
                device_id=0,
                comm=group,
                layer_indices=[LAYER],
                num_experts_per_worker=configs[rank][0],
                num_prefetch_experts=configs[rank][1],
                num_prefetch_slots=2,
            )
        except Exception as exc:  # the test inspects every rank's outcome
            outcome.error = exc

    threads = [threading.Thread(target=run, args=(rank,), daemon=True) for rank in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not any(thread.is_alive() for thread in threads), "setup_dwdp did not finish"
    return outcomes


@pytest.mark.parametrize(
    "num_experts, dwdp_size, size, stride",
    [(896, 12, 0, 0), (72, 2, 40, 40), (64, 4, 16, 16), (256, 3, 86, 85)],
    ids=["balanced", "capped", "uniform", "redundant"],
)
def test_every_peer_is_mapped_whole_with_its_own_size_and_rows(
    device: _FakeDevice, num_experts: int, dwdp_size: int, size: int, stride: int
) -> None:
    """Every peer maps a rank's handle, the pages of its range, whole and views its rows.

    Every rank makes the same collectives, gets the full ``fc31_alpha`` and hands the
    partition's ranges to the weight buffer and manager.
    """
    partition = ExpertPartition.from_config(
        num_experts=num_experts,
        dwdp_size=dwdp_size,
        num_experts_per_worker=size,
        num_prefetch_experts=stride,
    )

    outcomes = _run_setup(num_experts, [(size, stride)] * dwdp_size, partition.ranges)

    for rank, outcome in enumerate(outcomes):
        assert outcome.error is None, f"rank {rank}: {outcome.error!r}"
        assert outcome.log == ALL_COLLECTIVES
        handles = outcome.result._transport.get_handle_set()
        views = outcome.result._transport.get_peer_views()
        for name, width in WEIGHTS.items():
            assert handles.get_size(LAYER, name) == _pages(*partition.range_of(rank), 4 * width)
            for peer, (start, end) in enumerate(partition.ranges):
                if peer != rank:
                    assert torch.equal(views[(peer, LAYER, name)], _rows(start, end, width))
        manager = outcome.result.kwargs
        assert manager["peer_ranges"] == partition.peer_ranges
        assert manager["repeated_layer_indices"] == ()
        ring = manager["weight_buffer"].kwargs
        assert (ring["local_start"], ring["local_end"]) == partition.range_of(rank)
        assert ring["num_slots"] == 2
        alpha = outcome.model.layers[LAYER].mlp.fc31_alpha
        assert torch.equal(alpha, torch.arange(num_experts, dtype=torch.float32))
    for outcome in outcomes:
        outcome.result.release()
    assert device.handles == device.va_ranges == device.mappings == {}


FAILING = 2


@pytest.mark.parametrize(
    "fault, collectives",
    [
        ("rows", ["transport", "handshake"]),
        ("partition", ["transport", "handshake"]),
        ("dtype", ["transport", "handshake"]),
        ("create", ["transport", "handshake", "export", "export"]),
        ("import", ALL_COLLECTIVES[:5]),
        ("ring", ALL_COLLECTIVES),
    ],
)
def test_a_failure_on_one_rank_raises_on_every_rank_after_the_same_collective(
    device: _FakeDevice, fault: str, collectives: list[str]
) -> None:
    """Rank 2 fails; every rank raises after the collective that reports it and releases all.

    A handshake mismatch (a row more, another partition, another dtype of the same bytes) raises
    the same error everywhere before any handle exists.  Otherwise the failing rank raises its
    own error, the others one naming it.
    """
    partition = ExpertPartition.balanced(num_experts=13, dwdp_size=4)  # 4 + 3 + 3 + 3
    configs, loaded, weights = [(0, 0)] * 4, list(partition.ranges), {}
    if fault == "rows":
        loaded[FAILING] = (loaded[FAILING][0], loaded[FAILING][1] + 1)
    elif fault == "partition":
        configs[FAILING], loaded[FAILING] = (4, 3), (6, 10)  # redundant: rank 2 stores [6, 10)
    elif fault == "dtype":
        weights = {"w2_weight": _rows(*loaded[FAILING], WEIGHTS["w2_weight"]).view(torch.float32)}
    else:
        device.fault = (FAILING, fault)
        device.injected = (PrefetchRingMemoryError if fault == "ring" else RuntimeError)("injected")

    outcomes = _run_setup(13, configs, loaded, {FAILING: weights})

    assert [outcome.log for outcome in outcomes] == [collectives] * 4
    assert device.handles == device.va_ranges == device.mappings == {}
    if collectives == ["transport", "handshake"]:
        assert device.calls["create"] == 0
        assert all(type(outcome.error) is RuntimeError for outcome in outcomes)
        assert len({str(outcome.error) for outcome in outcomes}) == 1
        return
    assert fault != "create" or not device.imported
    for rank, outcome in enumerate(outcomes):
        if rank == FAILING:
            assert outcome.error is device.injected
        else:  # a plain RuntimeError: a store timeout would be a DistStoreError
            assert type(outcome.error) is RuntimeError, repr(outcome.error)
            assert re.search(rf"\brank {FAILING}\b", str(outcome.error)), str(outcome.error)


def test_the_handshake_names_rank_0_when_it_alone_computed_another_partition(
    device: _FakeDevice,
) -> None:
    """Each rank is compared with the most common report, so the error names rank 0 here."""
    loaded = ExpertPartition.balanced(num_experts=13, dwdp_size=4).ranges  # rank 0: [0, 4) too
    outcomes = _run_setup(13, [(4, 3)] + [(0, 0)] * 3, loaded)  # rank 0 redundant, 1-3 balanced

    assert len({str(outcome.error) for outcome in outcomes}) == 1
    named = re.findall(r"\brank (\d+) computed the (\w+) partition", str(outcomes[0].error))
    assert named == [("0", "redundant")]


def _setup_posix_scm_mocks(device: _FakeDevice, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Install shared POSIX/SCM_RIGHTS DWDP setup mocks and track every owned descriptor."""
    import errno
    import os
    import struct
    import time as time_mod

    from tensorrt_llm._torch.distributed import mnnvl_memory as mnnvl_mod
    from tensorrt_llm._torch.modules.dwdp import page_pool as dwdp_page_pool
    from tensorrt_llm._torch.modules.dwdp import weight_buffer as dwdp_weight_buffer

    fabric_t = transport.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    posix_t = transport.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

    def _mixed_peer_handle_type(device_id: int | None = None):
        return fabric_t if _RANK.value == 0 else posix_t

    def _distinct_granularity(device_id: int, use_cache: bool = True, handle_type=None) -> int:
        if handle_type != posix_t:
            return GRANULARITY * 2
        return GRANULARITY

    exported_fds: set[int] = set()
    open_owned_fds: set[int] = set()
    fd_lock = threading.Lock()
    real_os_close = os.close

    def _tracked_close(fd: int) -> None:
        with fd_lock:
            try:
                real_os_close(fd)
            finally:
                open_owned_fds.discard(fd)

    monkeypatch.setattr(os, "close", _tracked_close)

    def _export_pipe_fd(handle: int, htype) -> int:
        assert htype == posix_t
        with fd_lock:
            read_fd, write_fd = os.pipe()
            os.set_inheritable(read_fd, False)
            # Two peers each read one 8-byte handle ID from the duplicated descriptor's shared pipe.
            try:
                os.write(write_fd, struct.pack("<Q", handle) * 2)
            finally:
                real_os_close(write_fd)
            exported_fds.add(read_fd)
            open_owned_fds.add(read_fd)
        return read_fd

    clock_offset = [0.0]
    real_monotonic = time_mod.monotonic

    def _import_pipe_fd(local_fd: int, htype) -> int:
        assert htype == posix_t
        assert not os.get_inheritable(local_fd)
        (handle_id,) = struct.unpack("<Q", os.read(local_fd, 8))
        clock_offset[0] += 15.0
        return device.import_handle(handle_id, htype)

    # Peer-specific EPERM: rank 0 succeeds pidfd_getfd against rank 1, denied ONLY against rank 2.
    pid_to_rank = {1000 + r: r for r in range(3)}

    def _pidfd_open_by_rank(pid: int) -> int:
        with fd_lock:
            fd = os.open("/dev/null", os.O_RDONLY)
            pid_to_rank[fd] = pid_to_rank.get(pid, -1)
            open_owned_fds.add(fd)
        return fd

    def _peer_specific_pidfd_getfd(pidfd: int, remote_fd: int) -> int:
        with fd_lock:
            target_rank = pid_to_rank.get(pidfd, -1)
            is_real_export = remote_fd in exported_fds
            # Deny ONLY real exported descriptors (not /dev/null surrogates) to pin real-FD probing.
            if _RANK.value == 0 and target_rank == 2 and is_real_export:
                raise transport._PidfdError("peer 2 denied", errno.EPERM)
            fd = os.open("/dev/null", os.O_RDONLY)
            open_owned_fds.add(fd)
            return fd

    real_os_getpid = os.getpid
    monkeypatch.setattr(transport, "peer_handle_type", _mixed_peer_handle_type)
    monkeypatch.setattr(dwdp_setup, "get_allocation_granularity", _distinct_granularity)
    monkeypatch.setattr(transport, "get_allocation_granularity", _distinct_granularity)
    monkeypatch.setattr(dwdp_weight_buffer, "get_allocation_granularity", _distinct_granularity)
    monkeypatch.setattr(dwdp_page_pool, "get_allocation_granularity", _distinct_granularity)
    monkeypatch.setattr(transport, "_export_handle", _export_pipe_fd)
    monkeypatch.setattr(transport, "_import_handle", _import_pipe_fd)
    monkeypatch.setattr(mnnvl_mod, "peer_host_info", lambda: ("hostA", "bootA"), raising=False)
    monkeypatch.setattr(mnnvl_mod.time, "monotonic", lambda: real_monotonic() + clock_offset[0])
    monkeypatch.setattr(transport, "_pidfd_open", _pidfd_open_by_rank)
    monkeypatch.setattr(transport, "_pidfd_getfd", _peer_specific_pidfd_getfd)
    monkeypatch.setattr(dwdp_setup.WeightBuffer, "create", _REAL_WEIGHT_BUFFER_CREATE)
    monkeypatch.setattr(
        dwdp_weight_buffer,
        "reserve_va",
        lambda size, align: device._add(device.va_ranges, size, size + align),
    )
    monkeypatch.setattr(dwdp_weight_buffer, "map_handle", device.map)
    monkeypatch.setattr(dwdp_weight_buffer, "set_access", lambda va, size, dev: None)
    monkeypatch.setattr(
        dwdp_weight_buffer,
        "tensor_from_ptr",
        lambda ptr, shape, dtype, device_id: torch.empty(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        dwdp_weight_buffer, "unmap_va", lambda va, size: device._drop(device.mappings, va)
    )
    monkeypatch.setattr(
        dwdp_weight_buffer, "free_va", lambda va, size: device._drop(device.va_ranges, va)
    )
    monkeypatch.setattr(dwdp_page_pool, "map_handle", device.map)
    monkeypatch.setattr(
        dwdp_page_pool, "unmap_va", lambda va, size: device._drop(device.mappings, va)
    )
    monkeypatch.setattr(
        dwdp_page_pool,
        "create_local_handle",
        lambda size, dev: device._add(device.handles, torch.zeros(size, dtype=torch.uint8)),
    )
    monkeypatch.setattr(
        dwdp_page_pool, "release_handle", lambda handle: device._drop(device.handles, handle)
    )
    real_exchange = getattr(mnnvl_mod, "exchange_posix_fd_via_scm_rights", None)
    exchange_counts = Counter()
    if real_exchange is not None:

        def _checked_exchange(comm, local_fd, _pids, **kw):
            assert list(_pids) == [1000, 1001, 1002], _pids
            exchange_counts[_RANK.value] += 1
            fds = real_exchange(comm, local_fd, [real_os_getpid()] * 3, **kw)
            with fd_lock:
                for fd in fds:
                    if fd >= 0:
                        open_owned_fds.add(fd)
            return fds

        monkeypatch.setattr(
            transport,
            "exchange_posix_fd_via_scm_rights",
            _checked_exchange,
        )
    monkeypatch.setattr(transport.os, "getpid", lambda: 1000 + _RANK.value)
    return SimpleNamespace(
        posix_t=posix_t,
        exported_fds=exported_fds,
        open_owned_fds=open_owned_fds,
        exchange_counts=exchange_counts,
        import_pipe_fd=_import_pipe_fd,
        dwdp_weight_buffer=dwdp_weight_buffer,
    )


def test_posix_fd_nonempty_setup_falls_back_to_scm_rights_on_pidfd_eperm(
    device: _FakeDevice, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nonempty POSIX setup handles peer-specific EPERM, >20s mapping, and WeightBuffer geometry."""
    mocks = _setup_posix_scm_mocks(device, monkeypatch)
    partition = ExpertPartition.balanced(num_experts=9, dwdp_size=3)
    outcomes = _run_setup(9, [(0, 0)] * 3, list(partition.ranges))
    try:
        for rank, outcome in enumerate(outcomes):
            assert outcome.error is None, f"rank {rank}: {outcome.error!r}"
            wb = outcome.result.kwargs["weight_buffer"]
            assert isinstance(wb, mocks.dwdp_weight_buffer.WeightBuffer)
            assert wb.granularity == GRANULARITY
            assert wb._page_pool is not None and wb._page_pool.granularity == GRANULARITY
            views = outcome.result._transport.get_peer_views()
            for name, width in WEIGHTS.items():
                for peer, (start, end) in enumerate(partition.ranges):
                    if peer != rank:
                        assert torch.equal(views[(peer, LAYER, name)], _rows(start, end, width))
        assert device.handle_types and set(device.handle_types) == {mocks.posix_t}
    finally:
        for outcome in outcomes:
            if outcome.result is not None:
                outcome.result.release()
    assert device.handles == device.va_ranges == device.mappings == {}
    assert mocks.open_owned_fds == set()

    # One-rank first-weight import failure under SCM_RIGHTS: every rank must still participate in
    # the second weight's exchange, report the original failure (no timeout), and clean up.
    mocks.exchange_counts.clear()
    mocks.exported_fds.clear()
    first_import_failed = [False]

    def _failing_first_import(local_fd: int, htype) -> int:
        if _RANK.value == 1 and not first_import_failed[0]:
            first_import_failed[0] = True
            raise RuntimeError("injected posix import failure")
        return mocks.import_pipe_fd(local_fd, htype)

    monkeypatch.setattr(transport, "_import_handle", _failing_first_import)
    fail_outcomes = _run_setup(9, [(0, 0)] * 3, list(partition.ranges))
    try:
        assert all(
            isinstance(o.error, RuntimeError) and "injected posix import failure" in str(o.error)
            for o in fail_outcomes
        ), fail_outcomes
        assert all(mocks.exchange_counts[r] == len(WEIGHTS) for r in range(3)), (
            mocks.exchange_counts
        )
    finally:
        for outcome in fail_outcomes:
            if outcome.result is not None:
                outcome.result.release()
    assert device.handles == device.va_ranges == device.mappings == {}
    assert mocks.open_owned_fds == set()

    # Separate network namespaces (including known/known/None across 3 ranks) under pidfd EPERM
    # on the first real exported CUDA FD must reject while keeping all original weights intact.
    mocks.exported_fds.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            transport,
            "_net_namespace_id",
            lambda: (1001, 1002, None)[_RANK.value],
            raising=False,
        )
        netns_outcomes = _run_setup(9, [(0, 0)] * 3, list(partition.ranges))
    try:
        assert all(
            isinstance(o.error, RuntimeError) and "same network namespace" in str(o.error)
            for o in netns_outcomes
        ), netns_outcomes
        for outcome in netns_outcomes:
            mlp = outcome.model.layers[LAYER].mlp
            for name in WEIGHTS:
                assert getattr(mlp, name).untyped_storage().nbytes() > 0
    finally:
        for outcome in netns_outcomes:
            if outcome.result is not None:
                outcome.result.release()
    assert device.handles == device.va_ranges == device.mappings == {}
    assert mocks.open_owned_fds == set()


def test_posix_fd_deferred_first_weight_release_error_preserves_exception(
    device: _FakeDevice, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deferred first-weight release errors raise collectively while keeping the local exception."""
    mocks = _setup_posix_scm_mocks(device, monkeypatch)
    partition = ExpertPartition.balanced(num_experts=9, dwdp_size=3)

    r1_start, r1_end = partition.range_of(1)
    non_resizable_first = torch.from_numpy(_rows(r1_start, r1_end, WEIGHTS["w2_weight"]).numpy())
    free_fail_outcomes = _run_setup(
        9,
        [(0, 0)] * 3,
        list(partition.ranges),
        weights={1: {"w2_weight": non_resizable_first}},
    )
    try:
        assert all(
            isinstance(o.error, RuntimeError) and "not resizable" in str(o.error)
            for o in free_fail_outcomes
        ), free_fail_outcomes
        assert "[DWDPTransport]" not in str(free_fail_outcomes[1].error)
        assert all(
            "[DWDPTransport] Failed to release original storage" in str(free_fail_outcomes[r].error)
            for r in (0, 2)
        )
    finally:
        for outcome in free_fail_outcomes:
            if outcome.result is not None:
                outcome.result.release()
    assert device.handles == device.va_ranges == device.mappings == {}
    assert mocks.open_owned_fds == set()

    mocks.exported_fds.clear()
    injected_release_exc = ValueError("custom storage release failure")

    class _VoteTimeoutGroup(_Group):
        def allgather(self, obj: object) -> list[object]:
            if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "first_weight_free":
                raise TimeoutError("first_weight_free vote timed out")
            return super().allgather(obj)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            transport.torch.cuda,
            "empty_cache",
            lambda: (_ for _ in ()).throw(injected_release_exc) if _RANK.value == 1 else None,
        )
        vote_timeout_outcomes = _run_setup(
            9,
            [(0, 0)] * 3,
            list(partition.ranges),
            group_cls=_VoteTimeoutGroup,
        )
    try:
        assert vote_timeout_outcomes[1].error is injected_release_exc, vote_timeout_outcomes
        assert all(isinstance(vote_timeout_outcomes[r].error, TimeoutError) for r in (0, 2)), (
            vote_timeout_outcomes
        )
    finally:
        for outcome in vote_timeout_outcomes:
            if outcome.result is not None:
                outcome.result.release()
    assert device.handles == device.va_ranges == device.mappings == {}
    assert mocks.open_owned_fds == set()


def test_posix_fd_scm_rights_tolerates_inter_weight_import_skew_over_20s(
    device: _FakeDevice, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-weight DWDP SCM_RIGHTS setup survives >20 s skew/completion delay and Store timeout."""
    from datetime import timedelta

    from tensorrt_llm._torch.distributed import mnnvl_memory as mnnvl_mod

    mocks = _setup_posix_scm_mocks(device, monkeypatch)
    partition = ExpertPartition.balanced(num_experts=9, dwdp_size=3)
    real_sleep = mnnvl_mod.time.sleep

    def _run_mpi_delay_case(delay_at: str, jump_s: float) -> None:
        mocks.exported_fds.clear()
        virtual_now = [0.0]
        clock_lock = threading.Lock()
        import_calls = Counter()
        waiters: set[int] = set()
        wait_lock = threading.Lock()
        peers_waiting = threading.Event()
        entered_via_polling = threading.Event()
        polling_cancels: set[int] = set()
        polling_cancelled = threading.Event()
        delay_applied = threading.Event()
        msg_lock = threading.Lock()
        mailboxes: dict[tuple[int, int, int, int], object] = {}
        send_seq: dict[tuple[int, int, int], int] = Counter()
        recv_seq: dict[tuple[int, int, int], int] = Counter()
        seen_rendezvous: set[int] = set()
        delayed_rank1 = [False]

        def _monotonic() -> float:
            with clock_lock:
                return virtual_now[0]

        def _virtual_sleep(dt: float) -> None:
            # Keep virtual time pinned before delay_applied so earlier phases never time out;
            # afterward advance immediately so any timed-out polling peer exits without leaks.
            if delay_applied.is_set():
                with clock_lock:
                    virtual_now[0] += dt
            else:
                real_sleep(0)

        def _rank_at_target(rank: int) -> bool:
            if rank == 1:
                return False
            return import_calls[rank] >= 2 if delay_at == "import_skew" else True

        def _note_waiter(rank: int, *, via_polling: bool) -> None:
            with wait_lock:
                if _rank_at_target(rank):
                    if via_polling:
                        entered_via_polling.set()
                    waiters.add(rank)
                    if len(waiters) >= 2:
                        peers_waiting.set()

        def _apply_rank1_delay() -> None:
            if not delayed_rank1[0]:
                delayed_rank1[0] = True
                assert peers_waiting.wait(timeout=5.0)
                with clock_lock:
                    virtual_now[0] += jump_s
                delay_applied.set()
                if entered_via_polling.is_set():
                    polling_cancelled.wait(timeout=5.0)

        class _FakeMpiReq:
            def __init__(self, rank: int, key: tuple[int, int, int, int] | None):
                self._rank = rank
                self._key = key
                self._cancelled = False

            def test(self):
                if self._cancelled or self._key is None:
                    return (True, None)
                with msg_lock:
                    if self._key in mailboxes:
                        return (True, mailboxes.pop(self._key))
                # Fires strictly after _checkpoint_allgather has sampled its polling deadline.
                _note_waiter(self._rank, via_polling=True)
                return (False, None)

            def Cancel(self):
                self._cancelled = True
                with wait_lock:
                    if _rank_at_target(self._rank):
                        polling_cancels.add(self._rank)
                        if len(polling_cancels) >= 2:
                            polling_cancelled.set()

            def Free(self):
                pass

        class _MpiRequestPollingGroup(_Group):
            def irecv(self, source: int, tag: int):
                if delay_at == "completion_delay" and self.Get_rank() == 1 and 1 in seen_rendezvous:
                    _apply_rank1_delay()
                with msg_lock:
                    key = (source, self.Get_rank(), tag, recv_seq[(source, self.Get_rank(), tag)])
                    recv_seq[(source, self.Get_rank(), tag)] += 1
                return _FakeMpiReq(self.Get_rank(), key)

            def isend(self, value: object, dest: int, tag: int):
                with msg_lock:
                    key = (self.Get_rank(), dest, tag, send_seq[(self.Get_rank(), dest, tag)])
                    send_seq[(self.Get_rank(), dest, tag)] += 1
                    mailboxes[key] = value
                return _FakeMpiReq(self.Get_rank(), None)

            def allgather(self, obj: object) -> list[object]:
                rank = self.Get_rank()
                if isinstance(obj, tuple) and len(obj) == 3 and isinstance(obj[0], bytes):
                    seen_rendezvous.add(rank)
                    if delay_at == "import_skew":
                        _note_waiter(rank, via_polling=False)
                elif (
                    delay_at == "completion_delay"
                    and (obj is None or isinstance(obj, str))
                    and rank in seen_rendezvous
                ):
                    if rank == 1:
                        _apply_rank1_delay()
                    else:
                        _note_waiter(rank, via_polling=False)
                return super().allgather(obj)

        def _skewed_import(local_fd: int, htype) -> int:
            rank = _RANK.value
            import_calls[rank] += 1
            if delay_at == "import_skew" and rank == 1 and import_calls[rank] == 1:
                _apply_rank1_delay()
            return mocks.import_pipe_fd(local_fd, htype)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(transport, "_import_handle", _skewed_import)
            mp.setattr(mnnvl_mod.time, "monotonic", _monotonic)
            mp.setattr(mnnvl_mod.time, "sleep", _virtual_sleep)
            outcomes = _run_setup(
                9, [(0, 0)] * 3, list(partition.ranges), group_cls=_MpiRequestPollingGroup
            )
        try:
            assert delay_applied.is_set()
            assert virtual_now[0] >= jump_s
            if delay_at == "import_skew":
                assert import_calls[0] >= 2 and import_calls[2] >= 2, import_calls
            for rank, outcome in enumerate(outcomes):
                assert outcome.error is None, f"rank {rank}: {outcome.error!r}"
                views = outcome.result._transport.get_peer_views()
                for name, width in WEIGHTS.items():
                    for peer, (start, end) in enumerate(partition.ranges):
                        if peer != rank:
                            assert torch.equal(views[(peer, LAYER, name)], _rows(start, end, width))
        finally:
            for outcome in outcomes:
                if outcome.result is not None:
                    outcome.result.release()
        assert device.handles == device.va_ranges == device.mappings == {}
        assert mocks.open_owned_fds == set()

    # 1. >20 s (25 s) inter-weight import skew and 2. >40 s (45 s) asymmetric completion delay
    # over an MPI-style isend/irecv polling group (inheriting _Group's 20 s fixture deadline).
    _run_mpi_delay_case("import_skew", 25.0)
    _run_mpi_delay_case("completion_delay", 45.0)

    # Real StoreDwdpGroup (HashStore) late-peer timeout during weight B's socket rendezvous:
    # HashStore raises DistStoreError (not TimeoutError); timed-out ranks must roll back
    # directly without entering Phase 3 or pairing Phase 3 with the late peer's completion vote.
    mocks.exported_fds.clear()
    store_import_calls = Counter()
    timed_out_lock = threading.Lock()
    timed_out_ranks: set[int] = set()
    weight_b_rendezvous_ranks: set[int] = set()
    rank1_held_in_weight_a = threading.Event()
    early_peers_timed_out = threading.Event()
    post_timeout_allgathers: list[tuple[int, object]] = []

    class _ShortTimeoutStoreGroup(_Group):
        def __init__(self, store: HashStore, rank: int, size: int) -> None:
            StoreDwdpGroup.__init__(self, rank, size, "unused", timeout_s=20, store=store)
            self.log = []

        def allgather(self, obj: object) -> list[object]:
            rank = self.Get_rank()
            is_weight_b_rendezvous = (
                isinstance(obj, tuple)
                and len(obj) == 3
                and isinstance(obj[0], bytes)
                and store_import_calls[rank] >= 2
            )
            with timed_out_lock:
                if rank in timed_out_ranks:
                    post_timeout_allgathers.append((rank, obj))
                if is_weight_b_rendezvous:
                    weight_b_rendezvous_ranks.add(rank)
                    self._timeout = timedelta(seconds=0.3)
                elif rank == 1 and early_peers_timed_out.is_set():
                    self._timeout = timedelta(seconds=0.3)
            try:
                return super().allgather(obj)
            except BaseException:
                with timed_out_lock:
                    timed_out_ranks.add(rank)
                    if {0, 2}.issubset(timed_out_ranks & weight_b_rendezvous_ranks):
                        early_peers_timed_out.set()
                raise

    def _delayed_store_import(local_fd: int, htype) -> int:
        rank = _RANK.value
        store_import_calls[rank] += 1
        # Hold rank 1 during weight A's first import until ranks 0 & 2 time out in weight B's
        # real HashStore-backed rendezvous allgather.
        if rank == 1 and store_import_calls[rank] == 1:
            rank1_held_in_weight_a.set()
            assert early_peers_timed_out.wait(timeout=5.0)
        return mocks.import_pipe_fd(local_fd, htype)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(transport, "_import_handle", _delayed_store_import)
        timeout_outcomes = _run_setup(
            9, [(0, 0)] * 3, list(partition.ranges), group_cls=_ShortTimeoutStoreGroup
        )
    try:
        assert rank1_held_in_weight_a.is_set()
        assert {0, 2}.issubset(weight_b_rendezvous_ranks), weight_b_rendezvous_ranks
        assert store_import_calls[0] >= 2 and store_import_calls[2] >= 2, store_import_calls
        assert store_import_calls[1] >= 1, store_import_calls
        assert early_peers_timed_out.is_set()
        assert all(
            isinstance(o.error, torch.distributed.DistStoreError) for o in timeout_outcomes
        ), timeout_outcomes
        assert post_timeout_allgathers == [], post_timeout_allgathers
    finally:
        for outcome in timeout_outcomes:
            if outcome.result is not None:
                outcome.result.release()
    assert device.handles == device.va_ranges == device.mappings == {}
    assert mocks.open_owned_fds == set()


def test_transport_agreement_propagates_probe_cross_host_and_granularity_errors(
    device: _FakeDevice, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probe errors, cross-host POSIX groups, and granularity errors raise on every rank."""
    from tensorrt_llm._torch.distributed import mnnvl_memory as mnnvl_mod

    fabric_t = transport.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    posix_t = transport.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    partition = ExpertPartition.balanced(num_experts=6, dwdp_size=2)

    # 1. One-rank probe OOM raises collectively after transport agreement.
    def _oom_probe(device_id: int | None = None):
        if _RANK.value == 1:
            raise RuntimeError("CUDA_ERROR_OUT_OF_MEMORY")
        return fabric_t

    monkeypatch.setattr(transport, "peer_handle_type", _oom_probe)
    monkeypatch.setattr(mnnvl_mod, "peer_host_info", lambda: ("hostA", "bootA"), raising=False)
    outcomes = _run_setup(6, [(0, 0)] * 2, list(partition.ranges))
    assert all(type(outcome.error) is RuntimeError for outcome in outcomes)
    assert len({str(outcome.error) for outcome in outcomes}) == 1
    assert "OUT_OF_MEMORY" in str(outcomes[0].error)
    assert device.calls["create"] == 0
    assert device.handles == device.va_ranges == device.mappings == {}

    # 2. Cross-host group without fabric on all ranks raises collectively after transport agreement.
    monkeypatch.setattr(transport, "peer_handle_type", lambda device_id=None: posix_t)
    monkeypatch.setattr(
        mnnvl_mod,
        "peer_host_info",
        lambda: ("hostA", "bootA") if _RANK.value == 0 else ("hostB", "bootB"),
        raising=False,
    )
    outcomes = _run_setup(6, [(0, 0)] * 2, list(partition.ranges))
    assert all(type(outcome.error) is RuntimeError for outcome in outcomes)
    assert len({str(outcome.error) for outcome in outcomes}) == 1
    assert "multiple hosts" in str(outcomes[0].error)
    assert device.calls["create"] == 0
    assert device.handles == device.va_ranges == device.mappings == {}

    # 3. Local granularity failure on one rank propagates collectively in the handshake.
    monkeypatch.setattr(mnnvl_mod, "peer_host_info", lambda: ("hostA", "bootA"), raising=False)

    def _flaky_granularity(device_id: int, use_cache: bool = True, handle_type=None) -> int:
        if _RANK.value == 1:
            raise RuntimeError("CUDA_ERROR_INVALID_VALUE")
        return GRANULARITY

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dwdp_setup, "get_allocation_granularity", _flaky_granularity)
        outcomes = _run_setup(6, [(0, 0)] * 2, list(partition.ranges))
    assert all(type(outcome.error) is RuntimeError for outcome in outcomes)
    assert len({str(outcome.error) for outcome in outcomes}) == 1
    assert "CUDA_ERROR_INVALID_VALUE" in str(outcomes[0].error)
    assert device.calls["create"] == 0
    assert device.handles == device.va_ranges == device.mappings == {}

    # 4. Partial pre-agreed transport arguments (e.g. handle_type without all_pids/granularity)
    # must be rejected rather than bypassing host-locality agreement.
    with pytest.raises(ValueError, match="pre-agreed transport state"):
        transport.DWDPTransport.create(
            layer_weight_specs={},
            local_params={},
            comm=StoreDwdpGroup(0, 2, "unused", timeout_s=5, store=HashStore()),
            dwdp_rank=0,
            device_id=0,
            partition=partition,
            handle_type=posix_t,
        )

    # 5. Direct DWDPTransport.create() rejects unequal granularities before consuming weights
    # and succeeds when granularities match.
    def _run_direct_create(per_rank_gran: list[int]):
        store = HashStore()
        direct_outcomes: list[object] = [None, None]
        direct_params: list[dict[tuple[int, str], torch.Tensor]] = []
        for r in range(2):
            start, end = partition.range_of(r)
            direct_params.append({(LAYER, "w2_weight"): _rows(start, end, WEIGHTS["w2_weight"])})
        specs = {
            LAYER: {
                "w2_weight": dwdp_setup.WeightSpec(
                    num_experts=6,
                    chunk_shape=(3, WEIGHTS["w2_weight"]),
                    full_shape=(6, WEIGHTS["w2_weight"]),
                    dtype=torch.int32,
                )
            }
        }
        monkeypatch.setattr(transport, "peer_handle_type", lambda device_id=None: fabric_t)
        monkeypatch.setattr(
            transport,
            "get_allocation_granularity",
            lambda device_id, use_cache=True, handle_type=None: per_rank_gran[_RANK.value],
        )

        def _worker(rank: int) -> None:
            _RANK.value = rank
            comm = StoreDwdpGroup(rank, 2, "unused", timeout_s=5, store=store)
            try:
                direct_outcomes[rank] = transport.DWDPTransport.create(
                    layer_weight_specs=specs,
                    local_params=direct_params[rank],
                    comm=comm,
                    dwdp_rank=rank,
                    device_id=0,
                    partition=partition,
                )
            except Exception as exc:
                direct_outcomes[rank] = exc

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()
        return direct_outcomes, direct_params

    calls_before = device.calls["create"]
    unequal_outcomes, unequal_params = _run_direct_create([GRANULARITY, GRANULARITY * 2])
    assert all(
        isinstance(err, RuntimeError) and "unequal allocation granularities" in str(err)
        for err in unequal_outcomes
    ), unequal_outcomes
    assert device.calls["create"] == calls_before
    assert all(
        params[(LAYER, "w2_weight")].untyped_storage().nbytes() > 0 for params in unequal_params
    )

    equal_outcomes, _ = _run_direct_create([GRANULARITY, GRANULARITY])
    try:
        assert all(isinstance(res, transport.DWDPTransport) for res in equal_outcomes), (
            equal_outcomes
        )
    finally:
        for res in equal_outcomes:
            if isinstance(res, transport.DWDPTransport):
                res.release()
    assert device.handles == device.va_ranges == device.mappings == {}

    # 6. MPI-like communicator with isend/irecv and >20 s arrival skew between ranks must complete
    # setup_dwdp via blocking comm.allgather without calling isend/irecv or hitting a 20 s deadline.
    virtual_now = [0.0]
    rank0_waiting = threading.Event()

    class _MpiLikeDelayedGroup(_Group):
        def isend(self, *args, **kwargs):
            raise AssertionError("agree_on_transport must use blocking comm.allgather, not isend")

        def irecv(self, *args, **kwargs):
            raise AssertionError("agree_on_transport must use blocking comm.allgather, not irecv")

        def allgather(self, obj: object) -> list[object]:
            if isinstance(obj, dict) and obj.get("tag") == "transport":
                if self.Get_rank() == 0:
                    rank0_waiting.set()
                else:
                    assert rank0_waiting.wait(timeout=5)
                    virtual_now[0] += 25.0
            return super().allgather(obj)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(transport, "peer_handle_type", lambda device_id=None: fabric_t)
        mp.setattr(
            dwdp_setup,
            "get_allocation_granularity",
            lambda device_id, use_cache=True, handle_type=None: GRANULARITY,
        )
        mp.setattr(
            transport,
            "get_allocation_granularity",
            lambda device_id, use_cache=True, handle_type=None: GRANULARITY,
        )
        mp.setattr(mnnvl_mod.time, "monotonic", lambda: virtual_now[0])
        delayed_outcomes = _run_setup(
            6, [(0, 0)] * 2, list(partition.ranges), group_cls=_MpiLikeDelayedGroup
        )
    try:
        assert all(o.error is None for o in delayed_outcomes), delayed_outcomes
        assert virtual_now[0] == 25.0
    finally:
        for o in delayed_outcomes:
            if o.result is not None:
                o.result.release()
    assert device.handles == device.va_ranges == device.mappings == {}

    # 7. A peer sending a non-transport payload raises the same-tree RuntimeError, not TypeError.
    class _OldTreePeerComm:
        def allgather(self, obj: object) -> list[object]:
            return [obj, (1, 6, ((0, 3), (3, 6)), "balanced", GRANULARITY, ())]

    with pytest.raises(RuntimeError, match="same TensorRT-LLM tree"):
        transport.agree_on_transport(_OldTreePeerComm(), device_id=0)

    # 8. Separate PID namespaces on POSIX reject collectively before Phase 1 consumes weights.
    real_stat = mnnvl_mod.os.stat
    for bad_pid_ns in ((2001, 2002), (None, None)):

        def _fake_pid_ns_stat(path, *args, _pair=bad_pid_ns, **kwargs):
            if path == "/proc/self/ns/pid":
                ns = _pair[_RANK.value]
                if ns is None:
                    raise OSError("pid namespace unreadable")
                return SimpleNamespace(st_ino=ns)
            return real_stat(path, *args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(transport, "peer_handle_type", lambda device_id=None: posix_t)
            mp.setattr(mnnvl_mod.os, "stat", _fake_pid_ns_stat)
            calls_before = device.calls["create"]
            pidns_outcomes = _run_setup(6, [(0, 0)] * 2, list(partition.ranges))
        try:
            assert all(
                isinstance(o.error, RuntimeError) and "same PID namespace" in str(o.error)
                for o in pidns_outcomes
            ), (bad_pid_ns, pidns_outcomes)
            assert device.calls["create"] == calls_before
            for o in pidns_outcomes:
                mlp = o.model.layers[LAYER].mlp
                for name in WEIGHTS:
                    assert getattr(mlp, name).untyped_storage().nbytes() > 0
        finally:
            for o in pidns_outcomes:
                if o.result is not None:
                    o.result.release()
        assert device.handles == device.va_ranges == device.mappings == {}
