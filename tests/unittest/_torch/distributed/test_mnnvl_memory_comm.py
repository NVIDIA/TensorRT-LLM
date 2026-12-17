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
"""Communicator selection for MnnvlMemory (the MoE / MNNVL workspace allocator).

Sibling of test_mnnvl_workspace_comm.py, which pins the same dispatch for the
AllReduce workspace in _torch/distributed/ops.py. _mnnvl_utils.py used
mpi_comm().Split() unconditionally, so under Ray -- where workers are not
launched by mpirun and each process is its own MPI singleton -- Get_size()
returned 1 while the MoE workspace was sized and indexed with moe_ep_size. The
strided workspace tensor then had one segment instead of ep_size, and
FusedMoeWorkspace::initializeLocalWorkspace memset past the end of the
allocation: CUDA_ERROR_ILLEGAL_ADDRESS, a poisoned CUDA context, and an
apparently unrelated illegal-access failure at the next CUDA call.

These tests need neither GPUs nor a multi-rank job.
"""

from collections.abc import Iterator

import pytest
import torch

from tensorrt_llm._torch.distributed import mnnvl_memory as _mnnvl_utils
from tensorrt_llm._torch.distributed.mnnvl_memory import (
    HelixCpMnnvlMemory,
    MnnvlMemory,
    ProcessGroupComm,
)
from tensorrt_llm._torch.models.modeling_utils import MetaInitException, MetaInitMode


class _FakeProcessGroup:
    """Stands in for c10d.ProcessGroup; identity is all the dispatch needs."""

    def __init__(self, name: str = "pg") -> None:
        self.name = name


class _VirtualClock:
    """Deterministic virtual clock that fails fast if polling exceeds ``max_budget``."""

    def __init__(self, *, step: float, max_budget: float) -> None:
        self.now = 0.0
        self._step = step
        self._max_budget = max_budget

    def monotonic(self) -> float:
        return self.now

    def sleep(self, _dt: float) -> None:
        self.now += self._step
        if self.now > self._max_budget:
            raise AssertionError(
                f"Polling exceeded virtual deadline budget {self._max_budget}s (now={self.now}s)"
            )


class _VirtualMpiRequest:
    """Minimal MPI request double driven by ``_VirtualClock``."""

    def __init__(
        self,
        clock: _VirtualClock,
        ready_at: float | None = None,
        value: object = None,
        cancelled_log: list[bool] | None = None,
    ) -> None:
        self._clock = clock
        self._ready_at = ready_at
        self._value = value
        self._cancelled_log = cancelled_log
        self.cancelled = False

    def configure(self, ready_at: float | None, value: object = None) -> None:
        self._ready_at = ready_at
        self._value = value

    def test(self) -> tuple[bool, object]:
        if self.cancelled:
            return (True, None)
        if self._ready_at is not None and self._clock.now >= self._ready_at:
            return (True, self._value)
        return (False, None)

    def Cancel(self) -> None:
        self.cancelled = True
        if self._cancelled_log is not None:
            self._cancelled_log.append(True)

    def Free(self) -> None:
        pass


def _run_scm_pipe_exchange_rank(
    store_path: str,
    rank: int,
    peer_pids: list[int],
    send_payload: bytes,
    expect_payload: bytes,
) -> None:
    """Run one rank of a two-process pipe-FD SCM_RIGHTS exchange with guaranteed FD cleanup."""
    import os

    from torch.distributed import FileStore

    from tensorrt_llm._torch.modules.dwdp.rendezvous import StoreDwdpGroup

    store = FileStore(store_path, 2)
    comm = StoreDwdpGroup(rank, 2, "unused", timeout_s=10, store=store)
    r_fd, w_fd = os.pipe()
    try:
        try:
            os.write(w_fd, send_payload)
        finally:
            os.close(w_fd)
        received_fds: list[int] = []
        try:
            received_fds = _mnnvl_utils.exchange_posix_fd_via_scm_rights(comm, r_fd, peer_pids)
            peer = 1 - rank
            assert received_fds[rank] == -1 and received_fds[peer] >= 0
            assert not os.get_inheritable(received_fds[peer])
            assert os.read(received_fds[peer], 32) == expect_payload
        finally:
            for fd in received_fds:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
    finally:
        os.close(r_fd)


class _FakeMapping:
    """Just enough of Mapping for the communicator helpers."""

    def __init__(self, tp_group_pg=None, cp_group_pg=None) -> None:
        self.world_size = 4
        self.pp_size = 1
        self.tp_size = 4
        self.tp_rank = 1
        self.pp_rank = 0
        self.cp_size = 1
        self.cp_rank = 0
        self.moe_tp_size = 1
        self.moe_tp_rank = 0
        self.moe_ep_size = 1
        self.moe_cluster_size = 1
        self.tp_group_pg = tp_group_pg
        self.cp_group_pg = cp_group_pg


@pytest.fixture(autouse=True)
def _reset_cached_comms() -> Iterator[None]:
    """get_comm() memoizes comm + layout signature; keep tests independent."""
    for cls in (MnnvlMemory, HelixCpMnnvlMemory):
        cls.comm = None
        cls.comm_signature = None
    yield
    for cls in (MnnvlMemory, HelixCpMnnvlMemory):
        cls.comm = None
        cls.comm_signature = None


@pytest.fixture
def ray_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_mnnvl_utils, "mpi_disabled", lambda: True)


@pytest.fixture
def mpi_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_mnnvl_utils, "mpi_disabled", lambda: False)


def _forbid_mpi(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_mpi() -> None:
        pytest.fail("mpi_comm() must not be used when MPI is disabled")

    monkeypatch.setattr(_mnnvl_utils, "mpi_comm", _no_mpi)


def test_get_comm_uses_tp_process_group_under_ray(
    ray_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_mpi(monkeypatch)
    pg = _FakeProcessGroup("tp")

    comm = MnnvlMemory.get_comm(_FakeMapping(tp_group_pg=pg))

    assert isinstance(comm, ProcessGroupComm)
    assert comm._pg is pg


def test_helix_cp_get_comm_uses_cp_process_group_under_ray(
    ray_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_mpi(monkeypatch)
    pg = _FakeProcessGroup("cp")

    comm = HelixCpMnnvlMemory.get_comm(_FakeMapping(cp_group_pg=pg))

    assert isinstance(comm, ProcessGroupComm)
    assert comm._pg is pg


def test_get_comm_rejects_missing_process_group(
    ray_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_mpi(monkeypatch)
    with pytest.raises(ValueError, match="ProcessGroup not initialised"):
        MnnvlMemory.get_comm(_FakeMapping(tp_group_pg=None))


def test_get_comm_still_splits_mpi_comm_under_mpi(
    mpi_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The MPI path must be untouched: same split key and ordering as before."""
    recorded = {}

    class _FakeMpiComm:
        def Split(self, color, key):
            recorded["color"] = color
            recorded["key"] = key
            return "mpi-split-comm"

    monkeypatch.setattr(_mnnvl_utils, "mpi_comm", lambda: _FakeMpiComm())

    mapping = _FakeMapping()
    comm = MnnvlMemory.get_comm(mapping)

    assert comm == "mpi-split-comm"
    # (pp_rank * cp_size + cp_rank) * moe_tp_size + moe_tp_rank, keyed by tp_rank
    assert recorded["color"] == 0
    assert recorded["key"] == mapping.tp_rank


def test_get_comm_is_cached(ray_mode: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_mpi(monkeypatch)
    mapping = _FakeMapping(tp_group_pg=_FakeProcessGroup())

    first = MnnvlMemory.get_comm(mapping)
    second = MnnvlMemory.get_comm(mapping)

    assert first is second

    # A different parallel layout must invalidate the cache and rebuild the
    # communicator around the new ProcessGroup (get_comm's signature check).
    changed_mapping = _FakeMapping(tp_group_pg=_FakeProcessGroup("changed"))
    changed_mapping.moe_cluster_size = 2
    rebuilt = MnnvlMemory.get_comm(changed_mapping)

    assert rebuilt is not first
    assert isinstance(rebuilt, ProcessGroupComm)
    assert rebuilt._pg is changed_mapping.tp_group_pg


def test_process_group_comm_delegates_size_and_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pg = _FakeProcessGroup()
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: 4 if group is pg else -1
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 2 if group is pg else -1)

    comm = ProcessGroupComm(pg)

    assert comm.Get_size() == 4
    assert comm.Get_rank() == 2


def test_process_group_comm_allgather_returns_one_entry_per_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pg = _FakeProcessGroup()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 3)

    def _fake_all_gather_object(out_list, obj, group=None):
        assert group is pg
        for i in range(len(out_list)):
            out_list[i] = (i, obj)

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_object)

    assert ProcessGroupComm(pg).allgather("handle") == [
        (0, "handle"),
        (1, "handle"),
        (2, "handle"),
    ]


def test_process_group_comm_allgather_survives_meta_init_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The regression this adapter exists for.

    MNNVL workspaces are built while the model is under MetaInitMode, which
    redirects aten.empty to the meta device and then rejects any non-random-init
    op that touches a meta tensor. all_gather_object materializes a real byte
    tensor and calls aten.set_.source_Storage on it, so without popping the
    dispatch modes the handle exchange dies with
    "Meta tensor used in unsupported function".
    """
    pg = _FakeProcessGroup()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

    def _all_gather_object_like_torch(out_list, obj, group=None):
        # Mirror _object_to_tensor: allocate, then set_ from a storage. Under an
        # active MetaInitMode the allocation becomes meta and set_ raises.
        buf = torch.empty(8, dtype=torch.uint8)
        buf.set_(torch.empty(8, dtype=torch.uint8).untyped_storage())
        for i in range(len(out_list)):
            out_list[i] = obj

    monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_object_like_torch)

    comm = ProcessGroupComm(pg)

    # Sanity: the same call pattern really is rejected when modes stay active.
    with MetaInitMode():
        with pytest.raises(MetaInitException):
            buf = torch.empty(8, dtype=torch.uint8)
            buf.set_(torch.empty(8, dtype=torch.uint8).untyped_storage())

    with MetaInitMode():
        assert comm.allgather("handle") == ["handle", "handle"]


def test_process_group_comm_barrier_uses_cpu_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Barrier must go straight to the CPU backend.

    The public ProcessGroup.barrier() is a c10d operator, so MetaInitMode
    intercepts it before it reaches Gloo; ops.py::_mnnvl_workspace_all_succeeded
    takes the same shortcut.
    """
    waited = []

    class _Work:
        def wait(self):
            waited.append(True)

    class _Backend:
        def barrier(self):
            return _Work()

    class _Pg:
        def __init__(self):
            self.requested_devices = []

        def _get_backend(self, device):
            self.requested_devices.append(device)
            return _Backend()

    pg = _Pg()
    ProcessGroupComm(pg).barrier()

    assert pg.requested_devices == [torch.device("cpu")]
    assert waited == [True]


@pytest.fixture
def _clear_fabric_handle_cache() -> Iterator[None]:
    from tensorrt_llm._torch.modules.dwdp import vmm as dwdp_vmm

    if hasattr(MnnvlMemory, "_supports_fabric_handle"):
        MnnvlMemory._supports_fabric_handle.cache_clear()
    dwdp_vmm._get_allocation_granularity_cached.cache_clear()
    yield
    if hasattr(MnnvlMemory, "_supports_fabric_handle"):
        MnnvlMemory._supports_fabric_handle.cache_clear()
    dwdp_vmm._get_allocation_granularity_cached.cache_clear()


def _mock_fabric_cuda(
    monkeypatch: pytest.MonkeyPatch,
    *,
    attr_fn=None,
    create_fn=None,
    export_fn=None,
    import_fn=None,
    release_fn=None,
    granularity_fn=None,
) -> None:
    from types import SimpleNamespace

    cuda = _mnnvl_utils.cuda
    monkeypatch.setattr(cuda, "cuInit", lambda flags: (cuda.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(cuda, "cuDeviceGet", lambda ordinal: (cuda.CUresult.CUDA_SUCCESS, ordinal))
    monkeypatch.setattr(
        cuda,
        "cuDeviceGetAttribute",
        attr_fn or (lambda attr, dev: (cuda.CUresult.CUDA_SUCCESS, 1)),
    )
    monkeypatch.setattr(
        cuda,
        "cuMemGetAllocationGranularity",
        granularity_fn or (lambda prop, option: (cuda.CUresult.CUDA_SUCCESS, 2 * 1024 * 1024)),
    )
    monkeypatch.setattr(
        cuda,
        "cuMemCreate",
        create_fn or (lambda size, prop, flags=0: (cuda.CUresult.CUDA_SUCCESS, 101)),
    )
    monkeypatch.setattr(
        cuda,
        "cuMemExportToShareableHandle",
        export_fn
        or (
            lambda handle, htype, flags: (
                cuda.CUresult.CUDA_SUCCESS,
                SimpleNamespace(data=b"fab"),
            )
        ),
    )
    monkeypatch.setattr(
        cuda,
        "cuMemImportFromShareableHandle",
        import_fn or (lambda data, htype: (cuda.CUresult.CUDA_SUCCESS, 202)),
    )
    monkeypatch.setattr(
        cuda,
        "cuMemRelease",
        release_fn or (lambda handle: (cuda.CUresult.CUDA_SUCCESS,)),
    )


def _make_prop(dev_id: int, *, use_fabric: bool):
    cuda = _mnnvl_utils.cuda
    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = dev_id
    prop.requestedHandleTypes = (
        cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        if use_fabric
        else cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    )
    return prop


@pytest.mark.cpu_only
def test_get_allocation_prop_aarch64_falls_back_to_posix_when_fabric_unsupported(
    monkeypatch: pytest.MonkeyPatch,
    _clear_fabric_handle_cache: None,
) -> None:
    from tensorrt_llm._torch.modules.dwdp import vmm as dwdp_vmm

    cuda = _mnnvl_utils.cuda
    create_calls = []
    monkeypatch.setattr(_mnnvl_utils.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(dwdp_vmm.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    _mock_fabric_cuda(
        monkeypatch,
        attr_fn=lambda attr, dev: (cuda.CUresult.CUDA_SUCCESS, 0),
        create_fn=lambda *args, **kwargs: create_calls.append(args),
    )

    posix_t = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    assert MnnvlMemory.get_allocation_prop(0).requestedHandleTypes == posix_t
    assert create_calls == []
    assert dwdp_vmm.peer_handle_type() == posix_t


@pytest.mark.cpu_only
def test_get_allocation_prop_aarch64_uses_fabric_when_probe_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    _clear_fabric_handle_cache: None,
) -> None:
    from tensorrt_llm._torch.modules.dwdp import vmm as dwdp_vmm

    cuda = _mnnvl_utils.cuda
    created: set[int] = set()
    released: set[int] = set()
    monkeypatch.setattr(_mnnvl_utils.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(dwdp_vmm.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    _mock_fabric_cuda(
        monkeypatch,
        create_fn=lambda size, prop, flags=0: created.add(101) or (cuda.CUresult.CUDA_SUCCESS, 101),
        import_fn=lambda data, htype: created.add(202) or (cuda.CUresult.CUDA_SUCCESS, 202),
        release_fn=lambda handle: released.add(handle) or (cuda.CUresult.CUDA_SUCCESS,),
    )

    fabric_t = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    assert MnnvlMemory.get_allocation_prop(0).requestedHandleTypes == fabric_t
    assert released == created
    assert dwdp_vmm.peer_handle_type() == fabric_t


@pytest.mark.cpu_only
@pytest.mark.parametrize("failing_stage", ["export", "import"])
def test_get_allocation_prop_aarch64_falls_back_when_fabric_op_not_permitted(
    monkeypatch: pytest.MonkeyPatch,
    _clear_fabric_handle_cache: None,
    failing_stage: str,
) -> None:
    cuda = _mnnvl_utils.cuda
    created: set[int] = set()
    released: set[int] = set()
    monkeypatch.setattr(_mnnvl_utils.platform, "machine", lambda: "aarch64")
    _mock_fabric_cuda(
        monkeypatch,
        create_fn=lambda size, prop, flags=0: created.add(303) or (cuda.CUresult.CUDA_SUCCESS, 303),
        export_fn=(
            (lambda handle, htype, flags: (cuda.CUresult.CUDA_ERROR_NOT_PERMITTED, None))
            if failing_stage == "export"
            else None
        ),
        import_fn=(
            (lambda data, htype: (cuda.CUresult.CUDA_ERROR_NOT_PERMITTED, None))
            if failing_stage == "import"
            else None
        ),
        release_fn=lambda handle: released.add(handle) or (cuda.CUresult.CUDA_SUCCESS,),
    )

    posix_t = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    assert MnnvlMemory.get_allocation_prop(0).requestedHandleTypes == posix_t
    assert released == created


@pytest.mark.cpu_only
@pytest.mark.parametrize("oom_stage", ["attr", "create"])
def test_get_allocation_prop_aarch64_does_not_cache_driver_oom(
    monkeypatch: pytest.MonkeyPatch,
    _clear_fabric_handle_cache: None,
    oom_stage: str,
) -> None:
    cuda = _mnnvl_utils.cuda
    calls: list[int] = []

    def _flaky_attr(attr, dev_id: int):
        calls.append(dev_id)
        if oom_stage == "attr" and len(calls) == 1:
            return (cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY, 0)
        return (cuda.CUresult.CUDA_SUCCESS, 1)

    def _flaky_create(size, prop, flags=0):
        if oom_stage == "create" and len(calls) == 1:
            return (cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY, None)
        return (cuda.CUresult.CUDA_SUCCESS, 505)

    monkeypatch.setattr(_mnnvl_utils.platform, "machine", lambda: "aarch64")
    _mock_fabric_cuda(monkeypatch, attr_fn=_flaky_attr, create_fn=_flaky_create)

    with pytest.raises(RuntimeError):
        MnnvlMemory.get_allocation_prop(0)

    prop = MnnvlMemory.get_allocation_prop(0)
    assert prop.requestedHandleTypes == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    assert calls == [0, 0]


@pytest.mark.cpu_only
def test_get_allocation_prop_x86_uses_posix_without_fabric_probe(
    monkeypatch: pytest.MonkeyPatch,
    _clear_fabric_handle_cache: None,
) -> None:
    cuda = _mnnvl_utils.cuda
    probe_calls: list[int] = []
    monkeypatch.setattr(_mnnvl_utils.platform, "machine", lambda: "x86_64")
    _mock_fabric_cuda(
        monkeypatch,
        attr_fn=lambda attr, dev_id: probe_calls.append(dev_id) or (cuda.CUresult.CUDA_SUCCESS, 1),
    )

    posix_t = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    assert MnnvlMemory.get_allocation_prop(0).requestedHandleTypes == posix_t
    assert probe_calls == []


@pytest.mark.cpu_only
def test_dwdp_vmm_probes_requested_device_and_skips_probe_for_local_handle(
    monkeypatch: pytest.MonkeyPatch,
    _clear_fabric_handle_cache: None,
) -> None:
    from tensorrt_llm._torch.modules.dwdp import vmm as dwdp_vmm

    cuda = _mnnvl_utils.cuda
    fabric_t = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    posix_t = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    created_props = []

    monkeypatch.setattr(_mnnvl_utils.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(dwdp_vmm.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # Device 0 (current) supports fabric, device 1 does not -> requesting device 1 must pick POSIX.
    _mock_fabric_cuda(
        monkeypatch,
        attr_fn=lambda attr, dev_id: (cuda.CUresult.CUDA_SUCCESS, 1 if dev_id == 0 else 0),
        create_fn=lambda size, prop, flags=0: created_props.append(
            (size, prop.location.id, prop.requestedHandleTypes)
        )
        or (cuda.CUresult.CUDA_SUCCESS, 707),
        granularity_fn=lambda prop, option: (
            (cuda.CUresult.CUDA_ERROR_NOT_SUPPORTED, 0)
            if prop.requestedHandleTypes == fabric_t
            else (cuda.CUresult.CUDA_SUCCESS, 4096)
        ),
    )
    assert dwdp_vmm.get_allocation_prop(1, fabric_only=False).requestedHandleTypes == posix_t
    assert dwdp_vmm.get_allocation_granularity(1, use_cache=False, handle_type=posix_t) == 4096

    # VA-only reservation must not call cuMemCreate even if physical FABRIC allocation OOMs.
    _mock_fabric_cuda(
        monkeypatch,
        create_fn=lambda *args, **kwargs: (cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY, None),
        granularity_fn=lambda prop, option: (cuda.CUresult.CUDA_SUCCESS, 4096),
    )
    monkeypatch.setattr(dwdp_vmm, "reserve_va", lambda size, align: 0x20000)
    monkeypatch.setattr(dwdp_vmm, "free_va", lambda va, size: None)
    dwdp_vmm._get_allocation_granularity_cached.cache_clear()
    region = dwdp_vmm.VARegion(4096, 0)
    assert region.va == 0x20000
    region.release()

    # Reverse: device 0 (current) lacks fabric, device 1 supports fabric -> device 1 picks FABRIC.
    MnnvlMemory._supports_fabric_handle.cache_clear()
    _mock_fabric_cuda(
        monkeypatch,
        attr_fn=lambda attr, dev_id: (cuda.CUresult.CUDA_SUCCESS, 1 if dev_id == 1 else 0),
        create_fn=lambda size, prop, flags=0: created_props.append(
            (size, prop.location.id, prop.requestedHandleTypes)
        )
        or (cuda.CUresult.CUDA_SUCCESS, 707),
    )
    assert dwdp_vmm.get_allocation_prop(1, fabric_only=False).requestedHandleTypes == fabric_t

    # Local-only handles must build HANDLE_TYPE_NONE directly without probing peer fabric handles.
    created_props.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            dwdp_vmm,
            "peer_handle_type",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("must not probe peer handle")
            ),
        )
        assert dwdp_vmm.create_local_handle(4096, 1) == 707
        assert created_props == [(4096, 1, cuda.CUmemAllocationHandleType(0))]

    # Paired VMMHandle + VARegion must align both physical allocation and VA to POSIX granularity
    # (e.g. FABRIC=4096, POSIX=8192) and VARegion must work even if FABRIC granularity is denied.
    from tensorrt_llm._torch.modules.dwdp import page_pool as dwdp_page_pool

    with pytest.MonkeyPatch.context() as mp:
        MnnvlMemory._supports_fabric_handle.cache_clear()
        dwdp_vmm._get_allocation_granularity_cached.cache_clear()
        vmm_created: list[tuple[int, object]] = []
        reserved_aligns: list[int] = []
        mapped_calls: list[tuple[int, int, int]] = []

        def _strict_posix_create(size, prop, flags=0):
            vmm_created.append((size, prop.requestedHandleTypes))
            if prop.requestedHandleTypes == posix_t and size % 8192 != 0:
                return (cuda.CUresult.CUDA_ERROR_INVALID_VALUE, None)
            return (cuda.CUresult.CUDA_SUCCESS, 808)

        _mock_fabric_cuda(
            mp,
            attr_fn=lambda attr, dev_id: (cuda.CUresult.CUDA_SUCCESS, 1),
            export_fn=lambda h, ht, f: (cuda.CUresult.CUDA_ERROR_NOT_PERMITTED, None),
            granularity_fn=lambda prop, option: (
                cuda.CUresult.CUDA_SUCCESS,
                4096 if prop.requestedHandleTypes == fabric_t else 8192,
            ),
            create_fn=_strict_posix_create,
        )
        mp.setattr(
            dwdp_vmm,
            "reserve_va",
            lambda size, align: reserved_aligns.append(align)
            or (0x40000 + (0 if align >= 8192 else 4096)),
        )
        mp.setattr(dwdp_vmm, "free_va", lambda va, size: None)
        mp.setattr(
            dwdp_vmm,
            "map_handle",
            lambda va, size, handle, offset=0: (
                (_ for _ in ()).throw(RuntimeError("CUDA_ERROR_INVALID_VALUE"))
                if va % 8192 != 0
                else mapped_calls.append((va, size, handle))
            ),
        )
        mp.setattr(dwdp_vmm, "set_access", lambda va, size, dev: None)
        mp.setattr(dwdp_vmm, "unmap_va", lambda va, size: None)
        vmm_handle = dwdp_vmm.VMMHandle(4096, 0)
        va_region = dwdp_vmm.VARegion(4 * vmm_handle.size, 0)
        try:
            assert vmm_handle.size == 8192
            assert (8192, posix_t) in vmm_created
            assert reserved_aligns == [8192]
            va_region.map(0, vmm_handle.size, vmm_handle.handle)
            assert mapped_calls == [(0x40000, 8192, 808)]
        finally:
            va_region.release()
            vmm_handle.release()
            dwdp_vmm._get_allocation_granularity_cached.cache_clear()

        # VARegion succeeds without cuMemCreate even when FABRIC granularity query is unsupported.
        _mock_fabric_cuda(
            mp,
            create_fn=lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("VARegion must not call cuMemCreate")
            ),
            granularity_fn=lambda prop, option: (
                (cuda.CUresult.CUDA_ERROR_NOT_SUPPORTED, 0)
                if prop.requestedHandleTypes == fabric_t
                else (cuda.CUresult.CUDA_SUCCESS, 8192)
            ),
        )
        reserved_aligns.clear()
        va_only = dwdp_vmm.VARegion(4096, 0)
        try:
            assert reserved_aligns == [8192]
        finally:
            va_only.release()
            dwdp_vmm._get_allocation_granularity_cached.cache_clear()

        # Reverse pair: FABRIC=8192, POSIX=4096 -> VARegion must reserve with 8192 alignment.
        _mock_fabric_cuda(
            mp,
            granularity_fn=lambda prop, option: (
                cuda.CUresult.CUDA_SUCCESS,
                8192 if prop.requestedHandleTypes == fabric_t else 4096,
            ),
        )
        reserved_aligns.clear()
        va_fabric_larger = dwdp_vmm.VARegion(4096, 0)
        try:
            assert reserved_aligns == [8192]
        finally:
            va_fabric_larger.release()

        # PagePool.create uses local/default granularity (unaffected by larger POSIX
        # recommendations) and preserves page_size as the 3rd positional argument.
        _mock_fabric_cuda(
            mp,
            granularity_fn=lambda prop, option: (
                cuda.CUresult.CUDA_SUCCESS,
                8192 if prop.requestedHandleTypes == posix_t else 4096,
            ),
        )
        pool_sizes: list[int] = []
        mp.setattr(
            dwdp_page_pool,
            "create_local_handle",
            lambda size, dev: pool_sizes.append(size) or len(pool_sizes),
        )
        mp.setattr(dwdp_page_pool, "release_handle", lambda handle: None)
        for req_slot, req_page, exp_page in (
            ([4096], 4096, 4096),
            ([4096], None, 32768),
        ):
            pool_sizes.clear()
            pool = (
                dwdp_page_pool.PagePool.create(req_slot, 0)
                if req_page is None
                else dwdp_page_pool.PagePool.create(req_slot, 0, req_page)
            )
            try:
                assert pool.page_size == exp_page
                assert pool_sizes == [exp_page]
            finally:
                pool.release()
        dwdp_vmm._get_allocation_granularity_cached.cache_clear()


@pytest.mark.cpu_only
def test_open_and_checkpoint_restore_agree_collectively_and_preserve_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import threading
    from types import SimpleNamespace

    from torch.distributed import HashStore

    from tensorrt_llm._torch.modules.dwdp.rendezvous import StoreDwdpGroup

    cuda = _mnnvl_utils.cuda
    fabric_t = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    posix_t = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

    def _run_two_ranks(
        per_rank_prop,
        per_rank_host,
        *,
        exercise_restore: bool = False,
        interrupt_on_map_call: int | None = None,
        per_rank_granularity=None,
        alloc_size: int = 4096,
    ):
        store = HashStore()
        rank_local = threading.local()
        outcomes = [None, None]
        opened_mems: list[MnnvlMemory | None] = [None, None]
        created_types: list[list[object]] = [[], []]
        created_sizes: list[list[int]] = [[], []]
        queried_gran_types: list[list[object]] = [[], []]
        freed_vas: list[tuple[int, int]] = []
        map_calls: list[int] = [0, 0]

        def _get_prop(cls, dev_id):
            val = per_rank_prop[rank_local.rank]
            if isinstance(val, Exception):
                raise val
            return _make_prop(dev_id, use_fabric=(val == fabric_t))

        def _fake_create(size, prop, flags=0):
            created_types[rank_local.rank].append(prop.requestedHandleTypes)
            created_sizes[rank_local.rank].append(int(size))
            return (cuda.CUresult.CUDA_SUCCESS, 10 + rank_local.rank)

        def _fake_export(handle, htype, flags):
            if htype == fabric_t:
                return (cuda.CUresult.CUDA_SUCCESS, SimpleNamespace(data=b"fab"))
            return (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY))

        comms = [StoreDwdpGroup(rank, 2, "unused", timeout_s=5, store=store) for rank in range(2)]
        rank_classes = []
        for rank in range(2):

            def _get_gran(cls, dev_id, allocation_prop=None):
                queried_gran_types[rank_local.rank].append(
                    None if allocation_prop is None else allocation_prop.requestedHandleTypes
                )
                if isinstance(per_rank_granularity, dict):
                    key = None if allocation_prop is None else allocation_prop.requestedHandleTypes
                    return per_rank_granularity[key]
                if per_rank_granularity is not None:
                    val = per_rank_granularity[rank_local.rank]
                    if isinstance(val, Exception):
                        raise val
                    return val
                return 4096

            rank_cls = type(
                f"_IsolatedMnnvlRank{rank}",
                (MnnvlMemory,),
                {
                    "allocated_map": {},
                    "address_refcnt": {},
                    "current_start_address": 0,
                    "current_rank_stride": 0,
                    "current_mem_offset": 0,
                    "current_address_comm_size": 0,
                    "get_allocation_prop": classmethod(_get_prop),
                    "get_allocation_granularity": classmethod(_get_gran),
                    "new_mnnvl_memory_address": classmethod(
                        lambda cls, mapping, size: setattr(cls, "current_start_address", 4096)
                        or setattr(cls, "current_rank_stride", 8192)
                        or setattr(cls, "current_mem_offset", 0)
                        or setattr(cls, "current_address_comm_size", 2)
                    ),
                    "get_comm": classmethod(lambda cls, m: comms[m.rank]),
                    "close_mnnvl_memory": classmethod(lambda cls, ptr: None),
                },
            )
            rank_classes.append(rank_cls)

        monkeypatch.setattr(
            _mnnvl_utils, "peer_host_info", lambda: per_rank_host[rank_local.rank], raising=False
        )
        monkeypatch.setattr(MnnvlMemory, "initialize", staticmethod(lambda: None))
        monkeypatch.setattr(MnnvlMemory, "dev_id", 0)
        monkeypatch.setattr(MnnvlMemory, "get_allocation_prop", classmethod(_get_prop))
        monkeypatch.setattr(cuda, "cuCtxGetDevice", lambda: (cuda.CUresult.CUDA_SUCCESS, 0))
        monkeypatch.setattr(cuda, "cuMemCreate", _fake_create)
        monkeypatch.setattr(cuda, "cuMemExportToShareableHandle", _fake_export)
        monkeypatch.setattr(
            cuda,
            "cuMemImportFromShareableHandle",
            lambda data, htype: (cuda.CUresult.CUDA_SUCCESS, 200),
        )

        def _fake_map(*args):
            rank = rank_local.rank
            map_calls[rank] += 1
            if interrupt_on_map_call is not None and map_calls[rank] == interrupt_on_map_call:
                raise KeyboardInterrupt("cancelled during map")
            return (cuda.CUresult.CUDA_SUCCESS,)

        monkeypatch.setattr(cuda, "cuMemMap", _fake_map)
        monkeypatch.setattr(
            cuda,
            "cuMemAddressFree",
            lambda ptr, size: freed_vas.append((int(ptr), int(size)))
            or (cuda.CUresult.CUDA_SUCCESS,),
        )
        monkeypatch.setattr(cuda, "cuMemSetAccess", lambda *args: (cuda.CUresult.CUDA_SUCCESS,))
        monkeypatch.setattr(cuda, "cuMemUnmap", lambda *args: (cuda.CUresult.CUDA_SUCCESS,))
        monkeypatch.setattr(cuda, "cuMemRelease", lambda *args: (cuda.CUresult.CUDA_SUCCESS,))
        monkeypatch.setattr(
            _mnnvl_utils.ctypes,
            "CDLL",
            lambda *args, **kwargs: SimpleNamespace(
                syscall=lambda *a: os.open("/dev/null", os.O_RDONLY)
            ),
        )
        monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

        def _worker(rank: int) -> None:
            rank_local.rank = rank
            mapping = _FakeMapping()
            setattr(mapping, "rank", rank)
            try:
                mem = rank_classes[rank](mapping, alloc_size)
                opened_mems[rank] = mem
                if exercise_restore:
                    mem.checkpoint_prepare()
                    mem.checkpoint_restore(comms[rank])
            except BaseException as exc:
                outcomes[rank] = exc

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=25)
            assert not thread.is_alive(), f"worker thread still alive; outcomes={outcomes!r}"
        return (
            outcomes,
            created_types,
            created_sizes,
            rank_classes,
            freed_vas,
            opened_mems,
            queried_gran_types,
        )

    # 1. One-rank probe OOM raises collectively on both ranks.
    outcomes, _, _, _, _, _, _ = _run_two_ranks(
        [fabric_t, RuntimeError("CUDA_ERROR_OUT_OF_MEMORY")],
        [("hostA", "bootA"), ("hostA", "bootA")],
    )
    assert all(isinstance(err, RuntimeError) and "OUT_OF_MEMORY" in str(err) for err in outcomes)

    # 2. Mixed fabric/POSIX agrees on POSIX at open AND preserves POSIX through real restore.
    # Give FABRIC and POSIX distinct granularities so omitting allocation_prop would fail.
    outcomes, created_types, created_sizes, _, _, _, queried_gran_types = _run_two_ranks(
        [fabric_t, posix_t],
        [("hostA", "bootA"), ("hostA", "bootA")],
        exercise_restore=True,
        per_rank_granularity={fabric_t: 4096, posix_t: 8192},
    )
    assert outcomes == [None, None], outcomes
    assert created_types == [[posix_t, posix_t], [posix_t, posix_t]]
    assert queried_gran_types == [[posix_t], [posix_t]]
    assert created_sizes == [[8192, 8192], [8192, 8192]]

    # 3. Cross-host without fabric on all ranks raises collectively on both ranks.
    outcomes, _, _, _, _, _, _ = _run_two_ranks(
        [fabric_t, posix_t],
        [("hostA", "bootA"), ("hostB", "bootB")],
    )
    assert all(isinstance(err, RuntimeError) and "multiple hosts" in str(err) for err in outcomes)

    # 4. KeyboardInterrupt during open rolls back the newly reserved VA; during restore marks BROKEN.
    outcomes, _, _, rank_classes, freed_vas, _, _ = _run_two_ranks(
        [posix_t, posix_t],
        [("hostA", "bootA"), ("hostA", "bootA")],
        interrupt_on_map_call=1,
    )
    assert all(isinstance(err, KeyboardInterrupt) for err in outcomes), outcomes
    assert len(freed_vas) == 2
    assert all(rc.current_start_address == 0 and rc.allocated_map == {} for rc in rank_classes)

    outcomes, _, _, rank_classes, _, _, _ = _run_two_ranks(
        [posix_t, posix_t],
        [("hostA", "bootA"), ("hostA", "bootA")],
        exercise_restore=True,
        interrupt_on_map_call=3,
    )
    assert all(isinstance(err, KeyboardInterrupt) for err in outcomes), outcomes
    for rc in rank_classes:
        record = next(iter(rc.allocated_map.values()))
        assert record.state is _mnnvl_utils._MnnvlAllocationState.BROKEN
        assert record.pending_comm is None

    # 5. One-rank granularity query failure raises collectively on both ranks without hanging.
    outcomes, _, _, rank_classes, freed_vas, _, _ = _run_two_ranks(
        [posix_t, posix_t],
        [("hostA", "bootA"), ("hostA", "bootA")],
        per_rank_granularity=[4096, RuntimeError("CUDA_ERROR_INVALID_VALUE")],
    )
    assert all(
        isinstance(err, RuntimeError) and "CUDA_ERROR_INVALID_VALUE" in str(err) for err in outcomes
    ), outcomes
    assert freed_vas == []
    assert all(rc.current_start_address == 0 and rc.allocated_map == {} for rc in rank_classes)

    # 6. Different granularity recommendations (4096 vs 8192) agree on a common LCM aligned size
    # so both 8192-byte and 4096-byte requests produce identical 8192-byte peer handles.
    for req_size in (8192, 4096):
        outcomes, _, created_sizes, _, _, _, _ = _run_two_ranks(
            [posix_t, posix_t],
            [("hostA", "bootA"), ("hostA", "bootA")],
            per_rank_granularity=[4096, 8192],
            alloc_size=req_size,
        )
        assert outcomes == [None, None], (req_size, outcomes)
        assert created_sizes == [[8192], [8192]], (req_size, created_sizes)

    # 7. Socket rendezvous TimeoutError during checkpoint_restore must propagate directly
    # at the MPI request boundary without starting another collective and leave state BROKEN.
    import errno as errno_mod

    outcomes, _, _, rank_classes, _, opened_mems, _ = _run_two_ranks(
        [posix_t, posix_t],
        [("hostA", "bootA"), ("hostA", "bootA")],
    )
    assert outcomes == [None, None], outcomes
    restore_obj = opened_mems[0]
    assert restore_obj is not None
    restore_record = rank_classes[0].allocated_map[restore_obj.ptr]
    restore_obj.checkpoint_prepare()

    restore_clock = _VirtualClock(step=5.0, max_budget=25.0)
    orphans: list[object] = []

    class _RestoreTimeoutMpiComm:
        def __init__(self):
            self._pending_recv: _VirtualMpiRequest | None = None
            self.timed_out_collective_started = False
            self.started_after_timeout = False

        def Get_rank(self):
            return 0

        def Get_size(self):
            return 2

        def irecv(self, source, tag):
            if self.timed_out_collective_started:
                self.started_after_timeout = True
            req = _VirtualMpiRequest(restore_clock, ready_at=None, value=None)
            self._pending_recv = req
            return req

        def isend(self, value, dest, tag):
            req = self._pending_recv
            assert req is not None
            if isinstance(value, int):
                req.configure(0.0, 1)
            elif isinstance(value, dict):
                req.configure(0.0, {**value, "handle": 101})
            elif isinstance(value, tuple) and len(value) == 2:
                req.configure(0.0, value)
            elif isinstance(value, tuple) and len(value) == 3 and isinstance(value[0], bytes):
                self.timed_out_collective_started = True
                req.configure(None, None)
            else:
                req.configure(0.0, None)
            return _VirtualMpiRequest(restore_clock, ready_at=0.0, value=None)

    restore_comm = _RestoreTimeoutMpiComm()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_mnnvl_utils, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", orphans)
        mp.setattr(_mnnvl_utils, "peer_host_info", lambda: ("hostA", "bootA"), raising=False)
        mp.setattr(_mnnvl_utils.time, "monotonic", restore_clock.monotonic)
        mp.setattr(_mnnvl_utils.time, "sleep", restore_clock.sleep)
        mp.setattr(
            _mnnvl_utils.ctypes,
            "CDLL",
            lambda *args, **kwargs: SimpleNamespace(
                syscall=lambda num, *a: -1 if num == 438 else os.open("/dev/null", os.O_RDONLY)
            ),
        )
        mp.setattr(_mnnvl_utils.ctypes, "get_errno", lambda: errno_mod.EPERM)
        mp.setattr(
            cuda,
            "cuMemCreate",
            lambda size, prop, flags=0: (cuda.CUresult.CUDA_SUCCESS, 10),
        )
        mp.setattr(
            cuda,
            "cuMemExportToShareableHandle",
            lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
        )
        with pytest.raises(TimeoutError, match="socket rendezvous"):
            restore_obj.checkpoint_restore(restore_comm)
    assert restore_comm.timed_out_collective_started
    assert not restore_comm.started_after_timeout
    assert restore_record.state is _mnnvl_utils._MnnvlAllocationState.BROKEN
    assert orphans == []

    # 8. Conflicting nonempty boot IDs with a missing boot ID and matching hostnames must reject
    # POSIX selection, while agreeing nonempty boot IDs and non-conflicting fallback still succeed.
    real_os_stat = os.stat

    def _patch_pid_ns_stat(mp, ns_getter):
        def _fake_stat(path, *args, **kwargs):
            if path == "/proc/self/ns/pid":
                ns = ns_getter()
                if ns is None:
                    raise OSError("pid namespace unreadable")
                return SimpleNamespace(st_ino=ns)
            return real_os_stat(path, *args, **kwargs)

        mp.setattr(_mnnvl_utils.os, "stat", _fake_stat)

    def _run_three_rank_agreement(
        host_reports, is_fabric_reports, pid_ns_reports=(3001, 3001, 3001)
    ):
        store = HashStore()
        rl = threading.local()
        results: list[object] = [None, None, None]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(_mnnvl_utils, "peer_host_info", lambda: host_reports[rl.rank])
            _patch_pid_ns_stat(mp, lambda: pid_ns_reports[rl.rank])

            def _w(r: int) -> None:
                rl.rank = r
                comm = StoreDwdpGroup(r, 3, "unused", timeout_s=5, store=store)
                try:
                    results[r] = _mnnvl_utils.agree_on_peer_handle_type(
                        comm, lambda: is_fabric_reports[r], label="MNNVL"
                    )
                except Exception as exc:
                    results[r] = exc

            threads = [threading.Thread(target=_w, args=(r,), daemon=True) for r in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)
                assert not t.is_alive(), results
        return results

    conflict_res = _run_three_rank_agreement(
        [("worker", "boot-A"), ("worker", "boot-B"), ("worker", "")],
        [True, False, True],
    )
    assert all(isinstance(r, RuntimeError) and "multiple hosts" in str(r) for r in conflict_res), (
        conflict_res
    )

    agree_res = _run_three_rank_agreement(
        [("worker", "boot-A"), ("worker", "boot-A"), ("worker", "boot-A")],
        [True, False, True],
    )
    assert agree_res == [(False, [None, None, None])] * 3, agree_res

    fallback_res = _run_three_rank_agreement(
        [("worker", "boot-A"), ("worker", "boot-A"), ("worker", "")],
        [True, False, True],
    )
    assert fallback_res == [(False, [None, None, None])] * 3, fallback_res

    # 9. Separate or unreadable PID namespaces reject POSIX before pidfd_open on both open and
    # checkpoint_restore (replacement communicator).
    for bad_pid_ns in ((3001, 3002, 3001), (3001, None, 3001), (None, None, None)):
        pid_ns_res = _run_three_rank_agreement(
            [("worker", "boot-A")] * 3,
            [False, False, False],
            pid_ns_reports=bad_pid_ns,
        )
        assert all(
            isinstance(r, RuntimeError) and "same PID namespace" in str(r) for r in pid_ns_res
        ), (bad_pid_ns, pid_ns_res)

    outcomes, _, _, rank_classes, _, opened_mems, _ = _run_two_ranks(
        [posix_t, posix_t],
        [("hostA", "bootA"), ("hostA", "bootA")],
    )
    assert outcomes == [None, None], outcomes
    pid_restore_obj = opened_mems[0]
    assert pid_restore_obj is not None
    pid_restore_obj.checkpoint_prepare()
    pidfd_called = [False]

    class _CrossPidNsRestoreComm:
        def Get_rank(self):
            return 0

        def Get_size(self):
            return 2

        def allgather(self, value):
            if isinstance(value, int):
                return [0, 1]
            if isinstance(value, dict):
                return [value, {**value, "handle": 101, "pid": 1, "pid_ns": 999999}]
            return [value, value]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_mnnvl_utils, "peer_host_info", lambda: ("hostA", "bootA"))
        _patch_pid_ns_stat(mp, lambda: 111111)
        mp.setattr(
            _mnnvl_utils.ctypes,
            "CDLL",
            lambda *a, **kw: SimpleNamespace(
                syscall=lambda *sa: pidfd_called.__setitem__(0, True) or -1
            ),
        )
        mp.setattr(cuda, "cuMemCreate", lambda s, p, flags=0: (cuda.CUresult.CUDA_SUCCESS, 10))
        mp.setattr(
            cuda,
            "cuMemExportToShareableHandle",
            lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
        )
        with pytest.raises(RuntimeError, match="same PID namespace"):
            pid_restore_obj.checkpoint_restore(_CrossPidNsRestoreComm())
    assert not pidfd_called[0]


@pytest.mark.cpu_only
def test_checkpoint_allgather_cancels_pending_requests_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    orphaned_requests: list[object] = []
    monkeypatch.setattr(_mnnvl_utils, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", orphaned_requests)
    receive_request = SimpleNamespace(
        test=Mock(side_effect=[(False, None), (True, None)]),
        Cancel=Mock(),
        Free=Mock(),
    )
    send_request = SimpleNamespace(
        test=Mock(side_effect=[(False, None), (True, None)]),
        Cancel=Mock(),
        Free=Mock(),
    )
    comm = SimpleNamespace(
        Get_rank=lambda: 0,
        Get_size=lambda: 2,
        irecv=Mock(return_value=receive_request),
        isend=Mock(return_value=send_request),
    )
    monkeypatch.setattr(_mnnvl_utils, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 10.0)
    monkeypatch.setattr(
        _mnnvl_utils.time, "sleep", Mock(side_effect=KeyboardInterrupt("interrupted during poll"))
    )

    with pytest.raises(KeyboardInterrupt, match="interrupted during poll"):
        _mnnvl_utils._checkpoint_allgather(comm, None, operation="allocation geometry")

    receive_request.Cancel.assert_called_once_with()
    send_request.Cancel.assert_called_once_with()
    assert orphaned_requests == []


@pytest.mark.cpu_only
def test_create_and_map_handles_falls_back_to_scm_rights_on_pidfd_eperm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno
    import os
    import socket as socket_mod
    import threading
    from types import SimpleNamespace

    from torch.distributed import HashStore

    from tensorrt_llm._torch.modules.dwdp.rendezvous import StoreDwdpGroup

    cuda = _mnnvl_utils.cuda

    class _IsolatedMnnvl(MnnvlMemory):
        pass

    rank_local = threading.local()

    def _deny_syscall(num, *args):
        if num == 438:
            # Succeed on the first descriptor dup and return EPERM on the next so MnnvlMemory's
            # partial remote_fds cleanup before SCM_RIGHTS fallback is also exercised.
            calls = getattr(rank_local, "getfd_calls", 0)
            rank_local.getfd_calls = calls + 1
            if calls == 0:
                return os.open("/dev/null", os.O_RDONLY)
            return -1
        return os.open("/dev/null", os.O_RDONLY)

    monkeypatch.setattr(MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(cuda, "cuCtxGetDevice", lambda: (cuda.CUresult.CUDA_SUCCESS, 0))
    monkeypatch.setattr(
        cuda,
        "cuMemCreate",
        lambda size, prop, flags=0: (cuda.CUresult.CUDA_SUCCESS, 10 + rank_local.rank),
    )
    monkeypatch.setattr(cuda, "cuMemMap", lambda *args: (cuda.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(cuda, "cuMemUnmap", lambda *args: (cuda.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(cuda, "cuMemRelease", lambda *args: (cuda.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(cuda, "cuMemSetAccess", lambda *args: (cuda.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(
        _mnnvl_utils.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(syscall=_deny_syscall)
    )
    monkeypatch.setattr(_mnnvl_utils.ctypes, "get_errno", lambda: errno.EPERM)
    monkeypatch.setattr(_mnnvl_utils, "peer_host_info", lambda: ("hostA", "bootA"), raising=False)
    prop = _make_prop(0, use_fabric=False)
    monkeypatch.setattr(MnnvlMemory, "get_allocation_prop", classmethod(lambda cls, dev_id: prop))

    def _run_two_ranks(export_fn, import_fn, comm_factory=None, *, world_size: int = 2):
        store = HashStore()
        outcomes: list[object] = [None] * world_size
        monkeypatch.setattr(cuda, "cuMemExportToShareableHandle", export_fn)
        monkeypatch.setattr(cuda, "cuMemImportFromShareableHandle", import_fn)

        def _worker(rank: int) -> None:
            rank_local.rank = rank
            rank_local.getfd_calls = 0
            comm = (
                comm_factory(store, rank)
                if comm_factory is not None
                else StoreDwdpGroup(rank, world_size, "unused", timeout_s=5, store=store)
            )
            try:
                outcomes[rank] = _IsolatedMnnvl._create_and_map_handles(
                    comm, 4096, 0x10000, 0x4000, 0, use_fabric=False
                )
            except BaseException as exc:
                outcomes[rank] = exc

        threads = [
            threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(world_size)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=25)
            assert not thread.is_alive(), f"worker thread still alive; outcomes={outcomes!r}"
        return outcomes

    # 1. EPERM falls back to real SCM_RIGHTS with FD_CLOEXEC and leaves zero leaked FDs.
    fd_count_before = len(os.listdir("/proc/self/fd"))
    pipes = [os.pipe(), os.pipe()]
    os.write(pipes[0][1], b"rank0")
    os.write(pipes[1][1], b"rank1")
    os.close(pipes[0][1])
    os.close(pipes[1][1])
    imported_payloads: list[dict[int, bytes]] = [{}, {}]
    imported_inheritable: list[bool] = []

    def _fake_import(fd, htype):
        imported_inheritable.append(os.get_inheritable(int(fd)))
        data = os.read(int(fd), 16)
        imported_payloads[rank_local.rank][len(imported_payloads[rank_local.rank])] = data
        return (cuda.CUresult.CUDA_SUCCESS, 100 + int(fd))

    outcomes = _run_two_ranks(
        lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, pipes[rank_local.rank][0]),
        _fake_import,
    )
    assert all(isinstance(res, list) and len(res) == 2 for res in outcomes), outcomes
    assert imported_payloads[0] == {0: b"rank1"}
    assert imported_payloads[1] == {0: b"rank0"}
    assert imported_inheritable == [False, False]
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 2. Socket setup failure on rank 0 raises collectively on both ranks without leaking FDs.
    real_socket = socket_mod.socket

    def _flaky_socket(*args, **kwargs):
        if getattr(rank_local, "rank", None) == 0:
            raise OSError("socket creation failed")
        return real_socket(*args, **kwargs)

    monkeypatch.setattr(_mnnvl_utils.socket, "socket", _flaky_socket)
    try:
        outcomes = _run_two_ranks(
            lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
            lambda fd, t: (cuda.CUresult.CUDA_SUCCESS, 100),
        )
        assert all(
            isinstance(err, RuntimeError) and "socket creation failed" in str(err)
            for err in outcomes
        ), outcomes
        assert len(os.listdir("/proc/self/fd")) == fd_count_before
    finally:
        monkeypatch.setattr(_mnnvl_utils.socket, "socket", real_socket)

    # 3. Failed rendezvous allgather closes bound sockets with zero FD leak.
    class _FailingRendezvousComm(StoreDwdpGroup):
        def allgather(self, obj):
            if isinstance(obj, tuple) and len(obj) >= 2 and isinstance(obj[0], bytes):
                raise RuntimeError("rendezvous failed")
            return super().allgather(obj)

    outcomes = _run_two_ranks(
        lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
        lambda fd, t: (cuda.CUresult.CUDA_SUCCESS, 100),
        comm_factory=lambda s, r: _FailingRendezvousComm(r, 2, "unused", timeout_s=5, store=s),
    )
    assert all(
        isinstance(err, RuntimeError) and "rendezvous failed" in str(err) for err in outcomes
    ), outcomes
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 4. Recipient authentication via SO_PEERCRED rejects an impostor PID BEFORE transferring FDs.
    import subprocess
    import sys
    import uuid

    impostor_name = f"trtllm-impostor-{os.getpid()}-{uuid.uuid4().hex}"
    impostor_addr = b"\0" + impostor_name.encode("ascii")
    impostor_script = (
        "import array, socket, sys\n"
        "addr = b'\\0' + sys.argv[1].encode('ascii')\n"
        "s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)\n"
        "s.bind(addr)\n"
        "s.listen(4)\n"
        "print('READY', flush=True)\n"
        "s.settimeout(5)\n"
        "total_fds = 0\n"
        "for _ in range(2):\n"
        "    conn, _ = s.accept()\n"
        "    conn.settimeout(5)\n"
        "    msg, ancdata, _, _ = conn.recvmsg(16, socket.CMSG_SPACE(array.array('i').itemsize))\n"
        "    fds = array.array('i')\n"
        "    for lvl, typ, data in ancdata:\n"
        "        if lvl == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:\n"
        "            fds.frombytes(data[: len(data) - (len(data) % fds.itemsize)])\n"
        "    total_fds += len(fds)\n"
        "    conn.close()\n"
        "print(f'FDS={total_fds}', flush=True)\n"
        "s.close()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", impostor_script, impostor_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "READY"

        class _HijackedPeerComm(StoreDwdpGroup):
            def allgather(self, obj):
                res = super().allgather(obj)
                if isinstance(obj, tuple) and len(obj) >= 2 and isinstance(obj[0], bytes):
                    peer = 1 - self.Get_rank()
                    res = list(res)
                    res[peer] = (impostor_addr, None, *res[peer][2:])
                return res

        outcomes = _run_two_ranks(
            lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
            lambda fd, t: (cuda.CUresult.CUDA_SUCCESS, 100),
            comm_factory=lambda s, r: _HijackedPeerComm(r, 2, "unused", timeout_s=5, store=s),
        )
        out_line = proc.stdout.readline().strip()
        proc.wait(timeout=5)
        assert out_line == "FDS=0", f"impostor must receive 0 FDs, got {out_line!r}"
        assert all(
            isinstance(err, RuntimeError) and "Rejected unexpected Unix socket peer" in str(err)
            for err in outcomes
        ), outcomes
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 5. Cancellation (KeyboardInterrupt) at completion collective closes all received FDs.
    class _InterruptOnCompletionComm(StoreDwdpGroup):
        def allgather(self, obj):
            if obj is None:
                raise KeyboardInterrupt("cancelled during completion")
            return super().allgather(obj)

    interrupt_outcomes = _run_two_ranks(
        lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
        lambda fd, t: (cuda.CUresult.CUDA_SUCCESS, 100),
        comm_factory=lambda s, r: _InterruptOnCompletionComm(r, 2, "unused", timeout_s=5, store=s),
    )
    assert all(isinstance(err, KeyboardInterrupt) for err in interrupt_outcomes), interrupt_outcomes
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 6. Ranks in separate network namespaces (including known/known/None in a real 3-rank group)
    # fail fast collectively with an actionable error and leak zero FDs.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            _mnnvl_utils,
            "_net_namespace_id",
            lambda: (1001, 1002, None)[rank_local.rank],
            raising=False,
        )
        ns_outcomes = _run_two_ranks(
            lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
            lambda fd, t: (cuda.CUresult.CUDA_SUCCESS, 100),
            world_size=3,
        )
    assert all(
        isinstance(err, RuntimeError) and "same network namespace" in str(err)
        for err in ns_outcomes
    ), ns_outcomes
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 7. An unsolicited non-member connecting BEFORE rendezvous completes is queued first in the
    # listener backlog and must be ignored without failing the legitimate two-rank exchange.
    class _UnsolicitedConnectorComm(StoreDwdpGroup):
        def allgather(self, obj):
            if (
                isinstance(obj, tuple)
                and len(obj) >= 2
                and isinstance(obj[0], bytes)
                and self.Get_rank() == 0
            ):
                addr_name = obj[0][1:].decode("ascii")
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import socket, sys\n"
                        "s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)\n"
                        "s.connect(b'\\0' + sys.argv[1].encode('ascii'))\n"
                        "s.close()\n",
                        addr_name,
                    ],
                    check=True,
                    timeout=5,
                )
            return super().allgather(obj)

    unsolicited_outcomes = _run_two_ranks(
        lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
        lambda fd, t: (cuda.CUresult.CUDA_SUCCESS, 100),
        comm_factory=lambda s, r: _UnsolicitedConnectorComm(r, 2, "unused", timeout_s=5, store=s),
    )
    assert all(isinstance(res, list) and len(res) == 2 for res in unsolicited_outcomes), (
        unsolicited_outcomes
    )
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 8. SO_PEERCRED decodes unsigned uid_t (including >= 2**31) and compares against geteuid().
    import struct

    high_uid = 2**31
    packed_high_uid = struct.pack("iII", os.getpid(), high_uid, 0)

    class _HighUidSocketWrapper:
        def __init__(self, inner):
            self._inner = inner

        def getsockopt(self, level, optname, buflen=0):
            if level == socket_mod.SOL_SOCKET and optname == socket_mod.SO_PEERCRED:
                return packed_high_uid
            return self._inner.getsockopt(level, optname, buflen)

        def accept(self):
            conn, addr = self._inner.accept()
            return _HighUidSocketWrapper(conn), addr

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_mnnvl_utils.os, "getuid", lambda: 1000)
        mp.setattr(_mnnvl_utils.os, "geteuid", lambda: high_uid)
        mp.setattr(
            _mnnvl_utils.socket,
            "socket",
            lambda *a, **kw: _HighUidSocketWrapper(real_socket(*a, **kw)),
        )
        high_uid_outcomes = _run_two_ranks(
            lambda h, t, f: (cuda.CUresult.CUDA_SUCCESS, os.open("/dev/null", os.O_RDONLY)),
            lambda fd, t: (cuda.CUresult.CUDA_SUCCESS, 100),
        )
    assert all(isinstance(res, list) and len(res) == 2 for res in high_uid_outcomes), (
        high_uid_outcomes
    )
    assert _mnnvl_utils._PEERCRED_STRUCT.unpack(packed_high_uid) == (os.getpid(), high_uid, 0)
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 9. Virtual-clock MPI completion deadline covers remaining ring time so an early-failing
    # rank preserves its transfer error when a peer arrives at 20.5 s and still times out at 40 s.
    for peer_ready_at in (20.5, None):
        clock = _VirtualClock(step=0.5, max_budget=41.0)
        orphans: list[object] = []
        cancelled_reqs: list[bool] = []

        class _CompletionDeadlineComm:
            def __init__(self):
                self.step = 0

            def Get_rank(self):
                return 0

            def Get_size(self):
                return 2

            def irecv(self, source, tag):
                self.step += 1
                if self.step == 1:
                    return _VirtualMpiRequest(
                        clock,
                        0.0,
                        (b"\0trtllm-nonexistent-peer-" + uuid.uuid4().hex.encode(), None, 1001),
                    )
                return _VirtualMpiRequest(
                    clock,
                    peer_ready_at,
                    "TimeoutError: peer timed out in accept",
                    cancelled_log=cancelled_reqs,
                )

            def isend(self, value, dest, tag):
                return _VirtualMpiRequest(clock, 0.0, None)

        null_fd = os.open("/dev/null", os.O_RDONLY)
        try:
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(_mnnvl_utils, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", orphans)
                mp.setattr(_mnnvl_utils, "_net_namespace_id", lambda: 1001)
                mp.setattr(_mnnvl_utils.time, "monotonic", clock.monotonic)
                mp.setattr(_mnnvl_utils.time, "sleep", clock.sleep)
                if peer_ready_at is not None:
                    with pytest.raises(
                        RuntimeError, match=r"(?s)rank 0:.*rank 1: TimeoutError"
                    ) as ei:
                        _mnnvl_utils.exchange_posix_fd_via_scm_rights(
                            _CompletionDeadlineComm(), null_fd, [os.getpid(), os.getpid()]
                        )
                    assert 20.5 <= clock.now < 40.0, clock.now
                    assert "ConnectionRefusedError" in str(ei.value) or "OSError" in str(ei.value)
                else:
                    with pytest.raises(TimeoutError, match="POSIX FD socket completion"):
                        _mnnvl_utils.exchange_posix_fd_via_scm_rights(
                            _CompletionDeadlineComm(), null_fd, [os.getpid(), os.getpid()]
                        )
                    assert 40.0 <= clock.now <= 40.5, clock.now
                    assert cancelled_reqs == [True]
                assert orphans == []
        finally:
            os.close(null_fd)
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 10. Genuine two-process CPU pipe-FD exchange through exchange_posix_fd_via_scm_rights
    # with distinct OS PIDs and real kernel SO_PEERCRED verification.
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = os.path.join(tmpdir, "scm_two_proc_store")
        parent_pid = os.getpid()
        child_script = (
            "import os, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from test_mnnvl_memory_comm import _run_scm_pipe_exchange_rank\n"
            "_run_scm_pipe_exchange_rank(\n"
            "    sys.argv[2], 1, [int(sys.argv[3]), os.getpid()], b'from-child', b'from-parent'\n"
            ")\n"
            "print('CHILD_OK', flush=True)\n"
        )
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                child_script,
                os.path.dirname(os.path.abspath(__file__)),
                store_path,
                str(parent_pid),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _run_scm_pipe_exchange_rank(
                store_path, 0, [parent_pid, child.pid], b"from-parent", b"from-child"
            )
            out, err = child.communicate(timeout=15)
            assert child.returncode == 0, f"rc={child.returncode} out={out!r} err={err!r}"
            assert "CHILD_OK" in out.splitlines(), out
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            if child.stdout is not None:
                child.stdout.close()
            if child.stderr is not None:
                child.stderr.close()
    assert len(os.listdir("/proc/self/fd")) == fd_count_before

    # 11. Interruption while decoding a realizable SCM_RIGHTS control record inside
    # exchange_posix_fd_via_scm_rights closes every received FD exactly once (no leak/double-close).
    import array as array_mod

    fd_a, w_a = os.pipe()
    fd_b, w_b = os.pipe()
    os.close(w_a)
    os.close(w_b)
    created_fds = (fd_a, fd_b)
    owned_fds = set(created_fds)
    cmsg_payload = array_mod.array("i", [fd_a, fd_b]).tobytes()
    closed_fds: list[int] = []
    real_os_close = os.close
    real_array = array_mod.array
    array_calls = [0]
    peer_pid_11 = os.getpid() + 1
    peer_cred_11 = struct.pack("iII", peer_pid_11, os.geteuid(), os.getegid())

    class _FakeRecvConn:
        def getsockopt(self, level, optname, buflen):
            assert level == socket_mod.SOL_SOCKET and optname == socket_mod.SO_PEERCRED
            return peer_cred_11

        def settimeout(self, _timeout):
            pass

        def recvmsg(self, _bufsize, ancbufsize, _flags=0):
            assert socket_mod.CMSG_LEN(len(cmsg_payload)) <= ancbufsize
            return (
                struct.pack("<I", 1),
                [(socket_mod.SOL_SOCKET, socket_mod.SCM_RIGHTS, cmsg_payload)],
                0,
                None,
            )

        def close(self):
            pass

    class _FakeSocket11:
        def bind(self, _addr):
            pass

        def listen(self, _backlog):
            pass

        def settimeout(self, _timeout):
            pass

        def connect(self, _addr):
            pass

        def getsockopt(self, level, optname, buflen):
            assert level == socket_mod.SOL_SOCKET and optname == socket_mod.SO_PEERCRED
            return peer_cred_11

        def sendmsg(self, _buffers, _ancdata=()):
            return 4

        def accept(self):
            return _FakeRecvConn(), None

        def close(self):
            pass

    class _TwoRankComm11:
        def Get_rank(self):
            return 0

        def Get_size(self):
            return 2

        def allgather(self, value):
            return [value, (b"\0peer11", None, value[2]) if isinstance(value, tuple) else None]

    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        owned_fds.discard(fd)
        real_os_close(fd)

    def _interrupting_array(typecode, *args, **kwargs):
        array_calls[0] += 1
        if array_calls[0] == 2:
            raise KeyboardInterrupt("interrupted during ancillary decode")
        return real_array(typecode, *args, **kwargs)

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(_mnnvl_utils.socket, "socket", lambda *a, **kw: _FakeSocket11())
            mp.setattr(_mnnvl_utils.os, "close", _spy_close)
            mp.setattr(_mnnvl_utils.array, "array", _interrupting_array)
            with pytest.raises(KeyboardInterrupt, match="interrupted during ancillary decode"):
                _mnnvl_utils.exchange_posix_fd_via_scm_rights(
                    _TwoRankComm11(), 0, [os.getpid(), peer_pid_11]
                )
        for received_fd in created_fds:
            assert closed_fds.count(received_fd) == 1, (received_fd, closed_fds)
            with pytest.raises(OSError) as ei:
                os.fstat(received_fd)
            assert ei.value.errno == errno.EBADF
    finally:
        for fd in list(owned_fds):
            owned_fds.discard(fd)
            try:
                real_os_close(fd)
            except OSError:
                pass
    assert len(os.listdir("/proc/self/fd")) == fd_count_before
