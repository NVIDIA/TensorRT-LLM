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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import tensorrt_llm._torch.distributed.mnnvl_memory as mnnvl
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_two_sided import (
    MnnvlMoe,
    NVLinkTwoSided,
)
from tensorrt_llm.mapping import Mapping


class _FakeComm:
    def __init__(self, rank=0, size=2, membership=(0, 1)):
        self.rank = rank
        self.size = size
        self.membership = membership
        self.barrier_count = 0

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def barrier(self):
        self.barrier_count += 1

    def allgather(self, value):
        if isinstance(value, int) and not isinstance(value, bool):
            return list(self.membership)
        return [value] * self.size


class _TestMnnvlMemory(mnnvl.MnnvlMemory):
    pass


@pytest.mark.cpu_only
@pytest.mark.parametrize("transport", ["ipc", "ll_ipc", "ll_mnnvl"])
def test_peer_buffers_vote_against_failed_probe(
    monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    from tensorrt_llm import _ipc_utils, _utils
    from tensorrt_llm._torch.distributed import ll_exchange, peer_buffers

    multi_node = transport == "ll_mnnvl"
    mapping = Mapping(world_size=2, rank=0, tp_size=2, gpus_per_node=1 if multi_node else 2)
    buffers = peer_buffers.PeerBuffers if transport == "ipc" else ll_exchange._PeerBuffers
    probe = Mock(side_effect=RuntimeError("probe failed"))
    if multi_node:
        monkeypatch.setattr(mnnvl.MnnvlMemory, "supports_mnnvl", probe)
    else:
        monkeypatch.setattr(_ipc_utils, "can_access_peer", probe)
    monkeypatch.setattr(_utils, "mpi_disabled", lambda: False)
    comm = SimpleNamespace(allgather=Mock(side_effect=lambda local: [local, [1, 8, 0]]))
    monkeypatch.setattr(peer_buffers, "peer_comm", lambda mapping: comm)

    assert buffers.create(mapping, 8) is None
    probe.assert_called_once()
    comm.allgather.assert_called_once_with([0, 8, 0])


@pytest.mark.cpu_only
def test_peer_buffers_finish_zeroing_before_fallback(monkeypatch):
    """A peer can fail to map while the local rank still has a pending write."""
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    memory = Mock()
    memory.return_value.as_torch_strided_tensor.return_value = [torch.ones(1)]
    memory.return_value.ptr, memory.return_value.rank_stride = 32, 8
    sync = Mock()

    def peer_failed(local):
        sync.assert_called_once()
        if len(local) == 1:
            memory.return_value.close.assert_called_once()
            return [local, local]
        return [local, (False, True)]

    memory.get_comm.return_value = SimpleNamespace(allgather=peer_failed)
    monkeypatch.setattr(mnnvl, "TpMnnvlMemory", memory)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)

    assert PeerBuffers.create(SimpleNamespace(tp_rank=0, tp_size=2), 1, PeerTransport.MNNVL) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", ["checkpoint", "readiness"])
def test_checkpoint_allgather_timeout_is_bounded(monkeypatch, phase):
    monkeypatch.setattr(mnnvl, "_failed_comms", {})
    orphaned_requests = []
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", orphaned_requests)
    receive_request = SimpleNamespace(
        test=lambda: (False, None),
        Cancel=Mock(),
        Free=Mock(),
    )
    send_request = SimpleNamespace(
        test=lambda: (False, None),
        Cancel=Mock(),
        Free=Mock(),
    )
    comm = SimpleNamespace(
        Get_rank=lambda: 0,
        Get_size=lambda: 2,
        irecv=lambda **kwargs: receive_request,
        isend=Mock(return_value=send_request),
    )
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S", 0.0)

    if phase == "checkpoint":
        with pytest.raises(TimeoutError, match="mapping readiness"):
            mnnvl._checkpoint_allgather(comm, None, operation="mapping readiness")
    else:
        from tensorrt_llm._torch.distributed import peer_buffers

        memory = Mock(side_effect=RuntimeError("peer could not export handle"))
        memory.get_comm.return_value = comm
        monkeypatch.setattr(mnnvl, "TpMnnvlMemory", memory)
        with pytest.raises(TimeoutError, match=phase):
            peer_buffers.PeerBuffers.create(
                SimpleNamespace(tp_rank=0, tp_size=2), 1, peer_buffers.PeerTransport.MNNVL
            )
        comm.isend.assert_called_with(False, dest=1, tag=mnnvl._MNNVL_PEER_DECISION_TAG)
        # The peer may have sent an acceptance that we never received. Another
        # allocation on this cached communicator must fail before exchanging votes.
        with pytest.raises(mnnvl.MnnvlCollectiveError, match="Cannot reuse"):
            peer_buffers.PeerBuffers.create(
                SimpleNamespace(tp_rank=0, tp_size=2), 1, peer_buffers.PeerTransport.MNNVL
            )
        assert comm.isend.call_count == 2
    receive_request.Cancel.assert_called_once_with()
    receive_request.Free.assert_not_called()
    send_request.Cancel.assert_called_once_with()
    send_request.Free.assert_not_called()
    assert orphaned_requests[:2] == [receive_request, send_request]


@pytest.mark.cpu_only
@pytest.mark.parametrize("accepted", [True, False])
def test_peer_readiness_requires_confirmation(monkeypatch, accepted):
    monkeypatch.setattr(mnnvl, "_failed_comms", {})
    # Receiving a buffered vote does not mean its sender completed the vote.
    comm = Mock(spec=_FakeComm, wraps=_FakeComm())
    sent = Mock()
    sent.test.return_value = (True, None)
    comm.isend = Mock(return_value=sent)
    vote = SimpleNamespace(test=lambda: (True, (True, True)))
    comm.irecv = Mock(side_effect=[vote, SimpleNamespace(wait=lambda: accepted)])
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", [])
    if accepted:
        assert mnnvl._peer_buffer_readiness(comm, True, True) == (True, True)
        sent.wait.assert_called_once()
        assert not mnnvl._MNNVL_CHECKPOINT_ORPHANED_REQUESTS
    else:
        with pytest.raises(TimeoutError, match="failed to confirm"):
            mnnvl._peer_buffer_readiness(comm, True, True)
        with pytest.raises(mnnvl.MnnvlCollectiveError, match="Cannot reuse"):
            mnnvl._peer_buffer_readiness(comm, True, True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", ["send", "receive", "completion"])
def test_mpi_decision_failure_aborts_and_preserves_requests(monkeypatch, phase):
    monkeypatch.setattr(mnnvl, "_failed_comms", {})
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", [])
    comm = Mock(spec=_FakeComm, wraps=_FakeComm(size=3))
    comm.Abort = Mock()
    sent = SimpleNamespace(test=lambda: (True, None), wait=Mock())
    vote = SimpleNamespace(test=lambda: (True, (True, True)))
    decision = SimpleNamespace(wait=Mock(return_value=True))
    comm.isend = Mock(
        side_effect=[sent, sent, sent, RuntimeError("post") if phase == "send" else sent]
    )
    comm.irecv = Mock(side_effect=[vote, vote, decision, decision])
    if phase == "receive":
        decision.wait.side_effect = KeyboardInterrupt
    if phase == "completion":
        sent.wait.side_effect = RuntimeError("completion")

    with pytest.raises(KeyboardInterrupt if phase == "receive" else mnnvl.MnnvlCollectiveError):
        mnnvl._peer_buffer_readiness(comm, True, True)
    comm.Abort.assert_called_once_with(1)
    assert sent in mnnvl._MNNVL_CHECKPOINT_ORPHANED_REQUESTS
    if phase == "receive":
        assert decision in mnnvl._MNNVL_CHECKPOINT_ORPHANED_REQUESTS
    with pytest.raises(mnnvl.MnnvlCollectiveError, match="Cannot reuse"):
        mnnvl._peer_buffer_readiness(comm, True, True)


@pytest.mark.cpu_only
def test_process_group_confirmation_failure_retires_all_adapters(monkeypatch):
    from tensorrt_llm._torch.distributed import peer_buffers

    pg = object()
    mapping = SimpleNamespace(tp_group_pg=pg, tp_rank=0, tp_size=2)
    comm = mnnvl.ProcessGroupComm(pg)
    comm.allgather = Mock(return_value=[(True, True)] * 2)
    comm.barrier = Mock(side_effect=RuntimeError("confirmation"))
    memory = Mock()
    memory.get_comm.return_value = comm
    memory.return_value.ptr, memory.return_value.rank_stride = 32, 8
    memory.return_value.as_torch_strided_tensor.return_value = [torch.ones(1)]
    monkeypatch.setattr(mnnvl, "_failed_comms", {})
    monkeypatch.setattr(mnnvl, "TpMnnvlMemory", memory)
    monkeypatch.setattr(peer_buffers, "_retained_allocations", [])
    monkeypatch.setattr(peer_buffers, "mpi_disabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())

    with pytest.raises(mnnvl.PeerBufferError, match="confirmation"):
        peer_buffers.PeerBuffers.create(mapping, 1, peer_buffers.PeerTransport.MNNVL)
    assert peer_buffers._retained_allocations == [memory.return_value]
    with pytest.raises(mnnvl.PeerBufferError, match="Cannot reuse"):
        mnnvl._peer_buffer_readiness(mnnvl.ProcessGroupComm(pg), True, True)
    with pytest.raises(mnnvl.PeerBufferError, match="Cannot reuse"):
        peer_buffers.PeerBuffers.create(mapping, 1)
    memory.return_value.close.assert_not_called()


def test_checkpoint_request_cleanup_retains_request_when_cancel_fails(monkeypatch):
    orphaned_requests = []
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", orphaned_requests)
    request = SimpleNamespace(
        test=Mock(return_value=(False, None)),
        Cancel=Mock(side_effect=RuntimeError("cancel failed")),
        Free=Mock(),
    )
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)

    mnnvl._cancel_checkpoint_requests([request])

    request.Cancel.assert_called_once_with()
    request.test.assert_called_once_with()
    request.Free.assert_not_called()
    assert orphaned_requests == [request]


def test_checkpoint_allgather_uses_bounded_object_requests():
    class _ReceiveRequest:
        def __init__(self, value):
            self.value = value

        def test(self):
            return True, self.value

    comm = SimpleNamespace(
        Get_rank=lambda: 1,
        Get_size=lambda: 3,
        irecv=lambda source, tag: _ReceiveRequest(f"rank-{source}"),
        isend=lambda value, dest, tag: SimpleNamespace(test=lambda: (True, None)),
        allgather=Mock(side_effect=AssertionError("blocking fallback used")),
    )

    result = mnnvl._checkpoint_allgather(comm, "rank-1", operation="test")

    assert result == ["rank-0", "rank-1", "rank-2"]
    comm.allgather.assert_not_called()


def test_checkpoint_allgather_post_failure_retires_partial_requests():
    requests = [
        SimpleNamespace(test=Mock(return_value=(True, None)), Cancel=Mock(), Free=Mock()),
        SimpleNamespace(test=Mock(return_value=(True, None)), Cancel=Mock(), Free=Mock()),
        SimpleNamespace(test=Mock(return_value=(True, None)), Cancel=Mock(), Free=Mock()),
    ]
    receive_requests = iter(requests[:2])
    send_requests = iter([requests[2], RuntimeError("post failed")])

    def isend(value, dest, tag):
        result = next(send_requests)
        if isinstance(result, Exception):
            raise result
        return result

    comm = SimpleNamespace(
        Get_rank=lambda: 0,
        Get_size=lambda: 3,
        irecv=lambda source, tag: next(receive_requests),
        isend=isend,
    )

    with pytest.raises(RuntimeError, match="post failed"):
        mnnvl._checkpoint_allgather(comm, None, operation="test")

    for request in requests:
        request.Cancel.assert_called_once_with()
        request.test.assert_called_once_with()
        request.Free.assert_not_called()


@pytest.fixture
def memory(monkeypatch):
    monkeypatch.setattr(_TestMnnvlMemory, "_quarantined", [])
    comm = _FakeComm()
    record = mnnvl._MnnvlAllocationRecord(
        comm=comm,
        comm_size=2,
        comm_rank=0,
        comm_membership=(0, 1),
        aligned_size=64,
        mem_handles=[11, 22],
        start_address=1000,
        rank_stride=256,
        address_offset=32,
    )
    obj = _TestMnnvlMemory.__new__(_TestMnnvlMemory)
    obj.ptr = 1032
    obj.mapping = SimpleNamespace(rank=0)
    _TestMnnvlMemory.allocated_map = {obj.ptr: record}
    _TestMnnvlMemory.address_refcnt = {record.start_address: 1}
    _TestMnnvlMemory.current_start_address = record.start_address
    _TestMnnvlMemory.current_rank_stride = record.rank_stride
    _TestMnnvlMemory.current_mem_offset = record.address_offset + record.aligned_size

    monkeypatch.setattr(mnnvl.torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(mnnvl, "_check_cu_result", lambda result: result)
    monkeypatch.setattr(mnnvl.cuda, "cuMemUnmap", Mock(return_value=None))
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", Mock(return_value=None))
    yield obj, record
    _TestMnnvlMemory.allocated_map = {}
    _TestMnnvlMemory.address_refcnt = {}
    if hasattr(obj, "ptr"):
        del obj.ptr


@pytest.mark.cpu_only
def test_failed_close_keeps_ownership_and_disables_reuse(memory):
    obj, record = memory
    mnnvl.cuda.cuMemUnmap.side_effect = [RuntimeError("unmap"), None]
    with pytest.raises(RuntimeError, match="unmap"):
        obj.close()
    assert _TestMnnvlMemory.allocated_map[obj.ptr] is record
    assert _TestMnnvlMemory.address_refcnt == {record.start_address: 1}
    assert record.mem_handles == [11, None]
    with pytest.raises(mnnvl.PeerBufferError, match="broken"):
        obj.close()
    assert mnnvl.cuda.cuMemUnmap.call_count == 2


def test_checkpoint_prepare_preserves_va_and_is_idempotent(memory):
    obj, record = memory

    obj.checkpoint_prepare()

    assert not obj.mapped
    assert record.start_address == 1000
    assert record.rank_stride == 256
    assert record.address_offset == 32
    assert record.mem_handles == [None, None]
    assert record.comm.barrier_count == 0
    assert [call.args[0] for call in mnnvl.cuda.cuMemUnmap.call_args_list] == [1032, 1288]

    obj.checkpoint_prepare()
    assert record.comm.barrier_count == 0


def _restore_handles(comm, record):
    record.mem_handles[:] = [33, 44]


def test_checkpoint_restore_reuses_layout_with_fresh_handles(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    restored_comm = _FakeComm()
    create_and_map = Mock(side_effect=_restore_handles)
    monkeypatch.setattr(_TestMnnvlMemory, "_create_and_map_handles", create_and_map)

    assert obj.checkpoint_restore(restored_comm)

    create_and_map.assert_called_once_with(restored_comm, record)
    assert obj.ptr == 1032
    assert not obj.mapped
    assert record.state is mnnvl._MnnvlAllocationState.RESTORING
    assert record.mem_handles == [33, 44]
    assert record.comm is not restored_comm
    assert record.pending_comm is restored_comm
    obj._checkpoint_restore_complete()
    assert obj.mapped
    assert record.comm is restored_comm
    assert _TestMnnvlMemory.comm is restored_comm


def test_checkpoint_restore_rejects_changed_ordered_membership(memory):
    obj, record = memory
    obj.checkpoint_prepare()

    with pytest.raises(RuntimeError, match="ordered membership differs"):
        obj.checkpoint_restore(_FakeComm(membership=(1, 0)))

    assert record.state is mnnvl._MnnvlAllocationState.UNMAPPED
    assert record.pending_comm is None


def test_checkpoint_prepare_failure_is_terminal_and_fails_closed(memory):
    obj, record = memory
    mnnvl.cuda.cuMemUnmap.side_effect = [None, RuntimeError("unmap failed")]

    with pytest.raises(RuntimeError, match="unmap failed"):
        obj.checkpoint_prepare()

    assert not obj.mapped
    assert record.state is mnnvl._MnnvlAllocationState.BROKEN
    with pytest.raises(RuntimeError, match="broken state"):
        obj.checkpoint_prepare()


def test_checkpoint_restore_failure_is_terminal_and_fails_closed(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(
        _TestMnnvlMemory,
        "_create_and_map_handles",
        Mock(side_effect=RuntimeError("restore failed")),
    )

    with pytest.raises(RuntimeError, match="restore failed"):
        obj.checkpoint_restore(_FakeComm())

    assert not obj.mapped
    assert record.state is mnnvl._MnnvlAllocationState.BROKEN
    with pytest.raises(RuntimeError, match="broken state"):
        obj.checkpoint_restore(_FakeComm())


def test_checkpoint_restore_membership_timeout_is_terminal(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S", 0.0)

    receive_request = SimpleNamespace(
        test=lambda: (False, None),
        Cancel=Mock(),
        Free=Mock(),
    )
    comm = SimpleNamespace(
        Get_rank=lambda: 0,
        Get_size=lambda: 2,
        irecv=lambda source, tag: receive_request,
        isend=lambda value, dest, tag: SimpleNamespace(test=lambda: (True, None)),
    )
    with pytest.raises(TimeoutError, match="communicator membership"):
        obj.checkpoint_restore(comm)

    assert record.state is mnnvl._MnnvlAllocationState.BROKEN
    assert record.pending_comm is None
    with pytest.raises(RuntimeError, match="broken state"):
        obj.checkpoint_restore(comm)


def test_checkpoint_restore_timeout_retains_possibly_published_handles(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(
        _TestMnnvlMemory,
        "_create_and_map_handles",
        Mock(side_effect=_restore_handles),
    )
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S", 0.0)

    pending = object()

    class Request:
        def __init__(self, result=pending):
            self.result = result

        def test(self):
            return (self.result is not pending, None if self.result is pending else self.result)

        def Cancel(self):
            pass

        def Free(self):
            pass

    class TimeoutComm(_FakeComm):
        def __init__(self):
            super().__init__()
            self.receive_requests = iter([Request(1), Request()])

        def irecv(self, source, tag):
            return next(self.receive_requests)

        def isend(self, value, dest, tag):
            return Request(None)

    with pytest.raises(TimeoutError, match="mapping readiness"):
        obj.checkpoint_restore(TimeoutComm())

    assert record.state is mnnvl._MnnvlAllocationState.BROKEN
    assert record.mem_handles == [33, 44]
    assert _TestMnnvlMemory._quarantined == [record]
    assert mnnvl.cuda.cuMemUnmap.call_count == 2  # prepare only


def test_handle_exchange_timeout_does_not_start_second_collective(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(
        _TestMnnvlMemory,
        "_create_and_map_handles",
        Mock(side_effect=TimeoutError("handle exchange timed out")),
    )

    class CountingComm(_FakeComm):
        def __init__(self):
            super().__init__()
            self.allgather_count = 0

        def allgather(self, value):
            self.allgather_count += 1
            return super().allgather(value)

    comm = CountingComm()
    with pytest.raises(TimeoutError, match="handle exchange timed out"):
        obj.checkpoint_restore(comm)

    assert comm.allgather_count == 1
    assert record.state is mnnvl._MnnvlAllocationState.BROKEN


def test_failed_frontend_restore_releases_unpublished_handles(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(
        _TestMnnvlMemory,
        "_create_and_map_handles",
        Mock(side_effect=_restore_handles),
    )

    assert obj.checkpoint_restore(_FakeComm())
    obj._checkpoint_restore_failed()

    assert record.state is mnnvl._MnnvlAllocationState.BROKEN
    assert record.mem_handles == [None, None]
    assert record.pending_comm is None
    assert [call.args[0] for call in mnnvl.cuda.cuMemUnmap.call_args_list[-2:]] == [1032, 1288]
    assert [call.args[0] for call in mnnvl.cuda.cuMemRelease.call_args_list[-2:]] == [33, 44]


def test_failed_frontend_restore_cleanup_continues_after_cuda_errors(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(
        _TestMnnvlMemory,
        "_create_and_map_handles",
        Mock(side_effect=_restore_handles),
    )

    assert obj.checkpoint_restore(_FakeComm())
    mnnvl.cuda.cuMemUnmap.reset_mock()
    mnnvl.cuda.cuMemRelease.reset_mock()
    mnnvl.cuda.cuMemUnmap.side_effect = [RuntimeError("unmap failed"), None]
    mnnvl.cuda.cuMemRelease.side_effect = [RuntimeError("release failed"), None]

    obj._checkpoint_restore_failed()

    assert record.state is mnnvl._MnnvlAllocationState.BROKEN
    assert record.mem_handles == [33, 44]
    assert record.pending_comm is None
    assert [call.args[0] for call in mnnvl.cuda.cuMemUnmap.call_args_list] == [1032, 1288]
    mnnvl.cuda.cuMemRelease.assert_called_once_with(44)


def test_checkpoint_restore_rejects_changed_rank_layout(memory):
    obj, _ = memory
    obj.checkpoint_prepare()

    with pytest.raises(RuntimeError, match="rank/size 1/2 != 0/2"):
        obj.checkpoint_restore(_FakeComm(rank=1))

    assert not obj.mapped


def test_mnnvl_moe_restore_publishes_all_workspaces_after_frontend_ready(monkeypatch):
    first = Mock()
    first.checkpoint_restore.return_value = True
    second = Mock()
    second.checkpoint_restore.return_value = True
    workspace_tensor = Mock()
    mapping = SimpleNamespace(moe_ep_rank=0, moe_ep_size=2)
    initialize_workspace = Mock()
    synchronize = Mock()
    comm = _FakeComm()
    monkeypatch.setattr(MnnvlMoe, "moe_workspace", first)
    monkeypatch.setattr(MnnvlMoe, "moe_prepare_workspace", second)
    monkeypatch.setattr(MnnvlMoe, "moe_workspace_tensor", workspace_tensor)
    monkeypatch.setattr(MnnvlMoe, "moe_mapping", mapping)
    monkeypatch.setattr(
        mnnvl.torch.ops.trtllm,
        "moe_initialize_workspace",
        initialize_workspace,
    )
    monkeypatch.setattr(mnnvl.torch.cuda, "synchronize", synchronize)

    MnnvlMoe.checkpoint_restore(comm)

    first.checkpoint_restore.assert_called_once_with(comm)
    second.checkpoint_restore.assert_called_once_with(comm)
    initialize_workspace.assert_called_once_with(workspace_tensor, 0, 2)
    synchronize.assert_called_once_with()
    assert comm.barrier_count == 0
    first._checkpoint_restore_complete.assert_called_once_with()
    second._checkpoint_restore_complete.assert_called_once_with()


def test_mnnvl_moe_restore_prepare_only_skips_main_workspace_initialization(monkeypatch):
    main_workspace = Mock()
    main_workspace.checkpoint_restore.return_value = False
    prepare_workspace = Mock()
    prepare_workspace.checkpoint_restore.return_value = True
    workspace_tensor = Mock()
    initialize_workspace = Mock()
    synchronize = Mock()
    comm = _FakeComm()
    monkeypatch.setattr(MnnvlMoe, "moe_workspace", main_workspace)
    monkeypatch.setattr(MnnvlMoe, "moe_prepare_workspace", prepare_workspace)
    monkeypatch.setattr(MnnvlMoe, "moe_workspace_tensor", workspace_tensor)
    monkeypatch.setattr(
        mnnvl.torch.ops.trtllm,
        "moe_initialize_workspace",
        initialize_workspace,
    )
    monkeypatch.setattr(mnnvl.torch.cuda, "synchronize", synchronize)

    MnnvlMoe.checkpoint_restore(comm)

    initialize_workspace.assert_not_called()
    synchronize.assert_called_once_with()
    assert comm.barrier_count == 0
    main_workspace._checkpoint_restore_complete.assert_not_called()
    prepare_workspace._checkpoint_restore_complete.assert_called_once_with()


def test_mnnvl_moe_restore_failure_marks_earlier_workspace_broken(monkeypatch):
    first = Mock()
    first.checkpoint_restore.return_value = True
    second = Mock()
    second.checkpoint_restore.side_effect = RuntimeError("second restore failed")
    monkeypatch.setattr(MnnvlMoe, "moe_workspace", first)
    monkeypatch.setattr(MnnvlMoe, "moe_prepare_workspace", second)

    with pytest.raises(RuntimeError, match="second restore failed"):
        MnnvlMoe.checkpoint_restore(_FakeComm())

    first._checkpoint_restore_failed.assert_called_once_with()
    first._checkpoint_restore_complete.assert_not_called()
    second._checkpoint_restore_complete.assert_not_called()


def test_close_detached_memory_only_frees_va(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    address_free = Mock(return_value=None)
    monkeypatch.setattr(mnnvl.cuda, "CUdeviceptr", lambda value: value)
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressFree", address_free)

    _TestMnnvlMemory.close_mnnvl_memory(obj.ptr)

    address_free.assert_called_once_with(
        record.start_address, record.comm_size * record.rank_stride
    )
    assert obj.ptr not in _TestMnnvlMemory.allocated_map
    assert record.start_address not in _TestMnnvlMemory.address_refcnt
    del obj.ptr


def _map_for_test(comm):
    class Memory(mnnvl.MnnvlMemory):
        pass

    record = mnnvl._MnnvlAllocationRecord(comm, 2, 0, (0, 1), 64, [None, None], 1000, 256, 32)
    try:
        Memory._map_all(comm, record)
    except BaseException as error:
        Memory._rollback(record, False, error)
        raise


def test_create_and_map_handles_cleans_partial_allocation(monkeypatch):
    comm = Mock()
    comm.isend = None
    comm.irecv = None
    comm.Get_rank.return_value = 0
    comm.Get_size.return_value = 2
    comm.allgather.side_effect = (
        lambda value: [
            value,
            {
                "error": None,
                "handle": b"remote",
                "is_fabric": True,
                "pid": 1001,
            },
        ]
        if isinstance(value, dict)
        else [value, value]
    )
    allocation_prop = SimpleNamespace(
        requestedHandleTypes=mnnvl.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC,
        location=object(),
    )
    access_desc = SimpleNamespace(location=None, flags=None)

    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(
        mnnvl.MnnvlMemory,
        "get_allocation_prop",
        Mock(return_value=allocation_prop),
    )
    monkeypatch.setattr(mnnvl, "_check_cu_result", lambda result: result)
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", Mock(return_value=0))
    monkeypatch.setattr(mnnvl.cuda, "cuMemCreate", Mock(return_value=11))
    monkeypatch.setattr(
        mnnvl.cuda,
        "cuMemExportToShareableHandle",
        Mock(return_value=SimpleNamespace(data=b"local")),
    )
    monkeypatch.setattr(mnnvl.cuda, "CUmemAccessDesc", Mock(return_value=access_desc))
    monkeypatch.setattr(mnnvl.cuda, "cuMemImportFromShareableHandle", Mock(return_value=22))
    map_memory = Mock(side_effect=[None, RuntimeError("map failed")])
    unmap_memory = Mock(return_value=None)
    release_memory = Mock(return_value=None)
    monkeypatch.setattr(mnnvl.cuda, "cuMemMap", map_memory)
    monkeypatch.setattr(mnnvl.cuda, "cuMemSetAccess", Mock(return_value=None))
    monkeypatch.setattr(mnnvl.cuda, "cuMemUnmap", unmap_memory)
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", release_memory)

    with pytest.raises(RuntimeError, match="map failed"):
        _map_for_test(comm)

    unmap_memory.assert_called_once_with(1032, 64)
    assert [call.args[0] for call in release_memory.call_args_list] == [11, 22]


def test_create_and_map_handles_releases_local_handle_on_export_failure(monkeypatch):
    comm = Mock()
    comm.isend = None
    comm.irecv = None
    comm.Get_rank.return_value = 0
    comm.Get_size.return_value = 2
    comm.allgather.side_effect = (
        lambda value: [
            value,
            {
                "error": None,
                "handle": b"remote",
                "is_fabric": True,
                "pid": 1001,
            },
        ]
        if isinstance(value, dict)
        else [value, value]
    )
    allocation_prop = SimpleNamespace(
        requestedHandleTypes=mnnvl.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC,
        location=object(),
    )
    release_memory = Mock(return_value=None)

    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(
        mnnvl.MnnvlMemory,
        "get_allocation_prop",
        Mock(return_value=allocation_prop),
    )
    monkeypatch.setattr(mnnvl, "_check_cu_result", lambda result: result)
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", Mock(return_value=0))
    monkeypatch.setattr(mnnvl.cuda, "cuMemCreate", Mock(return_value=11))
    monkeypatch.setattr(
        mnnvl.cuda,
        "cuMemExportToShareableHandle",
        Mock(side_effect=RuntimeError("export failed")),
    )
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", release_memory)

    with pytest.raises(RuntimeError, match="export failed"):
        _map_for_test(comm)

    release_memory.assert_called_once_with(11)


@pytest.mark.parametrize(
    ("errno_value", "expected_hint"),
    [(mnnvl.errno.EPERM, "--cap-add=SYS_PTRACE"), (mnnvl.errno.ENOSYS, "requires Linux 5.6+")],
)
def test_create_and_map_handles_preserves_pidfd_error_hint(monkeypatch, errno_value, expected_hint):
    comm = Mock()
    comm.isend = None
    comm.irecv = None
    comm.Get_rank.return_value = 0
    comm.Get_size.return_value = 2
    comm.allgather.side_effect = lambda value: (
        [
            value,
            {
                "error": None,
                "handle": 101,
                "is_fabric": False,
                "pid": 1001,
            },
        ]
        if isinstance(value, dict)
        else [value, value]
    )
    allocation_prop = SimpleNamespace(
        requestedHandleTypes=(
            mnnvl.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        ),
        location=object(),
    )
    syscall = Mock(side_effect=[10, 11, -1])

    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(
        mnnvl.MnnvlMemory,
        "get_allocation_prop",
        Mock(return_value=allocation_prop),
    )
    monkeypatch.setattr(mnnvl, "_check_cu_result", lambda result: result)
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", Mock(return_value=0))
    monkeypatch.setattr(mnnvl.cuda, "cuMemCreate", Mock(return_value=11))
    monkeypatch.setattr(mnnvl.cuda, "cuMemExportToShareableHandle", Mock(return_value=100))
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", Mock(return_value=None))
    monkeypatch.setattr(mnnvl.ctypes, "CDLL", Mock(return_value=SimpleNamespace(syscall=syscall)))
    monkeypatch.setattr(mnnvl.ctypes, "get_errno", Mock(return_value=errno_value))
    close_fd = Mock()
    monkeypatch.setattr(mnnvl.os, "close", close_fd)

    with pytest.raises(RuntimeError, match=expected_hint):
        _map_for_test(comm)

    assert comm.allgather.call_count == 4
    assert [call.args[0] for call in close_fd.call_args_list] == [10, 11, 100]


def test_create_and_map_handles_close_failure_does_not_mask_original_error(monkeypatch):
    comm = Mock()
    comm.isend = None
    comm.irecv = None
    comm.Get_rank.return_value = 0
    comm.Get_size.return_value = 2
    comm.allgather.side_effect = lambda value: (
        [
            value,
            {
                "error": None,
                "handle": 101,
                "is_fabric": False,
                "pid": 1001,
            },
        ]
        if isinstance(value, dict)
        else [value, value]
    )
    allocation_prop = SimpleNamespace(
        requestedHandleTypes=(
            mnnvl.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        ),
        location=object(),
    )
    access_desc = SimpleNamespace(location=None, flags=None)
    syscall = Mock(side_effect=[10, 11, 20, 21])

    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(
        mnnvl.MnnvlMemory,
        "get_allocation_prop",
        Mock(return_value=allocation_prop),
    )
    monkeypatch.setattr(mnnvl, "_check_cu_result", lambda result: result)
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", Mock(return_value=0))
    monkeypatch.setattr(mnnvl.cuda, "cuMemCreate", Mock(return_value=11))
    monkeypatch.setattr(mnnvl.cuda, "cuMemExportToShareableHandle", Mock(return_value=100))
    monkeypatch.setattr(mnnvl.cuda, "CUmemAccessDesc", Mock(return_value=access_desc))
    monkeypatch.setattr(mnnvl.cuda, "cuMemMap", Mock(side_effect=RuntimeError("map failed")))
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", Mock(return_value=None))
    monkeypatch.setattr(mnnvl.ctypes, "CDLL", Mock(return_value=SimpleNamespace(syscall=syscall)))
    close_fd = Mock(side_effect=[OSError("close failed"), None, None, None, None])
    monkeypatch.setattr(
        mnnvl,
        "os",
        SimpleNamespace(close=close_fd, getpid=mnnvl.os.getpid, strerror=mnnvl.os.strerror),
    )

    with pytest.raises(RuntimeError, match="map failed"):
        _map_for_test(comm)

    assert comm.allgather.call_count == 4
    assert [call.args[0] for call in close_fd.call_args_list] == [10, 11, 20, 21, 100]


def _make_moe_alltoall_for_lifecycle():
    obj = NVLinkOneSided.__new__(NVLinkOneSided)
    obj._destroyed = True
    obj.mnnvl_mem = Mock(mapped=True)
    return obj


def test_moe_alltoall_rejects_unmapped_workspace():
    obj = _make_moe_alltoall_for_lifecycle()
    obj.mnnvl_mem.mapped = False

    with pytest.raises(RuntimeError, match="workspace handles are unmapped"):
        obj._require_mapped()


def test_two_sided_combine_requires_new_prepare_before_next_dispatch(monkeypatch):
    communication = NVLinkTwoSided.__new__(NVLinkTwoSided)
    communication._dispatch_state = {
        "alltoall_info": object(),
        "original_token_count": 1,
    }
    communication.alltoall_workspace = object()
    communication.ep_rank = 0
    communication.ep_size = 1
    communication.top_k = 1
    communication.use_low_precision_combine = False
    communication.alltoall_result_do_sum = True
    monkeypatch.setattr(MnnvlMoe, "require_mapped", Mock())
    monkeypatch.setattr(
        MnnvlMoe,
        "mnnvl_moe_alltoallv_combine",
        Mock(return_value=torch.ones(1, 1)),
    )

    communication.combine(torch.ones(1, 1))

    with pytest.raises(ValueError, match=r"requires prepare_dispatch\(\) to be called first"):
        communication.dispatch(None, None, None, None, [1])


class _FakeSplitComm:
    """Sub-communicator returned by _FakeWorld.Split()."""

    def __init__(self, size):
        self._size = size
        self.freed = False

    def Get_size(self):
        return self._size

    def Free(self):
        self.freed = True


class _FakeWorld:
    """Minimal MPI world standing in for MPI_COMM_WORLD.

    group_sizes maps a split color to the sub-communicator size MPI would report for it,
    stated by the test instead of derived from the split rule under test: a get_comm() that
    computed an unexpected color would raise here rather than quietly agree with itself.
    """

    def __init__(self, group_sizes):
        self.group_sizes = group_sizes
        self.split_calls = []

    def Split(self, color, key):
        self.split_calls.append((color, key))
        return _FakeSplitComm(self.group_sizes[color])


class _CommCacheMemory(mnnvl.MnnvlMemory):
    """Isolated comm state, courtesy of MnnvlMemory.__init_subclass__."""


def _moe_mapping(rank, *, tp_size, pp_size, moe_ep_size, world_size=4):
    return Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=tp_size,
        pp_size=pp_size,
        moe_tp_size=1,
        moe_ep_size=moe_ep_size,
        enable_attention_dp=True,
    )


def _install_world(monkeypatch, group_sizes):
    world = _FakeWorld(group_sizes)
    monkeypatch.setattr(mnnvl, "mpi_comm", lambda: world)
    return world


class _FakeCuda:
    """Fake device lookup and virtual address management using real CUDA types."""

    def __init__(self, real, address):
        self._real = real
        self._address = address
        self.reserved_sizes = []
        self.cuCtxGetDevice = Mock(return_value=(real.CUresult.CUDA_SUCCESS, 0))
        self.cuMemUnmap = Mock(return_value=(real.CUresult.CUDA_SUCCESS,))
        self.cuMemRelease = Mock(return_value=(real.CUresult.CUDA_SUCCESS,))
        self.cuMemAddressFree = Mock(return_value=(real.CUresult.CUDA_SUCCESS,))

    def __getattr__(self, name):
        return getattr(self._real, name)

    def cuMemAddressReserve(self, size, alignment, addr, flags):
        self.reserved_sizes.append(size)
        return (self._real.CUresult.CUDA_SUCCESS, self._address)


@pytest.fixture
def comm_cache_cls():
    def reset():
        _CommCacheMemory.comm = None
        _CommCacheMemory.comm_signature = None
        _CommCacheMemory.allocated_map = {}
        _CommCacheMemory.address_refcnt = {}
        _CommCacheMemory._quarantined = []
        _CommCacheMemory.current_start_address = 0
        _CommCacheMemory.current_rank_stride = 0
        _CommCacheMemory.current_mem_offset = 0
        _CommCacheMemory.current_address_comm_size = 0

    reset()
    yield _CommCacheMemory
    reset()


def test_get_comm_rebuilds_when_parallel_layout_changes(comm_cache_cls, monkeypatch):
    """A reused MPI worker must not inherit the previous test's communicator.

    The CI worker pool is keyed on world size alone, so a tp4/ep4 test and a tp2/pp2/ep2
    test are served by the same process. The cached communicator's size becomes the
    leading dimension of the MoE workspace (as_torch_strided_tensor), so a stale one used
    to fail the epSize check inside the all-to-all kernel instead of being rejected here.
    """

    def polluter(rank):
        return _moe_mapping(rank, tp_size=4, pp_size=1, moe_ep_size=4)

    def victim(rank):
        return _moe_mapping(rank, tp_size=2, pp_size=2, moe_ep_size=2)

    # Rank 0 lands in the first PP group either way; that group spans the whole world
    # under tp4/pp1 and only half of it under tp2/pp2.
    _install_world(monkeypatch, {0: 4})
    stale = comm_cache_cls.get_comm(polluter(0))
    assert stale.Get_size() == polluter(0).moe_ep_size == 4

    _install_world(monkeypatch, {0: 2})
    fresh = comm_cache_cls.get_comm(victim(0))

    assert fresh is not stale
    assert fresh.Get_size() == victim(0).moe_ep_size == 2
    # Dropped, never freed. MPI_Comm_free is collective and allocated_map empties by
    # per-rank object lifetime, so no local answer to "is anyone still using it" may gate
    # the free; see drop_cached_comm().
    assert not stale.freed


def test_get_comm_reuses_communicator_within_one_layout(comm_cache_cls, monkeypatch):
    """An equal-but-distinct mapping must hit the cache: Split() is collective.

    Rebuilding unconditionally would satisfy the test above just as well, while putting a
    collective on a path whose callers expect a lookup.
    """

    def layout(rank):
        return _moe_mapping(rank, tp_size=4, pp_size=1, moe_ep_size=4)

    world = _install_world(monkeypatch, {0: 4})

    first = comm_cache_cls.get_comm(layout(0))
    second = comm_cache_cls.get_comm(layout(0))

    assert second is first
    assert len(world.split_calls) == 1

    # A failed blocking checkpoint exchange also invalidates the cached comm.
    monkeypatch.setattr(mnnvl, "_failed_comms", {})
    first.allgather = Mock(side_effect=[KeyboardInterrupt, AssertionError("retried")])
    with pytest.raises(KeyboardInterrupt):
        mnnvl._checkpoint_allgather(first, 0, operation="membership")
    with pytest.raises(mnnvl.MnnvlCollectiveError, match="Cannot reuse"):
        mnnvl._checkpoint_allgather(first, 0, operation="membership")
    with pytest.raises(mnnvl.MnnvlCollectiveError, match="Cannot reuse"):
        comm_cache_cls.get_comm(layout(0))
    first.allgather.assert_called_once()
    assert len(world.split_calls) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure", ["local", "peer", "peer_and_free", "mismatch", "timeout"])
def test_allocation_setup_failure_precedes_mapping(comm_cache_cls, monkeypatch, failure):
    cls = comm_cache_cls
    comm = Mock(wraps=_FakeComm())
    local = failure == "local"
    peer = (1, 16, 16, None) if failure == "mismatch" else (1, 8, 8, None if local else "peer")
    comm.allgather = Mock(side_effect=AssertionError("blocking gather"))
    comm.Abort = Mock()
    comm.isend = Mock(return_value=SimpleNamespace(test=lambda: (True, None), wait=Mock()))

    def receive(source, tag):
        value = {mnnvl._MNNVL_SETUP_TAG: peer, mnnvl._MNNVL_ROLLBACK_TAG: None}.get(tag)
        return SimpleNamespace(
            test=lambda: (failure != "timeout", value), wait=lambda: True, Cancel=Mock()
        )

    comm.irecv = Mock(side_effect=receive)
    monkeypatch.setattr(mnnvl, "_failed_comms", {})
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", [])
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(cls, "get_comm", lambda mapping: comm)
    monkeypatch.setattr(cls, "get_allocation_granularity", lambda dev: 8)
    monkeypatch.setattr(cls, "_create_and_map_handles", Mock())
    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", None)
    init = Mock(side_effect=RuntimeError("local") if local else None)
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", init)
    cuda = _FakeCuda(mnnvl.cuda, address=1 << 40)
    if failure == "peer_and_free":
        cuda.cuMemAddressFree.side_effect = OSError("free")
    monkeypatch.setattr(mnnvl, "cuda", cuda)
    cls.current_start_address, cls.current_rank_stride = 64, 16
    cls.current_mem_offset, cls.current_address_comm_size = 8, 1

    message = {
        "local": "rank 0: RuntimeError: local",
        "peer": "rank 1: peer",
        "peer_and_free": "rank 1: peer.*rollback failed: free",
        "mismatch": "Inconsistent",
        "timeout": "allocation setup",
    }[failure]
    mapping = _moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2)
    with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError, match=message):
        cls.open_mnnvl_memory(mapping, 8)

    comm.allgather.assert_not_called()
    comm.Abort.assert_not_called()
    assert comm.isend.call_args_list[0].kwargs["tag"] == mnnvl._MNNVL_SETUP_TAG
    if failure == "timeout":
        assert comm.isend.call_count == 2  # Setup and its rejection only.
        assert comm.isend.call_args.args == (False,)
        with pytest.raises(mnnvl.MnnvlCollectiveError, match="Cannot reuse"):
            cls.open_mnnvl_memory(mapping, 8)
    if failure == "peer_and_free":
        assert cls._quarantined[0].start_address == 1 << 40
        assert not cls.address_refcnt
        with pytest.raises(mnnvl.MnnvlCollectiveError, match="uncertain"):
            cls.new_mnnvl_memory_address(mapping, 8)
    cls._create_and_map_handles.assert_not_called()
    assert not cls.allocated_map
    assert (cls.current_start_address, cls.current_rank_stride) == (64, 16)
    assert (cls.current_mem_offset, cls.current_address_comm_size) == (8, 1)
    if local:
        cuda.cuMemAddressFree.assert_not_called()
    else:
        cuda.cuMemAddressFree.assert_called_once()
        ptr, size = cuda.cuMemAddressFree.call_args.args
        assert (int(ptr), size) == (1 << 40, 2 * cls.fabric_page_size)


@pytest.fixture
def rollback_setup(
    comm_cache_cls: type[_CommCacheMemory], monkeypatch: pytest.MonkeyPatch
) -> tuple[type[_CommCacheMemory], _FakeComm, _FakeCuda]:
    cls = comm_cache_cls
    comm = _FakeComm()
    cuda = _FakeCuda(mnnvl.cuda, address=1 << 40)
    monkeypatch.setattr(mnnvl, "cuda", cuda)
    monkeypatch.setattr(mnnvl, "_failed_comms", {})
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", Mock())
    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(cls, "get_comm", lambda mapping: comm)
    monkeypatch.setattr(cls, "get_allocation_granularity", lambda dev: 8)
    return cls, comm, cuda


@pytest.mark.cpu_only
@pytest.mark.parametrize("has_handle", [True, False])
def test_export_interruption_keeps_uncertain_resources(
    rollback_setup, monkeypatch: pytest.MonkeyPatch, has_handle: bool
) -> None:
    cls, comm, cuda = rollback_setup
    interrupt = KeyboardInterrupt("handle exchange")
    gather = Mock(side_effect=[[(0, 8, 8, None), (1, 8, 8, None)], interrupt])
    monkeypatch.setattr(comm, "allgather", gather)
    success = cuda.CUresult.CUDA_SUCCESS
    prop = SimpleNamespace(
        requestedHandleTypes=cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    )
    monkeypatch.setattr(mnnvl.MnnvlMemory, "get_allocation_prop", lambda dev: prop)
    cuda.cuMemCreate = Mock(return_value=(success, 11))
    cuda.cuMemExportToShareableHandle = Mock(return_value=(success, SimpleNamespace(data=b"local")))
    if not has_handle:
        cuda.cuMemCreate.side_effect = RuntimeError("allocation failed")
        cuda.cuMemAddressFree.side_effect = OSError("rollback failed")

    with pytest.raises(KeyboardInterrupt) as caught:
        cls.open_mnnvl_memory(_moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2), 8)

    assert caught.value is interrupt
    assert gather.call_count == 2
    (record,) = cls._quarantined
    assert record.mem_handles == [11 if has_handle else None, None]
    assert record.start_address == 1 << 40
    cuda.cuMemRelease.assert_not_called()
    assert cuda.cuMemAddressFree.call_count == (0 if has_handle else 1)


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure", ["timeout", "unmap"])
def test_quarantined_rollback_keeps_shared_window(
    rollback_setup, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    cls, comm, cuda = rollback_setup

    def map_handles(comm: _FakeComm, record: mnnvl._MnnvlAllocationRecord) -> None:
        record.mem_handles[:] = [11, 22] if not record.address_offset else [33, 44]
        record.mapped_count = 2
        if record.address_offset:
            if failure == "timeout":
                comm.allgather = Mock(side_effect=TimeoutError("mapping readiness"))
            else:
                cuda.cuMemUnmap.side_effect = RuntimeError("unmap")
                raise RuntimeError("mapping failed")

    monkeypatch.setattr(cls, "_create_and_map_handles", staticmethod(map_handles))
    mapping = _moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2)
    first = cls(mapping, 8)
    base = first.ptr
    expected = TimeoutError if failure == "timeout" else mnnvl.MnnvlCollectiveError
    with pytest.raises(expected, match="mapping readiness|unmap"):
        cls.open_mnnvl_memory(mapping, 8)

    cuda.cuMemUnmap.side_effect = None
    first.close()
    assert not cls.allocated_map
    (quarantined,) = cls._quarantined
    assert quarantined.start_address == base and quarantined.mem_handles == [33, 44]
    assert cls.address_refcnt == {base: 1}
    cuda.cuMemAddressFree.assert_not_called()


def test_comm_layout_signature_is_rank_invariant():
    """Every rank must reach the same cache verdict, or Split() deadlocks.

    If the signature embedded a per-rank field, one rank could reuse the cached
    communicator while the others blocked in the collective Split().
    """
    signatures = {
        mnnvl.MnnvlMemory.comm_layout_signature(
            _moe_mapping(rank, tp_size=2, pp_size=2, moe_ep_size=2)
        )
        for rank in range(4)
    }

    assert len(signatures) == 1


def test_allocation_keeps_its_own_layout_after_the_comm_is_rebuilt(memory, monkeypatch):
    """An allocation is described by the layout it was mapped with, not the current one.

    Rebuilding the class-level communicator lets an allocation outlive the communicator it
    was created with, so its segment count and its handle index have to keep coming from
    its own record. The hazard exists only because get_comm() can now rebuild at all.
    """
    obj, record = memory
    obj.segment_size = record.aligned_size
    obj.rank_stride = record.rank_stride

    seen = {}

    def fake_pack(ptr, segment_size, rank_stride, num_segments, dtype, dev_id):
        seen["num_segments"] = num_segments
        return "tensor"

    monkeypatch.setattr(mnnvl, "pack_strided_memory", fake_pack)
    # A communicator for a different, larger layout, as get_comm() would leave behind.
    monkeypatch.setattr(
        _TestMnnvlMemory, "comm", _FakeComm(rank=1, size=4, membership=(0, 1, 2, 3))
    )

    assert obj.as_torch_strided_tensor(torch.uint64) == "tensor"
    assert seen["num_segments"] == record.comm_size == 2
    assert obj.local_mem_handle == record.mem_handles[record.comm_rank] == 11


def test_reserved_address_range_is_not_shared_across_communicator_sizes(
    comm_cache_cls, monkeypatch
):
    """A reserved range belongs to the rank count it was reserved for.

    The range is one slot of rank_stride bytes per rank, so free bytes inside a slot do not
    make it reusable on their own. A larger communicator would map its extra ranks past the
    end of the range, and a range shared by two rank counts would be handed to
    cuMemAddressFree with a length matching neither, since close_mnnvl_memory() reads that
    length off whichever allocation closes last. Before get_comm() could rebuild, the rank
    count could not change within a process and the byte check alone was sufficient.
    """
    stride = mnnvl.MnnvlMemory.fabric_page_size
    quarter = stride // 4
    _install_world(monkeypatch, {0: 2})
    cuda_stub = _FakeCuda(mnnvl.cuda, address=1 << 40)
    monkeypatch.setattr(mnnvl, "cuda", cuda_stub)

    comm_cache_cls.new_mnnvl_memory_address(
        _moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2), quarter
    )
    # What open_mnnvl_memory() would leave behind after placing one allocation.
    comm_cache_cls.current_mem_offset = quarter

    assert cuda_stub.reserved_sizes == [stride * 2]
    assert comm_cache_cls.current_address_comm_size == 2
    # Three quarters of the slot are free, so only the rank count separates these.
    assert comm_cache_cls._address_window_fits(quarter, 2)
    assert not comm_cache_cls._address_window_fits(quarter, 4)
    assert not comm_cache_cls._address_window_fits(quarter, 1)
    # A matching rank count does not excuse an allocation that overruns the slot.
    assert not comm_cache_cls._address_window_fits(stride, 2)
