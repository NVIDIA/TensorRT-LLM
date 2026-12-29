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

    def Allreduce(self, send, status, *, op):
        pass  # peers report the same status

    def Allgather(self, fields, rows):
        rows[:] = fields

    def allgather(self, value):
        if isinstance(value, int) and not isinstance(value, bool) and value == self.rank:
            return list(self.membership)
        return [value] * self.size


class _TestMnnvlMemory(mnnvl.MnnvlMemory):
    pass


def test_checkpoint_allgather_timeout_is_bounded(monkeypatch):
    orphaned_requests = {}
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
        isend=lambda value, **kwargs: send_request,
    )
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S", 0.0)

    with pytest.raises(TimeoutError, match="mapping readiness"):
        mnnvl._checkpoint_allgather(
            comm,
            None,
            operation="mapping readiness",
        )
    receive_request.Cancel.assert_called_once_with()
    receive_request.Free.assert_not_called()
    send_request.Cancel.assert_called_once_with()
    send_request.Free.assert_not_called()
    assert list(orphaned_requests.values()) == [[receive_request, send_request]]


def test_checkpoint_request_cleanup_retains_request_when_cancel_fails(monkeypatch):
    orphaned_requests = {}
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
    assert list(orphaned_requests.values()) == [[request]]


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


@pytest.mark.cpu_only
def test_late_rank_rejects_payload_from_timed_out_peer(monkeypatch):
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", {})
    comm = Mock()
    comm.Get_rank.return_value, comm.Get_size.return_value = 0, 2
    payload, decision = Mock(), Mock()
    payload.test.return_value = (True, True)
    decision.test.return_value = (True, False)
    decision.wait.side_effect = AssertionError("blocking confirmation")
    comm.irecv.side_effect = (
        lambda source, tag: decision if tag == mnnvl._MNNVL_DECISION_TAG else payload
    )
    comm.isend.return_value.test.return_value = (True, None)
    with pytest.raises(TimeoutError, match="peer timed out"):
        mnnvl._allocation_allgather(comm, True, operation="mapping readiness")


@pytest.mark.cpu_only
@pytest.mark.parametrize("fault", ["before_send", "receive", "send"])
def test_mnnvl_decision_retains_incomplete_requests(monkeypatch, fault):
    slots = {}
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", slots)
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(mnnvl, "_checkpoint_allgather", lambda *args, **kwargs: [1, 1, 1])
    comm = Mock()
    comm.Get_rank.return_value, comm.Get_size.return_value = 1, 3
    comm.irecv.return_value.test.return_value = (fault != "receive", True)
    comm.isend.return_value.test.return_value = (False, None)
    before = fault == "before_send"
    decide = Mock(side_effect=KeyboardInterrupt) if before else min
    with pytest.raises(KeyboardInterrupt if before else mnnvl._UnconfirmedDecision) as exc:
        mnnvl._allocation_allgather(comm, 1, operation="restore", decide=decide, bounded=True)
    assert mnnvl._unconfirmed(exc.value) == (not before)
    assert [(c.kwargs["dest"], c.args[0]) for c in comm.isend.call_args_list] == [
        (0, not before),
        (2, not before),
    ]
    (pending,) = slots.values()
    assert pending[2:] == [comm.isend.return_value] * 2
    assert pending[:2] == [None if fault == "send" else comm.irecv.return_value] * 2
    comm.isend.return_value.Cancel.assert_not_called()


@pytest.mark.cpu_only
def test_close_preserves_recycled_pointer(memory, monkeypatch):
    obj, record = memory
    record.state = mnnvl._MnnvlAllocationState.UNMAPPED
    allocations = type(obj).allocated_map
    replacement = Mock()

    def reuse(*args):
        assert obj.ptr not in allocations
        allocations[obj.ptr] = replacement

    monkeypatch.setattr(mnnvl.cuda, "CUdeviceptr", int)
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressFree", reuse)
    obj.close()
    assert allocations[obj.ptr] is replacement


@pytest.fixture
def memory(monkeypatch):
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
def test_failed_close_keeps_the_mapping_record_and_never_retries(memory) -> None:
    obj, record = memory
    mnnvl.cuda.cuMemUnmap.side_effect = [RuntimeError("unmap failed"), None]
    with pytest.raises(RuntimeError, match="unmap failed"):
        obj.close()
    obj.close()
    assert record.state is mnnvl.MnnvlAllocationState.BROKEN
    assert type(obj).allocated_map[obj.ptr] is record
    assert type(obj).address_refcnt[record.start_address] == 1
    assert mnnvl.cuda.cuMemUnmap.call_count == 2
    mnnvl.cuda.cuMemRelease.assert_called_once_with(22)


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


def test_checkpoint_restore_reuses_layout_with_fresh_handles(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    restored_comm = _FakeComm()
    create_and_map = Mock(return_value=[33, 44])
    monkeypatch.setattr(_TestMnnvlMemory, "_create_and_map_handles", create_and_map)

    assert obj.checkpoint_restore(restored_comm)

    create_and_map.assert_called_once_with(restored_comm, record, checkpoint=True)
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


@pytest.mark.cpu_only
def test_checkpoint_restore_reports_the_peer_diagnostic(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    comm = _FakeComm()
    gather = comm.allgather
    comm.allgather = lambda value: [None, "peer remap failed"] if value is None else gather(value)
    monkeypatch.setattr(type(obj), "_create_and_map_handles", Mock(return_value=[33, 44]))
    with pytest.raises(RuntimeError, match="peer remap failed"):
        obj.checkpoint_restore(comm)
    assert record.pending_comm is None
    assert record.mem_handles == [None, None]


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


@pytest.mark.cpu_only
def test_restore_uses_reserved_error_if_receive_post_and_diagnostic_fail(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", {})
    comm = Mock()
    comm.Get_size.return_value, comm.Get_rank.return_value = 2, 0
    comm.irecv.side_effect = OSError("post failed")
    monkeypatch.setattr(mnnvl._UnconfirmedDecision, "__init__", Mock(side_effect=MemoryError))
    monkeypatch.setattr(mnnvl, "_describe", Mock(side_effect=MemoryError))
    with pytest.raises(mnnvl.MnnvlCollectiveError) as exc:
        obj.checkpoint_restore(comm)
    assert exc.value is record.transport_error
    assert isinstance(exc.value.__cause__, OSError)
    assert record.state is mnnvl.MnnvlAllocationState.BROKEN
    comm.irecv.assert_called_once()
    comm.isend.assert_not_called()


@pytest.mark.cpu_only
def test_restore_retains_on_interrupt_after_gloo_confirmation(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    comm = mnnvl.ProcessGroupComm(Mock())
    monkeypatch.setattr(comm, "Get_rank", lambda: 0)
    monkeypatch.setattr(comm, "Get_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", Mock())
    monkeypatch.setattr(type(obj), "_create_and_map_handles", Mock(return_value=[33, 44]))
    exchange = mnnvl._process_group_exchange

    def gather(dst, src, **kwargs):
        rows = dst.view(2, -1)
        rows.copy_(src)
        if record.state is mnnvl.MnnvlAllocationState.UNMAPPED:
            rows[1, 1] = 1

    def interrupt(*args):
        result = exchange(*args)
        if record.state is mnnvl.MnnvlAllocationState.RESTORING:
            assert result is None
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(mnnvl, "_process_group_exchange", interrupt)
    mnnvl.cuda.cuMemUnmap.reset_mock()
    with pytest.raises(KeyboardInterrupt) as exc:
        obj.checkpoint_restore(comm)
    assert exc.value.__cause__ is record.marker
    assert record.state is mnnvl.MnnvlAllocationState.BROKEN
    assert record.mem_handles == [33, 44]
    mnnvl.cuda.cuMemUnmap.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("accepted", [False, True])
def test_checkpoint_restore_retains_only_possibly_accepted_mappings(memory, monkeypatch, accepted):
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", {})
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(
        _TestMnnvlMemory,
        "_create_and_map_handles",
        Mock(return_value=[33, 44]),
    )
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S", 0.0)

    pending = object()

    class Request:
        def __init__(self, result=pending):
            self.result = result

        def test(self):
            return (self.result is not pending, None if self.result is pending else self.result)

        def wait(self):
            raise AssertionError("restore must poll confirmations")

        def Cancel(self):
            pass

        def Free(self):
            pass

    class TimeoutComm(_FakeComm):
        def __init__(self):
            super().__init__()
            self.receive_requests = iter(
                [Request(1), Request(True), Request(None) if accepted else Request()]
            )
            self.decisions = 0

        def irecv(self, source, tag):
            if tag == mnnvl._MNNVL_DECISION_TAG:
                return Request(True)
            return next(self.receive_requests)

        def isend(self, value, dest, tag):
            if tag == mnnvl._MNNVL_DECISION_TAG:
                self.decisions += 1
                if self.decisions == 3 and accepted:
                    return Request()  # No reply. The send confirmation must time out.
            return Request(None)

    mnnvl.cuda.cuMemUnmap.reset_mock()
    with pytest.raises(
        mnnvl.MnnvlCollectiveError if accepted else TimeoutError, match="mapping readiness"
    ):
        obj.checkpoint_restore(TimeoutComm())

    assert record.state is mnnvl._MnnvlAllocationState.BROKEN
    assert record.pending_comm is None
    assert record.mem_handles == ([33, 44] if accepted else [None, None])
    assert [call.args[0] for call in mnnvl.cuda.cuMemUnmap.call_args_list] == (
        [] if accepted else [1032, 1288]
    )


@pytest.mark.parametrize("timeout", [mnnvl._MnnvlTimeout, TimeoutError])
def test_restore_only_skips_mapping_readiness_after_a_transport_timeout(
    memory, monkeypatch, timeout
):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(
        _TestMnnvlMemory,
        "_create_and_map_handles",
        Mock(side_effect=timeout("handle exchange timed out")),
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

    assert comm.allgather_count == (2 if timeout is mnnvl._MnnvlTimeout else 3)
    assert record.state is mnnvl._MnnvlAllocationState.BROKEN


def test_failed_frontend_restore_releases_unpublished_handles(memory, monkeypatch):
    obj, record = memory
    obj.checkpoint_prepare()
    monkeypatch.setattr(
        _TestMnnvlMemory,
        "_create_and_map_handles",
        Mock(return_value=[33, 44]),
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
        Mock(return_value=[33, 44]),
    )

    assert obj.checkpoint_restore(_FakeComm())
    mnnvl.cuda.cuMemUnmap.reset_mock()
    mnnvl.cuda.cuMemRelease.reset_mock()
    mnnvl.cuda.cuMemUnmap.side_effect = [RuntimeError("unmap failed"), None]
    mnnvl.cuda.cuMemRelease.side_effect = [None]

    obj._checkpoint_restore_failed()

    assert record.state is mnnvl._MnnvlAllocationState.BROKEN
    assert record.mem_handles == [33, None]
    assert record.pending_comm is None
    assert [call.args[0] for call in mnnvl.cuda.cuMemUnmap.call_args_list] == [1032, 1288]
    mnnvl.cuda.cuMemRelease.assert_called_once_with(44)


def test_checkpoint_restore_rejects_changed_rank_layout(memory):
    obj, _ = memory
    obj.checkpoint_prepare()

    with pytest.raises(RuntimeError, match="rank/size 1/2 != 0/2"):
        obj.checkpoint_restore(_FakeComm(rank=1))

    assert not obj.mapped


@pytest.mark.cpu_only
@pytest.mark.parametrize("interrupt", [False, True])
def test_mnnvl_moe_restore_publishes_all_workspaces_after_frontend_ready(monkeypatch, interrupt):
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

    if interrupt:
        synchronize.side_effect = KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            MnnvlMoe.checkpoint_restore(comm)
        initialize_workspace.assert_called_once_with(workspace_tensor, 0, 2)
        first.checkpoint_fail_closed.assert_called_once_with()
        first._checkpoint_restore_failed.assert_not_called()
        second._checkpoint_restore_failed.assert_called_once_with()
        for workspace in (first, second):
            workspace._checkpoint_restore_complete.assert_not_called()
        return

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


@pytest.mark.cpu_only
def test_mnnvl_moe_restore_continues_if_rollback_fails(monkeypatch):
    first, second = Mock(), Mock()
    first.checkpoint_restore.return_value = second.checkpoint_restore.return_value = True
    first._checkpoint_restore_failed.side_effect = RuntimeError("rollback failed")
    monkeypatch.setattr(MnnvlMoe, "moe_workspace", first)
    monkeypatch.setattr(MnnvlMoe, "moe_prepare_workspace", second)
    monkeypatch.setattr(MnnvlMoe, "moe_workspace_tensor", None)
    monkeypatch.setattr(
        torch.cuda, "synchronize", Mock(side_effect=RuntimeError("frontend failed"))
    )

    with pytest.raises(RuntimeError, match="frontend failed"):
        MnnvlMoe.checkpoint_restore(_FakeComm())

    first._checkpoint_restore_failed.assert_called_once_with()
    first.checkpoint_fail_closed.assert_called_once_with()
    second._checkpoint_restore_failed.assert_called_once_with()
    second.checkpoint_fail_closed.assert_not_called()
    for workspace in (first, second):
        workspace._checkpoint_restore_complete.assert_not_called()


@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt])
def test_mnnvl_moe_restore_failure_marks_earlier_workspace_broken(monkeypatch, exc):
    first = Mock()
    first.checkpoint_restore.return_value = True
    second = Mock()
    second.checkpoint_restore.side_effect = exc("second restore failed")
    monkeypatch.setattr(MnnvlMoe, "moe_workspace", first)
    monkeypatch.setattr(MnnvlMoe, "moe_prepare_workspace", second)

    with pytest.raises(exc, match="second restore failed"):
        MnnvlMoe.checkpoint_restore(_FakeComm())

    first.checkpoint_fail_closed.assert_called_once_with()
    first._checkpoint_restore_failed.assert_not_called()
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


@pytest.mark.cpu_only
def test_failed_address_free_retires_window_before_release(memory, monkeypatch):
    obj, record = memory
    cls = type(obj)
    monkeypatch.setattr(cls, "current_address_comm_size", record.comm_size)
    monkeypatch.setattr(cls, "_pending_windows", {})
    warn = Mock(side_effect=MemoryError)
    monkeypatch.setattr(mnnvl.logger, "warning", warn)
    monkeypatch.setattr(mnnvl.cuda, "CUdeviceptr", int)

    def fail_free(ptr, length):
        assert not cls._address_window_fits(64, 2)
        raise RuntimeError("address free failed")

    free = Mock(side_effect=fail_free)
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressFree", free)

    assert cls._address_window_fits(64, 2)
    with pytest.raises(RuntimeError, match="address free failed"):
        obj.close()
    obj.close()
    free.assert_called_once_with(1000, 512)
    assert record.state is mnnvl.MnnvlAllocationState.BROKEN
    assert not cls._address_window_fits(64, 2)
    assert cls._pending_windows[id(record)] is record
    assert record.start_address not in cls.address_refcnt
    warn.assert_called_once()
    assert "base=1000 size=512" in warn.call_args.args[0]
    assert obj.ptr not in cls.allocated_map


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "window",
    [
        "clean",
        "shared",
        "new",
        "recycled",
        "unknown",
        "import",
        "import_free",
        "import_cancel",
        "mapping_cancel",
        "terminal_oom",
        "publish",
    ],
)
def test_create_and_map_handles_cleans_partial_allocation(memory, monkeypatch, window):
    obj, record = memory
    cls = type(obj)
    comm = record.comm
    monkeypatch.setattr(cls, "_pending_imports", {})
    monkeypatch.setattr(cls, "_pending_windows", {})
    monkeypatch.setattr(cls, "get_comm", Mock(return_value=comm))
    monkeypatch.setattr(cls, "current_address_comm_size", 2)
    monkeypatch.setattr(cls, "get_allocation_granularity", Mock(return_value=64))
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", Mock())
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressReserve", Mock(return_value=4096))
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressFree", Mock())
    monkeypatch.setattr(mnnvl.cuda, "CUdeviceptr", int)
    fresh = window in ("new", "import_free", "import_cancel")
    if fresh:
        cls.current_mem_offset = 240
    ptr = 4096 if fresh else record.start_address + cls.current_mem_offset
    size = 64
    if window == "recycled":
        # Finalization can release the old reservation just before CUDA reuses its base.
        def recycle(*args):
            record.state = mnnvl.MnnvlAllocationState.UNMAPPED
            obj.close()
            return record.start_address

        monkeypatch.setattr(mnnvl.cuda, "cuMemAddressReserve", recycle)
        ptr = record.start_address
        size = record.rank_stride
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
    # A returned error proves the second map failed. A binding exception
    # instead leaves the operation's outcome unknown.
    refusal = object()

    def check(result):
        if result is refusal:
            raise RuntimeError("map failed")
        return result

    monkeypatch.setattr(mnnvl, "_check_cu_result", check)
    map_memory = Mock(
        side_effect=[None, MemoryError("map failed") if window == "unknown" else refusal]
    )
    unmap_memory = Mock(return_value=None)
    release_memory = Mock(return_value=None)
    monkeypatch.setattr(mnnvl.cuda, "cuMemMap", map_memory)
    monkeypatch.setattr(mnnvl.cuda, "cuMemSetAccess", Mock(return_value=None))
    monkeypatch.setattr(mnnvl.cuda, "cuMemUnmap", unmap_memory)
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", release_memory)

    mapping = _moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2)
    if window == "publish":
        assign = mnnvl._MnnvlAllocationRecord.__setattr__

        def interrupt(self, attr, value):
            if attr == "state" and value is mnnvl.MnnvlAllocationState.MAPPED:
                raise KeyboardInterrupt
            assign(self, attr, value)

        monkeypatch.setattr(mnnvl._MnnvlAllocationRecord, "__setattr__", interrupt)
        map_memory.side_effect = None
        with pytest.raises(KeyboardInterrupt) as exc:
            cls.open_mnnvl_memory(mapping, size)
        assert mnnvl._unconfirmed(exc.value)
        assert cls.allocated_map[ptr].state is mnnvl.MnnvlAllocationState.BROKEN
        assert cls.allocated_map[ptr].mem_handles == [11, 22]
        unmap_memory.assert_not_called()
        release_memory.assert_not_called()
        return
    if window == "terminal_oom":
        # A peer lost an import. The local mapping is safe to roll back.
        map_memory.side_effect = None
        gather = comm.allgather

        def peer_veto(value):
            if isinstance(value, int) and not isinstance(value, bool) and map_memory.called:
                return [value, -1]
            return gather(value)

        comm.allgather = peer_veto
        monkeypatch.setattr(mnnvl, "_MnnvlCancelled", Mock(side_effect=MemoryError))
        with pytest.raises(mnnvl.MnnvlRollbackError) as exc:
            cls.open_mnnvl_memory(mapping, size)
        assert isinstance(exc.value.__cause__, MemoryError)
        assert unmap_memory.call_count == release_memory.call_count == 2
        assert ptr not in cls.allocated_map
        return
    if window == "mapping_cancel":
        original = mnnvl._allocation_allgather

        def fail_mapping(*args, operation, **kwargs):
            if operation == "mapping readiness":
                raise mnnvl.MnnvlCollectiveError("mapping vote")
            assert operation != "allocation rollback"
            return original(*args, operation=operation, **kwargs)

        monkeypatch.setattr(mnnvl, "_allocation_allgather", fail_mapping)
        mnnvl.cuda.cuMemImportFromShareableHandle.side_effect = KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt) as exc:
            cls.open_mnnvl_memory(mapping, size)
        assert isinstance(exc.value.__cause__, mnnvl.MnnvlCollectiveError)
        return
    if window in ("import_free", "import_cancel"):
        cancelled = window == "import_cancel"
        monkeypatch.setattr(mnnvl, "_describe", Mock(side_effect=MemoryError))
        mnnvl.cuda.cuMemAddressFree.side_effect = KeyboardInterrupt if cancelled else RuntimeError
        mnnvl.cuda.cuMemImportFromShareableHandle.side_effect = MemoryError("unknown import")
        with pytest.raises(KeyboardInterrupt if cancelled else mnnvl.MnnvlRollbackError) as exc:
            cls.open_mnnvl_memory(mapping, size)
        terminal = exc.value.__cause__ if cancelled else exc.value
        assert isinstance(terminal, mnnvl.MnnvlRollbackError)
        assert isinstance(terminal.__cause__, MemoryError)
        assert str(terminal.__cause__) == "unknown import"
        mnnvl.cuda.cuMemAddressFree.assert_called_once()
        release_memory.assert_called_once_with(11)
        return
    if window == "import":
        mnnvl.cuda.cuMemImportFromShareableHandle.side_effect = MemoryError("import failed")
        with pytest.raises(mnnvl.MnnvlRollbackError, match="import failed"):
            cls.open_mnnvl_memory(_moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2), size)
        release_memory.assert_called_once_with(11)
        unmap_memory.assert_called_once_with(ptr, size)
        assert cls.current_start_address + cls.current_mem_offset == ptr
        (pending,) = cls._pending_imports.values()
        assert pending.importing_rank == 1
        return
    if window not in ("clean", "unknown"):
        unmap_memory.side_effect = RuntimeError("unmap failed")
    with pytest.raises(RuntimeError, match="map failed"):
        cls.open_mnnvl_memory(_moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2), size)
    unmap_memory.assert_called_once_with(ptr, size)
    if window == "clean":
        assert [call.args[0] for call in release_memory.call_args_list] == [11, 22]
        assert record.start_address + cls.current_mem_offset == ptr
        return

    # An uncertain mapping must never be reused or freed with a sibling allocation.
    assert not cls._address_window_fits(64, 2)
    if window == "recycled":
        assert cls.address_refcnt == {record.start_address: 1}
        assert cls.allocated_map[ptr].state is mnnvl.MnnvlAllocationState.BROKEN
        mnnvl.cuda.cuMemAddressFree.assert_called_once_with(1000, 512)
        return
    mnnvl.cuda.cuMemAddressFree.assert_not_called()
    from tensorrt_llm._torch.memory.monitor.providers.mnnvl import MnnvlProvider

    provider = MnnvlProvider()
    monkeypatch.setattr(provider, "_maps", lambda: [cls.allocated_map])
    entries = provider.collect()
    assert any(entry.size_bytes is None for entry in entries) == (window != "unknown")
    assert cls.allocated_map[ptr].state is mnnvl.MnnvlAllocationState.BROKEN
    release_memory.assert_called_once_with(11 if window == "unknown" else 22)
    unmap_memory.side_effect = None
    obj.close()
    if window in ("shared", "unknown"):
        mnnvl.cuda.cuMemAddressFree.assert_not_called()
    else:
        mnnvl.cuda.cuMemAddressFree.assert_called_once_with(1000, 512)


def _test_record(comm):
    return mnnvl._MnnvlAllocationRecord(comm, 2, 0, (0, 1), 64, [], 1000, 256, 32)


@pytest.mark.cpu_only
def test_create_and_map_handles_releases_local_handle_on_export_failure(monkeypatch):
    comm = Mock()
    comm.irecv.return_value.test.side_effect = [(True, None), (True, True), (True, 0), (True, True)]
    comm.isend.return_value.test.return_value = (True, None)
    comm.Get_rank.return_value = 0
    comm.Get_size.return_value = 2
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
        _TestMnnvlMemory._create_and_map_handles(comm, _test_record(comm))

    release_memory.assert_called_once_with(11)
    comm.allgather.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("errno_value", "expected_hint"),
    [
        (None, "syscall lookup"),
        (mnnvl.errno.EPERM, "--cap-add=SYS_PTRACE"),
        (mnnvl.errno.ENOSYS, "requires Linux 5.6+"),
    ],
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
    syscall = Mock(side_effect=[11, -1])

    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(
        mnnvl.MnnvlMemory,
        "get_allocation_prop",
        Mock(return_value=allocation_prop),
    )
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", Mock(return_value=0))
    monkeypatch.setattr(mnnvl.cuda, "cuMemCreate", Mock(return_value=11))
    monkeypatch.setattr(
        mnnvl.cuda,
        "cuMemExportToShareableHandle",
        Mock(return_value=(mnnvl.cuda.CUresult.CUDA_SUCCESS, 100)),
    )
    monkeypatch.setattr(
        mnnvl, "_check_cu_result", lambda result: result[1] if isinstance(result, tuple) else result
    )
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", Mock(return_value=None))
    monkeypatch.setattr(mnnvl.ctypes, "CDLL", Mock(return_value=SimpleNamespace(syscall=syscall)))
    if errno_value is None:
        monkeypatch.setattr(mnnvl.ctypes, "CDLL", Mock(side_effect=OSError("syscall lookup")))
    monkeypatch.setattr(mnnvl.ctypes, "get_errno", Mock(return_value=errno_value))
    close_fd = Mock()
    monkeypatch.setattr(mnnvl.os, "close", close_fd)

    with pytest.raises(RuntimeError, match=expected_hint):
        _TestMnnvlMemory._create_and_map_handles(comm, _test_record(comm))

    assert comm.allgather.call_count == 2
    expected_fds = [100] if errno_value is None else [11, 100]
    assert [call.args[0] for call in close_fd.call_args_list] == expected_fds


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "phase",
    [
        "none",
        "success",
        "rollback",
        "export",
        "import",
        "unpublished",
        "drain",
        "close",
        "remote_close",
    ],
)
def test_create_and_map_handles_preserves_failure_during_fd_cleanup(monkeypatch, phase):
    interrupted = phase in ("success", "rollback")
    monkeypatch.setattr(_TestMnnvlMemory, "_pending_imports", {})
    monkeypatch.setattr(mnnvl.MnnvlMemory, "_pending_exports", {})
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
    syscall = Mock(side_effect=[11, 21])

    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(
        mnnvl.MnnvlMemory,
        "get_allocation_prop",
        Mock(return_value=allocation_prop),
    )
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", Mock(return_value=0))
    monkeypatch.setattr(mnnvl.cuda, "cuMemCreate", Mock(return_value=11))
    monkeypatch.setattr(
        mnnvl.cuda,
        "cuMemExportToShareableHandle",
        Mock(return_value=(mnnvl.cuda.CUresult.CUDA_SUCCESS, 100)),
    )
    monkeypatch.setattr(
        mnnvl, "_check_cu_result", lambda result: result[1] if isinstance(result, tuple) else result
    )
    monkeypatch.setattr(mnnvl.cuda, "CUmemAccessDesc", Mock(return_value=access_desc))
    monkeypatch.setattr(
        mnnvl.cuda,
        "cuMemMap",
        Mock(
            side_effect=None
            if phase in ("success", "close", "remote_close")
            else RuntimeError("map failed")
        ),
    )
    monkeypatch.setattr(mnnvl.cuda, "cuMemImportFromShareableHandle", Mock(return_value=22))
    monkeypatch.setattr(mnnvl.cuda, "cuMemSetAccess", Mock())
    monkeypatch.setattr(mnnvl.cuda, "cuMemUnmap", Mock())
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", Mock(return_value=None))
    monkeypatch.setattr(mnnvl.ctypes, "CDLL", Mock(return_value=SimpleNamespace(syscall=syscall)))
    close_fd = Mock(
        side_effect=[
            KeyboardInterrupt() if interrupted else None,
            OSError("close failed") if phase != "close" else None,
            OSError("export close") if phase == "close" else None,
        ]
    )
    monkeypatch.setattr(
        mnnvl,
        "os",
        SimpleNamespace(close=close_fd, getpid=mnnvl.os.getpid, strerror=mnnvl.os.strerror),
    )

    record = _test_record(comm)
    if phase == "drain":
        # Losing even the iterator for FD cleanup must not skip the handle loop.
        class DrainFailure(MemoryError):
            def __bool__(self):
                raise AssertionError("must not test exception truthiness")

        monkeypatch.setattr(record, "drain_fds", Mock(side_effect=DrainFailure))
        with pytest.raises(mnnvl.MnnvlRollbackError, match="map failed"):
            _TestMnnvlMemory._create_and_map_handles(comm, record)
        assert record.state is mnnvl.MnnvlAllocationState.BROKEN
        assert record.mem_handles == [11, None]
        assert record.exported is not None
        return
    if phase == "unpublished":

        def check(result):
            if isinstance(result, tuple):
                raise KeyboardInterrupt
            return result

        monkeypatch.setattr(mnnvl, "_check_cu_result", check)
        with pytest.raises(KeyboardInterrupt):
            _TestMnnvlMemory._create_and_map_handles(comm, record)
        close_fd.assert_called_once_with(100)
        assert not mnnvl.MnnvlMemory._pending_exports
        return
    if phase in ("export", "import"):
        from tensorrt_llm._torch.memory.monitor.providers.mnnvl import MnnvlProvider

        gather = comm.allgather.side_effect

        def fail_exchange(value):
            if isinstance(value, dict) == (phase == "export"):
                raise RuntimeError("lost transport")
            return gather(value)

        comm.allgather.side_effect = fail_exchange
        with pytest.raises(mnnvl.MnnvlCollectiveError, match="lost transport"):
            _TestMnnvlMemory._create_and_map_handles(comm, record)
        assert all(call.args[0] != 100 for call in close_fd.call_args_list)
        mnnvl.cuda.cuMemRelease.assert_called_once_with(11)
        provider = MnnvlProvider()
        record.state = mnnvl.MnnvlAllocationState.BROKEN
        for maps in ([], [{1032: record}]):
            monkeypatch.setattr(provider, "_maps", lambda: maps)
            entries = provider.collect()
            assert entries[0].size_bytes == 0
            assert entries[1].size_bytes is None and entries[1].note.startswith("64 bytes")
        return

    if phase == "remote_close":
        with pytest.raises(mnnvl.MnnvlRollbackError, match="close failed"):
            _TestMnnvlMemory._create_and_map_handles(comm, record)
        assert record.pending_fds == ([None, None], [None, 21])
        assert _TestMnnvlMemory._pending_imports[record.key] is record
        assert not mnnvl.MnnvlMemory._pending_exports
        assert [call.args[0] for call in close_fd.call_args_list] == [11, 21, 100]
        return
    expected = mnnvl.MnnvlRollbackError if phase == "close" else RuntimeError
    with pytest.raises(
        KeyboardInterrupt if interrupted else expected,
        match=None if interrupted else "export close" if phase == "close" else "map failed",
    ):
        _TestMnnvlMemory._create_and_map_handles(comm, record)
    assert bool(mnnvl.MnnvlMemory._pending_exports) == (phase == "close")
    assert mnnvl.cuda.cuMemUnmap.call_count == (
        2 if phase in ("success", "close", "remote_close") else 0
    )
    assert [c.args for c in syscall.call_args_list] == [(434, 1001, 0), (438, 11, 101, 0)]

    assert comm.allgather.call_count == 2
    assert [call.args[0] for call in close_fd.call_args_list] == [11, 21, 100]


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
    """Stands in for the driver module, faking only the one call this file reaches.

    new_mnnvl_memory_address() reserves virtual address space; everything else,
    _check_cu_result's CUresult lookup included, is served by the real module.
    """

    def __init__(self, real, address):
        self._real = real
        self._address = address
        self.reserved_sizes = []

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


@pytest.mark.cpu_only
@pytest.mark.parametrize("new_window", [False, True])
def test_last_owner_exits_during_allocation_setup(memory, monkeypatch, new_window):
    owner, record = memory
    cls = type(owner)
    mapping = _moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2)
    monkeypatch.setattr(cls, "current_address_comm_size", 2)
    monkeypatch.setattr(cls, "get_comm", Mock(return_value=record.comm))
    monkeypatch.setattr(cls, "get_allocation_granularity", lambda dev: 64)
    monkeypatch.setattr(cls, "_create_and_map_handles", Mock(return_value=[11, 22]))
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", Mock())
    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", lambda: 0)
    monkeypatch.setattr(mnnvl.cuda, "CUdeviceptr", int)
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressReserve", Mock(return_value=4096))
    free = Mock()
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressFree", free)

    def gather(value):
        if isinstance(value, tuple):
            owner.close()
            return [value, (1, 64, 64, None)]
        return [value, value]

    record.comm.allgather = gather
    if new_window:
        with pytest.raises(RuntimeError, match="Inconsistent"):
            cls(mapping, 256)
        assert [call.args[0] for call in free.call_args_list] == [1000, 4096]
        assert not cls._address_window_fits(64, 2)
    else:
        buf = cls(mapping, 64)
        free.assert_not_called()
        cls._create_and_map_handles.assert_called_once_with(record.comm, cls.allocated_map[buf.ptr])
        buf.close()
        free.assert_called_once_with(1000, 512)
    assert not cls.address_refcnt and not cls.allocated_map


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "failure",
    [
        "local",
        "unknown_reservation",
        "owner",
        "marker",
        "peer",
        "timeout",
        "collective",
        "collective_interrupt",
        "free",
        "record",
        "size",
        "preallocated",
    ],
)
def test_peer_buffers_agree_on_address_setup_before_handle_exchange(
    comm_cache_cls, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    cls = comm_cache_cls
    comm = _FakeComm()
    monkeypatch.setattr(cls, "_pending_windows", {})
    if failure == "owner":

        def assign(self, name, value):
            if name == "rank_stride":
                raise MemoryError("owner")
            object.__setattr__(self, name, value)

        monkeypatch.setattr(cls, "__setattr__", assign)
    if failure == "marker":
        monkeypatch.setattr(mnnvl, "_UnconfirmedDecision", Mock(side_effect=MemoryError))
    if failure == "record":

        class FullTable(dict):
            def __setitem__(self, ptr, record):
                raise MemoryError("cannot track buffer")

        monkeypatch.setattr(cls, "allocated_map", FullTable())
    mapping = _moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2)
    cls.current_start_address, cls.current_rank_stride = 1024, 256
    cls.address_refcnt[1024] = 1
    cls.current_mem_offset, cls.current_address_comm_size = 240, 2
    if failure == "preallocated":
        # The caller owns this reservation until an allocation succeeds.
        cls.address_refcnt.clear()
        cls.current_mem_offset = 0
    monkeypatch.setattr(mnnvl, "TpMnnvlMemory", cls)
    monkeypatch.setattr(cls, "get_comm", Mock(return_value=comm))
    monkeypatch.setattr(cls, "get_allocation_granularity", Mock(return_value=64))
    monkeypatch.setattr(cls, "_create_and_map_handles", Mock())
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", Mock())
    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", lambda: 0)
    monkeypatch.setattr(mnnvl.cuda, "CUdeviceptr", int)

    def check(result):
        if result == -1:
            raise RuntimeError("reserve")
        return result

    monkeypatch.setattr(mnnvl, "_check_cu_result", check)
    reserve = Mock(
        return_value=-1 if failure == "local" else 4096,
        side_effect=MemoryError if failure == "unknown_reservation" else None,
    )
    free = Mock(side_effect=RuntimeError("free") if failure == "free" else None)
    if failure == "collective_interrupt":
        free.side_effect = KeyboardInterrupt
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressReserve", reserve)
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressFree", free)
    warn = Mock()
    monkeypatch.setattr(mnnvl.logger, "warning", warn)

    def gather(value: object) -> list[object]:
        if value is None:
            assert failure in ("local", "record", "unknown_reservation", "owner", "marker")
        if isinstance(value, tuple) and len(value) == 4:
            assert value[:3] == (0, 33, 64)
            assert (value[3] is not None) == (failure in ("local", "record"))
            if failure in ("record", "size"):
                return [value, (1, 33 if failure == "record" else 34, 64, None)]
            if failure == "timeout":
                raise TimeoutError("setup")
            if failure in ("collective", "collective_interrupt"):
                raise RuntimeError("exchange")
            return [value, (1, 33, 64, None if failure == "local" else "reserve")]
        return [value, value]

    comm.allgather = Mock(side_effect=gather)
    if failure in ("timeout", "collective", "collective_interrupt"):
        expected = TimeoutError if failure == "timeout" else mnnvl.MnnvlCollectiveError
        if failure == "collective_interrupt":
            with pytest.raises(KeyboardInterrupt) as interrupted:
                PeerBuffers.create(mapping, 33, PeerTransport.MNNVL)
            assert mnnvl._transport_failed(interrupted.value)
        else:
            with pytest.raises(expected, match="setup"):
                PeerBuffers.create(mapping, 33, PeerTransport.MNNVL)
        comm.allgather.assert_called_once()
    elif failure == "unknown_reservation":
        with pytest.raises(mnnvl.RuntimeInitError):
            PeerBuffers.create(mapping, 33, PeerTransport.MNNVL)
    elif failure == "free":
        with pytest.raises(RuntimeError, match="rollback"):
            PeerBuffers.create(mapping, 33, PeerTransport.MNNVL)
    else:
        assert PeerBuffers.create(mapping, 33, PeerTransport.MNNVL) is None

    cls._create_and_map_handles.assert_not_called()
    if failure == "preallocated":
        reserve.assert_not_called()
        free.assert_not_called()
        assert cls.current_start_address == 1024 and not cls.address_refcnt
        return
    assert bool(cls._pending_windows) == (
        failure in ("free", "unknown_reservation", "collective_interrupt")
    )
    if failure in ("local", "unknown_reservation", "marker"):
        free.assert_not_called()
    else:
        free.assert_called_once_with(4096, 2 * cls.fabric_page_size)
    assert (cls.current_start_address, cls.current_rank_stride) == (1024, 256)
    assert (cls.current_mem_offset, cls.current_address_comm_size) == (240, 2)
    assert not cls.allocated_map
    if failure in ("free", "collective_interrupt"):
        warn.assert_called_once()
    else:
        warn.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("fault", ["packet", "receive", "layout_view", "pack", "transport"])
def test_peer_buffers_prepare_gloo_storage_before_export(comm_cache_cls, monkeypatch, fault):
    import weakref

    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    cls = comm_cache_cls
    mapping = _moe_mapping(0, tp_size=2, pp_size=2, moe_ep_size=2)
    comm = mnnvl.ProcessGroupComm(Mock())
    monkeypatch.setattr(comm, "Get_rank", lambda: 0)
    monkeypatch.setattr(comm, "Get_size", lambda: 2)
    monkeypatch.setattr(mnnvl, "TpMnnvlMemory", cls)
    monkeypatch.setattr(cls, "get_comm", Mock(return_value=comm))
    monkeypatch.setattr(cls, "get_allocation_granularity", lambda dev: 64)
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", Mock())
    monkeypatch.setattr(mnnvl.MnnvlMemory, "dev_id", 0)
    prop = SimpleNamespace(
        requestedHandleTypes=mnnvl.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    )
    monkeypatch.setattr(mnnvl.MnnvlMemory, "get_allocation_prop", lambda dev: prop)
    monkeypatch.setattr(mnnvl, "_check_cu_result", lambda result: result)
    monkeypatch.setattr(mnnvl.cuda, "cuCtxGetDevice", lambda: 0)
    monkeypatch.setattr(mnnvl.cuda, "CUdeviceptr", int)
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressReserve", Mock(return_value=4096))
    monkeypatch.setattr(mnnvl.cuda, "cuMemAddressFree", Mock())
    monkeypatch.setattr(mnnvl.cuda, "cuMemCreate", Mock(return_value=11))
    monkeypatch.setattr(mnnvl.cuda, "cuMemRelease", Mock())
    monkeypatch.setattr(
        mnnvl.cuda, "cuMemExportToShareableHandle", lambda *args: SimpleNamespace(data=b"handle")
    )
    empty, from_numpy = mnnvl.np.empty, torch.from_numpy
    votes, gathers = [], []

    def allocate(shape, **kwargs):
        if fault == "receive" and shape == (2, 512):
            raise MemoryError
        return empty(shape, **kwargs)

    def view(array):
        if fault == "layout_view" and array.size == 4:
            raise MemoryError
        return from_numpy(array)

    def fail(*args, **kwargs):
        raise MemoryError

    def gather(dst, src, **kwargs):
        gathers.append(src.numel())
        if src.numel() == 512:
            raise OSError("lost group")
        dst.view(2, -1).copy_(src)

    monkeypatch.setattr(mnnvl.np, "empty", allocate)
    monkeypatch.setattr(torch, "from_numpy", view)
    if fault == "packet":
        monkeypatch.setattr(mnnvl.np, "zeros", fail)
    if fault == "pack":
        monkeypatch.setattr(mnnvl.msgpack, "packb", fail)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t, **kw: votes.append(t))

    def attempt():
        previous = torch.empty(1)
        assert PeerBuffers.create(mapping, 33, PeerTransport.MNNVL) is None
        return weakref.ref(previous)

    if fault == "transport":
        with pytest.raises(mnnvl.MnnvlCollectiveError, match="lost group"):
            PeerBuffers.create(mapping, 33, PeerTransport.MNNVL)
        assert gathers == [4, 512]
    else:
        # A saved exception must not pin the previous output until cyclic GC.
        previous = attempt()
        assert previous() is None
        assert 512 not in gathers
    cls.get_comm.assert_called_once_with(mapping)
    assert votes and all(t is votes[0] for t in votes)
    assert not cls.allocated_map and not cls.address_refcnt
    assert mnnvl.cuda.cuMemAddressFree.call_count == mnnvl.cuda.cuMemAddressReserve.call_count
    if fault in ("pack", "transport"):
        mnnvl.cuda.cuMemRelease.assert_called_once_with(11)
    else:
        mnnvl.cuda.cuMemCreate.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", ["status", "layout", "handle", "oversize", "bad_length", "peer_decode"]
)
def test_mnnvl_process_group_exchange(monkeypatch, case):
    comm = mnnvl.ProcessGroupComm(Mock())
    monkeypatch.setattr(comm, "Get_rank", lambda: 0)
    monkeypatch.setattr(comm, "Get_size", lambda: 2)
    value = {
        "status": -1,
        "layout": (0, 64, 4096, None),
        "oversize": bytes(4096),
    }.get(case, {"handle": bytes(range(64)), "is_fabric": True, "pid": 12})
    peer = {
        "status": 1,
        "layout": (1, 128, 8192, None),
    }.get(case, {"handle": bytes(reversed(range(64))), "is_fabric": True, "pid": 34})
    gathered = False
    confirmations = []

    def gather(dst, src, *, group):
        nonlocal gathered
        local, remote = dst.view(2, -1)
        local.copy_(src)
        remote.zero_()
        if isinstance(peer, int):
            remote[1] = peer
        else:
            data = mnnvl.msgpack.packb(peer, use_bin_type=True)
            remote[0] = len(data)
            remote[1:].view(torch.uint8)[: len(data)] = torch.tensor(list(data), dtype=torch.uint8)
        if case == "bad_length":
            dst.view(2, -1)[1, 0] = dst.numel() * dst.element_size()
        gathered = True

    def reduce(status, *, op, group):
        if gathered:
            confirmations.append(status.item())
        if gathered and case == "peer_decode":
            status.fill_(-1)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    if case == "oversize":
        with pytest.raises(ValueError, match="too large"):
            mnnvl._process_group_exchange(comm, value, None)
        assert not gathered
    elif case == "bad_length":
        with pytest.raises(ValueError, match="Invalid MNNVL setup payload length"):
            mnnvl._process_group_exchange(comm, value, None)
        assert confirmations == [-1]
    elif case == "peer_decode":
        with pytest.raises(RuntimeError, match="peer could not decode"):
            mnnvl._process_group_exchange(comm, value, None)
    else:
        assert mnnvl._process_group_exchange(comm, value, None) == [value, peer]


@pytest.mark.cpu_only
@pytest.mark.parametrize("local", [False, True])
def test_mnnvl_layout_storage_refusal_skips_gloo_gather(monkeypatch, local):
    from tensorrt_llm._torch.distributed import peer_buffers

    comm = mnnvl.ProcessGroupComm(Mock())
    monkeypatch.setattr(comm, "Get_rank", lambda: 0)
    monkeypatch.setattr(comm, "Get_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", Mock())
    vote = peer_buffers._PeerVote(comm)

    def reduce(status, **kwargs):
        assert status.item() == (0 if local else peer_buffers._READY)
        status.fill_(0)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    gather = Mock()
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    if local:
        monkeypatch.setattr(torch, "from_numpy", Mock(side_effect=MemoryError))
    assert vote._gather((0, 4096, 4096, 0), allow_refusal=True) is None
    gather.assert_not_called()


@pytest.mark.cpu_only
def test_failed_process_group_vote_storage_still_reports_failure(monkeypatch):
    from tensorrt_llm._torch.distributed import peer_buffers

    comm = mnnvl.ProcessGroupComm(Mock())
    monkeypatch.setattr(comm, "Get_rank", lambda: 0)
    monkeypatch.setattr(comm, "Get_size", lambda: 2)
    monkeypatch.setattr(torch, "from_numpy", Mock(side_effect=MemoryError))
    reduce = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)

    with pytest.raises(RuntimeError, match="prepare TP setup vote") as exc:
        peer_buffers._PeerVote(comm)

    assert isinstance(exc.value.__cause__, MemoryError)
    reduce.assert_called_once()
    assert reduce.call_args.args[0].item() == peer_buffers._UNSAFE


@pytest.mark.cpu_only
@pytest.mark.parametrize("outcome", ["no_memory", "refused", "transport", "rollback"])
def test_tp2_allreduce_caches_only_agreed_fallback(monkeypatch, outcome):
    from tensorrt_llm._torch.custom_ops import torch_custom_ops
    from tensorrt_llm._torch.distributed import ll_exchange, ops
    from tensorrt_llm._torch.distributed.tp2_allreduce import Tp2AllReduceNorm

    mapping = Mapping(world_size=2, rank=0, tp_size=2)
    attrs = dict(
        allreduce_tp2_fused_norm=True, allreduce_hidden_size=4096, allreduce_max_num_tokens=2048
    )
    monkeypatch.setattr(ops, "get_model_extra_attrs", lambda: attrs)
    monkeypatch.setattr(torch_custom_ops, "AllReduceRunner", SimpleNamespace())
    monkeypatch.setattr(ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(ops, "get_allreduce_workspace", lambda mapping: None)
    monkeypatch.setattr(ops.AllReduce, "tp2_fused_norm_kernels", {})
    monkeypatch.setattr(Tp2AllReduceNorm, "is_supported", Mock(return_value=True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(multi_processor_count=1)
    )

    # The owner reports rank zero on a clean rollback after a local allocation failure.
    error = MemoryError("control buffer")
    monkeypatch.setattr(torch, "zeros", Mock(side_effect=error))
    confirm = Mock(return_value=0)
    buffers = SimpleNamespace(owner=SimpleNamespace(confirm=confirm))
    create = Mock(return_value=None if outcome == "no_memory" else buffers)
    monkeypatch.setattr(ll_exchange._PeerBuffers, "create", create)
    expected = None
    if outcome == "transport":
        expected = mnnvl.MnnvlCollectiveError("exchange")
        create.side_effect = expected
    elif outcome == "rollback":
        expected = mnnvl.MnnvlRollbackError("release")
        confirm.side_effect = expected

    def build():
        return ops.AllReduce(mapping, ops.AllReduceStrategy.TWOSHOT, torch.bfloat16)

    if expected is not None:
        with pytest.raises(type(expected)) as exc:
            build()
        assert exc.value is expected
        assert not ops.AllReduce.tp2_fused_norm_kernels
    else:
        assert build().tp2_allreduce is None
        assert build().tp2_allreduce is None
    create.assert_called_once()
    if outcome in ("refused", "rollback"):
        confirm.assert_called_once_with(error)
    else:
        confirm.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("rollback", [False, True])
def test_tp_exchange_never_caches_a_failed_collective(monkeypatch, rollback):
    from tensorrt_llm import _utils
    from tensorrt_llm._torch.distributed import ll_exchange
    from tensorrt_llm._torch.distributed.tp2_allreduce import Tp2AllReduceNorm, Tp2Unavailable

    mapping = Mapping(world_size=2, rank=0, tp_size=2, gpus_per_node=1)
    monkeypatch.setattr(_utils, "mpi_disabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=1)
    )
    monkeypatch.setattr(mnnvl.MnnvlMemory, "supports_mnnvl", lambda: True)
    monkeypatch.setattr(ll_exchange, "_GROUP_EXCHANGES", {})
    monkeypatch.setattr(ll_exchange, "_EXCHANGES", {})

    def fail_allocation(*args):
        if rollback:
            raise mnnvl.MnnvlRollbackError("release")
        comm.Allreduce = Mock(side_effect=AssertionError("reused failed communicator"))
        raise mnnvl.MnnvlCollectiveError("export")

    allocator = Mock(side_effect=fail_allocation)
    monkeypatch.setattr(mnnvl, "TpMnnvlMemory", allocator)
    for create in (
        lambda: ll_exchange.get_tp_group_exchange(mapping, 2, 4096, 1, 1),
        lambda: ll_exchange.create_tp_key_exchange(mapping, 64),
        lambda: Tp2AllReduceNorm(mapping, 4096, 4096),
    ):
        comm = _FakeComm()
        allocator.get_comm.return_value = comm
        if rollback:
            with pytest.raises(RuntimeError, match="rollback") as exc:
                create()
            assert not isinstance(exc.value, Tp2Unavailable)
        else:
            with pytest.raises(mnnvl.MnnvlCollectiveError, match="export"):
                create()
        assert not ll_exchange._GROUP_EXCHANGES and not ll_exchange._EXCHANGES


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


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "outcome", ["ready", "reservation", "refusal", "initialize", "fence", "report", "close"]
)
def test_helix_workspace_requires_mnnvl_readiness(monkeypatch, outcome):
    from unittest.mock import ANY

    from tensorrt_llm._torch.distributed import ops

    mapping = Mapping(world_size=2, rank=0, cp_size=2)
    helix = ops.HelixAllToAllNative
    workspace, stop, fence = Mock(), Mock(), Mock()
    allocate = Mock(return_value=workspace)
    interrupt = KeyboardInterrupt()
    votes = []
    original_hash = Mapping.__hash__

    class Cache(dict):
        def __setitem__(self, key, value):
            if outcome == "reservation":
                raise MemoryError
            super().__setitem__(key, value)

    def reduce(send, status, *, op):
        votes.append(int(status[0]))
        if len(votes) == 3:
            fence.assert_called_once_with()
            workspace.publish.assert_not_called()
            if outcome == "report":
                raise OSError("failed readiness")
            if outcome == "refusal":
                status[0] = 0
            if outcome == "ready":
                monkeypatch.setattr(Mapping, "__hash__", Mock(side_effect=MemoryError))

    def exchange(comm, closed, *, decide, operation, bounded):
        assert bounded
        workspace.close.assert_called_once_with()
        return decide([closed, True])

    allocate.get_comm.return_value = SimpleNamespace(
        Get_rank=lambda: 0, Get_size=lambda: 2, Allreduce=reduce
    )
    monkeypatch.setattr(helix, "_cache", Cache())
    monkeypatch.setattr(ops, "_stop_helix_workers", stop)
    monkeypatch.setattr(ops.MnnvlMemory, "initialize", Mock())
    monkeypatch.setattr(ops, "HelixCpMnnvlMemory", allocate)
    thop = Mock()
    monkeypatch.setattr(ops, "_tllm_internal", SimpleNamespace(thop=thop))
    thop.get_helix_workspace_size_per_rank.return_value = 128
    initialize = Mock()
    if outcome in ("initialize", "close"):
        initialize.side_effect = interrupt
    if outcome in ("fence", "report"):
        fence.side_effect = interrupt
    if outcome == "close":
        workspace.close.side_effect = OSError("failed close")
    monkeypatch.setattr(torch.ops.trtllm, "initialize_helix_workspace", initialize, raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", fence)
    monkeypatch.setattr(mnnvl, "_allocation_allgather", exchange)
    if outcome == "ready":
        instance = helix.get(mapping)
        monkeypatch.setattr(Mapping, "__hash__", original_hash)
        assert helix.get(mapping) is instance
        workspace.publish.assert_called_once_with()
    else:
        cancelled = outcome in ("initialize", "close", "fence", "report")
        with pytest.raises(
            KeyboardInterrupt if cancelled else mnnvl.MnnvlCollectiveError
        ) as caught:
            helix.get(mapping)
        if cancelled:
            assert caught.value is interrupt
        if outcome in ("close", "report"):
            assert isinstance(interrupt.__cause__, OSError)
        workspace.publish.assert_not_called()
    if outcome == "reservation":
        allocate.assert_not_called()
        stop.assert_not_called()
        return
    assert workspace.close.call_count == int(outcome in ("refusal", "initialize", "close"))
    terminal = outcome in ("close", "fence", "report")
    assert stop.call_count == int(terminal)
    if terminal:
        with pytest.raises(mnnvl.MnnvlCollectiveError, match="Incomplete"):
            helix.get(mapping)
    assert len(votes) == 3
    allocate.assert_called_once_with(mapping, 128, defer_release=True, vote=ANY)
    assert allocate.call_args.kwargs["vote"].comm is allocate.get_comm.return_value
    if outcome == "refusal":
        # A checked rollback leaves a cold slot that can be reused.
        allocate.return_value = Mock()
        retry = helix.get(mapping)
        assert retry.workspace is allocate.return_value
        assert helix.get(mapping) is retry
        assert len(votes) == 6
