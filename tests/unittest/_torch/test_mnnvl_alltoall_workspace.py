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

import gc
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import WeakSet

import pytest
import torch

import tensorrt_llm._torch.distributed.mnnvl_memory as mnnvl
import tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided as one_sided_module
from tensorrt_llm._torch.mnnvl_alltoall_workspace import _MnnvlAlltoAllWorkspaceLifecycle
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_two_sided import (
    MnnvlMoe,
    NVLinkTwoSided,
)
from tensorrt_llm.mapping import Mapping


class _Client:
    def __init__(self, *, idle: bool = True) -> None:
        self.idle = idle
        self.reset_count = 0

    def _mnnvl_checkpoint_is_idle(self) -> bool:
        return self.idle

    def _mnnvl_checkpoint_reset(self) -> None:
        self.reset_count += 1


class _FakeComm:
    def __init__(
        self,
        clients_idle_by_rank: list[bool] | None = None,
        gathered_values: list[list[bool]] | None = None,
    ) -> None:
        self.barrier_count = 0
        self.allgather_count = 0
        self.clients_idle_by_rank = clients_idle_by_rank
        self.gathered_values = list(gathered_values or [])

    def barrier(self) -> None:
        self.barrier_count += 1

    def allgather(self, local_clients_idle: bool) -> list[bool]:
        self.allgather_count += 1
        if self.gathered_values:
            return self.gathered_values.pop(0)
        if self.clients_idle_by_rank is not None:
            return self.clients_idle_by_rank
        return [local_clients_idle, local_clients_idle]


def _make_lifecycle() -> tuple[_MnnvlAlltoAllWorkspaceLifecycle, Mock, torch.Tensor]:
    workspace_state = {}
    memory = Mock(mapped=True)
    memory.comm = _FakeComm()
    workspace = torch.zeros(2, 8, dtype=torch.uint8)
    metainfo = torch.tensor([0])
    lifecycle = _MnnvlAlltoAllWorkspaceLifecycle.get_or_create(
        workspace_state=workspace_state,
        memory=memory,
        workspace=workspace,
        metainfo=metainfo,
        metainfo_index={
            "FLAG_VAL_OFFSET_INDEX": 0,
            "DISPATCH_COMPLETION_FLAGS_OFFSET_INDEX": 0,
            "COMBINE_COMPLETION_FLAGS_OFFSET_INDEX": 0,
        },
        ep_rank=0,
        ep_size=2,
        health=None,
    )
    return lifecycle, memory, metainfo


def _register_without_watchdog(
    lifecycle: _MnnvlAlltoAllWorkspaceLifecycle,
    client: _Client,
) -> None:
    lifecycle.register(
        client,
        watchdog_timeout_s=None,
        watchdog_poll_interval_s=0.1,
        watchdog_on_timeout=None,
    )


def test_checkpoint_prepare_rejects_any_active_shared_client() -> None:
    lifecycle, memory, _ = _make_lifecycle()
    idle = _Client()
    _register_without_watchdog(lifecycle, idle)
    active = _Client(idle=False)
    _register_without_watchdog(lifecycle, active)

    with pytest.raises(RuntimeError, match="active MoE All-to-All phase"):
        lifecycle.checkpoint_prepare()

    memory.checkpoint_prepare.assert_not_called()


def test_repeated_checkpoint_prepare_skips_shared_preflight() -> None:
    lifecycle, memory, _ = _make_lifecycle()
    memory.mapped = False

    lifecycle.checkpoint_prepare()

    assert memory.comm.allgather_count == 0
    memory.checkpoint_prepare.assert_called_once_with()


def test_detached_checkpoint_prepare_stops_stale_watchdog() -> None:
    lifecycle, memory, _ = _make_lifecycle()
    coordinator = Mock()
    watchdog = Mock()
    coordinator.acquire_watchdog.return_value = watchdog
    lifecycle._coordinator = coordinator
    lifecycle.register(
        _Client(),
        watchdog_timeout_s=5.0,
        watchdog_poll_interval_s=0.1,
        watchdog_on_timeout=None,
    )
    memory.mapped = False

    lifecycle.checkpoint_prepare()

    coordinator.release_watchdog.assert_called_once_with(watchdog)
    assert memory.comm.allgather_count == 0
    memory.checkpoint_prepare.assert_called_once_with()


def test_checkpoint_prepare_rejects_uninitialized_communicator() -> None:
    lifecycle, memory, _ = _make_lifecycle()
    memory.comm = None

    with pytest.raises(RuntimeError, match="communicator is not initialized"):
        lifecycle.checkpoint_prepare()

    memory.checkpoint_prepare.assert_not_called()


def test_checkpoint_prepare_rejects_communicator_size_mismatch() -> None:
    lifecycle, memory, _ = _make_lifecycle()
    memory.comm = _FakeComm(clients_idle_by_rank=[True])

    with pytest.raises(RuntimeError, match="communicator size does not match"):
        lifecycle.checkpoint_prepare()

    memory.checkpoint_prepare.assert_not_called()


def test_checkpoint_prepare_timeout_fails_closed(monkeypatch) -> None:
    lifecycle, memory, _ = _make_lifecycle()
    request = SimpleNamespace(
        test=lambda: (False, None),
        Cancel=Mock(),
        Free=Mock(),
    )
    memory.comm = SimpleNamespace(
        Get_rank=lambda: 0,
        Get_size=lambda: 2,
        irecv=lambda source, tag: request,
        isend=lambda value, dest, tag: SimpleNamespace(test=lambda: (True, None)),
    )
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S", 0.0)

    with pytest.raises(TimeoutError, match="workspace idle readiness"):
        lifecycle.checkpoint_prepare()

    memory.checkpoint_fail_closed.assert_called_once_with()
    memory.checkpoint_prepare.assert_not_called()


def test_checkpoint_prepare_rejects_remote_active_client_before_watchdog_stop() -> None:
    lifecycle, memory, _ = _make_lifecycle()
    memory.comm = _FakeComm(clients_idle_by_rank=[True, False])
    coordinator = Mock()
    watchdog = Mock()
    coordinator.acquire_watchdog.return_value = watchdog
    lifecycle._coordinator = coordinator
    client = _Client()
    lifecycle.register(
        client,
        watchdog_timeout_s=5.0,
        watchdog_poll_interval_s=0.1,
        watchdog_on_timeout=None,
    )

    with pytest.raises(RuntimeError, match=r"active MoE All-to-All phase on ranks \[1\]"):
        lifecycle.checkpoint_prepare()

    coordinator.release_watchdog.assert_not_called()
    memory.checkpoint_prepare.assert_not_called()


def test_checkpoint_suspends_and_recreates_one_shared_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle, memory, metainfo = _make_lifecycle()
    old_coordinator = Mock()
    old_watchdog = Mock()
    old_coordinator.acquire_watchdog.return_value = old_watchdog
    lifecycle._coordinator = old_coordinator
    first = _Client()
    second = _Client()

    for client in (first, second):
        lifecycle.register(
            client,
            watchdog_timeout_s=5.0,
            watchdog_poll_interval_s=0.1,
            watchdog_on_timeout=None,
        )

    old_coordinator.acquire_watchdog.assert_called_once_with(
        ep_size=2,
        timeout_s=5.0,
        poll_interval_s=0.1,
        on_timeout=None,
    )
    assert lifecycle.watchdog_for(first) is old_watchdog
    assert lifecycle.watchdog_for(second) is old_watchdog

    lifecycle.checkpoint_prepare()

    old_coordinator.release_watchdog.assert_called_once_with(old_watchdog)
    memory.checkpoint_prepare.assert_called_once_with()

    memory.mapped = False
    memory.checkpoint_restore.return_value = True
    new_coordinator = Mock()
    new_watchdog = Mock()
    new_coordinator.acquire_watchdog.return_value = new_watchdog
    monkeypatch.setattr(
        lifecycle,
        "_create_coordinator",
        Mock(return_value=new_coordinator),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    comm = _FakeComm()

    lifecycle.checkpoint_restore(comm, Mock(return_value=metainfo))

    memory._checkpoint_restore_complete.assert_called_once_with()
    new_coordinator.acquire_watchdog.assert_called_once_with(
        ep_size=2,
        timeout_s=5.0,
        poll_interval_s=0.1,
        on_timeout=None,
    )
    assert lifecycle.watchdog_for(first) is new_watchdog
    assert lifecycle.watchdog_for(second) is new_watchdog
    assert first.reset_count == 1
    assert second.reset_count == 1
    assert comm.allgather_count == 1


def test_unregister_stops_watchdog_after_last_enabled_client() -> None:
    lifecycle, _, _ = _make_lifecycle()
    coordinator = Mock()
    watchdog = Mock()
    coordinator.acquire_watchdog.return_value = watchdog
    lifecycle._coordinator = coordinator
    first = _Client()
    second = _Client()
    for client in (first, second):
        lifecycle.register(
            client,
            watchdog_timeout_s=5.0,
            watchdog_poll_interval_s=0.1,
            watchdog_on_timeout=None,
        )

    lifecycle.unregister(first)
    coordinator.release_watchdog.assert_not_called()

    lifecycle.unregister(second)
    coordinator.release_watchdog.assert_called_once_with(watchdog)


@pytest.mark.cpu_only
@pytest.mark.parametrize("action", ["unregister", "prepare"])
def test_failed_watchdog_release_prevents_later_unmap(monkeypatch, action):
    lifecycle, _, _ = _make_lifecycle()
    memory = mnnvl.MnnvlMemory.__new__(mnnvl.MnnvlMemory)
    memory.ptr = 1
    memory.quarantine()
    memory.comm = _FakeComm()
    record = SimpleNamespace(state=mnnvl.MnnvlAllocationState.MAPPED, comm_size=2)
    monkeypatch.setattr(type(memory), "allocated_map", {memory.ptr: record})
    unmap = Mock()
    monkeypatch.setattr(type(memory), "_unmap_and_release_handles", unmap)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    lifecycle._memory = memory
    coordinator = Mock()
    coordinator.release_watchdog.side_effect = RuntimeError("uncertain release")
    lifecycle._coordinator = coordinator
    client = _Client()
    lifecycle.register(
        client, watchdog_timeout_s=5.0, watchdog_poll_interval_s=0.1, watchdog_on_timeout=None
    )
    with pytest.raises(RuntimeError, match="uncertain release"):
        if action == "unregister":
            lifecycle.unregister(client)
        else:
            lifecycle.checkpoint_prepare()
    with pytest.raises(RuntimeError, match="broken state"):
        lifecycle.checkpoint_prepare()
    coordinator.release_watchdog.assert_called_once()
    unmap.assert_not_called()


def test_shared_watchdog_configuration_mismatch_rejects_new_client() -> None:
    lifecycle, _, _ = _make_lifecycle()
    coordinator = Mock()
    coordinator.acquire_watchdog.return_value = Mock()
    lifecycle._coordinator = coordinator
    first = _Client()
    second = _Client()
    lifecycle.register(
        first,
        watchdog_timeout_s=5.0,
        watchdog_poll_interval_s=0.1,
        watchdog_on_timeout=None,
    )

    with pytest.raises(ValueError, match="same watchdog configuration"):
        lifecycle.register(
            second,
            watchdog_timeout_s=10.0,
            watchdog_poll_interval_s=0.1,
            watchdog_on_timeout=None,
        )

    assert lifecycle.watchdog_for(second) is None
    coordinator.acquire_watchdog.assert_called_once()


def test_watchdog_registration_is_deferred_while_workspace_is_unmapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle, memory, metainfo = _make_lifecycle()
    memory.mapped = False
    memory.checkpoint_restore.return_value = True
    old_coordinator = Mock()
    lifecycle._coordinator = old_coordinator
    client = _Client()

    lifecycle.register(
        client,
        watchdog_timeout_s=5.0,
        watchdog_poll_interval_s=0.1,
        watchdog_on_timeout=None,
    )

    old_coordinator.acquire_watchdog.assert_not_called()
    assert lifecycle.watchdog_for(client) is None

    new_coordinator = Mock()
    new_watchdog = Mock()
    new_coordinator.acquire_watchdog.return_value = new_watchdog
    monkeypatch.setattr(
        lifecycle,
        "_create_coordinator",
        Mock(return_value=new_coordinator),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())

    lifecycle.checkpoint_restore(_FakeComm(), Mock(return_value=metainfo))

    assert lifecycle.watchdog_for(client) is new_watchdog


@pytest.mark.cpu_only
@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt])
def test_checkpoint_restore_failure_before_watchdog_start_stays_unpublished(
    monkeypatch: pytest.MonkeyPatch,
    exc,
) -> None:
    lifecycle, memory, _ = _make_lifecycle()
    client = _Client()
    _register_without_watchdog(lifecycle, client)
    memory.mapped = False
    memory.checkpoint_restore.return_value = True
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())

    comm = _FakeComm()
    with pytest.raises(exc, match="frontend restore failed"):
        lifecycle.checkpoint_restore(comm, Mock(side_effect=exc("frontend restore failed")))

    assert comm.allgather_count == 1
    memory.checkpoint_fail_closed.assert_called_once_with()
    memory._checkpoint_restore_failed.assert_not_called()
    memory._checkpoint_restore_complete.assert_not_called()
    assert client.reset_count == 0


@pytest.mark.cpu_only
def test_checkpoint_restore_rejects_changed_metainfo_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle, memory, _ = _make_lifecycle()
    client = _Client()
    _register_without_watchdog(lifecycle, client)
    memory.mapped = False
    memory.checkpoint_restore.return_value = True
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)

    with pytest.raises(RuntimeError, match="metainfo changed"):
        lifecycle.checkpoint_restore(
            _FakeComm(),
            Mock(return_value=torch.tensor([2])),
        )

    synchronize.assert_called_once_with()
    memory._checkpoint_restore_failed.assert_called_once_with()
    memory._checkpoint_restore_complete.assert_not_called()
    assert client.reset_count == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("report_fails", [False, True])
def test_interrupted_watchdog_handoff_retains_workspace(
    monkeypatch: pytest.MonkeyPatch, report_fails: bool
) -> None:
    lifecycle, memory, metainfo = _make_lifecycle()
    memory.mapped = False
    client = _Client()
    lifecycle.register(
        client, watchdog_timeout_s=5.0, watchdog_poll_interval_s=0.1, watchdog_on_timeout=None
    )
    coordinator = lifecycle.coordinator
    acquire = coordinator.acquire_watchdog
    interrupt = KeyboardInterrupt("watchdog handoff")

    def interrupted_acquire(**kwargs) -> None:
        acquire(**kwargs)
        raise interrupt

    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(lifecycle, "_create_coordinator", Mock(return_value=coordinator))
    monkeypatch.setattr(coordinator, "acquire_watchdog", interrupted_acquire)
    release = Mock()
    monkeypatch.setattr(coordinator, "release_watchdog", release)
    comm = SimpleNamespace(allgather=Mock(return_value=[False, True]))
    if report_fails:
        comm.allgather.side_effect = TimeoutError("readiness")
    with pytest.raises(KeyboardInterrupt) as caught:
        lifecycle.checkpoint_restore(comm, Mock(return_value=metainfo))

    assert caught.value is interrupt
    if report_fails:
        assert isinstance(interrupt.__cause__, mnnvl.MnnvlCollectiveError)
    comm.allgather.assert_called_once_with(False)
    lifecycle.unregister(client)
    state = coordinator._find_shared_state()
    assert state is not None and state.ref_count == 1
    release.assert_not_called()
    memory.checkpoint_fail_closed.assert_called_once_with()
    memory._checkpoint_restore_failed.assert_not_called()
    memory._checkpoint_restore_complete.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("exc, cleanup", [(RuntimeError, "unmap"), (KeyboardInterrupt, "release")])
def test_checkpoint_restore_failure_after_watchdog_start_stops_it(
    monkeypatch: pytest.MonkeyPatch,
    exc,
    cleanup,
) -> None:
    lifecycle, memory, metainfo = _make_lifecycle()
    old_coordinator = Mock()
    old_watchdog = Mock()
    old_coordinator.acquire_watchdog.return_value = old_watchdog
    lifecycle._coordinator = old_coordinator
    client = _Client()
    monkeypatch.setattr(
        client, "_mnnvl_checkpoint_reset", Mock(side_effect=exc("frontend reset failed"))
    )
    lifecycle.register(
        client,
        watchdog_timeout_s=5.0,
        watchdog_poll_interval_s=0.1,
        watchdog_on_timeout=None,
    )
    lifecycle.checkpoint_prepare()
    memory.mapped = False
    memory.checkpoint_restore.return_value = True
    new_coordinator = Mock()
    new_watchdog = Mock()
    new_coordinator.acquire_watchdog.return_value = new_watchdog
    monkeypatch.setattr(
        lifecycle,
        "_create_coordinator",
        Mock(return_value=new_coordinator),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())

    comm = _FakeComm()
    if cleanup == "unmap":
        memory._checkpoint_restore_failed.side_effect = KeyboardInterrupt("unmap")
    else:
        new_coordinator.release_watchdog.side_effect = RuntimeError("release")
    with pytest.raises((RuntimeError, KeyboardInterrupt), match="frontend reset failed") as error:
        lifecycle.checkpoint_restore(comm, Mock(return_value=metainfo))

    assert isinstance(error.value, exc)
    assert comm.allgather_count == 1
    assert lifecycle.watchdog_for(client) is None
    lifecycle.unregister(client)
    new_coordinator.release_watchdog.assert_called_once_with(new_watchdog)
    assert memory._checkpoint_restore_failed.call_count == int(cleanup == "unmap")
    memory.checkpoint_fail_closed.assert_called_once_with()
    memory._checkpoint_restore_complete.assert_not_called()


def test_checkpoint_restore_remote_failure_fails_closed_on_every_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle, memory, metainfo = _make_lifecycle()
    client = _Client()
    _register_without_watchdog(lifecycle, client)
    memory.mapped = False
    memory.checkpoint_restore.return_value = True
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    comm = _FakeComm(gathered_values=[[True, False]])

    with pytest.raises(RuntimeError, match="restore failed on rank 1"):
        lifecycle.checkpoint_restore(comm, Mock(return_value=metainfo))

    memory._checkpoint_restore_failed.assert_called_once_with()
    memory._checkpoint_restore_complete.assert_not_called()


@pytest.mark.cpu_only
def test_checkpoint_restore_reports_local_failure_to_every_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle, memory, metainfo = _make_lifecycle()
    memory.mapped = False
    memory.checkpoint_restore.return_value = True
    monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=KeyboardInterrupt))
    comm = SimpleNamespace(allgather=Mock(return_value=[False, True]))

    with pytest.raises(KeyboardInterrupt):
        lifecycle.checkpoint_restore(comm, Mock(return_value=metainfo))

    comm.allgather.assert_called_once_with(False)
    memory.checkpoint_fail_closed.assert_called_once_with()
    memory._checkpoint_restore_failed.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("two_sided", [False, True])
@pytest.mark.parametrize("veto", [False, True])
def test_restore_rejects_ready_payload_without_peer_confirmation(
    monkeypatch: pytest.MonkeyPatch, two_sided: bool, veto: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_ORPHANED_REQUESTS", {})
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    payload = SimpleNamespace(test=lambda: (True, None if two_sided else True))
    decision = SimpleNamespace(test=lambda: (veto, False))
    expected = TimeoutError if veto else mnnvl._UnconfirmedDecision
    comm = SimpleNamespace(
        Get_rank=lambda: 0,
        Get_size=lambda: 2,
        irecv=lambda source, tag: decision if tag == mnnvl._MNNVL_DECISION_TAG else payload,
        isend=lambda *args, **kw: SimpleNamespace(test=lambda: (True, None)),
    )
    if two_sided:
        memories = [Mock(), Mock()]
        monkeypatch.setattr(MnnvlMoe, "moe_workspace", memories[0])
        monkeypatch.setattr(MnnvlMoe, "moe_prepare_workspace", memories[1])
        monkeypatch.setattr(MnnvlMoe, "moe_workspace_tensor", None)
        with pytest.raises(expected) as caught:
            MnnvlMoe.checkpoint_restore(comm)
    else:
        lifecycle, memory, metainfo = _make_lifecycle()
        memory.mapped = False
        memories = [memory]
        client = _Client()
        lifecycle.register(
            client, watchdog_timeout_s=5.0, watchdog_poll_interval_s=0.1, watchdog_on_timeout=None
        )
        with pytest.raises(expected) as caught:
            lifecycle.checkpoint_restore(comm, Mock(return_value=metainfo))
        assert client.reset_count == 1
        assert lifecycle.watchdog_for(client) is None
        state = lifecycle.coordinator._find_shared_state()
        assert state is not None and state.ref_count == 0 and state.watchdog is None
    if not veto:
        assert isinstance(caught.value.__cause__, TimeoutError)
    for memory in memories:
        memory.checkpoint_fail_closed.assert_called_once_with()
        memory._checkpoint_restore_failed.assert_not_called()
        memory._checkpoint_restore_complete.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("early_commit", [True, False])
def test_interrupted_wakeup_stops_workers_after_local_mutation(
    monkeypatch: pytest.MonkeyPatch,
    early_commit: bool,
) -> None:
    from tensorrt_llm._torch import virtual_memory
    from tensorrt_llm._torch.pyexecutor import hang_detector
    from tensorrt_llm.executor.base_worker import BaseWorker

    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.rank = 0
    worker._backend = "pytorch"
    worker._fatal_error = None
    worker.llm_args = Mock(sleep_config=object(), parallel_config=Mock(world_size=2))
    worker.engine = engine = Mock()
    del engine.get_memory_status
    kill = Mock()
    monkeypatch.setattr(hang_detector, "propagate_hard_kill", kill)
    engine._sleep_wakeup_lock = nullcontext()
    engine.control_action.return_value = nullcontext()
    engine._has_mnnvl_checkpoint_resources.return_value = early_commit
    comm = engine._sleep_wakeup_comm
    comm.iprobe.return_value = True

    def acknowledge(payload: dict, **kwargs) -> None:
        comm.recv.return_value = {
            "status": "ok",
            "op_id": payload["op_id"],
            "phase": payload["action"],
        }

    comm.send.side_effect = acknowledge
    cause = mnnvl._UnconfirmedDecision("peer accepted")
    interrupt = KeyboardInterrupt()
    interrupt.__cause__ = cause
    materialize = Mock()
    if early_commit:
        engine._run_mnnvl_checkpoint_resources.side_effect = interrupt
    else:
        materialize.side_effect = interrupt
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(virtual_memory, "materialize_with_tag", materialize)

    with pytest.raises(KeyboardInterrupt) as caught:
        worker.wakeup(["kv_cache"])

    assert caught.value is interrupt and caught.value.__cause__ is cause
    assert comm.recv.return_value["phase"] == ("commit" if early_commit else "prepare")
    assert comm.recv.call_count == (2 if early_commit else 1)
    engine.executor_request_queue.fail_sleep_wakeup_transition.assert_called_once_with()
    engine.abort_wakeup_transition.assert_not_called()
    kill.assert_called_once_with(diagnostics=False)


def test_two_sided_checkpoint_prepare_rejects_active_shared_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances = WeakSet()
    monkeypatch.setattr(NVLinkTwoSided, "_INSTANCES", instances)
    checkpoint_prepare = Mock()
    monkeypatch.setattr(MnnvlMoe, "checkpoint_prepare", checkpoint_prepare)
    monkeypatch.setattr(
        MnnvlMoe,
        "moe_workspace",
        Mock(comm=_FakeComm()),
    )
    idle = NVLinkTwoSided.__new__(NVLinkTwoSided)
    idle.ep_size = 2
    idle._dispatch_state = {}
    active = NVLinkTwoSided.__new__(NVLinkTwoSided)
    active._dispatch_state = {"alltoall_info": object()}
    instances.update((idle, active))

    with pytest.raises(
        RuntimeError,
        match=r"active MoE All-to-All phase on ranks \[0, 1\]",
    ):
        idle.checkpoint_prepare()

    checkpoint_prepare.assert_not_called()


def test_two_sided_repeated_checkpoint_prepare_skips_shared_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances = WeakSet()
    monkeypatch.setattr(NVLinkTwoSided, "_INSTANCES", instances)
    checkpoint_prepare = Mock()
    monkeypatch.setattr(MnnvlMoe, "checkpoint_prepare", checkpoint_prepare)
    comm = _FakeComm()
    monkeypatch.setattr(
        MnnvlMoe,
        "moe_workspace",
        Mock(mapped=False, comm=comm),
    )
    monkeypatch.setattr(
        MnnvlMoe,
        "moe_prepare_workspace",
        Mock(mapped=False),
    )
    owner = NVLinkTwoSided.__new__(NVLinkTwoSided)
    owner.ep_size = 2
    owner._dispatch_state = {}
    instances.add(owner)

    owner.checkpoint_prepare()

    assert comm.allgather_count == 0
    checkpoint_prepare.assert_called_once_with()


def test_two_sided_checkpoint_prepare_rejects_uninitialized_communicator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances = WeakSet()
    monkeypatch.setattr(NVLinkTwoSided, "_INSTANCES", instances)
    checkpoint_prepare = Mock()
    monkeypatch.setattr(MnnvlMoe, "checkpoint_prepare", checkpoint_prepare)
    monkeypatch.setattr(
        MnnvlMoe,
        "moe_workspace",
        Mock(mapped=True, comm=None),
    )
    monkeypatch.setattr(
        MnnvlMoe,
        "moe_prepare_workspace",
        Mock(mapped=True),
    )
    owner = NVLinkTwoSided.__new__(NVLinkTwoSided)
    owner.ep_size = 2
    owner._dispatch_state = {}
    instances.add(owner)

    with pytest.raises(RuntimeError, match="communicator is not initialized"):
        owner.checkpoint_prepare()

    checkpoint_prepare.assert_not_called()


def test_two_sided_checkpoint_prepare_timeout_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances = WeakSet()
    monkeypatch.setattr(NVLinkTwoSided, "_INSTANCES", instances)
    request = SimpleNamespace(
        test=lambda: (False, None),
        Cancel=Mock(),
        Free=Mock(),
    )
    comm = SimpleNamespace(
        Get_rank=lambda: 0,
        Get_size=lambda: 2,
        irecv=lambda source, tag: request,
        isend=lambda value, dest, tag: SimpleNamespace(test=lambda: (True, None)),
    )
    main_workspace = Mock(mapped=True, comm=comm)
    prepare_workspace = Mock(mapped=True)
    monkeypatch.setattr(MnnvlMoe, "moe_workspace", main_workspace)
    monkeypatch.setattr(
        MnnvlMoe,
        "moe_prepare_workspace",
        prepare_workspace,
    )
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(mnnvl, "_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S", 0.0)
    owner = NVLinkTwoSided.__new__(NVLinkTwoSided)
    owner.ep_size = 2
    owner._dispatch_state = {}
    instances.add(owner)

    with pytest.raises(TimeoutError, match="workspace idle readiness"):
        owner.checkpoint_prepare()

    main_workspace.checkpoint_fail_closed.assert_called_once_with()
    prepare_workspace.checkpoint_fail_closed.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize("restored", [False, True])
def test_two_sided_checkpoint_restore_resets_all_shared_owners(
    monkeypatch: pytest.MonkeyPatch,
    restored: bool,
) -> None:
    instances = WeakSet()
    monkeypatch.setattr(NVLinkTwoSided, "_INSTANCES", instances)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(MnnvlMoe, "moe_workspace_tensor", None)
    for name in ("moe_workspace", "moe_prepare_workspace"):
        workspace = Mock(mapped=not restored)
        workspace.checkpoint_restore.return_value = restored
        monkeypatch.setattr(MnnvlMoe, name, workspace)
    first = NVLinkTwoSided.__new__(NVLinkTwoSided)
    first._dispatch_state = {"alltoall_info": object()}
    second = NVLinkTwoSided.__new__(NVLinkTwoSided)
    second._dispatch_state = {"alltoall_info": object()}
    instances.update((first, second))

    def gather(value: str | None) -> list[str | None]:
        assert first._dispatch_state == second._dispatch_state == {}
        return [value, value]

    comm = SimpleNamespace(allgather=Mock(side_effect=gather))

    first.checkpoint_restore(comm)

    if restored:
        comm.allgather.assert_called_once_with(None)
        assert first._dispatch_state == second._dispatch_state == {}
    else:
        comm.allgather.assert_not_called()
        assert first._dispatch_state and second._dispatch_state


def test_frontend_checkpoint_delegates_to_shared_lifecycle() -> None:
    wrapper = NVLinkOneSided.__new__(NVLinkOneSided)
    wrapper._workspace_lifecycle = Mock()
    comm = Mock()

    wrapper.checkpoint_prepare()
    wrapper.checkpoint_restore(comm)

    wrapper._workspace_lifecycle.checkpoint_prepare.assert_called_once_with()
    wrapper._workspace_lifecycle.checkpoint_restore.assert_called_once()
    assert wrapper._workspace_lifecycle.checkpoint_restore.call_args.args[0] is comm


def test_frontend_destroy_unregisters_from_shared_lifecycle() -> None:
    wrapper = NVLinkOneSided.__new__(NVLinkOneSided)
    wrapper._destroyed = False
    wrapper._workspace_registered = True
    lifecycle = Mock()
    wrapper._workspace_lifecycle = lifecycle
    wrapper._workspace_key = None

    wrapper.destroy()
    wrapper.destroy()

    lifecycle.unregister.assert_called_once_with(wrapper)


def test_one_sided_checkpoint_rejects_destroyed_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACES", {})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE_REFCOUNTS", {})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE", None)
    wrapper = NVLinkOneSided.__new__(NVLinkOneSided)
    wrapper._destroyed = False
    wrapper._workspace_lifecycle = Mock()
    wrapper._workspace_key = ("test",)
    wrapper._workspace_registered = True
    wrapper._workspace_state = {}
    wrapper.destroy()

    with pytest.raises(RuntimeError, match="workspace has been destroyed"):
        wrapper.checkpoint_prepare()


def test_one_sided_finalizer_unregisters_from_shared_lifecycle() -> None:
    class _Lifecycle:
        def __init__(self) -> None:
            self.unregister_count = 0

        def unregister(self, client: object) -> None:
            self.unregister_count += 1

    lifecycle = _Lifecycle()
    wrapper = NVLinkOneSided.__new__(NVLinkOneSided)
    wrapper._destroyed = False
    wrapper._workspace_lifecycle = lifecycle
    wrapper._workspace_key = None
    wrapper._workspace_registered = True

    del wrapper
    gc.collect()

    assert lifecycle.unregister_count == 1


def test_one_sided_finalizer_preserves_collective_workspace_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_key = ("shared",)
    workspace_state = {"memory": object()}
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACES", {workspace_key: workspace_state})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE_REFCOUNTS", {workspace_key: 1})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE", workspace_state)
    wrapper = NVLinkOneSided.__new__(NVLinkOneSided)
    wrapper._workspace_lifecycle = Mock()
    wrapper._workspace_key = workspace_key
    wrapper._workspace_registered = True

    del wrapper
    gc.collect()

    assert NVLinkOneSided._WORKSPACES[workspace_key] is workspace_state
    assert NVLinkOneSided._WORKSPACE is workspace_state
    assert workspace_key not in NVLinkOneSided._WORKSPACE_REFCOUNTS


def test_one_sided_aborted_construction_does_not_release_sibling_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_key = ("shared",)
    workspace_state = {}
    refcounts = {workspace_key: 2}
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACES", {workspace_key: workspace_state})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE_REFCOUNTS", refcounts)
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE", workspace_state)
    wrapper = NVLinkOneSided.__new__(NVLinkOneSided)
    wrapper._destroyed = False
    wrapper._workspace_lifecycle = Mock()
    wrapper._workspace_key = workspace_key
    wrapper._workspace_registered = False

    wrapper.destroy()

    assert refcounts[workspace_key] == 2
    assert NVLinkOneSided._WORKSPACES[workspace_key] is workspace_state
    assert NVLinkOneSided._WORKSPACE is workspace_state


def test_one_sided_failed_registration_does_not_publish_new_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Memory:
        mapped = True

        @staticmethod
        def initialize() -> None:
            pass

        def __init__(self, mapping: object, size: int) -> None:
            self.comm = _FakeComm()

        def as_torch_strided_tensor(self, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(1, dtype=torch.uint8)

    lifecycle = Mock()
    lifecycle.register.side_effect = RuntimeError("registration failed")
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACES", {})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE_REFCOUNTS", {})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE", None)
    monkeypatch.setattr(NVLinkOneSided, "is_platform_supported", Mock(return_value=True))
    monkeypatch.setattr(NVLinkOneSided, "_init_constants", Mock())
    monkeypatch.setattr(NVLinkOneSided, "FLAG_VAL_OFFSET_INDEX", 0)
    monkeypatch.setattr(NVLinkOneSided, "DISPATCH_COMPLETION_FLAGS_OFFSET_INDEX", 0)
    monkeypatch.setattr(NVLinkOneSided, "COMBINE_COMPLETION_FLAGS_OFFSET_INDEX", 0)
    monkeypatch.setattr(one_sided_module, "MnnvlMemory", _Memory)
    monkeypatch.setattr(
        _MnnvlAlltoAllWorkspaceLifecycle,
        "get_or_create",
        Mock(return_value=lifecycle),
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "moe_a2a_initialize",
        Mock(return_value=torch.tensor([1])),
    )
    mapping = Mapping(world_size=2, tp_size=2, moe_ep_size=2, enable_attention_dp=True)

    with pytest.raises(RuntimeError, match="registration failed"):
        NVLinkOneSided(
            mapping=mapping,
            num_slots=2,
            top_k=1,
            max_num_tokens_per_rank=1,
        )

    assert NVLinkOneSided._WORKSPACES == {}
    assert NVLinkOneSided._WORKSPACE_REFCOUNTS == {}
    assert NVLinkOneSided._WORKSPACE is None
    lifecycle.unregister.assert_not_called()


def _destroyable_one_sided(workspace_key: tuple, workspace_state: dict) -> NVLinkOneSided:
    comm = NVLinkOneSided.__new__(NVLinkOneSided)
    comm._destroyed = False
    comm._workspace_key = workspace_key
    comm._workspace_state = workspace_state
    comm._workspace_lifecycle = None
    comm._workspace_registered = True
    comm.mnnvl_mem = workspace_state["mnnvl_mem"]
    comm.workspace = workspace_state["workspace"]
    comm._dispatch_state = {"phase": "idle"}
    return comm


def test_destroy_last_reference_releases_only_its_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last communicator of a workspace frees that workspace and leaves a sibling alone.

    ``destroy`` -> ``_release_workspace`` pops the shared state and its refcount, clears the
    state, resets ``_WORKSPACE`` only when it is this state, and drops the instance's
    references; a second ``destroy`` is inert.
    """
    released_key, kept_key = ("workspace-a",), ("workspace-b",)
    released_state = {"workspace": object(), "ep_rank": 1, "mnnvl_mem": object()}
    kept_state = {"workspace": object(), "ep_rank": 1, "mnnvl_mem": object()}
    kept_snapshot = dict(kept_state)
    monkeypatch.setattr(
        NVLinkOneSided, "_WORKSPACES", {released_key: released_state, kept_key: kept_state}
    )
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE_REFCOUNTS", {released_key: 1, kept_key: 1})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE", kept_state)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    comm = _destroyable_one_sided(released_key, released_state)
    comm.destroy()
    comm.destroy()

    assert released_key not in NVLinkOneSided._WORKSPACES
    assert released_key not in NVLinkOneSided._WORKSPACE_REFCOUNTS
    assert released_state == {}
    assert comm.mnnvl_mem is None and comm.workspace is None
    # The sibling, which is also the current workspace, is untouched.
    assert NVLinkOneSided._WORKSPACES[kept_key] is kept_state
    assert NVLinkOneSided._WORKSPACE_REFCOUNTS[kept_key] == 1
    assert NVLinkOneSided._WORKSPACE is kept_state
    assert kept_state == kept_snapshot

    # Releasing the current workspace also resets _WORKSPACE.
    _destroyable_one_sided(kept_key, kept_state).destroy()
    assert NVLinkOneSided._WORKSPACES == {}
    assert NVLinkOneSided._WORKSPACE is None


def test_destroy_non_last_reference_keeps_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """A communicator that is not the last reference only drops the refcount."""
    workspace_key = ("shared-workspace",)
    workspace_state = {"workspace": object(), "ep_rank": 0, "mnnvl_mem": object()}
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACES", {workspace_key: workspace_state})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE_REFCOUNTS", {workspace_key: 2})
    monkeypatch.setattr(NVLinkOneSided, "_WORKSPACE", workspace_state)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    comm = _destroyable_one_sided(workspace_key, workspace_state)
    comm.destroy()

    assert NVLinkOneSided._WORKSPACES[workspace_key] is workspace_state
    assert NVLinkOneSided._WORKSPACE_REFCOUNTS[workspace_key] == 1
    assert NVLinkOneSided._WORKSPACE is workspace_state
    assert workspace_state["workspace"] is not None
    assert comm.workspace is None
