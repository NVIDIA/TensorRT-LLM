# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
from tensorrt_llm.executor.standby import (
    StandbyAdmissionError,
    StandbyConflictError,
    StandbyInstance,
)

pytestmark = pytest.mark.cpu_only
StandbyGroup = tuple[ExecutorRequestQueue, StandbyInstance, SimpleNamespace, Callable[..., dict]]


@pytest.fixture
def group(request: pytest.FixtureRequest) -> StandbyGroup:
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)
    owner = queue.standby = StandbyInstance(queue, getattr(request, "param", "active"))

    def sleep(tags: list[str]) -> None:
        queue.begin_sleep_transition(tags)
        queue.complete_sleep_transition()

    def wake(tags: list[str]) -> None:
        queue.begin_wakeup_transition(tags)
        queue.complete_wakeup_transition()

    worker = SimpleNamespace(
        engine=SimpleNamespace(wait_standby_drain=Mock()), sleep=sleep, wakeup=wake
    )
    identity = {
        "expected_instance_id": owner.instance_id,
        "group_revision": 1,
        "operation_id": "switch",
    }

    def command(action: str, /, cid: str | None = None, **fields: object) -> dict:
        return owner.execute(worker, action, {**identity, "command_id": cid or action, **fields})

    return queue, owner, worker, command


def test_command_budget_preserves_replay_and_exit(
    group: StandbyGroup, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm.executor import standby

    monkeypatch.setattr(standby, "_MAX_COMMAND_HISTORY", 2)
    _, owner, _, cmd = group
    bound = cmd("bind")
    cmd("drain")
    assert cmd("bind") == bound
    assert cmd("cancel_drain")["admission_open"]
    with pytest.raises(StandbyConflictError, match="command limit"):
        cmd("drain", "extra")
    assert not cmd("finish")["bound"]
    assert cmd("bind", "new", group_revision=2)["bound"]
    assert len(owner.history) == 1


def test_partial_wake_preserves_admission_until_activation(group: StandbyGroup) -> None:
    q, owner, _, cmd = group
    q.close_checkpoint_admission("checkpoint")
    with pytest.raises(StandbyConflictError, match="Standby revision cannot acquire this instance"):
        cmd("bind")
    q.open_checkpoint_admission("checkpoint")
    cmd("bind")
    assert q.can_enqueue_request()
    with pytest.raises(StandbyConflictError, match="Standby owns"):
        q.close_checkpoint_admission("checkpoint")
    with pytest.raises(StandbyConflictError, match="Standby owns"):
        q.begin_sleep_transition(["model"])
    cmd("drain")
    cmd("sleep", tags=["model", "kv_cache"])
    assert cmd("wake", "one", tags=["model"])["parked_tags"] == ["kv_cache"]
    with pytest.raises(StandbyConflictError, match="Command ID has already been used"):
        cmd("wake", "one", tags=["kv_cache"])
    with pytest.raises(StandbyConflictError, match="Cannot activate during PARKED"):
        cmd("activate")
    assert cmd("wake", "rest")["phase"] == "RUNTIME_READY"
    assert cmd("drain", "before-activation")["can_cancel"]
    assert cmd("cancel_drain", "restore-ready")["phase"] == "RUNTIME_READY"
    with pytest.raises(StandbyConflictError, match="Unactivated"):
        cmd("finish")
    assert not q.can_enqueue_request()
    with pytest.raises(StandbyAdmissionError):
        q.enqueue_request(Mock())
    snapshot = cmd("activate")
    assert snapshot["admission_open"]
    assert cmd("activate") == snapshot
    assert cmd("drain", "second-drain")["can_cancel"]
    assert cmd("cancel_drain")["admission_open"]
    with pytest.raises(StandbyConflictError, match="Standby revision cannot acquire this instance"):
        cmd("bind", "next", group_revision=2)
    cmd("finish")
    with pytest.raises(StandbyConflictError, match="Stale worker instance identity"):
        cmd("bind", "old", expected_instance_id="another", group_revision=2)
    assert cmd("bind", "next", group_revision=2)["group_revision"] == 2
    with pytest.raises(StandbyConflictError, match="Stale standby operation or revision"):
        cmd("activate")


@pytest.mark.parametrize("group", ["active", "standby"], indirect=True)
def test_drain_timeout_can_be_cancelled_and_concurrent_requests_are_refused(
    group: StandbyGroup,
) -> None:
    q, owner, worker, cmd = group
    entered, release = threading.Event(), threading.Event()

    def drain(instance: StandbyInstance, timeout: float) -> None:
        entered.set()
        assert release.wait(5)
        raise TimeoutError("requests still running")

    worker.engine.wait_standby_drain = drain
    cmd("bind")
    if q.standby_phase == "RUNTIME_READY":
        cmd("activate")
    with ThreadPoolExecutor() as executor:
        future = executor.submit(cmd, "drain")
        assert entered.wait(5)
        assert cmd("drain")["active_command_id"] == "drain"
        assert not q.can_enqueue_request()
        with pytest.raises(StandbyAdmissionError):
            q.enqueue_request(Mock())
        with pytest.raises(StandbyConflictError, match="A standby command is in progress"):
            cmd("sleep")
        release.set()
        result = future.result()
    assert result["phase"] == "DRAINING" and result["can_cancel"]
    assert cmd("drain") == result
    assert cmd("cancel_drain")["admission_open"]


def test_late_sleep_completion_fails_closed(group: StandbyGroup, monkeypatch) -> None:
    from tensorrt_llm.executor import standby

    queue, _, worker, cmd = group
    cmd("bind")
    cmd("drain")
    sleep = worker.sleep
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(standby, "time", SimpleNamespace(monotonic=clock))

    def late_sleep(tags):
        sleep(tags)
        clock.return_value = 2.0

    worker.sleep = late_sleep
    result = cmd("sleep", tags=["model"], timeout_seconds=1)
    assert result["phase"] == result["memory_state"].upper() == "FAILED"
    assert "deadline expired during execution" in result["last_error"]
    assert not queue.can_enqueue_request()


def test_failed_rank_commit_stays_closed(group: StandbyGroup) -> None:
    q, _, worker, cmd = group

    def fail(tags: list[str]) -> None:
        q.begin_sleep_transition(tags)
        q.fail_sleep_wakeup_transition()
        raise RuntimeError("rank diverged")

    cmd("bind")
    cmd("drain")
    worker.sleep = fail
    failed = cmd("sleep")
    assert failed["last_error"] == "rank diverged" and failed["mutation_started"]
    for action in ("cancel_drain", "finish", "activate"):
        with pytest.raises(StandbyConflictError, match="Worker memory state is failed"):
            cmd(action)
    assert not q.can_enqueue_request()


def test_drain_poll_counts_peer_work_batches_and_transfers(group: StandbyGroup) -> None:
    from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
        DisaggPPTerminationHandler,
    )
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    q, owner, _, _ = group
    engine = object.__new__(PyExecutor)
    engine.dist = SimpleNamespace(world_size=2, rank=0, pp_size=1, allgather=Mock())
    engine.active_requests = []
    engine.waiting_queue = []
    engine.previous_batch = None
    transfers = {}
    engine.async_transfer_manager = SimpleNamespace(requests_in_transfer=lambda: transfers)
    participant = SimpleNamespace(has_pending_sleep_work=Mock(return_value=False))
    engine.kv_cache_transceiver = SimpleNamespace(sleep_participant=participant)
    engine.kv_connector_manager = None
    engine._disagg_coordinator = SimpleNamespace(
        has_local_retiring_gen_receives=False,
        supports_logical_context_cancellation=lambda req: True,
    )
    handler = engine._disagg_pp_termination_handler = DisaggPPTerminationHandler(
        dist=SimpleNamespace(pp_size=2, is_last_pp_rank=False), terminator_func=Mock()
    )
    engine._event_loop_error = engine._fatal_error = None
    engine.shutdown_event = threading.Event()
    engine._standby_drain_condition = threading.Condition()
    engine.executor_request_queue = q
    peer_counts = iter([2, 0, 0, 0, 0, 0])
    engine.dist.allgather.side_effect = lambda local: [local, next(peer_counts)]
    with ThreadPoolExecutor() as worker:
        vote = worker.submit(engine.wait_standby_drain, owner, 3)
        poll = q.request_queue.get(timeout=2)
        engine._vote_standby_drain(poll.control_id, 0)
        poll = q.request_queue.get(timeout=2)
        assert owner.remaining == 2 and not vote.done()
        engine.previous_batch = object()
        engine._vote_standby_drain(poll.control_id, 0)
        poll = q.request_queue.get(timeout=2)
        assert owner.remaining == 1 and not vote.done()
        engine.previous_batch = None
        handler.terminate(SimpleNamespace(py_request_id=7))
        engine._vote_standby_drain(poll.control_id, 0)
        poll = q.request_queue.get(timeout=2)
        assert owner.remaining == 1 and not vote.done()
        handler._pending_termination.clear()
        transfers[7] = SimpleNamespace(py_request_id=7)
        engine.enable_attention_dp = False
        engine.kv_connector_manager = SimpleNamespace(
            get_pending_transfer_requests=lambda: {42: transfers[7]} if transfers else {},
            has_pending_loads=lambda: False,
        )
        engine._vote_standby_drain(poll.control_id, 0)
        poll = q.request_queue.get(timeout=2)
        remaining = owner.remaining
        transfers.clear()
        participant.has_pending_sleep_work.return_value = True
        engine._vote_standby_drain(poll.control_id, 0)
        poll = q.request_queue.get(timeout=2)
        assert owner.remaining == 1 and not vote.done()
        participant.has_pending_sleep_work.return_value = False
        engine._vote_standby_drain(poll.control_id, 0)
        assert remaining == 1
        assert vote.result(timeout=2) is None
    assert owner.remaining == 0


def test_shutdown_interrupts_pending_drain(group: StandbyGroup) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    queue, _, worker, cmd = group
    engine = worker.engine = object.__new__(PyExecutor)
    engine._event_loop_error = engine._fatal_error = None
    engine.shutdown_event = threading.Event()
    engine.executor_request_queue = queue
    engine._standby_drain_condition = threading.Condition()
    cmd("bind")
    with ThreadPoolExecutor() as pool:
        result = pool.submit(cmd, "drain", timeout_seconds=5)
        queue.request_queue.get(timeout=2)
        engine.shutdown_event.set()
        status = result.result(timeout=2)
    assert status["phase"] == "FAILED"
    assert not status["mutation_started"] and not status["admission_open"]


def test_cancel_running_drain_fences_late_completion_after_rebind(group: StandbyGroup) -> None:
    q, owner, worker, cmd = group
    entered, release = threading.Event(), threading.Event()

    def wait_for_peer(instance: StandbyInstance, timeout: float) -> None:
        entered.set()
        assert release.wait(5)
        raise TimeoutError("late old vote")

    worker.engine.wait_standby_drain = wait_for_peer
    cmd("bind")
    with ThreadPoolExecutor() as background:
        draining = background.submit(cmd, "drain")
        assert entered.wait(5)
        with pytest.raises(
            StandbyConflictError, match="Command ID is in use with other parameters"
        ):
            cmd("cancel_drain", "drain")
        with pytest.raises(StandbyConflictError, match="A standby command is in progress"):
            cmd("cancel_drain", operation_id="another")
        restored = cmd("cancel_drain")
        assert restored["admission_open"] and q.can_enqueue_request()
        assert cmd("cancel_drain") == restored
        cmd("finish")
        cmd("bind", "new", group_revision=2, operation_id="next")
        release.set()
        assert draining.result(timeout=2)["last_error"] == "Drain was cancelled."
    current = owner.execute(worker, "status", {})
    assert current["group_revision"] == 2 and current["operation_id"] == "next"
    assert current["last_error"] is None and current["phase"] == "SERVING"


def test_parked_unbound_executor_failure_takes_precedence(group: StandbyGroup) -> None:
    _, owner, worker, cmd = group
    cmd("bind")
    cmd("drain")
    cmd("sleep", tags=["model"])
    assert cmd("finish")["phase"] == "PARKED"
    worker.engine.execution_error = RuntimeError("rank execution failed")
    stopped = owner.execute(worker, "status", {})
    assert stopped["phase"] == "FAILED" and stopped["memory_state"] == "parked"
    assert not stopped["admission_open"] and not stopped["transport_ready"]
    with pytest.raises(StandbyConflictError, match="rank execution failed"):
        cmd("bind", "next", group_revision=2)


def test_sleep_control_action_timeout_stays_recoverable_with_admission_closed(
    group: StandbyGroup,
) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    q, owner, worker, cmd = group
    engine = object.__new__(PyExecutor)
    engine.dist = SimpleNamespace(rank=0, world_size=1)
    engine.checkpoint = None
    engine.executor_request_queue = q
    engine._control_action_lock = threading.Lock()
    engine.control_request_barrier = threading.Event()
    engine.control_action_done = threading.Event()
    engine._active_control_id = None

    aborted = {}

    def timed_out_sleep(tags: list[str]) -> None:
        q.begin_sleep_transition(tags)
        try:
            with engine.control_action(control_id="op-timeout", timeout=0.0):
                raise AssertionError("control_action should have timed out")
        except Exception:
            q.abort_sleep_transition()
            aborted.update(cmd("status"))
            raise

    worker.sleep = timed_out_sleep
    cmd("bind")
    cmd("drain")
    result = cmd("sleep", tags=["model"])
    assert aborted["phase"] == "DRAINED" and not aborted["can_cancel"]
    assert not aborted["admission_open"]
    assert result["phase"] == "DRAINED" and result["can_cancel"]
    assert not result["mutation_started"]
    assert not result["admission_open"]
    assert not q.can_enqueue_request()
    assert q.admission_state.name == "RUNNING"
    assert "op-timeout" in engine._sleep_wakeup_pending_aborts
    # Verify the worker stays recoverable after a pre-mutation timeout.
    assert cmd("cancel_drain")["admission_open"]


@pytest.mark.parametrize(
    ("parked", "abort_result"),
    [(False, "ok"), (True, "ok"), (True, "withheld"), (True, "error"), (True, "listener_failure")],
)
def test_post_enqueue_scheduler_timeout_releases_follower(
    monkeypatch: pytest.MonkeyPatch,
    group: StandbyGroup,
    parked: bool,
    abort_result: str,
) -> None:
    import time

    from tensorrt_llm._torch import virtual_memory
    from tensorrt_llm._torch.pyexecutor import py_executor as executor_module
    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    py_executor = executor_module.PyExecutor
    q, _, worker, command = group
    leader = object.__new__(py_executor)
    follower = object.__new__(py_executor)
    for rank, executor in enumerate((leader, follower)):
        executor.dist = SimpleNamespace(rank=rank, world_size=2, pp_size=1, tp_size=1)
        executor.control_request_barrier = threading.Event()
        executor.control_action_done = threading.Event()
        executor._control_action_lock = threading.Lock()
        executor._active_control_id = None
        executor._sleep_wakeup_pending_abort_lock = threading.Lock()
        executor._sleep_wakeup_pending_aborts = {}
    leader.executor_request_queue = follower.executor_request_queue = q
    leader.checkpoint = None
    leader._sleep_wakeup_lock = threading.Lock()
    leader._sleeping_memory_tags = set()
    leader._has_mnnvl_checkpoint_resources = lambda tags: False
    follower.device_id = 0
    follower.enable_attention_dp = False
    follower.disable_overlap_scheduler = True
    follower.active_requests = []
    follower.waiting_queue = []
    follower.dwdp_manager = None
    follower.hang_detector = SimpleNamespace(pause=nullcontext)
    follower._has_pending_connector_transfers = lambda: False
    follower._num_inflight_kv_transfers = lambda: 0
    follower._retire_inflight_batch_for_control = lambda: None
    follower.control_requests = []

    follower._has_mnnvl_checkpoint_resources = lambda tags: False
    follower._run_mnnvl_checkpoint_resources = Mock()
    follower.validate_sleep_tags = Mock()
    follower.validate_sleep_config = Mock()
    follower.validate_memory_release = Mock()
    follower.invalidate_v1_prefix_cache_for_sleep = Mock()

    actions: Queue[dict] = Queue()
    acks: Queue[dict] = Queue()

    sent = []
    abort_seen = threading.Event()

    def isend(payload: dict, *, dest: int, tag: int) -> Mock:
        assert (dest, tag) == (1, executor_module._SleepWakeupTag.ACTION)
        sent.append(payload["action"])
        actions.put(payload)
        return Mock()

    leader._sleep_wakeup_comm = SimpleNamespace(
        isend=isend,
        send=isend,
        iprobe=lambda **_: not acks.empty(),
        recv=lambda **_: acks.get(timeout=2),
    )

    def send_ack(ack: dict, **_: object) -> None:
        if ack.get("phase") == executor_module._SleepWakeupAction.ABORT:
            abort_seen.set()
            if abort_result == "withheld":
                return
            if abort_result == "error":
                ack.update(status="error", error="abort rejected")
            if abort_result == "listener_failure":
                raise OSError("listener transport failure")
        acks.put(ack)

    follower._sleep_wakeup_comm = SimpleNamespace(
        recv=lambda **_: actions.get(timeout=2),
        send=send_ack,
    )
    monkeypatch.setattr(executor_module.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(executor_module.torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(executor_module, "CUASSERT", Mock())
    monkeypatch.setattr(executor_module.cudart, "cudaSetDevice", Mock())
    monkeypatch.setattr(executor_module, "set_thread_local_mpi_comm", Mock())
    monkeypatch.setattr(executor_module.torch.cuda, "empty_cache", Mock())
    monkeypatch.setattr(executor_module, "_SLEEP_WAKEUP_ACK_TIMEOUT_S", 0.15)
    hard_kill = Mock()
    monkeypatch.setattr(executor_module, "propagate_hard_kill", hard_kill)
    release = Mock()
    materialize = Mock()
    monkeypatch.setattr(virtual_memory, "release_with_tag", release)
    monkeypatch.setattr(virtual_memory, "materialize_with_tag", materialize)
    monkeypatch.setattr(
        virtual_memory,
        "backup_bytes",
        lambda tags: {
            "host_backup_bytes": 0,
            "disk_backup_bytes": 0,
        },
    )

    def timed_out_sleep(tags: list[str]) -> None:
        q.begin_sleep_transition(tags)
        try:
            with leader.control_action(control_id="first", drain=False, timeout=0.0):
                pytest.fail("Rank 0 never acknowledged its scheduler control")
        finally:
            q.abort_sleep_transition()

    worker.sleep = timed_out_sleep
    command("bind")
    command("drain")
    enqueue = q.enqueue_control_request
    group_worker = object.__new__(BaseWorker)
    group_worker.doing_shutdown = True
    group_worker.rank = 0
    group_worker.engine = leader
    group_worker.llm_args = SimpleNamespace(parallel_config=SimpleNamespace(world_size=2))
    group_worker._validate_sleep_config = Mock()
    group_worker._validate_memory_release = Mock()
    group_worker._invalidate_v1_prefix_cache_for_sleep = Mock()

    def sleep(tags: list[str]) -> None:
        q.begin_sleep_transition(tags)
        group_worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType(tag) for tag in tags])
        q.complete_sleep_transition()

    def wake(tags: list[str]) -> None:
        q.begin_wakeup_transition(tags)
        group_worker._multi_rank_sleep_wakeup("wakeup", [ExecutorMemoryType(tag) for tag in tags])
        q.complete_wakeup_transition()

    scheduler_jobs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        listener = pool.submit(follower._sleep_wakeup_listener_loop)

        def enqueue_control(**kwargs: object) -> None:
            enqueue(**kwargs)
            follower.control_requests = [q.request_queue.get(timeout=2)]
            if kwargs["control_id"] != "first":
                leader.control_request_barrier.set()
            if parked or kwargs["control_id"] != "first":
                scheduler_jobs.append(pool.submit(follower._handle_control_request))
                assert follower.control_request_barrier.wait(2)

        q.enqueue_control_request = enqueue_control
        try:
            started = time.monotonic()
            outcome = command("sleep", tags=["model"])
            assert abort_seen.is_set()
            if abort_result != "ok":
                assert time.monotonic() - started < 1
                assert outcome["phase"] == "FAILED"
                assert not outcome["admission_open"]
                assert hard_kill.call_count == (2 if abort_result == "listener_failure" else 1)
                release.assert_not_called()
                materialize.assert_not_called()
                return
            assert outcome["phase"] == "DRAINED"
            assert "Timed out draining the scheduler" in outcome["last_error"]
            if parked:
                assert not follower.control_request_barrier.is_set()
            else:
                assert "first" in follower._sleep_wakeup_pending_aborts
                assert pool.submit(follower._handle_control_request).result(timeout=2) is None
            assert command("cancel_drain")["admission_open"]
            assert command("drain", "retry")["phase"] == "DRAINED"
            worker.sleep = sleep
            worker.wakeup = wake
            assert command("sleep", "retry-sleep", tags=["model"])["phase"] == "PARKED"
            scheduler_jobs[-1].result(timeout=2)
            assert command("wake", "retry-wake")["phase"] == "RUNTIME_READY"
            scheduler_jobs[-1].result(timeout=2)
            assert command("activate")["admission_open"]
            assert sent.count(executor_module._SleepWakeupAction.ABORT) == 1
            assert release.call_count == materialize.call_count == 2
            hard_kill.assert_not_called()
        finally:
            follower.control_action_done.set()
            actions.put({"action": executor_module._SleepWakeupAction.SHUTDOWN})
            if abort_result == "listener_failure":
                with pytest.raises(OSError, match="listener transport failure"):
                    listener.result(timeout=2)
            else:
                listener.result(timeout=2)


@pytest.mark.parametrize(
    "fields",
    [{"schema_version": 2}, {"group_revision": True}, {"timeout_seconds": 1}, {"action": "wake"}],
)
def test_invalid_standby_command_cannot_change_placement(
    group: StandbyGroup,
    fields: dict[str, object],
) -> None:
    _, owner, _, command = group
    with pytest.raises(ValueError, match="validation error|Unexpected standby command fields"):
        command("bind", **fields)
    assert not owner.bound and owner.revision == 0
    assert command("bind", schema_version=1)["group_revision"] == 1
