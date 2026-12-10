# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import threading
from concurrent.futures import ThreadPoolExecutor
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


@pytest.fixture
def group():
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)
    owner = queue.standby = StandbyInstance(queue, "active")

    def sleep(tags):
        queue.begin_sleep_transition(tags)
        queue.complete_sleep_transition()

    def wake(tags):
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

    def command(action, cid=None, **fields):
        return owner.execute(worker, action, {**identity, "command_id": cid or action, **fields})

    return queue, owner, worker, command


def test_partial_wake_preserves_admission_until_activation(group):
    q, owner, _, cmd = group
    q.close_checkpoint_admission("checkpoint")
    with pytest.raises(StandbyConflictError):
        cmd("bind")
    q.open_checkpoint_admission("checkpoint")
    cmd("bind")
    assert q.can_enqueue_request()
    with pytest.raises(StandbyConflictError):
        q.close_checkpoint_admission("checkpoint")
    with pytest.raises(StandbyConflictError):
        q.begin_sleep_transition(["model"])
    cmd("drain")
    cmd("sleep", tags=["model", "kv_cache"])
    assert cmd("wake", "one", tags=["model"])["parked_tags"] == ["kv_cache"]
    with pytest.raises(StandbyConflictError):
        cmd("wake", "one", tags=["kv_cache"])
    with pytest.raises(StandbyConflictError):
        cmd("activate")
    assert cmd("wake", "rest")["phase"] == "RUNTIME_READY"
    assert not q.can_enqueue_request()
    with pytest.raises(StandbyAdmissionError):
        q.enqueue_request(Mock())
    snapshot = cmd("activate")
    assert snapshot["admission_open"]
    assert cmd("activate") == snapshot
    with pytest.raises(StandbyConflictError):
        cmd("bind", "next", group_revision=2)
    cmd("finish")
    with pytest.raises(StandbyConflictError):
        cmd("bind", "old", expected_instance_id="another", group_revision=2)
    assert cmd("bind", "next", group_revision=2)["group_revision"] == 2
    with pytest.raises(StandbyConflictError):
        cmd("activate")


def test_drain_timeout_can_be_cancelled_and_concurrent_requests_are_refused(group):
    q, _, worker, cmd = group
    entered, release = threading.Event(), threading.Event()

    def drain(instance, timeout):
        entered.set()
        assert release.wait(5)
        raise TimeoutError("requests still running")

    worker.engine.wait_standby_drain = drain
    cmd("bind")
    with ThreadPoolExecutor() as executor:
        future = executor.submit(cmd, "drain")
        assert entered.wait(5)
        assert cmd("drain")["active_command_id"] == "drain"
        assert not q.can_enqueue_request()
        with pytest.raises(StandbyAdmissionError):
            q.enqueue_request(Mock())
        with pytest.raises(StandbyConflictError):
            cmd("sleep")
        release.set()
        result = future.result()
    assert result["phase"] == "DRAINING" and result["can_cancel"]
    assert cmd("drain") == result
    assert cmd("cancel_drain")["admission_open"]


def test_failed_rank_commit_stays_closed(group):
    q, _, worker, cmd = group

    def fail(tags):
        q.begin_sleep_transition(tags)
        q.fail_sleep_wakeup_transition()
        raise RuntimeError("rank diverged")

    cmd("bind")
    cmd("drain")
    worker.sleep = fail
    failed = cmd("sleep")
    assert failed["last_error"] == "rank diverged" and failed["mutation_started"]
    for action in ("cancel_drain", "finish", "activate"):
        with pytest.raises(StandbyConflictError):
            cmd(action)
    assert not q.can_enqueue_request()


def test_initial_standby_private_probe_permit_is_one_use(group, monkeypatch):
    q, _, worker, _ = group
    monkeypatch.setenv(
        "TRTLLM_STANDBY_PROBE", '{"prompt_token_ids":[1],"expected_token_ids":[2,3]}'
    )
    owner = q.standby = StandbyInstance(q, "standby")
    bind = {"expected_instance_id": owner.instance_id, "group_revision": 1, "operation_id": "s"}
    owner.execute(worker, "bind", {**bind, "command_id": "bind"})
    with pytest.raises(StandbyConflictError):
        owner.execute(worker, "activate", {**bind, "command_id": "activate"})
    begin = owner.execute(worker, "probe", {**bind, "command_id": "probe"})
    token = begin["_probe_token"]
    req = Mock(py_checkpoint_validation_token=token)
    q._generate_child_request_ids = Mock(return_value=None)
    q.enqueue_request(req)
    with pytest.raises(StandbyAdmissionError):
        q.enqueue_request(req)
    with pytest.raises(StandbyConflictError):
        owner.execute(worker, "_complete_probe", {"command_id": "probe", "secret": "old"})
    result = owner.execute(
        worker, "_complete_probe", {"command_id": "probe", "secret": token, "output_ids": [2, 3]}
    )
    assert result["probe_passed"] and not result["admission_open"]
    assert owner.execute(worker, "activate", {**bind, "command_id": "activate"})["admission_open"]


def test_drain_poll_waits_for_peer_work_and_local_overlap(group):
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    q, owner, _, _ = group
    engine = object.__new__(PyExecutor)
    engine.dist = SimpleNamespace(world_size=2, rank=0, pp_size=1, allgather=Mock())
    engine.active_requests = []
    engine.waiting_queue = []
    engine.previous_batch = object()
    engine._num_inflight_kv_transfers = lambda: 0
    engine._has_pending_context_retirement = lambda: False
    engine._has_pending_connector_transfers = lambda: False
    engine._disagg_coordinator = SimpleNamespace(has_retiring_gen_receives=False)
    engine._standby_drain_condition = threading.Condition()
    engine.executor_request_queue = q
    peer_counts = iter([2, 0])
    engine.dist.allgather.side_effect = lambda local: [local, next(peer_counts)]
    with ThreadPoolExecutor() as worker:
        vote = worker.submit(engine.wait_standby_drain, owner, 3)
        poll = q.request_queue.get(timeout=2)
        engine._vote_standby_drain(poll.control_id, 0)
        poll = q.request_queue.get(timeout=2)
        assert owner.remaining == 2 and not vote.done()
        engine.previous_batch = None
        engine._vote_standby_drain(poll.control_id, 0)
        assert vote.result(timeout=2) is None
    assert owner.remaining == 0


def test_cancel_running_drain_fences_late_completion_after_rebind(group):
    q, owner, worker, cmd = group
    entered, release = threading.Event(), threading.Event()

    def wait_for_peer(instance, timeout):
        entered.set()
        assert release.wait(5)
        raise TimeoutError("late old vote")

    worker.engine.wait_standby_drain = wait_for_peer
    cmd("bind")
    with ThreadPoolExecutor() as background:
        draining = background.submit(cmd, "drain")
        assert entered.wait(5)
        with pytest.raises(StandbyConflictError):
            cmd("cancel_drain", "drain")
        with pytest.raises(StandbyConflictError):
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


def test_parked_unbound_executor_failure_takes_precedence(group):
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
