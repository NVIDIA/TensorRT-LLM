# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transfer drain must precede pool release, and deregistration must follow it."""

import threading
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import KvCacheTransceiver
from tensorrt_llm._torch.disaggregation.native.transfer import Sender, TransferWorker
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def worker() -> Iterator[TransferWorker]:
    worker = object.__new__(TransferWorker)
    worker._retirement_watchdog = Mock()
    worker._sender = Mock(_recover_agent=None, _unreleased_statuses=[])
    worker._receiver = Mock()
    worker._rank_info_server = Mock()
    worker._agent = Mock(bounce_enabled=False)
    worker._registered_mem = [object()]
    yield worker
    worker._retirement_watchdog.require_retired.side_effect = None
    worker.shutdown()


def test_worker_drain_retains_registration_until_shutdown(worker: TransferWorker) -> None:
    agent = worker._agent
    registered = worker._registered_mem.copy()
    worker.prepare_shutdown()
    worker.prepare_shutdown()

    worker._sender.shutdown.assert_called_once_with()
    worker._receiver.shutdown.assert_called_once_with()
    worker._rank_info_server.shutdown.assert_called_once_with()
    worker._retirement_watchdog.require_retired.assert_called_once_with()
    assert worker._agent is agent
    assert worker._registered_mem == registered
    agent.deregister_memory.assert_not_called()
    agent.shutdown.assert_not_called()

    worker.shutdown()
    worker.shutdown()
    agent.deregister_memory.assert_called_once_with(registered[0])
    agent.shutdown.assert_called_once_with()
    worker._sender.shutdown.assert_called_once_with()
    assert worker._registered_mem == []


def test_worker_drain_refusal_preserves_registration_and_can_retry(worker: TransferWorker) -> None:
    agent = worker._agent
    registered = worker._registered_mem.copy()
    worker._retirement_watchdog.require_retired.side_effect = RuntimeError("DMA still active")
    with pytest.raises(RuntimeError, match="DMA still active"):
        worker.prepare_shutdown()
    assert not getattr(worker, "_shutdown_prepared", False)
    assert worker._registered_mem == registered
    worker._sender.shutdown.assert_not_called()
    agent.deregister_memory.assert_not_called()
    agent.shutdown.assert_not_called()

    worker._retirement_watchdog.require_retired.side_effect = None
    worker.prepare_shutdown()
    assert worker._shutdown_prepared
    agent.deregister_memory.assert_not_called()


def test_transceiver_drain_refusal_preserves_sessions_and_registration(
    worker: TransferWorker,
) -> None:
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        resources_drained=Mock(return_value=False),
        close=Mock(return_value=True),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._recv_sessions = {1: session}
    transceiver._recv_reqs = {1: object()}
    transceiver._transfer_worker = worker
    agent = worker._agent

    with pytest.raises(RuntimeError, match="physical resources remain active"):
        transceiver.prepare_shutdown()
    assert transceiver._recv_sessions[1] is session
    session.close.assert_not_called()
    worker._receiver.shutdown.assert_not_called()
    agent.deregister_memory.assert_not_called()

    session.resources_drained.return_value = True
    transceiver.prepare_shutdown()
    transceiver.prepare_shutdown()
    assert transceiver._recv_sessions == {}
    session.close.assert_called_once_with()
    worker._receiver.shutdown.assert_called_once_with()
    agent.deregister_memory.assert_not_called()
    assert not getattr(transceiver, "_shutdown_complete", False)

    transceiver.shutdown()
    assert transceiver._shutdown_complete
    agent.deregister_memory.assert_called_once()
    agent.shutdown.assert_called_once_with()


def test_legacy_transceiver_prepare_uses_full_shutdown() -> None:
    transceiver = SimpleNamespace(shutdown=Mock(side_effect=RuntimeError("DMA still active")))
    with pytest.raises(RuntimeError, match="DMA still active"):
        KvCacheTransceiver.prepare_shutdown(transceiver)
    transceiver.shutdown.assert_called_once_with()


def test_receiver_refusal_retries_after_real_sender_shutdown(worker: TransferWorker) -> None:
    """Retry a partial stop without deregistering memory or stopping sender twice."""
    sender = object.__new__(Sender)
    sender._sessions_lock = threading.Lock()
    sender._shutdown = False
    sender._sessions = {}
    sender._pending_settlements = []
    sender._messenger = Mock()
    sender._send_task_queues = []
    sender._worker_threads = []
    sender._loaded_remote_agents_lock = threading.Lock()
    sender._loaded_remote_agents = set()
    sender._dealers = {}
    worker._sender = sender
    agent = worker._agent
    worker._receiver.shutdown.side_effect = [RuntimeError("receiver busy"), None]
    with pytest.raises(RuntimeError, match="receiver busy"):
        worker.prepare_shutdown()
    assert sender._shutdown
    assert not getattr(worker, "_shutdown_prepared", False)
    agent.deregister_memory.assert_not_called()
    worker.prepare_shutdown()
    assert worker._shutdown_prepared
    sender._messenger.stop.assert_called_once_with()
    agent.deregister_memory.assert_not_called()


class _FailStop(BaseException):
    """Raised in place of the endless wait after the process kill."""


@pytest.fixture
def fail_stop(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace the kill with a recorder, and the endless wait after it with _FailStop."""
    from tensorrt_llm._torch.disaggregation.native import transfer

    hook = Mock()
    monkeypatch.setattr(transfer, "_fail_stop_hook", hook)
    monkeypatch.setattr(transfer, "_fail_stop_wait", Mock(side_effect=_FailStop))
    return hook


def test_worker_drain_stops_direct_peer_copy_before_pool_release(
    worker: TransferWorker, fail_stop: Mock
) -> None:
    """A copy that can still access the KV pool stops the process before the pool is released."""
    agent = worker._agent
    agent.direct_peer_copy_enabled = True
    worker._config = SimpleNamespace(fail_stop_mpi_comm=Mock())
    calls: list[str] = []
    worker._sender.shutdown.side_effect = lambda: calls.append("sender")
    worker._receiver.shutdown.side_effect = lambda: calls.append("receiver")
    agent.direct_peer_copy_stop.side_effect = lambda: calls.append("stop") or False

    with pytest.raises(_FailStop):
        worker.prepare_shutdown()
    # The copies stop after the sender stops submitting.
    assert calls == ["sender", "receiver", "stop"]
    (reason, communicator) = fail_stop.call_args.args
    assert "not proven complete" in reason
    assert communicator is worker._config.fail_stop_mpi_comm
    assert not getattr(worker, "_shutdown_prepared", False)
    agent.deregister_memory.assert_not_called()
    agent.shutdown.assert_not_called()
    agent.direct_peer_copy_stop.side_effect = None  # Let the fixture shut down.


def test_worker_drain_stops_direct_peer_copy_before_it_shuts_down_the_agent(
    worker: TransferWorker, fail_stop: Mock
) -> None:
    """With unreleased statuses, the drain shuts the agent down early, also its copies."""
    agent = worker._agent
    agent.direct_peer_copy_stop.return_value = False
    worker._config = SimpleNamespace(fail_stop_mpi_comm=None)
    worker._sender = MagicMock(_recover_agent=None, _unreleased_statuses=[object()])

    with pytest.raises(_FailStop):
        worker.prepare_shutdown()
    fail_stop.assert_called_once()
    agent.shutdown.assert_not_called()
    worker._sender._retire_unreleased_statuses.assert_not_called()
    assert worker._agent is agent

    agent.direct_peer_copy_stop.return_value = True  # Let the fixture shut down.
