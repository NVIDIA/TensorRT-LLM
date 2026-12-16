# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transfer drain must precede pool release, and deregistration must follow it."""

import threading
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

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


@pytest.mark.parametrize("quiesced", [True, False])
def test_worker_drain_quiesces_direct_peer_copy_before_pool_release(
    worker: TransferWorker, monkeypatch: pytest.MonkeyPatch, quiesced: bool
) -> None:
    from tensorrt_llm._torch.disaggregation.native import transfer

    agent = worker._agent
    agent.direct_peer_copy_enabled = True
    agent.direct_peer_copy_stats.return_value = {"copy_engine_submits": 2}
    calls: list[str] = []
    worker._sender.shutdown.side_effect = lambda: calls.append("sender")
    worker._receiver.shutdown.side_effect = lambda: calls.append("receiver")

    def quiesce(timeout_ms: int) -> bool:
        calls.append("quiesce")
        return quiesced

    agent.direct_peer_copy_quiesce.side_effect = quiesce
    errors: list[str] = []
    infos: list[str] = []
    monkeypatch.setattr(transfer.logger, "error", lambda *msg: errors.append(" ".join(msg)))
    monkeypatch.setattr(transfer.logger, "info", lambda *msg: infos.append(" ".join(msg)))

    worker.prepare_shutdown()
    # Copies end (or the wait times out) after the sender stops submitting and before the
    # caller releases the KV pool; registrations stay until shutdown.
    assert calls == ["sender", "receiver", "quiesce"]
    agent.direct_peer_copy_quiesce.assert_called_once_with(
        transfer._DIRECT_PEER_COPY_QUIESCE_TIMEOUT_MS
    )
    assert len(errors) == (0 if quiesced else 1)
    agent.deregister_memory.assert_not_called()

    worker.shutdown()
    assert any("direct_peer_copy_stats" in msg and "copy_engine_submits" in msg for msg in infos)
    agent.direct_peer_copy_quiesce.assert_called_once()
