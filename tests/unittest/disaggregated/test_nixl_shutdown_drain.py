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
"""Check NIXL transfer ownership at memory deregistration and shutdown."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from itertools import count
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call, patch

import pytest
import torch

from tensorrt_llm._torch.disaggregation.base.agent import (
    MemoryDescs,
    MemoryType,
    RegMemoryDescs,
    TransferOp,
    TransferRequest,
    use_pure_python_transfer_agent,
)
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.disaggregation.native.transfer import TransferWorker
    from tensorrt_llm._torch.disaggregation.nixl._agent_py import NixlTransferAgent

_HAS_NIXL = any(find_spec(name) is not None for name in ("nixl_cu13", "nixl_cu12", "nixl"))
_REGION = RegMemoryDescs("VRAM", [(1024, 64, 0, "")])


def _worker(agent: NixlTransferAgent, *regions: RegMemoryDescs) -> TransferWorker:
    from tensorrt_llm._torch.disaggregation.native.transfer import TransferWorker

    worker = object.__new__(TransferWorker)
    worker._agent = agent
    worker._registered_mem = list(regions)
    worker._shutdown_prepared = True
    return worker


@pytest.fixture(scope="module", autouse=True)
def _optional_nixl() -> Iterator[None]:
    if _HAS_NIXL:
        yield
    else:
        with patch.dict(sys.modules, {"nixl_cu13": Mock()}):
            yield


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> NixlTransferAgent:
    from tensorrt_llm._torch.disaggregation.nixl import _agent_py

    backend = Mock()
    backend.initialize_xfer.side_effect = count()
    backend.transfer.return_value = "PROC"
    backend.check_xfer_state.return_value = "DONE"
    monkeypatch.setattr(_agent_py, "nixl_agent_config", Mock())
    monkeypatch.setattr(_agent_py, "nixl_agent", Mock(return_value=backend))
    return _agent_py.NixlTransferAgent("sender")


@pytest.mark.cpu_only
class TestShutdownDrain:
    @pytest.mark.parametrize("action", ["deregister", "shutdown", "worker"])
    def test_drain_dropped_handles(self, agent: NixlTransferAgent, action: str) -> None:
        backend = agent.agent
        states = ["PROC", "PROC"]
        polls = [0, 0]

        def poll(handle: int) -> str:
            assert agent.agent is backend
            polls[handle] += 1
            if polls[handle] == handle + 3:
                states[handle] = "DONE"
            return states[handle]

        at_deregister = []
        backend.check_xfer_state.side_effect = poll
        backend.deregister_memory.side_effect = lambda _: at_deregister.append(states.copy())
        for _ in states:
            agent.submit_transfer_requests(Mock())
        if action == "worker":
            _worker(agent, _REGION).shutdown()
        elif action == "shutdown":
            agent.shutdown()
        else:
            agent.deregister_memory(_REGION)

        assert backend.transfer.call_args_list == [call(0), call(1)]
        assert polls == [3, 4]
        assert not agent.has_active_transfers
        assert at_deregister == ([] if action == "shutdown" else [["DONE", "DONE"]])
        assert (agent.agent is None) == (action != "deregister")

    @pytest.mark.parametrize("state", ["DONE", "ERROR", "ERR"])
    def test_retire_on_poll_or_wait(self, agent: NixlTransferAgent, state: str) -> None:
        from tensorrt_llm._torch.disaggregation.nixl._agent_py import TransferState

        backend = agent.agent
        backend.check_xfer_state.return_value = (
            TransferState.ERROR.value if state == "ERROR" else state
        )
        attempts = 100 if state == "DONE" else 2
        for i in range(attempts):
            status = agent.submit_transfer_requests(Mock())
            success = status.is_completed() if i % 2 else status.wait(timeout_ms=100)
            assert success is (state == "DONE")
            assert not agent._active_transfers
        agent.shutdown()
        assert backend.check_xfer_state.call_count == attempts

    def test_worker_retires_failed_transfer_on_retry(self, agent: NixlTransferAgent) -> None:
        from tensorrt_llm._torch.disaggregation.nixl._agent_py import TransferState

        backend = agent.agent
        backend.check_xfer_state.side_effect = ["PROC", ConnectionError("peer disconnected")]
        status = agent.submit_transfer_requests(Mock())
        worker = _worker(agent, _REGION)
        with patch.object(agent, "_DRAIN_TIMEOUT_MS", 0):
            worker.shutdown()
        backend.deregister_memory.assert_not_called()
        assert agent.has_active_transfers

        worker.shutdown()
        assert status._state == TransferState.ERROR
        assert not status.is_completed()
        assert not status.wait(timeout_ms=100)
        assert backend.check_xfer_state.call_args_list == [call(status.handle)] * 2
        assert not agent.has_active_transfers
        backend.deregister_memory.assert_called_once()
        assert not worker._registered_mem
        assert worker._agent is None
        assert agent.agent is None

    def test_prune_failed_peer_does_not_block_submit(self, agent: NixlTransferAgent) -> None:
        backend = agent.agent
        backend.check_xfer_state.side_effect = [ConnectionError("peer disconnected"), "DONE"]
        failed = agent.submit_transfer_requests(Mock(remote_name="failed"))
        agent._until_prune = 1
        healthy = agent.submit_transfer_requests(Mock(remote_name="healthy"))

        assert agent._active_transfers == {healthy}
        assert not failed.is_completed()
        assert healthy.wait(timeout_ms=100)
        assert backend.check_xfer_state.call_args_list == [
            call(failed.handle),
            call(healthy.handle),
        ]
        assert not agent.has_active_transfers
        agent.shutdown()

    @pytest.mark.parametrize("success", [True, False])
    def test_concurrent_poll_retires_once(self, agent: NixlTransferAgent, success: bool) -> None:
        polling = threading.Event()
        resume = threading.Event()
        backend = agent.agent

        def poll(handle: int) -> str:
            polling.set()
            assert resume.wait(5)
            if not success:
                raise ConnectionError("peer disconnected")
            return "DONE"

        backend.check_xfer_state.side_effect = poll
        with patch.object(agent, "_retire_transfer", wraps=agent._retire_transfer) as retire:
            status = agent.submit_transfer_requests(Mock())
        lock = status._lock

        def acquire() -> None:
            # Release the first poll only when the second caller contends for the lock.
            if lock.locked():
                resume.set()
            assert lock.acquire(timeout=5)

        with patch.object(status, "_lock") as guard, ThreadPoolExecutor(max_workers=1) as pool:
            guard.__enter__.side_effect = acquire
            guard.__exit__.side_effect = lock.__exit__
            first = pool.submit(status.is_completed)
            try:
                assert polling.wait(5)
                assert status.wait(timeout_ms=5000) is success
                assert resume.is_set()
            finally:
                resume.set()
            assert first.result(timeout=5) is success

        backend.check_xfer_state.assert_called_once_with(status.handle)
        retire.assert_called_once_with(status)
        assert not agent._active_transfers
        agent.shutdown()

    def test_inline_completion(self, agent: NixlTransferAgent) -> None:
        agent.agent.transfer.return_value = "DONE"
        agent.submit_transfer_requests(Mock())
        assert not agent.has_active_transfers
        agent.shutdown()

    def test_prune_unobserved_transfers(self, agent: NixlTransferAgent) -> None:
        for _ in range(2 * agent._PRUNE_INTERVAL):
            agent.submit_transfer_requests(Mock())
        assert len(agent._active_transfers) <= agent._PRUNE_INTERVAL
        agent.shutdown()
        assert not agent._active_transfers

    @pytest.mark.parametrize("state", ["PENDING", "PROC"])
    def test_timeout_keeps_registration_for_retry(
        self, agent: NixlTransferAgent, state: str
    ) -> None:
        backend = agent.agent
        backend.check_xfer_state.return_value = state
        agent._DRAIN_TIMEOUT_MS = 0
        status = agent.submit_transfer_requests(Mock())
        assert not status.wait(timeout_ms=0)
        with pytest.raises(RuntimeError, match="in-flight"):
            agent.deregister_memory(_REGION)
        with pytest.raises(RuntimeError, match="in-flight"):
            agent.shutdown()
        assert agent.agent is backend
        assert status in agent._active_transfers
        backend.deregister_memory.assert_not_called()
        backend.check_xfer_state.return_value = "DONE"
        agent.deregister_memory(_REGION)
        backend.deregister_memory.assert_called_once()
        agent.shutdown()

    @pytest.mark.parametrize("regions", [(), (_REGION, _REGION)])
    def test_worker_retries_stalled_drain(
        self, agent: NixlTransferAgent, regions: tuple[RegMemoryDescs, ...]
    ) -> None:
        backend = agent.agent
        backend.check_xfer_state.return_value = "PROC"
        agent._DRAIN_TIMEOUT_MS = 0
        agent.submit_transfer_requests(Mock())
        worker = _worker(agent, *regions)
        worker.shutdown()
        backend.deregister_memory.assert_not_called()
        assert worker._registered_mem == list(regions)
        assert worker._agent is agent
        backend.check_xfer_state.return_value = "DONE"
        worker.shutdown()
        assert backend.deregister_memory.call_count == len(regions)
        assert worker._agent is None

    def test_worker_retains_memory_until_sender_exits(self) -> None:
        agent = Mock(bounce_enabled=False)
        other = RegMemoryDescs("DRAM", [(2048, 64, 0, "")])
        worker = _worker(agent, _REGION, other)
        thread = Mock(spec=threading.Thread)
        thread.is_alive.return_value = True
        worker._sender = SimpleNamespace(_worker_threads=[thread])
        with patch.object(logger, "warning") as warning:
            worker.shutdown()
        assert "sender workers" in warning.call_args.args[0]
        assert worker._registered_mem == [_REGION, other]
        assert worker._agent is agent
        assert not agent.method_calls

        thread.is_alive.return_value = False
        worker.shutdown()
        worker.shutdown()
        assert agent.method_calls == [
            call.deregister_memory(_REGION),
            call.deregister_memory(other),
            call.shutdown(),
        ]
        assert not worker._registered_mem
        assert worker._agent is None

    @pytest.mark.parametrize(("timeout_ms", "states"), [(0, ["DONE"]), (5000, ["PROC", "DONE"])])
    def test_shutdown_during_submit(
        self, agent: NixlTransferAgent, timeout_ms: int, states: list[str]
    ) -> None:
        posted = threading.Event()
        resume = threading.Event()
        backend = agent.agent

        def post(handle: int) -> str:
            posted.set()
            assert resume.wait(5)
            return "PROC"

        wait = agent._activity.wait
        polls = iter(states)

        def wait_for_submit(timeout: float | None = None) -> bool:
            # Let transfer() return only after shutdown starts waiting for publication.
            assert timeout is not None and timeout > 0
            resume.set()
            return wait(timeout)

        def poll(handle: int) -> str:
            assert agent.agent is backend
            return next(polls)

        backend.transfer.side_effect = post
        backend.check_xfer_state.side_effect = poll
        agent._DRAIN_TIMEOUT_MS = timeout_ms
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(agent.submit_transfer_requests, Mock())
            try:
                assert posted.wait(5)
                if timeout_ms:
                    with patch.object(agent._activity, "wait", side_effect=wait_for_submit):
                        agent.shutdown()
                    assert agent.agent is None
                else:
                    with pytest.raises(RuntimeError, match="in-flight"):
                        agent.shutdown()
                    assert agent.agent is backend
            finally:
                resume.set()
            status = result.result(timeout=5)
        if not timeout_ms:
            agent.shutdown()
        assert agent.agent is None
        assert not agent.has_active_transfers
        assert backend.check_xfer_state.call_args_list == [call(status.handle)] * len(states)
        assert status.is_completed()
        with pytest.raises(RuntimeError, match="shutdown"):
            agent.submit_transfer_requests(Mock())

    def test_drain_blocks_new_submissions(self, agent: NixlTransferAgent) -> None:
        def poll(handle: int) -> str:
            with pytest.raises(RuntimeError, match="teardown"):
                agent.submit_transfer_requests(Mock())
            return "DONE"

        backend = agent.agent
        backend.check_xfer_state.side_effect = poll
        agent.submit_transfer_requests(Mock())
        agent.deregister_memory(_REGION)
        backend.transfer.assert_called_once()
        backend.deregister_memory.assert_called_once()

    def test_drain_shares_one_deadline(self, agent: NixlTransferAgent) -> None:
        from tensorrt_llm._torch.disaggregation.nixl import _agent_py

        elapsed = 0.0

        def advance(delay: float) -> None:
            nonlocal elapsed
            elapsed += delay

        agent.agent.check_xfer_state.return_value = "PROC"
        for _ in range(3):
            agent.submit_transfer_requests(Mock())
        clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=advance)
        with patch.object(_agent_py, "time", clock), pytest.raises(RuntimeError, match="in-flight"):
            agent._drain_active_transfers(timeout_ms=50)
        assert elapsed == pytest.approx(0.05)
        assert len(agent._active_transfers) == 3
        agent.agent.check_xfer_state.return_value = "DONE"
        agent.shutdown()


@pytest.mark.skipif(not _HAS_NIXL, reason="NIXL Python package unavailable")
@pytest.mark.skipif(not use_pure_python_transfer_agent(), reason="Set TRTLLM_USE_PY_NIXL_KVCACHE=1")
@pytest.mark.parametrize("trial", range(5))
def test_shutdown_during_cuda_write(trial: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the native UCX handle immediately before the backend deregisters the source."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from tensorrt_llm._torch.disaggregation.nixl._agent_py import NixlTransferAgent

    monkeypatch.setenv("UCX_TLS", "^ib,gdr_copy")
    size = 128 * 1024 * 1024
    chunk = size // 16
    src = torch.full((size,), 0x5A, device="cuda:0", dtype=torch.uint8)
    dst = torch.zeros_like(src)
    torch.cuda.synchronize(0)

    def chunks(buf: torch.Tensor) -> MemoryDescs:
        return MemoryDescs(
            MemoryType.VRAM, [(buf.data_ptr() + i * chunk, chunk, 0) for i in range(16)]
        )

    with (
        NixlTransferAgent(f"receiver_{trial}") as receiver,
        NixlTransferAgent(f"sender_{trial}") as sender,
    ):
        local = RegMemoryDescs(MemoryType.VRAM, [(src.data_ptr(), size, 0, "")])
        remote = RegMemoryDescs(MemoryType.VRAM, [(dst.data_ptr(), size, 0, "")])
        sender.register_memory(local)
        receiver.register_memory(remote)
        sender.load_remote_agent(receiver.name, receiver.get_local_agent_desc())
        receiver.load_remote_agent(sender.name, sender.get_local_agent_desc())
        worker = _worker(sender, local)
        backend = sender.agent
        deregister = backend.deregister_memory
        observed = []

        def record(descs: object) -> None:
            state = backend.check_xfer_state(status.handle)
            if state == "DONE":
                deregister(descs)
            observed.append(state)

        monkeypatch.setattr(backend, "deregister_memory", record)
        request = TransferRequest(TransferOp.WRITE, chunks(src), chunks(dst), receiver.name)
        status = sender.submit_transfer_requests(request)
        worker.shutdown()
        assert observed == ["DONE"]
        assert sender.agent is None
        assert torch.equal(src, dst)
        receiver.deregister_memory(remote)
