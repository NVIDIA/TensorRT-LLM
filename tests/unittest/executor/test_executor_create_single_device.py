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
"""GenerationExecutor.create picks a worker launcher mpi4py can serve.

Builds with ENABLE_MULTI_DEVICE=OFF have no mpi4py, so the default single-GPU
path must not reach MpiPoolSession (NameError: MPIPoolExecutor, #20647).
"""

import multiprocessing
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import tensorrt_llm.llmapi.engine_client.executor as executor_module
from tensorrt_llm.executor.utils import ProcessPoolExecutorSession
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor


@pytest.fixture
def created(monkeypatch: pytest.MonkeyPatch):
    """Record which launcher create() picks, without starting any worker."""
    calls = []

    def fake_ipc(worker_kwargs, *, mpi_session, use_worker, **kwargs):
        calls.append(("ipc", mpi_session, use_worker))
        return SimpleNamespace(_owns_mpi_session=False)

    def fake_rpc(worker_kwargs, *, mpi_session, **kwargs):
        calls.append(("rpc", mpi_session, None))
        return SimpleNamespace(_owns_mpi_session=False)

    class FakePoolSession:
        def __init__(self, n_workers, mp_context):
            self.n_workers = n_workers
            self.aborted = False

        def abort(self):
            self.aborted = True

    monkeypatch.setattr(GenerationExecutor, "_create_ipc_executor", staticmethod(fake_ipc))
    monkeypatch.setattr(GenerationExecutor, "_create_rpc_executor", staticmethod(fake_rpc))
    monkeypatch.setattr(executor_module, "ProcessPoolExecutorSession", FakePoolSession)
    monkeypatch.setattr(
        executor_module, "external_mpi_comm_available", lambda model_world_size: False
    )
    monkeypatch.setattr(executor_module, "need_spawn_mpi_workers", lambda model_world_size: False)
    monkeypatch.setattr(executor_module.platform, "system", lambda: "Linux")
    monkeypatch.delenv("TLLM_WORKER_USE_SINGLE_PROCESS", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    return calls, FakePoolSession


def test_single_device_build_does_not_spawn_an_mpi_pool(monkeypatch, created):
    calls, fake_pool_session = created
    monkeypatch.setattr(executor_module, "ENABLE_MULTI_DEVICE", False)

    executor = GenerationExecutor.create(model_world_size=1, world_size=1)

    [(kind, mpi_session, use_worker)] = calls
    assert kind == "ipc" and use_worker is False
    assert isinstance(mpi_session, fake_pool_session)
    assert mpi_session.n_workers == 1
    assert executor._owns_mpi_session


def test_multi_device_build_keeps_the_mpi_pool_path(monkeypatch, created):
    calls, _ = created
    monkeypatch.setattr(executor_module, "ENABLE_MULTI_DEVICE", True)

    GenerationExecutor.create(model_world_size=1, world_size=1)

    # mpi_session=None makes the proxy create its own MpiPoolSession.
    assert calls == [("ipc", None, False)]


@pytest.mark.parametrize("orchestrator, kind", [(None, "ipc"), ("rpc", "rpc")])
def test_single_device_build_forwards_a_supplied_session(monkeypatch, created, orchestrator, kind):
    """A caller's own session is used as is, with the requested orchestrator."""
    calls, _ = created
    monkeypatch.setattr(executor_module, "ENABLE_MULTI_DEVICE", False)
    supplied = object()
    llm_args = SimpleNamespace(orchestrator_type=orchestrator) if orchestrator else None

    GenerationExecutor.create(
        model_world_size=1, world_size=1, mpi_session=supplied, llm_args=llm_args
    )

    [(called, mpi_session, _)] = calls
    assert called == kind
    assert mpi_session is supplied


def test_single_device_build_rejects_rpc_without_a_session(monkeypatch, created):
    """The RPC proxy would build an MpiPoolSession, which needs mpi4py."""
    calls, _ = created
    monkeypatch.setattr(executor_module, "ENABLE_MULTI_DEVICE", False)
    llm_args = SimpleNamespace(orchestrator_type="rpc")

    with pytest.raises(ValueError, match="orchestrator_type='rpc'"):
        GenerationExecutor.create(model_world_size=1, world_size=1, llm_args=llm_args)

    assert calls == []


def test_single_device_build_aborts_the_pool_when_the_proxy_fails(monkeypatch, created):
    """The proxy does not own the pool until it is built, so create() kills it."""
    monkeypatch.setattr(executor_module, "ENABLE_MULTI_DEVICE", False)
    sessions = []

    def failing_ipc(worker_kwargs, *, mpi_session, **kwargs):
        sessions.append(mpi_session)
        raise RuntimeError("worker did not get ready")

    monkeypatch.setattr(GenerationExecutor, "_create_ipc_executor", staticmethod(failing_ipc))

    with pytest.raises(RuntimeError, match="worker did not get ready"):
        GenerationExecutor.create(model_world_size=1, world_size=1)

    [session] = sessions
    assert session.aborted


def test_process_pool_session_runs_and_shuts_down():
    """The session create() falls back to must be constructible (#20647)."""
    session = ProcessPoolExecutorSession(
        n_workers=1, mp_context=multiprocessing.get_context("spawn")
    )
    try:
        assert session.submit_sync(abs, -3) == [3]
    finally:
        session.shutdown(wait=True)


def _block_after_ready(ready_file):
    """Source for a worker task that signals it is running, then blocks."""
    return (
        "import pathlib, time;"
        f" pathlib.Path({str(ready_file)!r}).write_text('ready');"
        " time.sleep(600)"
    )


def _wait_for(path, timeout=30):
    """Wait for a readiness file, with a protective timeout."""
    deadline = time.monotonic() + timeout
    while not os.path.exists(path):
        assert time.monotonic() < deadline, f"{path} was not created in {timeout} s"
        time.sleep(0.05)


def test_process_pool_session_abort_kills_its_workers(tmp_path):
    session = ProcessPoolExecutorSession(
        n_workers=1, mp_context=multiprocessing.get_context("spawn")
    )
    session.submit_sync(abs, -1)
    workers = list(session.mpi_pool._processes.values())
    ready = tmp_path / "ready"
    try:
        session.submit(exec, _block_after_ready(ready))
        _wait_for(ready)

        session.abort()

        for worker in workers:
            worker.join(timeout=30)
            assert not worker.is_alive()
    finally:
        # If the readiness wait or an assertion failed, abort() may not have
        # run: do not leave a worker sleeping for 600 s behind the test.
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=30)


def test_process_pool_session_abort_after_shutdown_without_wait(tmp_path):
    """shutdown(wait=False) makes the pool forget its workers; abort() must not."""
    session = ProcessPoolExecutorSession(
        n_workers=1, mp_context=multiprocessing.get_context("spawn")
    )
    session.submit_sync(abs, -1)
    workers = list(session.mpi_pool._processes.values())
    ready = tmp_path / "ready"
    try:
        session.submit(exec, _block_after_ready(ready))
        _wait_for(ready)

        session.shutdown(wait=False)
        session.abort()

        for worker in workers:
            worker.join(timeout=30)
            assert not worker.is_alive()
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=30)


_ABANDON_WITH_A_STUCK_WORKER = """
import multiprocessing
import os
import sys
import time

from tensorrt_llm.executor.utils import ProcessPoolExecutorSession

if __name__ == "__main__":
    ready_file, task = sys.argv[1], sys.argv[2]
    session = ProcessPoolExecutorSession(
        n_workers=1, mp_context=multiprocessing.get_context("spawn"))
    session.submit_sync(abs, -1)
    session.submit(exec, task)
    deadline = time.monotonic() + 30
    while not os.path.exists(ready_file):
        if time.monotonic() > deadline:
            sys.exit("the worker never started its task")
        time.sleep(0.05)
    session.abandon()
"""


def test_process_pool_session_abandon_lets_the_interpreter_exit(tmp_path):
    """A stuck worker must not hang interpreter exit once a dead engine is abandoned."""
    script = tmp_path / "abandon_with_a_stuck_worker.py"
    script.write_text(_ABANDON_WITH_A_STUCK_WORKER)
    ready = tmp_path / "ready"
    proc = subprocess.Popen(
        [sys.executable, str(script), str(ready), _block_after_ready(ready)],
        start_new_session=True,
    )
    try:
        assert proc.wait(timeout=120) == 0
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
