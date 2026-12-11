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
"""GPU-free unit tests for disaggregated startup helpers.

pytest -sv disaggregated/test_server_start_timeout.py
"""

import asyncio
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import suppress
from unittest.mock import MagicMock

import disagg_test_utils
import psutil
import pytest
from disagg_test_utils import (
    ProcessWrapper,
    _start_etcd,
    resolve_server_start_timeout,
    terminate,
    wait_for_disagg_server_ready,
    wait_for_disagg_server_status,
    wait_for_port_released,
)


def _config(ctx_pp: int, gen_pp: int) -> dict:
    return {
        "context_servers": {"pipeline_parallel_size": ctx_pp},
        "generation_servers": {"pipeline_parallel_size": gen_pp},
    }


def test_resolve_server_start_timeout():
    """900s default across GPUs; an explicit value wins.

    Budgets are written out as numbers so that a change to the default fails here.
    """
    top_level_pp2 = {"pipeline_parallel_size": 2, "context_servers": {}, "generation_servers": {}}
    # (case, config, explicit budget, SM version, expected budget)
    cases = [
        ("ctx PP2 on SM100", _config(2, 1), None, 100, 900),
        ("gen PP2 on SM103", _config(1, 2), None, 103, 900),
        ("PP4 on SM107", _config(4, 4), None, 107, 900),
        ("PP4 on SM90", _config(4, 4), None, 90, 900),
        ("no PP on SM100", _config(1, 1), None, 100, 900),
        ("no PP on SM90", _config(1, 1), None, 90, 900),
        ("no server sections", {}, None, 100, 900),
        ("top-level PP inherited", top_level_pp2, None, 100, 900),
        ("explicit below default", _config(4, 4), 600, 100, 600),
        ("explicit above default", _config(1, 1), 1200, 100, 1200),
    ]
    failures = [
        f"{case}: got {actual}s, expected {expected}s"
        for case, config, explicit, sm_version, expected in cases
        if (actual := resolve_server_start_timeout(config, explicit, sm_version)) != expected
    ]
    assert not failures, "\n".join(failures)


def _healthy_session(peer_url: str) -> MagicMock:
    session = MagicMock()
    session.__enter__.return_value = session
    session.get.return_value.status_code = 200
    session.post.return_value.status_code = 200
    session.post.return_value.json.return_value = {"members": [{"peerURLs": [peer_url]}]}
    return session


def test_start_etcd_rejects_foreign_health_endpoint(monkeypatch) -> None:
    """A healthy foreign member must not complete this attempt's readiness check."""
    foreign_session = _healthy_session("http://127.0.0.1:2380")
    owned_session = _healthy_session("http://127.0.0.1:103")
    sessions = iter([foreign_session, owned_session])
    first_process = MagicMock()
    # Without peer validation, the second poll accepts the foreign member.
    first_process.poll.side_effect = [None, None, 1]
    first_process.returncode = 1
    owned_process = MagicMock()
    owned_process.poll.return_value = None
    owned_process.returncode = None
    stop = MagicMock()

    monkeypatch.setattr(disagg_test_utils.requests, "Session", lambda: next(sessions))
    monkeypatch.setattr(
        disagg_test_utils.subprocess, "Popen", MagicMock(side_effect=[first_process, owned_process])
    )
    monkeypatch.setattr(
        disagg_test_utils, "get_free_port", MagicMock(side_effect=[100, 101, 102, 103])
    )
    monkeypatch.setattr(disagg_test_utils, "_stop_etcd", stop)

    process, uri, _ = _start_etcd("/unused")

    assert process is owned_process
    assert uri == "etcd://127.0.0.1:102"
    stop.assert_called_once()
    assert stop.call_args.args[0] is first_process
    assert foreign_session.post.call_count == 2
    owned_session.post.assert_called_once()


def test_wait_for_disagg_server_ready_fails_fast_on_exited_process(monkeypatch) -> None:
    """wait_for_disagg_server_ready raises immediately when a worker crashes."""

    async def _unexpected_poll(*_args, **_kwargs):
        pytest.fail("status check should not be polled after a worker exited")

    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _unexpected_poll)
    exited = MagicMock()
    exited.pid = 4242
    exited.poll.return_value = 1
    exited.returncode = 1
    with pytest.raises(RuntimeError, match=r"Process 4242 exited early with code 1"):
        asyncio.run(
            wait_for_disagg_server_ready(port=1, timeout=900, processes=[ProcessWrapper(exited)])
        )


def test_terminate_kills_process_group(monkeypatch) -> None:
    """Signal all workers before waiting and checking for stragglers."""
    events: list[tuple] = []
    proc = MagicMock()
    proc.pid = 4242
    proc.kill.side_effect = lambda: events.append(("kill",))
    proc.wait.side_effect = lambda timeout=None: events.append(("wait", timeout))
    other = MagicMock(pid=4243)
    other.kill.side_effect = lambda: events.append(("kill_other",))
    log_file = MagicMock()
    log_file.close.side_effect = lambda: events.append(("close",))

    def _cleanup(process, has_session=False):
        events.append(("cleanup", process, has_session))

    monkeypatch.setattr(disagg_test_utils, "cleanup_process_tree", _cleanup)
    monkeypatch.setattr(
        disagg_test_utils, "_stop_session_children", lambda ids: events.append(("children", ids))
    )
    wrapper = ProcessWrapper(proc, log_file=log_file)

    terminate(wrapper, None, ProcessWrapper(other))

    assert wrapper.process is None
    assert wrapper.log_file is None
    assert events == [
        ("kill",),
        ("kill_other",),
        ("children", {4242, 4243}),
        ("wait", 10),
        ("cleanup", proc, True),
        ("close",),
        ("cleanup", other, True),
    ]


def test_terminate_reaps_workers_when_session_lookup_fails(monkeypatch) -> None:
    proc = MagicMock(pid=4242)
    log_file = MagicMock()
    wrapper = ProcessWrapper(proc, log_file=log_file)
    cleanup = MagicMock()
    monkeypatch.setattr(
        disagg_test_utils, "_stop_session_children", MagicMock(side_effect=PermissionError)
    )
    monkeypatch.setattr(disagg_test_utils, "cleanup_process_tree", cleanup)

    terminate(wrapper)

    proc.wait.assert_called_once_with(timeout=10)
    cleanup.assert_called_once_with(proc, has_session=True)
    log_file.close.assert_called_once_with()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux session cleanup")
def test_list_process_sid_skips_unreadable_uids(monkeypatch: pytest.MonkeyPatch) -> None:
    from defs.trt_test_alternative import list_process_sid

    uid = os.getuid()
    processes = [
        MagicMock(pid=101, info={"uids": None}),
        MagicMock(pid=102, info={"uids": (uid + 1,) * 3}),
        MagicMock(pid=103, info={"uids": (uid,) * 3}),
    ]
    monkeypatch.setattr(psutil, "process_iter", MagicMock(return_value=processes))
    getsid = MagicMock(return_value=100)
    monkeypatch.setattr(os, "getsid", getsid)

    assert list_process_sid(100) == [103]
    getsid.assert_called_once_with(103)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux session cleanup")
def test_stop_session_children_across_process_groups() -> None:
    """A worker in a separate process group still belongs to the launcher's session."""
    child = """
import os
os.setpgrp()
print(os.getpid(), flush=True)
os.read(0, 1)
"""
    leader = """
import subprocess
import sys
result = subprocess.run([sys.executable, "-c", sys.argv[1]])
print(result.returncode, flush=True)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", leader, child],
        start_new_session=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    child_pid = None
    with proc.stdout:
        try:
            assert select.select([proc.stdout], [], [], 5)[0], "Child did not report its PID"
            child_pid = int(proc.stdout.readline())
            assert os.getpgid(child_pid) == child_pid
            assert os.getsid(child_pid) == proc.pid
            disagg_test_utils._stop_session_children({proc.pid})
        finally:
            # EOF releases the child if the test fails before the launcher reaps it.
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    if child_pid is not None and os.getsid(child_pid) == proc.pid:
                        os.kill(child_pid, signal.SIGKILL)
                proc.kill()
                proc.wait(timeout=5)
                raise
        assert proc.returncode == 0
        assert int(proc.stdout.readline()) == -signal.SIGKILL


def _patch_fake_clock(monkeypatch) -> list[float]:
    clock = [0.0]

    def _monotonic() -> float:
        return clock[0]

    async def _sleep(dt: float) -> None:
        clock[0] += dt

    monkeypatch.setattr(time, "monotonic", _monotonic)
    monkeypatch.setattr(disagg_test_utils.asyncio, "sleep", _sleep)
    return clock


def test_shared_startup_deadline_carries_remaining_budget_across_phases(monkeypatch) -> None:
    """First registration at 350s leaves the remaining 900s budget for readiness."""
    import test_auto_scaling

    clock = _patch_fake_clock(monkeypatch)

    async def _status_phase1_350s(
        port, ready, min_ctx_workers=-1, min_gen_workers=-1, request_timeout=5
    ):
        del port, min_ctx_workers, min_gen_workers, request_timeout
        if not ready:
            return clock[0] >= 350.0
        return clock[0] >= 400.0

    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _status_phase1_350s)
    deadline = time.monotonic() + test_auto_scaling.AUTOSCALING_STARTUP_BUDGET
    asyncio.run(
        wait_for_disagg_server_status(
            port=1,
            min_ctx_workers=1,
            min_gen_workers=1,
            timeout=test_auto_scaling._remaining_startup_timeout(deadline),
        )
    )
    assert clock[0] >= 350.0
    remaining_for_phase2 = test_auto_scaling._remaining_startup_timeout(deadline)
    assert 0 < remaining_for_phase2 <= test_auto_scaling.AUTOSCALING_STARTUP_BUDGET - 350.0
    asyncio.run(wait_for_disagg_server_ready(port=1, timeout=remaining_for_phase2))
    assert clock[0] >= 400.0


def test_shared_startup_deadline_expires_at_budget_and_runs_teardown(monkeypatch) -> None:
    """An autoscaling timeout raises at AUTOSCALING_STARTUP_BUDGET and terminates all processes."""
    import test_auto_scaling

    clock = _patch_fake_clock(monkeypatch)
    terminated_calls: list[tuple[float, tuple]] = []

    async def _never_ready(*_args, **_kwargs):
        return False

    def _live_wrapper() -> ProcessWrapper:
        proc = MagicMock()
        proc.poll.return_value = None
        return ProcessWrapper(proc)

    ctx_w, gen_w, srv_w = _live_wrapper(), _live_wrapper(), _live_wrapper()
    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _never_ready)
    monkeypatch.setattr(test_auto_scaling, "run_ctx_worker", lambda *_a, **_kw: ctx_w)
    monkeypatch.setattr(test_auto_scaling, "run_gen_worker", lambda *_a, **_kw: gen_w)
    monkeypatch.setattr(test_auto_scaling, "run_disagg_server", lambda *_a, **_kw: srv_w)
    monkeypatch.setattr(
        test_auto_scaling,
        "terminate",
        lambda *args, **_kw: terminated_calls.append((clock[0], args)),
    )

    with pytest.raises(TimeoutError):
        asyncio.run(
            test_auto_scaling.test_service_discovery(
                "dummy-model",
                {},
                {},
                "round_robin",
                (None, "http://localhost:1"),
                1,
                "/unused",
            )
        )

    assert len(terminated_calls) == 1
    at_time, terminated_procs = terminated_calls[0]
    assert at_time == pytest.approx(test_auto_scaling.AUTOSCALING_STARTUP_BUDGET)
    assert terminated_procs == (ctx_w, gen_w, srv_w)


def test_poll_disagg_server_caps_final_probe_and_wait_for_port_released_honors_timeout(
    monkeypatch,
) -> None:
    """_poll_disagg_server caps request_timeout to remaining budget; port wait honors timeout."""
    import socket

    clock = _patch_fake_clock(monkeypatch)
    seen_timeouts: list[float] = []

    async def _slow_unready(port, ready, min_ctx_workers=-1, min_gen_workers=-1, request_timeout=5):
        del port, ready, min_ctx_workers, min_gen_workers
        seen_timeouts.append(request_timeout)
        clock[0] += request_timeout
        return False

    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _slow_unready)
    with pytest.raises(TimeoutError):
        asyncio.run(wait_for_disagg_server_ready(port=1, timeout=2.0))
    assert seen_timeouts == [pytest.approx(2.0)]

    clock[0] = 0.0
    monkeypatch.setattr(
        socket.socket,
        "bind",
        MagicMock(side_effect=OSError("Address already in use")),
    )
    with pytest.raises(TimeoutError):
        asyncio.run(wait_for_port_released(port=1, timeout=7.0))
    assert clock[0] == pytest.approx(7.0)


def test_http_status_probe_enforces_total_timeout_on_trickle_response() -> None:
    """_wait_for_disagg_server_status cancels a trickling response when total timeout expires."""
    from aiohttp import web

    async def _run() -> None:
        async def _fast(_request):
            return web.json_response({"is_ready": True})

        async def _trickle(request):
            resp = web.StreamResponse(status=200, headers={"Content-Type": "application/json"})
            await resp.prepare(request)
            try:
                for chunk in (b"{", b'"is_ready":', b" true}"):
                    await resp.write(chunk)
                    await asyncio.sleep(0.15)
                await resp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError):
                pass
            return resp

        for handler, req_timeout, expected in ((_fast, 2.0, True), (_trickle, 0.2, False)):
            app = web.Application()
            app.router.add_get("/cluster_info", handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            try:
                assert isinstance(site._server, asyncio.Server) and site._server.sockets
                port = site._server.sockets[0].getsockname()[1]
                result = await disagg_test_utils._wait_for_disagg_server_status(
                    port, ready=True, request_timeout=req_timeout
                )
                assert result is expected
            finally:
                await runner.cleanup()

    asyncio.run(_run())


def test_wait_for_port_released_blocks_active_listener_and_allows_time_wait() -> None:
    """The bind probe fails on a live listener but passes once only TIME_WAIT remains."""
    import socket

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(TimeoutError):
            asyncio.run(wait_for_port_released(port, timeout=0.05, interval=0.02))
        client.connect(("127.0.0.1", port))
        accepted, _ = listener.accept()
        # The accepted socket closes first, so its endpoint lingers in
        # TIME_WAIT on `port`; the SO_REUSEADDR probe still binds.
        accepted.close()
        listener.close()
        assert asyncio.run(wait_for_port_released(port, timeout=1.0, interval=0.05)) is True
    finally:
        client.close()
        listener.close()


def test_wait_for_disagg_server_ready_forwards_min_worker_counts(monkeypatch) -> None:
    """min_ctx_workers/min_gen_workers reach the readiness status check."""
    calls = []

    async def _status_poll(*args, **kwargs):
        calls.append((args, kwargs))
        return True

    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _status_poll)

    ready = asyncio.run(
        wait_for_disagg_server_ready(port=1234, min_ctx_workers=2, min_gen_workers=2, interval=0.05)
    )

    assert ready is True
    assert calls[0][0][:2] == (1234, True)
    assert calls[0][1]["min_ctx_workers"] == 2
    assert calls[0][1]["min_gen_workers"] == 2
