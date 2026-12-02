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
from unittest.mock import MagicMock

import disagg_test_utils
import pytest
from disagg_test_utils import (
    ProcessWrapper,
    _start_etcd,
    resolve_server_start_timeout,
    terminate,
    wait_for_disagg_server_ready,
    wait_for_disagg_server_status,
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
    """terminate() kills and waits on the leader before session-tree cleanup."""
    events: list[tuple] = []
    proc = MagicMock()
    proc.pid = 4242
    proc.kill.side_effect = lambda: events.append(("kill",))
    proc.wait.side_effect = lambda timeout=None: events.append(("wait", timeout))
    log_file = MagicMock()
    log_file.close.side_effect = lambda: events.append(("close",))

    def _cleanup(process, has_session=False):
        events.append(("cleanup", process, has_session))

    monkeypatch.setattr(disagg_test_utils, "cleanup_process_tree", _cleanup)
    wrapper = ProcessWrapper(proc, log_file=log_file)

    terminate(wrapper)

    assert wrapper.process is None
    assert wrapper.log_file is None
    assert events == [
        ("kill",),
        ("wait", 10),
        ("cleanup", proc, True),
        ("close",),
    ]


def test_shared_startup_deadline_covers_350s_registration_and_never_ready(monkeypatch) -> None:
    """Shared autoscaling deadline allows 350s first registration and leaves teardown headroom."""
    import test_auto_scaling

    clock = [0.0]

    def _monotonic() -> float:
        return clock[0]

    async def _sleep(dt: float) -> None:
        clock[0] += dt

    monkeypatch.setattr(disagg_test_utils.time, "monotonic", _monotonic)
    monkeypatch.setattr(test_auto_scaling.time, "monotonic", _monotonic)
    monkeypatch.setattr(disagg_test_utils.asyncio, "sleep", _sleep)

    # Case 1: first registration finishes at 350s (past old 300s cap), phase 2
    # shares the remaining budget and completes before 900s.
    async def _status_phase1_350s(
        port, ready, min_ctx_workers=-1, min_gen_workers=-1, request_timeout=5
    ):
        del port, min_ctx_workers, min_gen_workers, request_timeout
        if not ready:
            return clock[0] >= 350.0
        return clock[0] >= 400.0

    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _status_phase1_350s)
    deadline = test_auto_scaling.time.monotonic() + test_auto_scaling.AUTOSCALING_STARTUP_BUDGET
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

    # Case 2: live cluster never becomes ready -> expires at AUTOSCALING_STARTUP_BUDGET (900s),
    # leaving 300s before the 1200s pytest timeout so finally: terminate() still runs.
    clock[0] = 0.0
    terminated = []

    async def _never_ready(*_args, **_kwargs):
        return False

    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _never_ready)
    live = MagicMock()
    live.poll.return_value = None
    deadline2 = test_auto_scaling.time.monotonic() + test_auto_scaling.AUTOSCALING_STARTUP_BUDGET
    with pytest.raises(TimeoutError):
        try:
            asyncio.run(
                wait_for_disagg_server_ready(
                    port=1,
                    timeout=test_auto_scaling._remaining_startup_timeout(deadline2),
                    processes=[ProcessWrapper(live)],
                )
            )
        finally:
            terminated.append(clock[0])

    assert terminated == [pytest.approx(test_auto_scaling.AUTOSCALING_STARTUP_BUDGET)]
    assert terminated[0] < test_auto_scaling.AUTOSCALING_TEST_TIMEOUT

    # Case 3: final probe is capped by remaining budget and rejected if its response arrives late.
    clock[0] = 0.0
    seen_timeouts: list[float] = []

    async def _late_response(
        port, ready, min_ctx_workers=-1, min_gen_workers=-1, request_timeout=5
    ):
        del port, ready, min_ctx_workers, min_gen_workers
        seen_timeouts.append(request_timeout)
        clock[0] += 2.5
        return True

    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _late_response)
    with pytest.raises(TimeoutError):
        asyncio.run(wait_for_disagg_server_ready(port=1, timeout=2.0))
    assert seen_timeouts == [pytest.approx(2.0)]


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
