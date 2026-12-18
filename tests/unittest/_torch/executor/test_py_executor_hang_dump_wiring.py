# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How the executor drives the hang dump's GIL-free watchdog (hang_dump.py, TLLM_HANG_DUMP_S + TLLM_HANG_DUMP_NATIVE).

* each loop iteration's ``_arm_native_watchdog`` is the dump's ``tick`` (it owns faulthandler's one timer, so
  TLLM_EXECUTOR_NATIVE_WATCHDOG_S does not re-arm it), and the loop's exit stops it;
* the fetch cancels it before the wait for requests of an idle fleet and re-arms it once the request broadcast
  returned; a fetch with live requests leaves it armed.
No GPU required (the fetch harness of test_gpu_keepalive_idle.py).
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster

pytestmark = pytest.mark.cpu_only


def _dump(calls):
    dump = Mock(native=True)
    for name in ("tick", "pause_native", "resume_native", "stop_native"):
        getattr(dump, name).side_effect = lambda _n=name: calls.append(_n)
    return dump


def test_the_loop_ticks_the_dump_instead_of_rearming_faulthandler(monkeypatch):
    import faulthandler

    rearmed = []
    monkeypatch.setattr(faulthandler, "dump_traceback_later", lambda *a, **k: rearmed.append(a))
    calls = []
    ex = object.__new__(PyExecutor)
    ex._hang_dump = _dump(calls)
    ex._native_watchdog_s = 1800.0  # set, but superseded
    ex._native_watchdog_armed = False
    for _ in range(3):
        PyExecutor._arm_native_watchdog(ex)
    PyExecutor._disarm_native_watchdog(ex)
    assert calls == ["tick", "tick", "tick", "stop_native"] and rearmed == []


def _fetch_executor(items, calls):
    ex = object.__new__(PyExecutor)
    ex._hang_dump = _dump(calls)
    ex.kv_connector_manager = None
    ex.control_requests = []
    ex.is_shutdown = False
    ex._disable_mpi = False
    ex.request_accumulated = []
    ex.hang_detector = SimpleNamespace(pause=nullcontext)
    ex.dist = SimpleNamespace(rank=0, world_size=1, tp_size=1, has_pp=False, cp_size=1)
    ex.request_broadcaster = RequestBroadcaster(ex.dist, ex.hang_detector)
    ex.executor_request_queue = Mock()
    ex.executor_request_queue.get_from_request_queue.side_effect = (
        lambda timeout: calls.append(f"get timeout={timeout}") or items
    )
    ex._has_pending_connector_transfers = lambda: False
    ex._kv_defer_close_armed = False
    return ex


@pytest.mark.parametrize("live", [0, 3])
def test_the_wait_for_requests_of_an_idle_fleet_is_not_watched(live):
    calls = []
    ex = _fetch_executor([], calls)
    waiting_queue = Mock()
    waiting_queue.__len__ = Mock(return_value=0)
    try:
        PyExecutor._fetch_and_enqueue_requests(ex, waiting_queue, total_num_live_requests=live)
    except Exception:  # noqa: BLE001 - the rest of the fetch glue is not stubbed; only the hook order matters
        pass
    if live == 0:  # idle: the queue get blocks (no timeout) between the cancel and the re-arm
        assert calls == ["pause_native", "get timeout=None", "resume_native"]
    else:  # busy: no wait (timeout 0), the watchdog stays armed (resume is a no-op when not paused)
        assert "pause_native" not in calls and calls[0] == "get timeout=0:00:00"
