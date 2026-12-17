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
"""Bounded re-post of transient KV transfer-agent failures (sender, no physical ownership)."""

from __future__ import annotations

import threading
from unittest.mock import Mock, create_autospec

import pytest

from tensorrt_llm._torch.disaggregation.native import xfer_retry

pytestmark = pytest.mark.cpu_only

BACKEND = "NIXL_ERR_BACKEND"


class _Clock:
    """A monotonic clock the test advances by hand."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _status(ok: bool, detail: str = BACKEND, released: bool = True) -> Mock:
    status = Mock()
    status.wait.return_value = ok
    status.last_status_str.return_value = "" if ok else detail
    status.release.return_value = released
    status.unquiesced = False
    return status


def _policy(**overrides) -> xfer_retry.RetryPolicy:
    kwargs = dict(max_retries=4, backoff_ms=20, budget_ms=5000, empty_cache=False)
    kwargs.update(overrides)
    return xfer_retry.RetryPolicy(**kwargs)


@pytest.fixture(autouse=True)
def map_reserve(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """No memory relief and no device reserve; returns the stand-in for the reserve class."""
    monkeypatch.setattr(xfer_retry, "relieve_device_memory", lambda policy: "relief=none")
    reserve_cls = create_autospec(xfer_retry.MapReserve)
    monkeypatch.setattr(xfer_retry, "MapReserve", reserve_cls)
    monkeypatch.setattr(xfer_retry, "_reserve", None)
    monkeypatch.setattr(xfer_retry, "_reserve_initialized", False)
    return reserve_cls


def _prepare(clock: _Clock, status: Mock, *, sleep=None, task_open=lambda: True, deadline=None):
    return xfer_retry.prepare_retry(
        _policy(),
        0,
        BACKEND,
        status,
        started_at=clock.now,
        task_open=task_open,
        context="unique_rid=1",
        sleep=sleep or (lambda s: setattr(clock, "now", clock.now + s)),
        clock=clock,
        deadline=deadline,
    )


# ---- deadline of the re-post (pure, no CUDA) ----


def test_reposts_within_the_deadline() -> None:
    clock = _Clock()
    status = _status(False)

    assert _prepare(clock, status, deadline=clock.now + 1.0)
    status.release.assert_called_once_with()


def test_slow_release_denies_the_late_repost() -> None:
    clock = _Clock()
    status = _status(False)
    status.release.side_effect = lambda: setattr(clock, "now", clock.now + 2.0) or True

    assert not _prepare(clock, status, deadline=clock.now + 1.0)


def test_slow_relief_denies_the_late_repost(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()

    def slow_relief(policy) -> str:
        clock.now += 2.0
        return "relief=slow"

    monkeypatch.setattr(xfer_retry, "relieve_device_memory", slow_relief)

    assert not _prepare(clock, _status(False), deadline=clock.now + 1.0)


def test_sleep_overshoot_denies_the_late_repost() -> None:
    clock = _Clock()

    def oversleep(seconds: float) -> None:
        clock.now += seconds + 5.0

    assert not _prepare(clock, _status(False), sleep=oversleep, deadline=clock.now + 1.0)


def test_slow_logger_cannot_cause_a_late_repost(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()

    def slow_warning(*args, **kwargs) -> None:
        clock.now += 2.0

    monkeypatch.setattr(xfer_retry.logger, "warning", slow_warning)
    checks = []
    real_clock = clock

    def recording_clock() -> float:
        checks.append(real_clock.now)
        return real_clock.now

    status = _status(False)
    denied = not xfer_retry.prepare_retry(
        _policy(),
        0,
        BACKEND,
        status,
        started_at=clock.now,
        task_open=lambda: True,
        context="unique_rid=1",
        sleep=lambda s: setattr(clock, "now", clock.now + s),
        clock=recording_clock,
        deadline=clock.now + 1.0,
    )

    assert denied
    # The last deadline read is after the slow log line, so it saw the delay.
    assert checks[-1] >= 102.0


def test_cancellation_during_backoff_denies_the_repost() -> None:
    clock = _Clock()
    state = {"open": True}

    def sleep_then_cancel(seconds: float) -> None:
        clock.now += seconds
        state["open"] = False

    assert not _prepare(
        clock,
        _status(False),
        sleep=sleep_then_cancel,
        task_open=lambda: state["open"],
        deadline=clock.now + 1.0,
    )


def test_deadline_is_clamped_inside_the_receivers_retention() -> None:
    policy = _policy(budget_ms=60_000)
    started_at = 100.0
    # Budget alone.
    assert xfer_retry.retry_deadline(policy, started_at) == pytest.approx(160.0)
    # A share of the receivers' transfer timeout, less the margin.
    clamped = xfer_retry.retry_deadline(policy, started_at, receiver_timeout_s=10.0)
    assert clamped == pytest.approx(
        started_at + xfer_retry.RECEIVER_TIMEOUT_SHARE * 10.0 - xfer_retry.DEADLINE_MARGIN_S
    )
    # The sender session's own deadline, less the margin.
    assert xfer_retry.retry_deadline(
        policy, started_at, receiver_timeout_s=10.0, session_deadline=102.0
    ) == pytest.approx(102.0 - xfer_retry.DEADLINE_MARGIN_S)


def test_spent_deadline_denies_before_releasing() -> None:
    clock = _Clock()
    status = _status(False)

    assert not _prepare(clock, status, deadline=clock.now)
    status.release.assert_not_called()


# ---- the sender's submission path (needs the full package) ----


def _sender(statuses: list, **policy):
    transfer_mod = pytest.importorskip("tensorrt_llm._torch.disaggregation.native.transfer")
    sender = object.__new__(transfer_mod.Sender)
    sender._shutdown = True  # No worker threads or transport were created by this fixture.
    sender._sessions_lock = threading.Lock()
    sender._enforce_physical_ownership = False
    sender._context_first_ownership = False
    sender._fabric = None
    sender._device_id = 0
    sender._agent = Mock(
        submit_transfer_requests=Mock(side_effect=statuses),
        check_remote_descs=Mock(return_value=True),
        bounce_enabled=False,
    )
    kwargs = dict(max_retries=3, backoff_ms=0, budget_ms=60_000, empty_cache=False)
    kwargs.update(policy)
    sender._xfer_retry_policy = xfer_retry.RetryPolicy(**kwargs)
    return sender, transfer_mod


def _task(transfer_mod, rid: int = 7):
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=rid))
    task._enforce_physical_ownership = False
    return task


def _request(transfer_mod) -> Mock:
    return Mock(op=transfer_mod.TransferOp.WRITE, remote_name="gen-peer")


def test_transient_backend_error_is_reposted_and_recovers(map_reserve: Mock) -> None:
    first, second = _status(False), _status(True)
    sender, mod = _sender([first, second])
    request = _request(mod)

    map_reserve.assert_not_called()
    assert sender._submit_transfer(_task(mod), 3, request) == (True, None)
    assert sender._agent.submit_transfer_requests.call_count == 2
    sender._agent.submit_transfer_requests.assert_called_with(request)
    first.release.assert_called_once_with()
    # The first recovered re-post allocates the map reserve.
    map_reserve.assert_called_once_with(0, xfer_retry.MAP_RESERVE_MB)


def test_transfer_without_retry_does_not_allocate_map_reserve(map_reserve: Mock) -> None:
    sender, mod = _sender([_status(True)])
    task = _task(mod)

    assert sender._submit_transfer(task, 3, _request(mod)) == (True, None)
    map_reserve.assert_not_called()
    assert task._native_inflight == 0


def test_map_reserve_is_created_once_and_released(map_reserve: Mock) -> None:
    xfer_retry.init_map_reserve(0)
    xfer_retry.init_map_reserve(0)
    map_reserve.assert_called_once_with(0, xfer_retry.MAP_RESERVE_MB)
    reserve = map_reserve.return_value

    xfer_retry.release_map_reserve()
    reserve.release_all.assert_called_once_with()
    assert xfer_retry._reserve is None
    xfer_retry.release_map_reserve()  # Nothing is held: a second release is a no-op.
    reserve.release_all.assert_called_once_with()


def test_persistent_backend_error_gives_up_after_max_retries() -> None:
    statuses = [_status(False) for _ in range(4)]
    sender, mod = _sender(statuses, max_retries=3)

    assert sender._submit_transfer(_task(mod), 3, _request(mod)) == (False, BACKEND)
    assert sender._agent.submit_transfer_requests.call_count == 4
    # The last failure is reported, not released for a fifth post.
    assert [s.release.call_count for s in statuses] == [1, 1, 1, 0]


@pytest.mark.parametrize(
    "detail",
    ["NIXL_ERR_REMOTE_DISCONNECT", "bounce: no GRANT/ACK progress within requestTimeoutMs"],
)
def test_final_statuses_are_not_retried(detail: str) -> None:
    failed = _status(False, detail=detail)
    sender, mod = _sender([failed, _status(True)])

    assert sender._submit_transfer(_task(mod), 3, _request(mod)) == (False, detail)
    assert sender._agent.submit_transfer_requests.call_count == 1
    failed.release.assert_not_called()


def test_unreleased_handle_is_not_reposted() -> None:
    sender, mod = _sender([_status(False, released=False), _status(True)])

    assert sender._submit_transfer(_task(mod), 3, _request(mod)) == (False, BACKEND)
    assert sender._agent.submit_transfer_requests.call_count == 1


def test_resolved_task_is_not_reposted() -> None:
    sender, mod = _sender([_status(False), _status(True)])
    task = _task(mod)
    task.fail(RuntimeError("cancelled by peer"))

    assert sender._submit_transfer(task, 3, _request(mod)) == (False, BACKEND)
    assert sender._agent.submit_transfer_requests.call_count == 1


def test_short_receiver_timeout_stops_retries() -> None:
    sender, mod = _sender([_status(False), _status(True)])
    # Half of 1 s less the 1 s margin leaves no window.
    sender._xfer_retry_receiver_timeout_s = 1.0

    assert sender._submit_transfer(_task(mod), 3, _request(mod)) == (False, BACKEND)
    assert sender._agent.submit_transfer_requests.call_count == 1
