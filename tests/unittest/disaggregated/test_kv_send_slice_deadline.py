# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native KV sender's per-slice deadline (RuntimeHooks.kv_send_slice_deadline_s).

Off unless a model sets it; a slice still in flight past it is parked with its in-flight reservation held, settles
through the normal delivery once it ends, and releases the slices of its stream queued behind it in order.
Device-free: the Sender is built without its constructor and given only the state the code under test reads.
"""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.native import transfer

pytestmark = pytest.mark.cpu_only


class _Status:
    """A transfer status that stays in progress until ``finish`` is called."""

    def __init__(self, finish_ok: bool = True) -> None:
        self.in_progress = True
        self._ok = finish_ok
        self._done = False

    def finish(self) -> None:
        self._done = True

    def wait(self, timeout_ms=None) -> bool:
        self.in_progress = not self._done
        return self._done and self._ok

    def last_status_str(self) -> str:
        return "failed"


def _sender(deadline_ms):
    sender = object.__new__(transfer.Sender)
    sender._slice_deadline_ms = deadline_ms
    sender._thread_local = threading.local()
    sender._thread_local.worker_idx = 0
    sender._parked_sends = [[]]
    sender._parked_blocked = [{}]
    sender._agent = SimpleNamespace(bounce_enabled=False)
    return sender


def _task():
    return SimpleNamespace(lock=threading.Lock(), _native_inflight=1)


def _record(status, rid=5, peer=1, slice_id=0):
    expired = transfer._TransferDeadlineExpired(status, transfer.TransferOp.WRITE, 0.0)
    expired.cleanup = Mock()
    write_meta = SimpleNamespace(unique_rid=rid, peer_rank=peer, slice_id=slice_id, task=Mock())
    return transfer._ParkedKvSend(
        write_meta=write_meta,
        session=Mock(),
        task=_task(),
        timer=None,
        request=None,
        owned=False,
        requires_drain=False,
        settles_unsubmitted=False,
        submitted=[True],
        expired=expired,
    )


def test_parking_is_off_by_default_and_capped_per_worker(monkeypatch):
    monkeypatch.setattr(transfer, "_model_send_slice_deadline_s", None)
    transfer.set_model_send_slice_deadline(0)
    assert transfer._model_send_slice_deadline_s is None
    assert not _sender(None)._can_park()
    sender = _sender(30_000)
    assert sender._can_park()
    sender._parked_sends[0] = [object()] * transfer._SEND_PARK_MAX
    assert not sender._can_park()


def test_a_parked_slice_settles_once_it_ends_and_releases_its_stream_in_order():
    sender = _sender(30_000)
    settled, dispatched = [], []
    sender._settle_kv_submission = lambda *args: settled.append(args[-1])
    sender._dispatch_write_meta = dispatched.append
    status = _Status()
    rec = _record(status)
    sender._park_kv_send(rec)
    queued = [SimpleNamespace(name="next0"), SimpleNamespace(name="next1")]
    sender._parked_blocked[0][(5, 1)].extend(queued)

    sender._poll_parked_kv_sends(0)
    assert settled == [] and dispatched == [] and rec.task._native_inflight == 1

    status.finish()
    sender._poll_parked_kv_sends(0)
    assert settled == [(True, None)]
    assert rec.task._native_inflight == 0
    rec.expired.cleanup.close.assert_called_once()
    assert dispatched == queued
    assert sender._parked_sends[0] == [] and sender._parked_blocked[0] == {}


def test_a_parked_slice_that_fails_settles_as_a_failure():
    sender = _sender(30_000)
    settled = []
    sender._settle_kv_submission = lambda *args: settled.append(args[-1])
    status = _Status(finish_ok=False)
    rec = _record(status)
    sender._park_kv_send(rec)
    status.finish()

    sender._poll_parked_kv_sends(0)

    assert settled == [(False, "failed")]
    assert rec.task._native_inflight == 0
