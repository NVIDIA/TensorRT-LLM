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
"""Deterministic fault and interleaving tests of the KV fabric writer (no GPU needed).

The CUDA runtime is replaced by a recorder that tracks which streams still hold copies.
"""

import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.native import fabric_writer
from tensorrt_llm._torch.disaggregation.native import transfer as transfer_mod
from tensorrt_llm.disaggregated_params import DisaggregatedParams

pytestmark = pytest.mark.cpu_only

RUN_BASE, RUN_SIZE, LOCAL_BASE = 1 << 30, 1 << 26, 1 << 40


@pytest.fixture
def fw(monkeypatch):
    """The fabric_writer module, with its patched state and environment restored afterwards."""
    for name in ("cudart", "_fail_stop_hook"):
        monkeypatch.setattr(fabric_writer, name, getattr(fabric_writer, name))
    for k in [k for k in os.environ if k.startswith("TRTLLM_KV_FABRIC_WRITE")]:
        monkeypatch.delenv(k)
    return fabric_writer


class _Cuda:
    """Recorder standing in for cuda.bindings.runtime."""

    cudaMemcpySrcAccessOrder = SimpleNamespace(cudaMemcpySrcAccessOrderStream=1)
    cudaMemcpyFlags = SimpleNamespace(cudaMemcpyFlagPreferOverlapWithCompute=1)

    class cudaMemcpyAttributes:  # noqa: N801
        srcAccessOrder = 0
        flags = 0

    def __init__(self, fail_record=False, fail_stream_sync=False):
        self.fail_record = fail_record
        self.fail_stream_sync = fail_stream_sync
        self.pending = set()
        self.event_stream = {}
        self.copies = 0
        self.n = 0

    def cudaSetDevice(self, *_):  # noqa: N802
        return (0,)

    cudaFree = cudaSetDevice  # noqa: N815

    def cudaStreamCreateWithFlags(self, flags):  # noqa: N802
        self.n += 1
        return (0, f"handle{self.n}")

    cudaEventCreateWithFlags = cudaStreamCreateWithFlags  # noqa: N815

    def cudaMemcpyBatchAsync(self, dsts, srcs, sizes, count, attrs, idxs, nattrs, stream):  # noqa: N802
        assert isinstance(sizes, list) and len(dsts) == len(srcs) == len(sizes) == count
        self.copies += 1
        self.pending.add(stream)
        return (0,)

    def cudaEventRecord(self, event, stream):  # noqa: N802
        if self.fail_record:
            return (400,)
        self.event_stream[event] = stream
        return (0,)

    def cudaEventSynchronize(self, event):  # noqa: N802
        self.pending.discard(self.event_stream.get(event))
        return (0,)

    def cudaStreamSynchronize(self, stream):  # noqa: N802
        if self.fail_stream_sync:
            return (700,)
        self.pending.discard(stream)
        return (0,)


class _Agent:
    """The NIXL agent: records each fallback and whether a copy was still pending then."""

    def __init__(self, cuda):
        self.cuda = cuda
        self.fallbacks = []

    def submit_transfer_requests(self, request):
        self.fallbacks.append({"copy_still_pending": bool(self.cuda.pending)})
        return SimpleNamespace(
            wait=lambda *a: True, is_completed=lambda: True, last_status_str=lambda: "ok"
        )


class _Stopped(Exception):
    pass


def _meta():
    offsets = np.arange(4, dtype=np.int64) * (512 << 10)
    return SimpleNamespace(
        sizes=np.full(4, 256 << 10, dtype=np.int64),
        dst_ptrs=RUN_BASE + offsets,
        src_ptrs=(1 << 20) + offsets,
        dst_device_id=1,
        peer_name="p0",
    )


def _writer(fw, cuda, prepare=True):
    """A writer with one mapped peer "p0" (and one prepared request); returns (w, agent, peer, job)."""
    fw.cudart = cuda
    agent = _Agent(cuda)
    w = fw.FabricWriter(agent, 0, fw.FabricWriteConfig())
    # Peers are installed by hand; a joinable placeholder keeps the import thread from starting.
    w._importer = SimpleNamespace(join=lambda timeout=None: None)
    peer = fw._PeerMap("p0", "digest-old")
    peer.rstart, peer.rend, peer.lbase = (
        np.asarray([x], dtype=np.uint64) for x in (RUN_BASE, RUN_BASE + RUN_SIZE, LOCAL_BASE)
    )
    peer.ready = True
    peer.released_calls = []
    peer.release = lambda: peer.released_calls.append(1)
    w._peers["p0"] = peer
    job = w.prepare(_meta(), lambda: "nixl-request") if prepare else None
    assert job is not None or not prepare
    return w, agent, peer, job


def _install_stop_hook(fw):
    stops = []

    def hook(reason):
        stops.append(reason)
        raise _Stopped(reason)

    fw._fail_stop_hook = hook
    return stops


@pytest.mark.parametrize(
    "model_default, raw, expected",
    [(False, None, False), (True, None, True), (True, "0", False)],
    ids=["off", "model_opt_in", "variable_turns_off"],
)
def test_fabric_write_follows_the_model_unless_the_variable_is_set(
    fw, monkeypatch, model_default, raw, expected
):
    monkeypatch.setattr(fw, "_model_default", False)
    fw.set_model_default(model_default)
    if raw is not None:
        monkeypatch.setenv("TRTLLM_KV_FABRIC_WRITE", raw)
    assert fw.fabric_write_enabled() is expected


@pytest.mark.parametrize("drain_fails", [False, True], ids=["drained", "unquiesced"])
def test_event_record_failure(fw, drain_fails):
    """A failed event record: NIXL fallback only after the drain; a failed drain fail-stops."""
    cuda = _Cuda(fail_record=True, fail_stream_sync=drain_fails)
    w, agent, peer, job = _writer(fw, cuda)
    status = w.submit(job)
    assert job.done.wait(30), "fabric dispatcher did not complete the job"
    polled_before_wait = status.is_completed()
    ok = status.wait()
    stops = _install_stop_hook(fw)
    try:
        w.shutdown()
    except _Stopped:
        pass
    assert cuda.copies == 1
    if not drain_fails:
        assert len(agent.fallbacks) == 1, agent.fallbacks
        assert not agent.fallbacks[0]["copy_still_pending"], "fallback ran with the copy pending"
        assert ok and peer.inflight == 0, (ok, peer.inflight)
        return
    assert not agent.fallbacks, f"fallback admitted with an unproven copy: {agent.fallbacks}"
    assert not ok, "request reported success"
    assert peer.inflight == 1, "mapping unpinned with a copy possibly in flight"
    assert not polled_before_wait and not status.is_completed() and not status.wait()
    assert len(stops) == 1, "shutdown returned with an unquiesced write"


def test_prepare_retire_race_keeps_the_mapping_pinned(fw):
    """A re-registration and a retire sweep during prepare never release a mapping in use."""
    w, _, old, _ = _writer(fw, _Cuda(), prepare=False)
    translate = old.translate

    def racing_translate(dst, sizes):
        w.add_peer("p0", b"a-different-export")
        w._release_retired()
        return translate(dst, sizes)

    old.translate = racing_translate
    try:
        job = w.prepare(_meta(), lambda: "nixl-request")
        released_at_return = len(old.released_calls)
        if job is None:
            # Declining the request is safe as long as nothing stays pinned.
            assert old.inflight == 0
            return
        assert job.peer is old
        assert released_at_return == 0, "mapping released while a returned request still uses it"
        with w._lock:
            w._finish_locked(job)
        w._release_retired()
        assert len(old.released_calls) == 1, old.released_calls
    finally:
        # The re-registration started the writer's threads.
        w.shutdown()


def test_unmap_keeps_only_healthy_peers_dormant(fw):
    """A peer disabled by a copy error stays on NIXL instead of re-importing on its next write."""
    w, _, peer, _ = _writer(fw, _Cuda(), prepare=False)
    peer.blob = b"export"
    peer.disabled = "copy error: boom"
    w.unmap_peer("p0", "had a write fail")
    assert "p0" not in w._dormant and "p0" not in w._peers
    assert len(peer.released_calls) == 1

    w2, _, healthy, _ = _writer(fw, _Cuda(), prepare=False)
    healthy.blob = b"export"
    w2.unmap_peer("p0", "idle")
    assert w2._dormant["p0"] == (healthy.digest, b"export")


def test_retired_map_released_by_the_importer_is_reaped(fw):
    """A map the importer already released (retired while importing) leaves the retired list."""
    w, _, peer, _ = _writer(fw, _Cuda(), prepare=False)
    peer.ready = False
    peer.released = True
    w.remove_peer("p0")
    assert peer not in w._retired and "p0" not in w._peers


def test_remove_peer_releases_an_idle_mapping_and_its_export(fw):
    """A peer that leaves is unmapped at once when no job uses it, and is never re-imported."""
    w, _, peer, _ = _writer(fw, _Cuda(), prepare=False)
    peer.blob = b"export"
    w._dormant["p0"] = ("digest-old", b"export")
    w.remove_peer("p0")
    assert len(peer.released_calls) == 1
    assert "p0" not in w._peers and "p0" not in w._dormant and not w._retired
    w.remove_peer("p0")  # unknown names are a no-op
    assert len(peer.released_calls) == 1


class _GatedCuda(_Cuda):
    """Holds the first copy until the test releases it."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.entered = threading.Event()
        self.gate = threading.Event()

    def cudaMemcpyBatchAsync(self, *args):  # noqa: N802
        self.entered.set()
        assert self.gate.wait(30), "test never released the copy"
        return super().cudaMemcpyBatchAsync(*args)


class _BounceAgent:
    """Transfer agent of a bounce destination whose write fails without drain evidence."""

    bounce_enabled = True

    def __init__(self, error=None):
        self.error = error
        self.submitted = []
        self.status = SimpleNamespace(
            wait=lambda *a, **k: False,
            last_status_str=lambda: "ERROR",
            wait_for_bounce_scatter_drain=lambda timeout: False,
        )

    def check_remote_descs(self, name, descs):
        return True

    def submit_transfer_requests(self, request):
        self.submitted.append(request)
        if self.error is not None:
            raise self.error
        return self.status


def _sender(w, agent=None):
    sender = object.__new__(transfer_mod.Sender)
    sender._shutdown = True  # No worker threads or transport were created here.
    sender._sessions_lock = threading.Lock()
    sender._fabric = w
    sender._fabric_job_threads = set()
    sender._shutdown_requested = False
    sender._agent = agent
    return sender


def _session():
    return SimpleNamespace(
        lock=threading.Lock(),
        _closed=False,
        _routed_cancelled=False,
        has_failed=lambda: False,
        _kv_writing_peer_ranks=set(),
        _kv_settled_peer_ranks=set(),
    )


def _task():
    task = transfer_mod.KVSendTask(None, DisaggregatedParams(disagg_request_id=1), 0)
    task._enforce_physical_ownership = False
    return task


def _agent_request():
    return SimpleNamespace(op=transfer_mod.TransferOp.WRITE, remote_name="p0", dst_descs=None)


def test_fabric_write_holds_admission_until_its_copy_ends(fw):
    """A cancellation during a fabric copy sees the peer as writing and the task as in flight."""
    cuda = _GatedCuda()
    w, _, peer, job = _writer(fw, cuda)
    sender, session, task = _sender(w), _session(), _task()
    result = {}

    def run():
        result["value"] = sender._submit_transfer(task, 3, job, session=session)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert cuda.entered.wait(30), "fabric dispatcher never issued the copy"
        with session.lock:
            assert 3 in session._kv_writing_peer_ranks
        assert task._native_inflight == 1 and sender._fabric_job_threads
    finally:
        cuda.gate.set()
        worker.join(30)
    try:
        assert result["value"] == (True, None)
        assert task._native_inflight == 0 and not sender._fabric_job_threads
        assert peer.inflight == 0
        # The worker retires the admission once it reports the result.
        assert session._kv_writing_peer_ranks == {3}
    finally:
        w.shutdown()


@pytest.mark.parametrize("refusal", ["shutdown", "routed_cancel", "settled"])
def test_refused_fabric_write_never_issues_and_unpins(fw, refusal):
    """A fabric job refused at admission issues no copy and leaves nothing pinned or reserved."""
    cuda = _Cuda()
    w, _, peer, job = _writer(fw, cuda)
    sender, session, task = _sender(w), _session(), _task()
    if refusal == "shutdown":
        sender._shutdown_requested = True
    elif refusal == "routed_cancel":
        session._routed_cancelled = True
    else:
        session._kv_settled_peer_ranks.add(3)
    with pytest.raises(transfer_mod._TransferNotSubmittedError):
        sender._submit_transfer(task, 3, job, session=session)
    assert cuda.copies == 0 and peer.inflight == 0
    assert task._native_inflight == 0 and not sender._fabric_job_threads
    assert not session._kv_writing_peer_ranks


def test_fabric_retry_keeps_bounce_status_without_drain_proof(fw):
    """A failed fabric write retries through the sender's bounce settlement, which keeps the
    status of a NIXL failure whose receiver scatter is not proven drained."""
    cuda = _Cuda(fail_record=True)
    w, _, peer, _ = _writer(fw, cuda, prepare=False)
    job = w.prepare(_meta(), _agent_request)
    agent = _BounceAgent()
    sender, session, task = _sender(w, agent), _session(), _task()
    try:
        with pytest.raises(transfer_mod._DestinationDrainUnproven) as raised:
            sender._submit_transfer(task, 3, job, session=session)
        assert raised.value.status is agent.status
        assert len(agent.submitted) == 1 and job.fallback_started
        # The retry may still write: the peer stays admitted.
        assert session._kv_writing_peer_ranks == {3}
        assert task._native_inflight == 0 and peer.inflight == 0
    finally:
        w.shutdown()


@pytest.mark.parametrize("started", [False, True], ids=["before_retry", "after_retry_started"])
def test_fabric_retry_error_is_a_rejection_only_before_the_retry_starts(fw, started):
    """An error before the transfer-agent retry starts is a rejection; one after it is not."""
    cuda = _Cuda(fail_record=True)
    w, _, _, _ = _writer(fw, cuda, prepare=False)
    agent = _BounceAgent(error=RuntimeError("posted then failed"))
    agent.bounce_enabled = False

    def fallback():
        if not started:
            raise RuntimeError("could not build the retry")
        return _agent_request()

    job = w.prepare(_meta(), fallback)
    sender, session, task = _sender(w, agent), _session(), _task()
    try:
        with pytest.raises(RuntimeError) as raised:
            sender._submit_transfer(task, 3, job, session=session)
        rejected = isinstance(raised.value, transfer_mod._TransferNotSubmittedError)
        assert rejected is not started
        assert job.fallback_started is started
        # Only a rejection lets the peer be settled as never written.
        assert session._kv_writing_peer_ranks == ({3} if started else set())
        assert task._native_inflight == 0
    finally:
        w.shutdown()
