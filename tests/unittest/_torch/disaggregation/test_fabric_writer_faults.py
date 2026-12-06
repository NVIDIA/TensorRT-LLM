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
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.native import fabric_writer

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
