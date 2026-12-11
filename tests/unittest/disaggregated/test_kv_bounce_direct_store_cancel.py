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
"""Destination page lifetime under direct store (TRTLLM_KV_BOUNCE_DIRECT_STORE).

With direct store a context sender stores KV fragments straight into the generation worker's cache
pages. A failed or cancelled receive must therefore keep its pages until no store into them can
still run or start: until every published writer has reported, or every sender has answered the
cancellation with DIRECT_STORE_FENCED, or the fence deadline has passed.
"""

import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

try:
    import tensorrt_llm._torch.disaggregation.native.transfer as transfer_mod
    from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus
    from tensorrt_llm._torch.disaggregation.native.transfer import (
        KVRecvTask,
        MessageType,
        RxSession,
        Sender,
        TaskStatus,
    )
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm.llmapi import DisaggregatedParams

    _IMPORT_ERROR = None
except ImportError as e:  # pragma: no cover - environment without the bindings
    _IMPORT_ERROR = e

needs_imports = pytest.mark.skipif(_IMPORT_ERROR is not None, reason=f"{_IMPORT_ERROR}")

_ENV = "TRTLLM_KV_BOUNCE_DIRECT_STORE"


# ---------------------------------------------------------------------------
# receiver-side gate (no GPU)
# ---------------------------------------------------------------------------


class _FakeReceiver:
    def __init__(self):
        self.cancels = []

    def send_cancel_to_senders(self, unique_rid, sender_endpoints):
        self.cancels.append(set(sender_endpoints))
        return set(sender_endpoints)


def _task(slice_id, expected):
    task = KVRecvTask(7, None, slice_id, DisaggregatedParams(disagg_request_id=7), None)
    task.expected_transfers = expected
    return task


def _rx(direct_store=True, tasks=(), endpoints=("ctx0", "ctx1")):
    """A receive session with only the state the direct-store gate reads."""
    rx = object.__new__(RxSession)
    rx._base_args = SimpleNamespace(params=DisaggregatedParams(disagg_request_id=7))
    rx._retirement = None
    rx._exception = None
    rx._terminal_status = None
    rx._need_aux = False
    rx._aux_status = TaskStatus.INIT
    rx._enforce_physical_ownership = False
    rx._kv_tasks = list(tasks)
    rx._sender_endpoints = set(endpoints)
    rx._cancelled_sender_endpoints = set()
    rx._cancel_notification_started = False
    rx._publication_lock = threading.Lock()
    rx.lock = threading.Lock()
    rx._receiver = _FakeReceiver()
    rx._direct_store = direct_store
    rx._ds_lock = threading.Lock()
    rx._ds_published_slices = set()
    rx._ds_fence_asked = set()
    rx._ds_fenced = set()
    rx._ds_fence_deadline = None
    rx._ds_deadline_logged = False
    return rx


def _publish(rx, slice_id):
    rx._kv_tasks[slice_id].status = TaskStatus.TRANSFERRING
    rx._ds_published_slices.add(slice_id)


@needs_imports
def test_cancel_with_a_store_in_flight_keeps_the_pages():
    rx = _rx(tasks=[_task(0, 2)])
    _publish(rx, 0)
    assert not rx.direct_store_release_pending()  # not failed: completion needs every report
    rx._terminal_status = SessionStatus.CANCELLED
    assert rx.direct_store_release_pending()
    assert KvCacheTransceiverV2._ownership_blocks_retirement(rx)
    assert rx.has_transferring_tasks()


@needs_imports
def test_one_writer_failing_keeps_the_pages_for_its_siblings():
    """A writer's FAILED ends the piece while a sibling may still be storing into it."""
    task = _task(0, 2)
    rx = _rx(tasks=[task])
    _publish(rx, 0)
    task.note_writer_report(0, False)
    task.status = TaskStatus.ERROR
    rx._terminal_status = SessionStatus.ERROR
    # Without direct store the piece no longer counts as being written ...
    rx._direct_store = False
    assert rx.resources_drained()
    # ... with it the sibling's report or fence is still owed.
    rx._direct_store = True
    assert not rx.resources_drained()
    assert KvCacheTransceiverV2._ownership_blocks_retirement(rx)
    task.note_writer_report(1, True)
    assert rx.resources_drained()
    assert not KvCacheTransceiverV2._ownership_blocks_retirement(rx)


@needs_imports
def test_every_sender_fencing_releases_the_pages():
    task = _task(0, 2)
    rx = _rx(tasks=[task])
    _publish(rx, 0)
    rx._terminal_status = SessionStatus.CANCELLED
    rx.notify_cancel()
    assert rx._receiver.cancels == [{"ctx0", "ctx1"}]
    rx.note_direct_store_fenced("ctx0")
    assert rx.direct_store_release_pending()
    rx.note_direct_store_fenced("ctx1")
    assert not rx.direct_store_release_pending()
    assert not KvCacheTransceiverV2._ownership_blocks_retirement(rx)
    # the writers never reported, so a cancel_request() keeps waiting on the task status as before
    assert rx.has_transferring_tasks()


@needs_imports
def test_cancel_asks_each_sender_once_and_later_ones_too():
    rx = _rx(tasks=[_task(0, 2)], endpoints=("ctx0",))
    _publish(rx, 0)
    rx._terminal_status = SessionStatus.CANCELLED
    rx.notify_cancel()
    rx.notify_cancel()
    assert rx._receiver.cancels == [{"ctx0"}]
    first_deadline = rx._ds_fence_deadline
    assert first_deadline is not None
    rx._sender_endpoints.add("ctx1")  # published after the first cancellation
    rx.notify_cancel()
    assert rx._receiver.cancels == [{"ctx0"}, {"ctx1"}]
    assert rx._ds_fence_deadline == first_deadline


@needs_imports
def test_unpublished_piece_and_reported_piece_hold_nothing():
    rx = _rx(tasks=[_task(0, 2), _task(1, 1)])
    rx._terminal_status = SessionStatus.CANCELLED
    assert not rx.direct_store_release_pending()  # nothing published
    _publish(rx, 1)
    rx._kv_tasks[1].note_writer_report(0, False)
    assert not rx.direct_store_release_pending()  # its one writer has reported


@needs_imports
def test_fence_deadline_releases_with_an_error(monkeypatch):
    rx = _rx(tasks=[_task(0, 1)])
    _publish(rx, 0)
    rx._terminal_status = SessionStatus.CANCELLED
    rx.notify_cancel()
    assert rx.direct_store_release_pending()
    rx._ds_fence_deadline = time.monotonic() - 1.0
    assert not rx.direct_store_release_pending()
    assert rx._ds_deadline_logged


@needs_imports
def test_knob_off_keeps_the_previous_behaviour():
    rx = _rx(direct_store=False, tasks=[_task(0, 2)])
    _publish(rx, 0)
    rx._terminal_status = SessionStatus.CANCELLED
    assert not rx.direct_store_release_pending()
    assert not KvCacheTransceiverV2._ownership_blocks_retirement(rx)
    rx.notify_cancel()
    rx.notify_cancel()
    assert len(rx._receiver.cancels) == 2  # no dedupe, no fence bookkeeping
    assert rx._ds_fence_deadline is None


# ---------------------------------------------------------------------------
# sender side: the fence rides the store queue (no GPU)
# ---------------------------------------------------------------------------


class _Registrar:
    def get_peer_rank_info(self, instance_name, instance_rank):
        return SimpleNamespace(self_endpoint=f"tcp://{instance_name}:{instance_rank}")


def _sender(direct_store=True, num_threads=4):
    sender = object.__new__(Sender)
    sender._sessions_lock = threading.Lock()
    sender._sessions = {}
    sender._pre_cancelled_rids = {}
    sender._enforce_physical_ownership = False
    sender._direct_store = object() if direct_store else None
    sender._registrar = _Registrar()
    sender._num_threads = num_threads
    sender._send_task_queues = [queue.Queue() for _ in range(num_threads)]
    sender._shutdown_requested = False
    return sender


@needs_imports
@pytest.mark.parametrize("rid, rank", [(11, 0), (12, 3), (2**40 + 5, 1)])
def test_cancel_queues_the_fence_behind_the_same_peer_stores(rid, rank):
    sender = _sender()
    store = SimpleNamespace(unique_rid=rid, peer_rank=rank)
    sender._enqueue(store)
    message = [MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", str(rank).encode()]
    sender._handle_cancel_session(message)
    # parked for a session not built yet, so a later store finds it cancelled
    assert sender._pre_cancelled_rids[rid] is True
    idx = hash((rid, rank)) % sender._num_threads
    q = sender._send_task_queues[idx]
    assert q.get_nowait() is store
    fence = q.get_nowait()
    assert isinstance(fence, transfer_mod._DirectStoreFence)
    assert (fence.unique_rid, fence.peer_rank, fence.endpoint) == (rid, rank, f"tcp://gen:{rank}")
    assert all(other.empty() for other in sender._send_task_queues)


@needs_imports
def test_cancel_without_direct_store_queues_no_fence():
    sender = _sender(direct_store=False)
    sender._handle_cancel_session([MessageType.CANCEL_SESSION, b"5", b"gen", b"0"])
    assert all(q.empty() for q in sender._send_task_queues)
    sender = _sender()
    sender._handle_cancel_session([MessageType.CANCEL_SESSION, b"5"])  # no rank named
    assert all(q.empty() for q in sender._send_task_queues)


# ---------------------------------------------------------------------------
# GPU: a fault after the copy launched drains the stream before it is reported
# ---------------------------------------------------------------------------


def _torch_gpu():
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    if _IMPORT_ERROR is not None or not torch.cuda.is_available():
        return None
    return torch


@pytest.mark.skipif(_torch_gpu() is None, reason="needs a GPU")
def test_store_fault_after_launch_drains_the_stream(monkeypatch):
    torch = _torch_gpu()
    from cuda.bindings import runtime as cudart

    from tensorrt_llm._torch.disaggregation.native.bounce import direct_store as ds
    from tensorrt_llm._torch.disaggregation.native.bounce import gather_scatter as gs

    writer = ds.DirectStoreWriter(torch.cuda.current_device(), 4)

    class _Pools:
        def translate(self, dst_ptrs, sizes):
            return np.asarray(dst_ptrs, dtype=np.int64)

    writer._peers["gen0"] = _Pools()
    seen = {}

    def launch_then_fail(dst, src, sizes, stream, *, num_programs):
        with torch.cuda.stream(torch.cuda.ExternalStream(int(stream))):
            torch.cuda._sleep(200_000_000)  # long enough to be still running when we raise
        seen["stream"] = stream
        raise RuntimeError("fault after launch")

    monkeypatch.setattr(gs, "copy_fragments_capped", launch_then_fail)
    buf = torch.zeros(64, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="fault after launch"):
        writer.store(
            "gen0",
            lambda: None,
            np.array([buf.data_ptr()]),
            np.array([buf.data_ptr()]),
            np.array([16]),
        )
    (err,) = cudart.cudaStreamQuery(seen["stream"])
    assert err == cudart.cudaError_t.cudaSuccess


# ---------------------------------------------------------------------------
# GPU: cancel while a direct store is in flight, through real transfer workers
# ---------------------------------------------------------------------------


@pytest.mark.skipif(_torch_gpu() is None, reason="needs a GPU")
@pytest.mark.timeout(300)
def test_cancel_during_direct_store_keeps_pages_until_the_store_is_fenced(monkeypatch):
    """The generation side cancels while the context writer's copy into its pages is in flight.

    The receive must not be retirable (its pages must not be released) until the copy has landed
    and the context sender fenced the request; afterwards it must be, without any writer report.
    """
    torch = _torch_gpu()
    import test_kv_transfer as tkt
    from cuda.bindings import runtime as cudart

    from tensorrt_llm._torch.disaggregation.base import CacheKind, Chunk, TokenRange
    from tensorrt_llm._torch.disaggregation.native.bounce import gather_scatter as gs
    from tensorrt_llm._utils import CUASSERT

    monkeypatch.setenv(_ENV, "1")
    monkeypatch.setattr(transfer_mod, "KV_TRANSFER_NUM_THREADS", 2)

    started, proceed = threading.Event(), threading.Event()
    landed_at = []
    real_copy = gs.copy_fragments_capped

    def gated_copy(dst, src, sizes, stream, *, num_programs):
        started.set()
        assert proceed.wait(120), "the test never released the copy"
        real_copy(dst, src, sizes, stream, num_programs=num_programs)
        CUASSERT(cudart.cudaStreamSynchronize(stream))
        landed_at.append(time.monotonic())

    monkeypatch.setattr(gs, "copy_fragments_capped", gated_copy)

    setup = tkt.create_transfer_worker_setup(
        ctx_tp=1,
        ctx_pp=1,
        ctx_enable_dp=False,
        gen_tp=1,
        gen_pp=1,
        gen_enable_dp=False,
        use_v2=True,
    )
    ctx_worker = setup["ctx_transfer_workers"][0]
    gen_worker = setup["gen_transfer_workers"][0]
    request_len = 64
    info = None
    try:
        info = tkt._setup_chunked_request(setup, 300, 301, request_len)
        ctx_ids, gen_ids = info["ctx_block_ids"][0], info["gen_block_ids"][0]

        def chunk(ids):
            return Chunk(
                block_ids_per_layer_groups=ids,
                kind_per_layer_group=[CacheKind.PAGED] * len(ids),
                token_range=TokenRange(start=0, end=request_len),
                is_last=True,
            )

        rx = gen_worker.create_rx_session(info["gen_request"])
        rx.receive(chunk(gen_ids))
        tx = ctx_worker.create_tx_session(info["ctx_request"])
        tx.send(chunk(ctx_ids))
        if not started.wait(120):
            pytest.fail(
                "direct store did not engage (the copy was never reached): "
                f"peers={ctx_worker._sender._direct_store._peers}"
            )

        # The writer passed its status check and its copy is in flight; the generation side gives up.
        rx.cancel()
        assert rx.status == SessionStatus.CANCELLED
        held_since = time.monotonic()
        time.sleep(1.0)  # the cancellation reaches the context sender well within this
        assert tx.has_failed()
        # The pages a store is still writing must not be retirable.
        assert KvCacheTransceiverV2._ownership_blocks_retirement(rx)
        assert rx.has_transferring_tasks()
        assert rx.direct_store_release_pending()
        assert not landed_at

        proceed.set()
        released_at = None
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if not KvCacheTransceiverV2._ownership_blocks_retirement(rx):
                released_at = time.monotonic()
                break
            time.sleep(0.005)
        assert released_at is not None, "the receive never became retirable"
        assert landed_at, "released before the copy finished"
        assert landed_at[0] <= released_at
        assert released_at - held_since < transfer_mod._DIRECT_STORE_FENCE_TIMEOUT_S
        # Released on evidence: the writer's report (sent after its copy) or the sender's fence.
        assert rx._ds_fenced or not rx._kv_tasks[0].reports_outstanding
        # The fence itself arrives too, behind the store on the same sender worker.
        deadline = time.monotonic() + 30
        while rx._ds_fenced != set(rx._sender_endpoints) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert rx._ds_fenced == set(rx._sender_endpoints), "the sender never fenced the request"

        # The bytes that landed are the context bytes: the copy finished before the release.
        torch.cuda.synchronize()
        for lg_id in range(len(ctx_ids)):
            ctx_data = tkt.get_block_data(
                setup["ctx_kv_cache_managers"][0],
                ctx_ids[lg_id],
                lg_id,
                True,
                info["ctx_request"].py_request_id,
            )
            gen_data = tkt.get_block_data(
                setup["gen_kv_cache_managers"][0],
                gen_ids[lg_id],
                lg_id,
                True,
                info["gen_request"].py_request_id,
            )
            assert ctx_data.equal(gen_data)
        rx.close()
        tx.wait_complete()
        tx.close()
    finally:
        proceed.set()
        if info is not None:
            torch.cuda.current_stream().synchronize()
            for kv in info["ctx_kv_caches"] + info["gen_kv_caches"]:
                kv.close()
        ctx_worker.shutdown()
        gen_worker.shutdown()


@pytest.mark.skipif(_torch_gpu() is None, reason="needs a GPU")
@pytest.mark.timeout(300)
def test_direct_store_transfer_through_workers_is_bitwise(monkeypatch):
    """The completing path is unchanged: a direct-store transfer lands the context bytes."""
    torch = _torch_gpu()
    import test_kv_transfer as tkt

    monkeypatch.setenv(_ENV, "1")
    monkeypatch.setattr(transfer_mod, "KV_TRANSFER_NUM_THREADS", 2)
    setup = tkt.create_transfer_worker_setup(
        ctx_tp=1,
        ctx_pp=1,
        ctx_enable_dp=False,
        gen_tp=1,
        gen_pp=1,
        gen_enable_dp=False,
        use_v2=True,
    )
    try:
        tkt.add_and_verify_request(setup, 400, 401, 64, send_first=True)
        peers = setup["ctx_transfer_workers"][0]._sender._direct_store._peers
        assert peers and all(p is not None for p in peers.values()), peers
    finally:
        torch.cuda.synchronize()
        for worker in setup["ctx_transfer_workers"] + setup["gen_transfer_workers"]:
            worker.shutdown()
