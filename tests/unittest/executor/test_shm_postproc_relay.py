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
"""CPU-only unit tests for POSIX SHM relay, RequestMetaTable, and direct per-ADP PostprocWorker."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import pickle
import signal
import sys
import threading
import time
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import pytest
import zmq

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker, pack_postproc_buckets
from tensorrt_llm.executor.ipc import ZeroMqQueue
from tensorrt_llm.executor.postproc_worker import (
    PackedPostprocBucket,
    PackedPostprocDelivery,
    PostprocWorker,
)
from tensorrt_llm.executor.request import PostprocArgs, PostprocParams
from tensorrt_llm.executor.result import CompletionOutput
from tensorrt_llm.executor.shm_postproc_relay import ShmPostprocRelay, load_r0_nogil
from tensorrt_llm.executor.shm_postproc_relay_child import encode_packed_no_fp_list
from tensorrt_llm.executor.utils import ErrorResponse, namespace_client_id
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _shm_path(shm_name: str) -> Path:
    return Path("/dev/shm") / shm_name.lstrip("/")


def _plain_response(client_id: int, is_final: bool = False) -> LlmResponse:
    py_res = SimpleNamespace(
        context_logits=None,
        context_prompt_logprob_rows=None,
        generation_logits=None,
        log_probs=None,
        additional_context_outputs=None,
        additional_generation_outputs=None,
        encoder_output=None,
        mm_embedding_handles=None,
        mrope_position_ids_handle=None,
        mrope_position_deltas_handle=None,
    )
    res = LlmResult(b"tok", py_res, is_final=is_final)
    res.return_perf_metrics = False
    return LlmResponse(request_id=client_id + 100, result=res, client_id=client_id)


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM ring is Linux-only")
def test_shm_ring_wrap_and_abnormal_gc_unlink():
    """Verify ring wrap-around with >cap/2 payloads and automatic /dev/shm unlink on GC."""
    ext = load_r0_nogil()
    assert ext is not None, "bindings.internal.r0_nogil must be compiled into main bindings"

    cap = 1024 * 1024  # 1 MiB minimum
    shm_name = f"/trtllm_test_wrap_{os.getpid()}_{int(time.time() * 1000)}"
    writer = ext.ShmRingWriter(shm_name, cap)
    assert _shm_path(shm_name).exists()
    reader = ext.ShmRingReader(shm_name)
    writer.unlink_shm()
    assert not _shm_path(shm_name).exists()

    # Push >cap/2 payloads across multiple wraps to verify two-step wrap never deadlocks.
    large = b"A" * (600 * 1024)
    received: list[tuple[int, int, bytes, bytes | None]] = []

    def _drain() -> None:
        while len(received) < 5:
            recs = reader.pop_batch(8, 200)
            received.extend(recs)

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    for wid in range(5):
        assert writer.push_frame(wid, 0, large, None, 2000) is True
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert [(r[0], len(r[2])) for r in received] == [(w, len(large)) for w in range(5)]

    reader.close()
    assert writer.is_reader_closed() is True
    # Subsequent push must fail promptly rather than hang when reader is closed.
    assert writer.push_frame(0, 0, b"x", None, 200) is False
    writer.close(True)

    # Abnormal drop (without calling close()) must unlink /dev/shm on GC.
    gc_name = f"/trtllm_test_gc_{os.getpid()}_{int(time.time() * 1000)}"
    orphan_writer = ext.ShmRingWriter(gc_name, cap)
    assert _shm_path(gc_name).exists()
    del orphan_writer
    gc.collect()
    assert not _shm_path(gc_name).exists()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_shm_postproc_relay_e2e_and_sigkill_cleanup():
    """Verify end-to-end SHM relay delivery, immediate /dev/shm unlink, and SIGKILL recovery."""
    chunks = [b"small", b"L" * 300]
    decoded = pickle.loads(encode_packed_no_fp_list(chunks))
    assert len(decoded) == 2
    assert all(type(x) is PackedPostprocDelivery and x.first_params is None for x in decoded)
    assert [x.raw_rsps for x in decoded] == chunks

    relay = ShmPostprocRelay(num_workers=2, capacity_mb=4)
    try:
        # Immediately unlinked after child attach: zero orphan /dev/shm files during runtime.
        assert not _shm_path(relay.shm_name).exists()
        assert relay.child_pid is not None

        clients = [
            ZeroMqQueue(address=q.address, is_server=False, name=f"test_ppw_rx_{i}")
            for i, q in enumerate(relay.proxy_queues)
        ]
        try:
            for c in clients:
                c.setup_lazily()
            relay.send_packed_batch([(0, b"p0"), (0, b"p1"), (1, b"p2")])
            relay.send_packed(0, b"with_fp", [(0, ("sp", None, None, True))])
            relay.send_generic(1, "hello")
            relay.proxy_queues[0].put(None)
            relay.proxy_queues[1].put(None)

            got0: list[object] = []
            while True:
                msg = clients[0].get(timeout=5.0)
                got0.extend(msg if isinstance(msg, list) else [msg])
                if None in got0:
                    break

            got1: list[object] = []
            while True:
                msg = clients[1].get(timeout=5.0)
                got1.extend(msg if isinstance(msg, list) else [msg])
                if None in got1:
                    break

            assert [type(x) for x in got0] == [
                PackedPostprocDelivery,
                PackedPostprocDelivery,
                PackedPostprocDelivery,
                type(None),
            ]
            d0, d1, d2 = got0[0], got0[1], got0[2]
            assert (
                isinstance(d0, PackedPostprocDelivery)
                and d0.raw_rsps == b"p0"
                and d0.first_params is None
            )
            assert (
                isinstance(d1, PackedPostprocDelivery)
                and d1.raw_rsps == b"p1"
                and d1.first_params is None
            )
            assert isinstance(d2, PackedPostprocDelivery) and d2.raw_rsps == b"with_fp"
            assert d2.first_params == [(0, ("sp", None, None, True))]
            assert isinstance(got1[0], PackedPostprocDelivery) and got1[0].raw_rsps == b"p2"
            assert got1[1] == "hello" and got1[2] is None
        finally:
            for c in clients:
                c.close()
    finally:
        relay.close()

    # Abnormal child death (SIGKILL): parent detects dead child without hanging and leaves no /dev/shm leak.
    relay2 = ShmPostprocRelay(num_workers=1, capacity_mb=4)
    pid2 = relay2.child_pid
    assert pid2 is not None
    assert not _shm_path(relay2.shm_name).exists()
    os.kill(pid2, signal.SIGKILL)
    proc2 = relay2._proc
    assert proc2 is not None
    deadline = time.monotonic() + 5.0
    while proc2.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        relay2.send_generic(0, "should-fail")
    relay2.close()
    assert not _shm_path(relay2.shm_name).exists()


def test_request_meta_table_and_packed_bucket_passthrough():
    """Verify RequestMetaTable duplicate-cid handling, rollback, and Rank-0 bucket passthrough."""
    ext = load_r0_nogil()
    assert ext is not None
    tbl = ext.RequestMetaTable()
    tbl.register_cid(10, True, False)
    tbl.register_cid(11, True, True)
    tbl.register_cid(12, False, False)

    # Duplicate cid 10 in one bucket emits first_params only once, and final erases it.
    ok, fidx, fin = tbl.scan_packed_meta([(10, False), (10, True), (11, False)])
    assert (ok, fidx, fin) == (True, [0], [10])
    assert tbl.size() == 2

    # Failing scan (cid 12 not passthrough-ok) must roll back tentative transmitted marks.
    tbl.register_cid(13, True, False)
    ok2, fidx2, fin2 = tbl.scan_packed_meta([(13, False), (12, False)])
    assert (ok2, fidx2, fin2) == (False, [], [])
    ok3, fidx3, fin3 = tbl.scan_packed_meta([(13, True)])
    assert (ok3, fidx3, fin3) == (True, [0], [13])

    # End-to-end pack_postproc_buckets -> AwaitResponseHelper.handle_for_ipc_batched.
    r1 = _plain_response(2, is_final=False)
    r2 = _plain_response(4, is_final=True)
    packed_pairs = pack_postproc_buckets([(102, r1), (104, r2)], num_postprocess_workers=2)
    assert len(packed_pairs) == 1
    _, bucket = packed_pairs[0]
    assert type(bucket) is PackedPostprocBucket and bucket.wid == 0

    sent: list[list[object]] = [[], []]
    meta_table = ext.RequestMetaTable()
    meta_table.register_cid(2, True, False)
    meta_table.register_cid(4, True, True)
    res2 = SimpleNamespace(
        sampling_params=SamplingParams(),
        postproc_params=None,
        disaggregated_params=None,
        _streaming=True,
        _params_transmitted=False,
        _logprob_params=None,
    )
    res4 = SimpleNamespace(
        sampling_params=SamplingParams(),
        postproc_params=None,
        disaggregated_params=None,
        _streaming=True,
        _params_transmitted=True,
        _logprob_params=None,
    )
    worker = SimpleNamespace(
        enable_postprocess_parallel=True,
        postproc_config=SimpleNamespace(num_postprocess_workers=2),
        postproc_queues=[SimpleNamespace(put=sent[i].append) for i in range(2)],
        frontend_result_queues=None,
        result_queue=None,
        _refused_client_ids=set(),
        _request_meta_table=meta_table,
        _has_background_error=lambda: False,
        _results={2: res2, 4: res4},
        _client_id_to_request_id={2: 102, 4: 104},
        _results_lock=RLock(),
    )
    worker._pop_result = BaseWorker._pop_result.__get__(worker, SimpleNamespace)

    AwaitResponseHelper(worker).handle_for_ipc_batched([bucket])
    assert len(sent[0]) == 1 and len(sent[1]) == 0
    delivery = sent[0][0][0]
    assert type(delivery) is PackedPostprocDelivery
    assert delivery.first_params is not None and len(delivery.first_params) == 1
    assert delivery.first_params[0][0] == 0
    assert res2._params_transmitted is True
    # Final cid 4 must be removed from both _results and _client_id_to_request_id.
    assert 4 not in worker._results
    assert 4 not in worker._client_id_to_request_id
    assert 2 in worker._results


def test_direct_per_adp_postproc_push_and_reg_fp_ordering(tmp_path: Path):
    """Verify REG_FP pre-registration, out-of-order buffering, proxy stripping, and PyExecutor direct push."""

    class _AsyncPipe:
        def __init__(self, items: list[object]) -> None:
            self._q: asyncio.Queue[object] = asyncio.Queue()
            for item in items:
                self._q.put_nowait(item)
            self.socket = None

        async def get_async(self) -> object:
            return await self._q.get()

        def put_nowait(self, item: object) -> None:
            self._q.put_nowait(item)

    class _Hook:
        def __init__(self) -> None:
            self.ended: list[tuple[int, str]] = []

        def on_request_end(self, req_id: int, reason: str) -> None:
            self.ended.append((req_id, reason))

    class _Record:
        def __init__(self, inp: PostprocWorker.Input, _tok: object) -> None:
            self.id = inp.rsp.client_id
            self.outputs = [CompletionOutput(index=0, text="ok")]
            self._done = False
            self._aborted = False
            self.postproc_params = inp.postproc_params
            self.metrics_dict = None
            self._disaggregated_params = inp.disaggregated_params

        def _handle_response(self, _rsp: object) -> None:
            pass

    async def _run_direct_loop() -> tuple[list[object], _Hook]:
        hook = _Hook()
        worker = object.__new__(PostprocWorker)
        worker._records = {}
        worker._post_processor_hook = hook
        worker._record_creator = _Record
        worker._tokenizer = None
        worker._to_stop = asyncio.Event()
        worker._pre_reg_fp = {}
        worker._pending_direct = {}
        worker._fp_sp_table = {}

        # Send direct response for cid=7 BEFORE its REG_FP arrives, then REG_FP, then ErrorResponse for cid=7.
        rsp7 = _plain_response(7, is_final=False)
        blob7 = pickle.dumps([rsp7], protocol=pickle.HIGHEST_PROTOCOL)
        direct_pipe = _AsyncPipe([])
        meta_pipe = _AsyncPipe([])
        pull_pipe = _AsyncPipe([])
        worker._direct_pull_pipe = direct_pipe  # type: ignore[assignment]
        worker._meta_pull_pipe = meta_pipe  # type: ignore[assignment]
        worker._pull_pipe = pull_pipe  # type: ignore[assignment]

        async def _feed() -> None:
            direct_pipe.put_nowait([PackedPostprocDelivery(blob7, None)])
            await asyncio.sleep(0.02)
            meta_pipe.put_nowait(("REG_FP", 7, SamplingParams(), None, ("GD", [42], 1, 2), True))
            await asyncio.sleep(0.02)
            direct_pipe.put_nowait([ErrorResponse(7, "boom", 107)])
            await asyncio.sleep(0.02)
            pull_pipe.put_nowait([None])

        feeder = asyncio.create_task(_feed())
        outputs: list[object] = []
        async for batch in worker._mainloop():
            if batch is not None:
                outputs.extend(batch)
        await feeder
        return outputs, hook

    outputs, hook = asyncio.run(_run_direct_loop())
    assert len(outputs) == 2
    assert isinstance(outputs[0], PostprocWorker.Output) and outputs[0].client_id == 7
    assert isinstance(outputs[1], ErrorResponse) and outputs[1].client_id == 7
    assert hook.ended == [(7, "error")]

    # Verify GenerationExecutorProxy._send_request sends REG_FP and strips/restores postproc_params.
    meta_sent: list[list[object]] = [[], []]
    req_sent: list[object] = []
    proxy = object.__new__(GenerationExecutorProxy)
    proxy.workers_started = False
    proxy._multi_frontend_ipc_dir = None
    proxy._request_sender = None
    proxy.request_queue = SimpleNamespace(put=lambda r: req_sent.append(r.postproc_params))
    proxy._direct_ppw_meta_queues = [SimpleNamespace(put=meta_sent[i].append) for i in range(2)]
    proxy._direct_ppw_meta_lock = threading.Lock()
    proxy._offload_direct_ppw_file = None

    from tensorrt_llm.executor.request import GenerationRequest

    pp = PostprocParams(post_processor=None, postproc_args=PostprocArgs())
    dp = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[99],
        ctx_request_id=5,
        disagg_request_id=6,
    )
    req = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(),
        postproc_params=pp,
        disaggregated_params=dp,
        streaming=True,
    )
    req.set_id(namespace_client_id(1, 3))
    proxy._send_request(req)
    assert req.postproc_params is pp  # restored in finally
    assert req_sent == [None]  # stripped on wire to Rank 0
    wid = req.id % 2
    assert len(meta_sent[wid]) == 1
    reg = meta_sent[wid][0]
    assert reg[0] == "REG_FP" and reg[1] == req.id and reg[3] is pp and reg[4] == ("GD", [99], 5, 6)

    # Verify PyExecutor direct push over real TCP ZMQ PUSH/PULL bypasses tp_gather.
    hmac_key = os.urandom(32)
    pull_q = ZeroMqQueue(
        address=("tcp://127.0.0.1:*", hmac_key),
        is_server=True,
        socket_type=zmq.PULL,
        name="test_direct_pull",
    )
    try:
        ep_file = tmp_path / ".offnode_ppw_direct.json"
        ep_file.write_text(
            json.dumps({"ppw_direct_addrs": [[pull_q.address[0], hmac_key.hex()]], "num_ppw": 1}),
            encoding="utf-8",
        )
        exe = object.__new__(PyExecutor)
        exe.enable_attention_dp = True
        exe.gather_all_responses = False
        exe.dist = SimpleNamespace(
            world_size=2,
            rank=1,
            mapping=SimpleNamespace(tp_group=[0, 1]),
            tp_gather=lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("tp_gather must be bypassed on direct PPW path")
            ),
        )
        exe._direct_postproc_endpoints_file = str(ep_file)
        exe._direct_postproc_sender = None
        exe._maybe_record_hang_diagnostic_phase = lambda _p: None

        exe._gather_and_publish_responses([(107, _plain_response(7, is_final=True))])
        delivered = pull_q.get(timeout=5.0)
        assert isinstance(delivered, list) and type(delivered[0]) is PackedPostprocDelivery
        unpacked = pickle.loads(delivered[0].raw_rsps)
        assert len(unpacked) == 1 and unpacked[0].client_id == 7
        assert exe._direct_postproc_sender is not None
        exe._direct_postproc_sender.close()
    finally:
        pull_q.close()

    # Verify BaseWorker.submit skips local GenerationResult for attached frontends when direct PPW is active.
    from types import MethodType
    from unittest.mock import MagicMock

    attached_req = GenerationRequest(
        prompt_token_ids=[1, 2], sampling_params=SamplingParams(max_tokens=8)
    )
    attached_req.set_id(namespace_client_id(1, 9))
    launcher_req = GenerationRequest(
        prompt_token_ids=[1, 2], sampling_params=SamplingParams(max_tokens=8)
    )
    launcher_req.set_id(namespace_client_id(0, 10))
    bw = MagicMock(
        rank=0,
        proxy_holds_results=True,
        postproc_queues=None,
        enable_postprocess_parallel=True,
        _direct_postproc_enabled=True,
        _request_meta_table=None,
        _results={},
        _client_id_to_request_id={},
        _results_lock=RLock(),
    )
    bw._get_logprob_params = MethodType(BaseWorker._get_logprob_params, bw)
    bw._handle_background_error = MethodType(lambda self: None, bw)
    bw._enqueue_request = lambda r: r.id + 1

    assert BaseWorker.submit(bw, attached_req) is None
    assert attached_req.id not in bw._results
    assert bw._client_id_to_request_id[attached_req.id] == attached_req.id + 1

    res_launcher = BaseWorker.submit(bw, launcher_req)
    assert res_launcher is not None
    assert bw._results[launcher_req.id] is res_launcher
