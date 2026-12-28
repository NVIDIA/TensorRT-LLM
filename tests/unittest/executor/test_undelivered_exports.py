# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exports of a response that is dropped on its way to the client.

A multimodal encoder's response carries its embeddings and MRoPE positions as exported
handles, which only a consumer that opens them, or ``release_dict``, consumes. The
exports here are CPU tensors: each lives in a ``/dev/shm`` file until its handles are
consumed.
"""

import base64
import collections
import gc
from functools import partial
from pathlib import Path
from queue import Queue
from threading import Lock
from types import MethodType, SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.executor.base_worker import (
    AwaitResponseHelper,
    BaseWorker,
    _drop_refused_response,
)
from tensorrt_llm.executor.utils import ErrorResponse, ResponseWrapper
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.llmapi.engine_client.rpc_proxy_mixin import RpcExecutorMixin

pytestmark = pytest.mark.cpu_only

CLIENT_ID = 7


def _exporting_response(client_id: int = CLIENT_ID) -> tuple[LlmResponse, set[Path]]:
    py_result = PyResult(prompt_len=1, max_new_tokens=1)
    py_result.append_mm_embeddings(torch.ones(2, 1024), [1, 1])
    py_result.set_mrope_position(torch.zeros(3, 1024), torch.zeros(1024))
    handles = [
        *py_result.mm_embedding_handles,
        py_result.mrope_position_ids_handle,
        py_result.mrope_position_deltas_handle,
    ]
    files = {
        Path("/dev/shm") / base64.b64decode(handle["storage_handle"]).decode().lstrip("/")
        for handle in handles
    }
    response = LlmResponse(
        request_id=client_id,
        result=LlmResult(b"", py_result, is_final=True),
        client_id=client_id,
    )
    return response, files


def _drop_at_worker(response):
    assert _drop_refused_response(SimpleNamespace(_refused_client_ids={CLIENT_ID}), response)


def _replace_at_worker_on_background_error(response):
    errors = Queue()
    errors.put(RuntimeError("background error"))
    sent = []
    worker = SimpleNamespace(
        enable_postprocess_parallel=False,
        _refused_client_ids=set(),
        _error_queue=errors,
        frontend_result_queues=None,
        result_queue=SimpleNamespace(put=sent.extend),
        _pop_result=lambda client_id: None,
    )
    worker._has_background_error = MethodType(BaseWorker._has_background_error, worker)
    worker._create_error_response = MethodType(BaseWorker._create_error_response, worker)
    AwaitResponseHelper(worker).handle_for_ipc_batched([response])
    assert sent == [ErrorResponse(CLIENT_ID, "background error", CLIENT_ID)]


class _ResultQueue:
    def __init__(self, item):
        self._item = item

    def get(self):
        return self._item


def _drop_at_proxy(response: LlmResponse, *, after_sentinel: bool = False) -> None:
    # Without __init__, which spawns workers; the attributes keep teardown a no-op.
    proxy = object.__new__(GenerationExecutorProxy)
    proxy.workers_started = False
    proxy._multi_frontend_ipc_dir = None
    client_queue = Queue()
    proxy._results = {CLIENT_ID: SimpleNamespace(queue=client_queue)} if after_sentinel else {}
    wrapped = ResponseWrapper(response)
    proxy.result_queue = _ResultQueue([None, wrapped] if after_sentinel else wrapped)
    assert proxy.dispatch_result_task() is not after_sentinel
    assert client_queue.empty()


class _RpcProxy(RpcExecutorMixin, GenerationExecutor):
    pass


_RpcProxy.__abstractmethods__ = frozenset()


def _drop_at_rpc_proxy(response):
    proxy = _RpcProxy.__new__(_RpcProxy)
    proxy._results = {}
    proxy._rpc_results_lock = Lock()
    proxy.handle_responses([[response]])


def _make_relay_drop(exc_factory):
    def _drop(response):
        from tensorrt_llm.executor.shm_postproc_relay import ShmPostprocRelay, ShmProxyQueue

        relay = object.__new__(ShmPostprocRelay)
        relay._num_workers = 1
        relay._cap_bytes = 1024 * 1024
        relay._proxy_addrs = None
        relay._faulted = set()
        relay._logged_faulted = set()
        relay._reported_cids = set()
        relay._pending_err_buckets = {}
        relay._in_flight = [collections.deque()]
        relay._recent_terminals = [collections.deque(maxlen=256)]
        relay._res = SimpleNamespace(
            closed=False,
            proc=None,
            writer=SimpleNamespace(faulted_mask=lambda: 0, lane_ack_seq=lambda _: 0),
        )

        class _FailingQueue(ShmProxyQueue):
            def put(self, batch):
                raise exc_factory(batch)

        q = _FailingQueue(relay, 0, ("ipc:///tmp/unused", None))
        relay._queues = [q]
        res_stub = SimpleNamespace(
            _params_transmitted=True,
            _streaming=False,
            _logprob_params=None,
            sampling_params=SimpleNamespace(return_perf_metrics=False),
            clear_logprob_params=lambda: None,
        )
        sent = []
        errors = Queue()
        worker = SimpleNamespace(
            enable_postprocess_parallel=True,
            postproc_config=SimpleNamespace(num_postprocess_workers=1),
            postproc_queues=[q],
            frontend_result_queues=None,
            result_queue=SimpleNamespace(put=sent.extend),
            _refused_client_ids=set(),
            _results={CLIENT_ID: res_stub},
            _client_id_to_request_id={CLIENT_ID: CLIENT_ID},
            _error_queue=errors,
            _fatal_error=None,
            _has_background_error=lambda: False,
            abort_request=lambda _: None,
            _pop_result=lambda cid: None,
        )
        worker._set_fatal_error = lambda err: setattr(worker, "_fatal_error", err)
        AwaitResponseHelper(worker).handle_for_ipc_batched([response])
        assert any(isinstance(r, ErrorResponse) and r.client_id == CLIENT_ID for r in sent)

    return _drop


def _relay_lane_fault_drop(response):
    from tensorrt_llm.executor.shm_postproc_relay import RelayLaneFaultError

    _make_relay_drop(lambda batch: RelayLaneFaultError(0, (), undelivered_inputs=batch))(response)


def _relay_dead_drop(response):
    from tensorrt_llm.executor.shm_postproc_relay import RelayFatalError

    _make_relay_drop(lambda batch: RelayFatalError("relay dead", undelivered_inputs=batch))(
        response
    )


def _relay_oversize_drop(response):
    from tensorrt_llm.executor.shm_postproc_relay import RelayOversizeFrameError

    _make_relay_drop(
        lambda batch: RelayOversizeFrameError(
            0, [(CLIENT_ID, CLIENT_ID)], (), undelivered_inputs=batch, frame_bytes=2 * 1024 * 1024
        )
    )(response)


def _make_pushed_relay_stub(
    *,
    push_results: collections.deque[bool] | None = None,
    fault_mask: list[int],
    dead_code: list[int | None],
    ack_seq: list[int] | None = None,
):
    from tensorrt_llm.executor.shm_postproc_relay import ShmPostprocRelay, ShmProxyQueue

    relay = object.__new__(ShmPostprocRelay)
    relay._num_workers = 1
    relay._cap_bytes = 1024 * 1024
    relay._push_timeout_ms = 5000
    relay._proxy_addrs = None
    relay._faulted = set()
    relay._logged_faulted = set()
    relay._reported_cids = set()
    relay._exhausted_cids = set()
    relay._pending_err_buckets = {}
    relay._lane_seqs = [0]
    relay._in_flight = [collections.deque()]
    relay._recent_terminals = [collections.deque(maxlen=256)]
    relay._error_cls = ErrorResponse
    relay._res = SimpleNamespace(
        closed=False,
        proc=SimpleNamespace(poll=lambda: dead_code[0]),
        writer=SimpleNamespace(
            push_frame=(
                (lambda *_: push_results.popleft())
                if push_results is not None
                else (lambda *_: True)
            ),
            faulted_mask=lambda: fault_mask[0],
            lane_ack_seq=lambda _: ack_seq[0] if ack_seq is not None else 0,
        ),
    )
    q = ShmProxyQueue(relay, 0, ("ipc:///tmp/unused", None))
    relay._queues = [q]
    return relay, q


@pytest.mark.parametrize(
    "drop",
    [
        _drop_at_worker,
        _replace_at_worker_on_background_error,
        _drop_at_proxy,
        partial(_drop_at_proxy, after_sentinel=True),
        _drop_at_rpc_proxy,
        _relay_lane_fault_drop,
        _relay_dead_drop,
        _relay_oversize_drop,
    ],
    ids=[
        "refused_at_worker",
        "errored_at_worker",
        "late_at_proxy",
        "after_sentinel_at_proxy",
        "unknown_at_rpc_proxy",
        "relay_faulted_lane",
        "relay_dead",
        "relay_oversize_singleton",
    ],
)
def test_a_dropped_response_releases_its_exports(drop):
    response, files = _exporting_response()
    gc.collect()
    assert all(path.exists() for path in files)

    drop(response)
    gc.collect()

    assert not any(path.exists() for path in files)


def test_pushed_relay_exports_are_never_released_by_rank0() -> None:
    """Rank 0 releases only unpushed inputs; pushed frames stay live across faults and closes."""
    from tensorrt_llm._torch.pyexecutor.llm_request import release_undelivered_response

    def _make_worker(q, cids: list[int], sent: list[object]):
        res_stub = SimpleNamespace(
            _params_transmitted=True,
            _streaming=False,
            _logprob_params=None,
            sampling_params=SimpleNamespace(return_perf_metrics=False),
            clear_logprob_params=lambda: None,
        )
        worker = SimpleNamespace(
            enable_postprocess_parallel=True,
            postproc_config=SimpleNamespace(num_postprocess_workers=1),
            postproc_queues=[q],
            frontend_result_queues=None,
            result_queue=SimpleNamespace(put=sent.extend),
            _refused_client_ids=set(),
            _results={cid: res_stub for cid in cids},
            _client_id_to_request_id={cid: cid for cid in cids},
            _error_queue=Queue(),
            _fatal_error=None,
            _has_background_error=lambda: False,
            abort_request=lambda _: None,
            _pop_result=lambda cid: None,
        )
        worker._set_fatal_error = lambda err: setattr(worker, "_fatal_error", err)
        return worker

    # 1. Lane fault and child death after push keep pushed exports alive on rank 0.
    for relay_dead, lane_faulted in ((False, True), (True, True), (True, False)):
        rsp, files = _exporting_response()
        try:
            fault_mask = [0]
            dead_code: list[int | None] = [None]
            _, q = _make_pushed_relay_stub(fault_mask=fault_mask, dead_code=dead_code)
            sent: list[object] = []
            helper = AwaitResponseHelper(_make_worker(q, [CLIENT_ID], sent))
            helper.handle_for_ipc_batched([rsp])
            if lane_faulted:
                fault_mask[0] = 1
            if relay_dead:
                dead_code[0] = -9
            helper.handle_for_ipc_batched([])
            gc.collect()
            assert any(isinstance(r, ErrorResponse) and r.client_id == CLIENT_ID for r in sent)
            assert all(path.exists() for path in files)
        finally:
            release_undelivered_response(rsp)
        assert not any(path.exists() for path in files)

    # 2. Drain racing with relay close keeps pushed exports alive.
    rsp_closed, files_closed = _exporting_response()
    try:
        fault_mask = [0]
        relay, _ = _make_pushed_relay_stub(fault_mask=fault_mask, dead_code=[None])
        relay.send_generic(0, [SimpleNamespace(rsp=rsp_closed)])
        fault_mask[0] = 1
        relay._res.closed = True
        relay.drain_all_undelivered()
        gc.collect()
        assert all(path.exists() for path in files_closed)
    finally:
        release_undelivered_response(rsp_closed)
    assert not any(path.exists() for path in files_closed)

    # 3. Push timeout with live child: pushed frame stays alive; timed-out batch releases.
    rsp_pushed, files_pushed = _exporting_response(CLIENT_ID)
    rsp_timeout, files_timeout = _exporting_response(CLIENT_ID + 1)
    try:
        _, q2 = _make_pushed_relay_stub(
            push_results=collections.deque([True, False]),
            fault_mask=[0],
            dead_code=[None],
        )
        sent2: list[object] = []
        worker2 = _make_worker(q2, [CLIENT_ID, CLIENT_ID + 1], sent2)
        helper2 = AwaitResponseHelper(worker2)
        helper2.handle_for_ipc_batched([rsp_pushed])
        helper2.handle_for_ipc_batched([rsp_timeout])
        gc.collect()
        assert worker2._fatal_error is not None
        assert all(path.exists() for path in files_pushed)
        assert not any(path.exists() for path in files_timeout)
    finally:
        release_undelivered_response(rsp_pushed)
        release_undelivered_response(rsp_timeout)
    assert not any(path.exists() for path in files_pushed)
