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


def _make_pushed_relay_drop(*, relay_dead: bool = False, lane_faulted: bool = True):
    def _drop(response):
        from tensorrt_llm.executor.shm_postproc_relay import ShmPostprocRelay, ShmProxyQueue

        fault_mask = [0]
        dead_code = [None]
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
        relay._in_flight_exports = [collections.deque()]
        relay._recent_terminals = [collections.deque(maxlen=256)]
        relay._release_response = None
        relay._error_cls = ErrorResponse
        relay._res = SimpleNamespace(
            closed=False,
            proc=SimpleNamespace(poll=lambda: dead_code[0]),
            writer=SimpleNamespace(
                push_frame=lambda *_: True,
                faulted_mask=lambda: fault_mask[0],
                lane_ack_seq=lambda _: 0,
            ),
        )
        q = ShmProxyQueue(relay, 0, ("ipc:///tmp/unused", None))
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
        helper = AwaitResponseHelper(worker)
        helper.handle_for_ipc_batched([response])
        assert len(relay._in_flight_exports[0]) == 1
        if lane_faulted:
            fault_mask[0] = 1
        if relay_dead:
            dead_code[0] = -9
        helper.handle_for_ipc_batched([])
        assert not relay._in_flight_exports[0]
        assert any(isinstance(r, ErrorResponse) and r.client_id == CLIENT_ID for r in sent)

    return _drop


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
        _make_pushed_relay_drop(relay_dead=False, lane_faulted=True),
        _make_pushed_relay_drop(relay_dead=True, lane_faulted=True),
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
        "relay_pushed_unacked_lane_fault",
        "relay_pushed_unacked_child_dead_lane_faulted",
    ],
)
def test_a_dropped_response_releases_its_exports(drop):
    response, files = _exporting_response()
    gc.collect()
    assert all(path.exists() for path in files)

    drop(response)
    gc.collect()

    assert not any(path.exists() for path in files)


def test_pushed_relay_exports_not_released_when_unmasked_or_closed() -> None:
    """Unmasked/closed relay drains must not release pushed exports a child may still deliver."""
    from tensorrt_llm._torch.pyexecutor.llm_request import release_undelivered_response
    from tensorrt_llm.executor.shm_postproc_relay import ShmPostprocRelay, ShmProxyQueue

    # 1. Dead child with lane outside native faulted_mask: do not release pushed exports.
    rsp_dead, files_dead = _exporting_response()
    try:
        _make_pushed_relay_drop(relay_dead=True, lane_faulted=False)(rsp_dead)
        gc.collect()
        assert all(path.exists() for path in files_dead)
    finally:
        release_undelivered_response(rsp_dead)
    assert not any(path.exists() for path in files_dead)

    # 2. Drain after close(): ack cannot be read, so even a masked lane must not release.
    rsp_closed, files_closed = _exporting_response()
    try:
        closed_fault_mask = [0]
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
        relay._in_flight_exports = [collections.deque()]
        relay._recent_terminals = [collections.deque(maxlen=256)]
        relay._release_response = release_undelivered_response
        relay._error_cls = ErrorResponse
        relay._res = SimpleNamespace(
            closed=False,
            proc=SimpleNamespace(poll=lambda: None),
            writer=SimpleNamespace(
                push_frame=lambda *_: True,
                faulted_mask=lambda: closed_fault_mask[0],
                lane_ack_seq=lambda _: 0,
            ),
        )
        relay._queues = [ShmProxyQueue(relay, 0, ("ipc:///tmp/unused", None))]
        relay.send_generic(0, [SimpleNamespace(rsp=rsp_closed)])
        assert len(relay._in_flight_exports[0]) == 1

        closed_fault_mask[0] = 1
        relay._res.closed = True
        relay.drain_all_undelivered()
        gc.collect()
        assert not relay._in_flight_exports[0]
        assert all(path.exists() for path in files_closed)
    finally:
        release_undelivered_response(rsp_closed)
    assert not any(path.exists() for path in files_closed)

    # 3. Push timeout with live child: pushed unmasked frame stays alive; timed-out batch releases.
    rsp_pushed, files_pushed = _exporting_response(CLIENT_ID)
    rsp_timeout, files_timeout = _exporting_response(CLIENT_ID + 1)
    try:
        push_results = collections.deque([True, False])
        relay2 = object.__new__(ShmPostprocRelay)
        relay2._num_workers = 1
        relay2._cap_bytes = 1024 * 1024
        relay2._push_timeout_ms = 5000
        relay2._proxy_addrs = None
        relay2._faulted = set()
        relay2._logged_faulted = set()
        relay2._reported_cids = set()
        relay2._exhausted_cids = set()
        relay2._pending_err_buckets = {}
        relay2._lane_seqs = [0]
        relay2._in_flight = [collections.deque()]
        relay2._in_flight_exports = [collections.deque()]
        relay2._recent_terminals = [collections.deque(maxlen=256)]
        relay2._release_response = None
        relay2._error_cls = ErrorResponse
        relay2._res = SimpleNamespace(
            closed=False,
            proc=SimpleNamespace(poll=lambda: None),
            writer=SimpleNamespace(
                push_frame=lambda *_: push_results.popleft(),
                faulted_mask=lambda: 0,
                lane_ack_seq=lambda _: 0,
            ),
        )
        q2 = ShmProxyQueue(relay2, 0, ("ipc:///tmp/unused", None))
        relay2._queues = [q2]
        res_stub = SimpleNamespace(
            _params_transmitted=True,
            _streaming=False,
            _logprob_params=None,
            sampling_params=SimpleNamespace(return_perf_metrics=False),
            clear_logprob_params=lambda: None,
        )
        sent: list[object] = []
        worker = SimpleNamespace(
            enable_postprocess_parallel=True,
            postproc_config=SimpleNamespace(num_postprocess_workers=1),
            postproc_queues=[q2],
            frontend_result_queues=None,
            result_queue=SimpleNamespace(put=sent.extend),
            _refused_client_ids=set(),
            _results={CLIENT_ID: res_stub, CLIENT_ID + 1: res_stub},
            _client_id_to_request_id={CLIENT_ID: CLIENT_ID, CLIENT_ID + 1: CLIENT_ID + 1},
            _error_queue=Queue(),
            _fatal_error=None,
            _has_background_error=lambda: False,
            abort_request=lambda _: None,
            _pop_result=lambda cid: None,
        )
        worker._set_fatal_error = lambda err: setattr(worker, "_fatal_error", err)
        helper = AwaitResponseHelper(worker)
        helper.handle_for_ipc_batched([rsp_pushed])
        assert len(relay2._in_flight_exports[0]) == 1

        helper.handle_for_ipc_batched([rsp_timeout])
        gc.collect()
        assert worker._fatal_error is not None
        assert not relay2._in_flight_exports[0]
        assert all(path.exists() for path in files_pushed)
        assert not any(path.exists() for path in files_timeout)
    finally:
        release_undelivered_response(rsp_pushed)
        release_undelivered_response(rsp_timeout)
    assert not any(path.exists() for path in files_pushed)


def test_acked_relay_response_keeps_exports_until_postproc_consumes() -> None:
    """Once the relay child acks a lane frame over ZMQ, lane fault must not double-release it."""
    from tensorrt_llm._torch.pyexecutor.llm_request import release_undelivered_response
    from tensorrt_llm.executor.shm_postproc_relay import ShmPostprocRelay, ShmProxyQueue

    response, files = _exporting_response()
    try:
        ack_seq = [0]
        fault_mask = [0]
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
        relay._in_flight_exports = [collections.deque()]
        relay._recent_terminals = [collections.deque(maxlen=256)]
        relay._release_response = release_undelivered_response
        relay._error_cls = ErrorResponse
        relay._res = SimpleNamespace(
            closed=False,
            proc=SimpleNamespace(poll=lambda: None),
            writer=SimpleNamespace(
                push_frame=lambda *_: True,
                faulted_mask=lambda: fault_mask[0],
                lane_ack_seq=lambda _: ack_seq[0],
            ),
        )
        q = ShmProxyQueue(relay, 0, ("ipc:///tmp/unused", None))
        relay._queues = [q]
        relay.send_generic(0, [SimpleNamespace(rsp=response)])
        assert len(relay._in_flight_exports[0]) == 1

        ack_seq[0] = relay._lane_seqs[0]
        fault_mask[0] = 1
        relay.poll_new_faults()
        gc.collect()
        assert not relay._in_flight_exports[0]
        assert all(path.exists() for path in files)
    finally:
        release_undelivered_response(response)
    assert not any(path.exists() for path in files)
