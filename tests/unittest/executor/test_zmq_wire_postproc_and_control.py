# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frontend postprocessing and typed rank-zero RPCs on the native proxy path."""

from __future__ import annotations

import ast
import asyncio
import errno
import json
import os
import pickle
import struct
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.contracts.engine.v1.bindings import (
    capabilities_pb2,
    common_pb2,
    control_pb2,
    stats_pb2,
)
from tensorrt_llm.executor.ipc import RawServeEngineFrame
from tensorrt_llm.executor.request import (
    CancellingRequest,
    GenerationRequest,
    PostprocArgs,
    PostprocParams,
)
from tensorrt_llm.executor.rpc.rpc_common import get_unique_ipc_addr
from tensorrt_llm.executor.utils import (
    EngineDeadError,
    PackedResponses,
    PostprocWorkerConfig,
    RequestError,
)
from tensorrt_llm.executor.zmq_wire import control
from tensorrt_llm.executor.zmq_wire.codec import (
    ZmqStepResponse,
    ZmqStepResult,
    encode_step_responses,
)
from tensorrt_llm.executor.zmq_wire.control import (
    ControlMethod,
    ZmqControlClient,
    ZmqControlError,
    ZmqControlServer,
)
from tensorrt_llm.executor.zmq_wire.transport import (
    ChannelTag,
    StrictProtoWireError,
    pack_raw_frame,
    unpack_raw_frame,
)
from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
from tensorrt_llm.llmapi.engine_client.postprocessor_hook import emit, terminate
from tensorrt_llm.llmapi.engine_client.proxy import (
    GenerationExecutorFrontendProxy,
    GenerationExecutorProxy,
)
from tensorrt_llm.llmapi.llm import RequestOutput
from tensorrt_llm.llmapi.llm_args import _RUNTIME_MEMORY_TYPES, TorchLlmArgs
from tensorrt_llm.llmapi.thinking_budget import ThinkingBudgetLogitsProcessor
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


class _Worker:
    mapping: SimpleNamespace
    dropped_event_count: int
    _fetch_stats_with_raw_entries: Callable[[], tuple[list[object], list[object], bool]]

    def __init__(self) -> None:
        self.engine = SimpleNamespace(_num_embeddings=256, enable_iter_perf_stats=True)
        self.llm_args = SimpleNamespace(max_beam_width=4, model="test")
        self.max_seq_len = 4096
        self._fatal_error = None
        self._error_queue = Queue()
        self._client_id_to_request_id = {10: 100, 11: 101}
        self.doing_shutdown = False
        self.profile = None
        self.admin_calls = []
        self.stats = []
        self.events = []

    def get_kv_cache_capacity(self) -> dict:
        return {
            "maxNumBlocks": 18,
            "tokensPerBlock": 32,
            "maxNumTokens": 576,
            "kvEventsEnabled": True,
        }

    def get_kv_cache_load(self) -> dict:
        return {
            "timestampUnixNanos": 11101,
            "usedKvBlocks": 7,
            "totalKvBlocks": 18,
            "waiting_requests": 3,
            "ranks": [
                {
                    "rank": 0,
                    "runningRequests": 1,
                    "usedKvBlocks": 7,
                    "totalKvBlocks": 18,
                    "timestampUnixNanos": 11102,
                }
            ],
        }

    def fetch_stats(self) -> list[dict]:
        rows, self.stats = self.stats, []
        return rows

    def fetch_kv_cache_events(self) -> list[dict]:
        events, self.events = self.events, []
        return events

    _stats_serializer = staticmethod(json.dumps)
    _kv_cache_events_serializer = staticmethod(json.dumps)

    def get_data_transceiver_state(self) -> bytes:
        return b"\x00opaque\xff"

    def start_profile(self, **profile: object) -> None:
        if profile.get("activities") == ["XPU"]:
            raise ValueError("start_profile: XPU profiling is unsupported on CUDA-only worker.")
        if self.profile is not None:
            raise RequestError("A profile is already in progress")
        self.profile = profile

    def stop_profile(self) -> None:
        self.profile = None

    def sleep(self, tags: list[str]) -> None:
        self.admin_calls.append(("sleep", tags))

    def wakeup(self, tags: list[str]) -> None:
        self.admin_calls.append(("wakeup", tags))


@pytest.fixture
def live_control() -> Iterator[tuple[_Worker, str, bytes, ZmqControlClient]]:
    worker = _Worker()
    addr, key = get_unique_ipc_addr(), os.urandom(32)
    server = ZmqControlServer(worker, addr, key)
    server.start()
    client = ZmqControlClient(addr, key, timeout=2.0)
    try:
        # Start both client-owned threads within the fixture lifecycle.
        client.submit(ControlMethod.HEALTH, control_pb2.HealthRequest()).result(timeout=2)
        yield worker, addr, key, client
    finally:
        client.close()
        server.close()


def test_control_round_trip(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
) -> None:
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )

    reset_global_wire_stats()
    worker, _, _, client = live_control
    info = client.call(ControlMethod.GET_INFO, control_pb2.GetInfoRequest())
    assert isinstance(info, control_pb2.GetInfoResponse)
    stats_after = get_global_wire_stats()
    assert stats_after["control_frames_sent"] >= 2 and stats_after["control_frames_recv"] >= 2
    assert (info.server.version.major, info.server.version.minor) == (1, 5)
    assert info.server.host_build == info.capabilities.model.engine_build
    assert info.server.host_build
    assert info.capabilities.model.vocab_size == 256
    assert info.capabilities.model.max_seq_len == 4096
    assert info.capabilities.beam.max_beam_width == 4
    assert info.capabilities.kv.tokens_per_block == 32
    assert info.capabilities.kv.total_blocks == 18
    assert not info.capabilities.admin.sleep_wakeup
    worker.engine.enable_kv_cache_events = True
    info = client.call(ControlMethod.GET_INFO, control_pb2.GetInfoRequest())
    assert isinstance(info, control_pb2.GetInfoResponse)
    assert info.capabilities.kv.events.mode == capabilities_pb2.KV_EVENTS_MODE_NONE
    worker.llm_args.sleep_config = object()
    worker.get_kv_cache_capacity = lambda: {"maxNumBlocks": 18, "tokensPerBlock": 32}
    info = client.call(ControlMethod.GET_INFO, control_pb2.GetInfoRequest())
    assert isinstance(info, control_pb2.GetInfoResponse)
    assert info.capabilities.admin.sleep_wakeup
    assert info.capabilities.kv.events.mode == capabilities_pb2.KV_EVENTS_MODE_PULL
    worker.get_kv_cache_capacity = _Worker.get_kv_cache_capacity.__get__(worker)

    health = client.call(ControlMethod.HEALTH, control_pb2.HealthRequest())
    assert isinstance(health, control_pb2.HealthResponse)
    assert health.state == control_pb2.HEALTH_STATE_SERVING
    assert {check.name: check.ok for check in health.checks} == {
        "executor_loop": True,
        "adapter": True,
    }
    worker.engine.kv_cache_transceiver = object()
    health = client.call(ControlMethod.HEALTH, control_pb2.HealthRequest())
    assert isinstance(health, control_pb2.HealthResponse)
    assert {check.name: check.ok for check in health.checks}["transceiver"]
    worker.engine.execution_error = RuntimeError("backend died")
    health = client.call(ControlMethod.HEALTH, control_pb2.HealthRequest())
    assert isinstance(health, control_pb2.HealthResponse)
    assert health.state == control_pb2.HEALTH_STATE_DEAD
    assert not health.checks[0].ok

    capacity = client.call(ControlMethod.GET_KV_CAPACITY, control_pb2.GetKvCapacityRequest())
    assert isinstance(capacity, control_pb2.KvCapacityResponse)
    assert (capacity.max_blocks, capacity.tokens_per_block, capacity.max_tokens) == (18, 32, 576)
    assert capacity.kv_events_enabled

    load = client.call(ControlMethod.GET_LOAD, control_pb2.GetLoadRequest())
    assert isinstance(load, control_pb2.LoadInfo)
    assert load.HasField("sampled_at_unix_nanos")
    assert load.sampled_at_unix_nanos == 11101
    assert (load.kv_blocks_used, load.kv_blocks_total, load.inflight_handles) == (7, 18, 2)
    assert load.kv_blocks_free == 11
    assert load.queued_requests == 3
    assert load.per_dp_rank[0].sampled_at_unix_nanos == 11102
    assert load.per_dp_rank[0].running_requests == 1

    response = client.call(
        ControlMethod.GET_TRANSCEIVER_STATE, control_pb2.GetTransceiverStateRequest()
    )
    assert isinstance(response, control_pb2.GetTransceiverStateResponse)
    assert response.state == b"\x00opaque\xff"


def test_control_stats_and_events(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
) -> None:
    worker, _, _, client = live_control
    worker.stats = [
        {"iter": 8, "iterLatencyMS": 7.25},
        {
            "iter": 9,
            "timestamp": "12-04-2026 07:05:01.123456",
            "kvCacheStats": {"maxNumBlocks": 18, "freeNumBlocks": 11},
        },
    ]
    delta = client.call(
        ControlMethod.GET_ITERATION_STATS,
        control_pb2.GetIterationStatsRequest(since_iter=8),
    )
    assert isinstance(delta, control_pb2.GetIterationStatsResponse)
    assert [stat.iter for stat in delta.stats] == [9]
    assert delta.stats[0].kv.free_num_blocks == 11
    assert delta.stats[0].wall_time_unix_ms == int(
        datetime(2026, 12, 4, 7, 5, 1, 123456).timestamp() * 1000
    )
    for expected in (8, 9):
        result = client.call(
            ControlMethod.GET_ITERATION_STATS,
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1),
        )
        assert isinstance(result, control_pb2.GetIterationStatsResponse)
        assert [stat.iter for stat in result.stats] == [expected]
    empty = client.call(
        ControlMethod.GET_ITERATION_STATS,
        control_pb2.GetIterationStatsRequest(consume=True),
    )
    assert isinstance(empty, control_pb2.GetIterationStatsResponse)
    assert not empty.stats

    worker.events = [
        {
            "event_id": 1,
            "window_size": 512,
            "data": {"type": "created", "num_blocks_per_cache_level": [18, 3]},
        },
        {
            "event_id": 2,
            "window_size": 512,
            "attention_dp_rank": 0,
            "data": {"type": "removed", "block_hashes": [2**63 + 2]},
        },
    ]
    first = client.call(ControlMethod.GET_KV_EVENTS, control_pb2.GetKvEventsRequest(max_count=1))
    assert isinstance(first, stats_pb2.KvEventBatch)
    second = client.call(ControlMethod.GET_KV_EVENTS, control_pb2.GetKvEventsRequest())
    assert isinstance(second, stats_pb2.KvEventBatch)
    assert first.events[0].kind == stats_pb2.KV_EVENT_KIND_CREATED
    assert list(first.events[0].created.num_blocks_per_cache_level) == [18, 3]
    assert second.events[0].event_id == 2
    assert second.events[0].HasField("dp_rank")
    assert list(second.events[0].removed.block_hashes) == [2**63 + 2]


@pytest.mark.parametrize("configured_limit", [-1, None, 0])
def test_control_stats_retention(configured_limit: int | None) -> None:
    worker = _Worker()
    worker.llm_args.iter_stats_max_iterations = configured_limit
    worker.engine.max_stats_len = 1001
    worker.stats = [{"iter": index} for index in range(1002)]
    addr, key = get_unique_ipc_addr(), os.urandom(32)
    server = ZmqControlServer(worker, addr, key)
    server.start()
    client = ZmqControlClient(addr, key)
    try:
        for consume in (False, True):
            start = 0 if consume or configured_limit == -1 else 1
            response = client.call(
                ControlMethod.GET_ITERATION_STATS,
                control_pb2.GetIterationStatsRequest(consume=consume),
            )
            assert isinstance(response, control_pb2.GetIterationStatsResponse)
            assert [stat.iter for stat in response.stats] == list(range(start, 1002))
        info = client.call(ControlMethod.GET_INFO, control_pb2.GetInfoRequest())
        assert isinstance(info, control_pb2.GetInfoResponse)
        assert info.capabilities.metrics.iteration_stats_max == (
            0 if configured_limit == -1 else 1001
        )
        if configured_limit != -1:
            # Repeated history-only polls with fresh batches must not accumulate
            # unbounded rows in _unread_stats when no consumer drains them.
            for batch_idx in range(3):
                base = 2000 + batch_idx * 500
                worker.stats = [{"iter": i} for i in range(base, base + 500)]
                history = client.call(
                    ControlMethod.GET_ITERATION_STATS,
                    control_pb2.GetIterationStatsRequest(consume=False),
                )
                assert isinstance(history, control_pb2.GetIterationStatsResponse)
                assert len(history.stats) == 1001
            # Single-rank PyExecutor retains max_stats_len + 1 rows (checks len > max before append).
            assert len(server._unread_stats) == 1002
            worker.stats = []
            drained = client.call(
                ControlMethod.GET_ITERATION_STATS,
                control_pb2.GetIterationStatsRequest(consume=True),
            )
            assert isinstance(drained, control_pb2.GetIterationStatsResponse)
            assert [stat.iter for stat in drained.stats] == list(range(2498, 3500))
    finally:
        client.close()
        server.close()


def test_control_unread_stats_preserve_attention_dp_siblings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _Worker()
    worker.engine.max_stats_len = 1
    worker.stats = [{"iter": 7, "attentionDpRank": rank} for rank in range(2)]
    server = ZmqControlServer(worker, get_unique_ipc_addr(), os.urandom(32))

    history = server._get_iteration_stats(control_pb2.GetIterationStatsRequest())
    assert [(row.iter, row.rank) for row in history.stats] == [(7, 1)]
    first = server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=1)
    )
    # An interleaved history-only poll with a fresh batch must not evict the
    # remaining unread sibling from the partial consume.
    worker.stats = [{"iter": 8, "attentionDpRank": 0}]
    mid_history = server._get_iteration_stats(control_pb2.GetIterationStatsRequest())
    assert [(row.iter, row.rank) for row in mid_history.stats] == [(8, 0)]
    rest = server._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [(row.iter, row.rank) for row in first.stats] == [(7, 0)]
    assert [(row.iter, row.rank) for row in rest.stats] == [(7, 1), (8, 0)]

    # 1. All-rank gather (TLLM_METRICS_ALL_RANKS=1) retains max_stats_len * tp_size
    # across history polls (matching native FIFO on overflow).
    monkeypatch.setenv("TLLM_METRICS_ALL_RANKS", "1")
    worker2 = _Worker()
    worker2.engine.max_stats_len = 2
    worker2.engine.enable_attention_dp = True
    worker2.mapping = SimpleNamespace(enable_attention_dp=True, tp_size=2)
    server2 = ZmqControlServer(worker2, get_unique_ipc_addr(), os.urandom(32))
    for it in (1, 2):
        worker2.stats = [{"iter": it, "attentionDpRank": r} for r in (0, 1)]
        server2._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    worker2.stats = []
    all_four = server2._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [(row.iter, row.rank) for row in all_four.stats] == [(1, 0), (1, 1), (2, 0), (2, 1)]

    worker3 = _Worker()
    worker3.engine.max_stats_len = 2
    worker3.engine.enable_attention_dp = True
    worker3.mapping = SimpleNamespace(enable_attention_dp=True, tp_size=2)
    server3 = ZmqControlServer(worker3, get_unique_ipc_addr(), os.urandom(32))
    # Shared attention-DP FIFO budget is max_stats_len * 2 = 4: intermediate history
    # polls retain the exact same rows as native FIFO on overflow.
    for batch in (
        [{"iter": 1, "attentionDpRank": 0}],
        [{"iter": 2, "attentionDpRank": 0}, {"iter": 2, "attentionDpRank": 1}],
        [{"iter": 3, "attentionDpRank": 1}],
    ):
        worker3.stats = batch
        server3._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    # Final consume fetching iter 4 also applies native FIFO trim at capacity 4.
    worker3.stats = [{"iter": 4, "attentionDpRank": 1}]
    fifo_overflow = server3._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [(row.iter, row.rank) for row in fifo_overflow.stats] == [
        (2, 0),
        (2, 1),
        (3, 1),
        (4, 1),
    ]

    # 2. Repeated partial consumes drain buffered rows before fetching fresh pairs;
    # exclusive since_iter is honored on consume=True; interleaved history polls stay bounded.
    worker2.stats = [{"iter": 3, "attentionDpRank": r} for r in (0, 1)]
    p1 = server2._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=1)
    )
    assert [(row.iter, row.rank) for row in p1.stats] == [(3, 0)]
    worker2.stats = [{"iter": 4, "attentionDpRank": r} for r in (0, 1)]
    # Interleaved history poll stages iter 4 into _unread_stats; consuming the remaining
    # pinned row (3, 1) must NOT move iter 4 into _partial_consume_tail.
    server2._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    p2 = server2._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=1)
    )
    assert [(row.iter, row.rank) for row in p2.stats] == [(3, 1)]
    assert not server2._partial_consume_tail
    assert len(server2._unread_stats) == 2
    p_rest = server2._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [(row.iter, row.rank) for row in p_rest.stats] == [(4, 0), (4, 1)]

    # Exclusive since_iter on consume=True skips rows <= since_iter before applying max_count.
    worker4 = _Worker()
    worker4.stats = [{"iter": 8}, {"iter": 9}]
    server4 = ZmqControlServer(worker4, get_unique_ipc_addr(), os.urandom(32))
    cursor_res = server4._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, since_iter=8, max_count=1)
    )
    assert [row.iter for row in cursor_res.stats] == [9]

    # With TLLM_METRICS_ALL_RANKS=0 (default), ADP TP=2 retains max_stats_len + 1 = 3
    # even when regular fanout rows carry multiple rank IDs.
    monkeypatch.setenv("TLLM_METRICS_ALL_RANKS", "0")
    worker5_off = _Worker()
    worker5_off.engine.max_stats_len = 2
    worker5_off.engine.enable_attention_dp = True
    worker5_off.mapping = SimpleNamespace(enable_attention_dp=True, tp_size=2)
    server5_off = ZmqControlServer(worker5_off, get_unique_ipc_addr(), os.urandom(32))
    for batch in (
        [{"iter": 1, "attentionDpRank": 0}, {"iter": 1, "attentionDpRank": 1}],
        [{"iter": 2, "attentionDpRank": 0}, {"iter": 2, "attentionDpRank": 1}],
    ):
        worker5_off.stats = batch
        server5_off._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    worker5_off.stats = []
    default_adp = server5_off._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True)
    )
    assert [(row.iter, row.rank) for row in default_adp.stats] == [(1, 1), (2, 0), (2, 1)]

    # With TLLM_METRICS_ALL_RANKS=1, configured ADP tp_size=2 uses shared capacity
    # max_stats_len * tp_size = 4 even before rank 1 reports.
    monkeypatch.setenv("TLLM_METRICS_ALL_RANKS", "1")
    worker5 = _Worker()
    worker5.engine.max_stats_len = 2
    worker5.engine.enable_attention_dp = True
    worker5.mapping = SimpleNamespace(enable_attention_dp=True, tp_size=2)
    server5 = ZmqControlServer(worker5, get_unique_ipc_addr(), os.urandom(32))
    for it in (1, 2, 3, 4):
        worker5.stats = [{"iter": it, "attentionDpRank": 0}]
        server5._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    worker5.stats = []
    early_adp = server5._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [row.iter for row in early_adp.stats] == [1, 2, 3, 4]
    monkeypatch.delenv("TLLM_METRICS_ALL_RANKS")

    # Single-rank PyExecutor with max_stats_len=1 retains 2 rows (checks len > 1 before append):
    # a history poll after row 1 followed by a consume after row 2 must return both rows.
    worker6 = _Worker()
    worker6.engine.max_stats_len = 1
    server6 = ZmqControlServer(worker6, get_unique_ipc_addr(), os.urandom(32))
    worker6.stats = [{"iter": 1}]
    server6._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    worker6.stats = [{"iter": 2}]
    both = server6._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [row.iter for row in both.stats] == [1, 2]

    # Unread FIFO uses worker.engine.max_stats_len independently of iter_stats_max_iterations.
    worker7 = _Worker()
    worker7.engine.max_stats_len = 4
    worker7.llm_args.iter_stats_max_iterations = 1
    server7 = ZmqControlServer(worker7, get_unique_ipc_addr(), os.urandom(32))
    worker7.stats = [{"iter": 1}]
    hist1 = server7._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [row.iter for row in hist1.stats] == [1]
    worker7.stats = [{"iter": 2}, {"iter": 3}]
    all_three = server7._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [row.iter for row in all_three.stats] == [1, 2, 3]

    # When the engine exposes non-destructive peek (stats + stats_lock /
    # peek_latest_iteration_stats), intermediate history polls never drain the
    # native buffer, so consume=True matches the exact producer retention on
    # BOTH _append_stats_rows (max_stats_len + 1 even with TLLM_METRICS_ALL_RANKS=1)
    # and _flush_iter_stats_synced (max_stats_len * tp_size).
    monkeypatch.setenv("TLLM_METRICS_ALL_RANKS", "1")
    for mode, expected_rows in (
        ("fanout", [(1, 1), (2, 0), (2, 1)]),
        ("dict_gather", [(1, 0), (1, 1), (2, 0), (2, 1)]),
    ):
        native_engine = SimpleNamespace(
            _num_embeddings=256,
            enable_iter_perf_stats=True,
            max_stats_len=2,
            enable_attention_dp=True,
            stats=[],
            stats_lock=threading.Lock(),
            _pending_rank_observations={},
        )

        def _append_native(batch: list[dict], *, _eng=native_engine, _mode=mode) -> None:
            with _eng.stats_lock:
                if _mode == "fanout":
                    for row in batch:
                        if len(_eng.stats) > _eng.max_stats_len:
                            _eng.stats.pop(0)
                        _eng.stats.append(row)
                else:
                    cap = _eng.max_stats_len * 2
                    overflow = max(0, len(_eng.stats) + len(batch) - cap)
                    if overflow:
                        del _eng.stats[:overflow]
                    _eng.stats.extend(batch)

        def _peek_native(*, _eng=native_engine) -> list[dict]:
            with _eng.stats_lock:
                return list(_eng.stats)

        def _drain_native(*, _eng=native_engine) -> list[dict]:
            with _eng.stats_lock:
                rows, _eng.stats = _eng.stats, []
                return rows

        native_engine.peek_latest_iteration_stats = _peek_native
        worker8 = _Worker()
        worker8.engine = native_engine
        worker8.mapping = SimpleNamespace(enable_attention_dp=True, tp_size=2)
        worker8.fetch_stats = _drain_native
        server8 = ZmqControlServer(worker8, get_unique_ipc_addr(), os.urandom(32))
        for it in (1, 2):
            _append_native([{"iter": it, "attentionDpRank": 0}, {"iter": it, "attentionDpRank": 1}])
            hist = server8._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
            assert hist.stats
        consumed = server8._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
        assert [(row.iter, row.rank) for row in consumed.stats] == expected_rows
    monkeypatch.delenv("TLLM_METRICS_ALL_RANKS")

    # History window larger than native max_stats_len retains earlier peeked rows
    # while consume=True returns only the native buffer contents without duplication.
    hist_engine = SimpleNamespace(
        _num_embeddings=256,
        enable_iter_perf_stats=True,
        max_stats_len=1,
        stats=[],
        stats_lock=threading.Lock(),
    )
    hist_engine.peek_latest_iteration_stats = lambda: list(hist_engine.stats)
    worker9 = _Worker()
    worker9.engine = hist_engine
    worker9.llm_args.iter_stats_max_iterations = 5

    def _drain9() -> list[dict]:
        rows, hist_engine.stats = hist_engine.stats, []
        return rows

    worker9.fetch_stats = _drain9
    server9 = ZmqControlServer(worker9, get_unique_ipc_addr(), os.urandom(32))
    for it in (1, 2, 3):
        if len(hist_engine.stats) > hist_engine.max_stats_len:
            hist_engine.stats.pop(0)
        hist_engine.stats.append({"iter": it})
        h = server9._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
        assert [row.iter for row in h.stats] == list(range(1, it + 1))
    c9 = server9._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [row.iter for row in c9.stats] == [2, 3]
    h9_after = server9._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [row.iter for row in h9_after.stats] == [1, 2, 3]

    # Replacing a trailing idle heartbeat keeps earlier measured rows deduplicated
    # in history while consume=True returns the exact native FIFO.
    hb_engine = SimpleNamespace(
        _num_embeddings=256,
        enable_iter_perf_stats=True,
        max_stats_len=4,
        stats=[{"iter": 8}, {"iter": 9}],
        stats_lock=threading.Lock(),
    )
    hb_engine.peek_latest_iteration_stats = lambda: list(hb_engine.stats)
    worker10 = _Worker()
    worker10.engine = hb_engine

    def _drain10() -> list[dict]:
        rows, hb_engine.stats = hb_engine.stats, []
        return rows

    worker10.fetch_stats = _drain10
    server10 = ZmqControlServer(worker10, get_unique_ipc_addr(), os.urandom(32))
    hb_h1 = server10._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [row.iter for row in hb_h1.stats] == [8, 9]
    # Native replaces heartbeat 9 with heartbeat 10 while keeping measured iter 8.
    hb_engine.stats[-1] = {"iter": 10}
    hb_h2 = server10._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [row.iter for row in hb_h2.stats] == [8, 10]
    hb_c = server10._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [row.iter for row in hb_c.stats] == [8, 10]
    hb_h3 = server10._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [row.iter for row in hb_h3.stats] == [8, 10]

    # Attention-DP idle heartbeat replacement after multi-rank measured rows.
    adp_hb_engine = SimpleNamespace(
        _num_embeddings=256,
        enable_iter_perf_stats=True,
        max_stats_len=4,
        stats=[
            {"iter": 8, "attentionDpRank": 0},
            {"iter": 8, "attentionDpRank": 1},
            {"iter": 9, "attentionDpRank": 0},
            {"iter": 9, "attentionDpRank": 1},
        ],
        stats_lock=threading.Lock(),
    )
    adp_hb_engine.peek_latest_iteration_stats = lambda: list(adp_hb_engine.stats)
    worker11 = _Worker()
    worker11.engine = adp_hb_engine

    def _drain11() -> list[dict]:
        rows, adp_hb_engine.stats = adp_hb_engine.stats, []
        return rows

    worker11.fetch_stats = _drain11
    server11 = ZmqControlServer(worker11, get_unique_ipc_addr(), os.urandom(32))
    adp_h1 = server11._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [(r.iter, r.rank) for r in adp_h1.stats] == [(8, 0), (8, 1), (9, 0), (9, 1)]
    adp_hb_engine.stats[-2:] = [
        {"iter": 10, "attentionDpRank": 0},
        {"iter": 10, "attentionDpRank": 1},
    ]
    adp_h2 = server11._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [(r.iter, r.rank) for r in adp_h2.stats] == [(8, 0), (8, 1), (10, 0), (10, 1)]
    adp_c = server11._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [(r.iter, r.rank) for r in adp_c.stats] == [(8, 0), (8, 1), (10, 0), (10, 1)]

    # Consume measured iter 8 first (leaving only replaceable heartbeat 9 in engine.stats),
    # then peek heartbeat 9 before native replaces it with heartbeat 10: with 4 history
    # slots, measured iter 8 must remain in history instead of being evicted by stale hb 9.
    hb9_rows = [
        {"iter": 9, "attentionDpRank": 0},
        {"iter": 9, "attentionDpRank": 1},
    ]
    hb10_rows = [
        {"iter": 10, "attentionDpRank": 0},
        {"iter": 10, "attentionDpRank": 1},
    ]
    adp_only_hb_engine = SimpleNamespace(
        _num_embeddings=256,
        enable_iter_perf_stats=True,
        max_stats_len=4,
        stats=[
            {"iter": 8, "attentionDpRank": 0},
            {"iter": 8, "attentionDpRank": 1},
        ],
        stats_lock=threading.Lock(),
        _idle_heartbeat_rows=[],
    )
    adp_only_hb_engine.peek_latest_iteration_stats = lambda: list(adp_only_hb_engine.stats)
    worker12 = _Worker()
    worker12.engine = adp_only_hb_engine
    worker12.llm_args.iter_stats_max_iterations = 4

    def _drain12() -> list[dict]:
        rows, adp_only_hb_engine.stats = adp_only_hb_engine.stats, []
        return rows

    worker12.fetch_stats = _drain12
    server12 = ZmqControlServer(worker12, get_unique_ipc_addr(), os.urandom(32))
    c12_m8 = server12._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [(r.iter, r.rank) for r in c12_m8.stats] == [(8, 0), (8, 1)]
    adp_only_hb_engine.stats = list(hb9_rows)
    adp_only_hb_engine._idle_heartbeat_rows = list(hb9_rows)
    h12_hb9 = server12._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [(r.iter, r.rank) for r in h12_hb9.stats] == [(8, 0), (8, 1), (9, 0), (9, 1)]
    adp_only_hb_engine.stats = list(hb10_rows)
    adp_only_hb_engine._idle_heartbeat_rows = list(hb10_rows)
    h12_hb10 = server12._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [(r.iter, r.rank) for r in h12_hb10.stats] == [(8, 0), (8, 1), (10, 0), (10, 1)]
    c12_hb10 = server12._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [(r.iter, r.rank) for r in c12_hb10.stats] == [(10, 0), (10, 1)]

    # Same-(iter, rank) rows are distinguished by raw object identity during promotion.
    row_a = {"iter": 7, "attentionDpRank": 0, "iterLatencyMS": 1.0}
    row_b = {"iter": 7, "attentionDpRank": 0, "iterLatencyMS": 2.0}
    row_c = {"iter": 8, "attentionDpRank": 0, "iterLatencyMS": 3.0}
    dup_engine = SimpleNamespace(
        _num_embeddings=256,
        enable_iter_perf_stats=True,
        max_stats_len=1,
        stats=[row_a, row_b],
        stats_lock=threading.Lock(),
    )
    dup_engine.peek_latest_iteration_stats = lambda: list(dup_engine.stats)
    worker13 = _Worker()
    worker13.engine = dup_engine
    worker13.llm_args.iter_stats_max_iterations = 5
    worker13.fetch_stats = lambda: dup_engine.stats[:]
    server13 = ZmqControlServer(worker13, get_unique_ipc_addr(), os.urandom(32))
    h13_1 = server13._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter_latency_ms for r in h13_1.stats] == [1.0, 2.0]
    dup_engine.stats = [row_b, row_c]
    h13_2 = server13._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter_latency_ms for r in h13_2.stats] == [1.0, 2.0, 3.0]
    # Complete eviction where the replacement row shares (iter, rank) still promotes evicted rows.
    row_d = {"iter": 8, "attentionDpRank": 0, "iterLatencyMS": 4.0}
    dup_engine.stats = [row_d]
    h13_3 = server13._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter_latency_ms for r in h13_3.stats] == [1.0, 2.0, 3.0, 4.0]

    # Pending rank-0 observation wraps iter 8 on peek #1, then moves to iter 9 on peek #2
    # (exposing original unwrapped iter 8): history must not duplicate iter 8, and consume
    # still returns [8, 9].
    def _overlay_obs(rows: list[object], pending: dict[int, dict[str, object]]) -> list[object]:
        out = list(rows)
        rem = dict(pending)
        for idx in range(len(out) - 1, -1, -1):
            if isinstance(out[idx], str):
                row = json.loads(out[idx])
                fields = rem.pop(row.get("attentionDpRank", 0), None)
                if fields is not None:
                    row.update(fields)
                    out[idx] = ("per_rank_dict", row)
            if not rem:
                break
        return out

    obs_engine = SimpleNamespace(
        _num_embeddings=256,
        enable_iter_perf_stats=True,
        max_stats_len=4,
        stats=[json.dumps({"iter": 8, "attentionDpRank": 0})],
        stats_lock=threading.Lock(),
        _pending_rank_observations={0: {"kvTransferOutcomes": {"success": 1}}},
        _idle_heartbeat_rows=[],
    )
    obs_engine._peek_iteration_stats_with_heartbeat_tail = lambda: (
        _overlay_obs(obs_engine.stats, obs_engine._pending_rank_observations),
        0,
        list(obs_engine.stats),
    )

    def _drain_obs(eng: SimpleNamespace) -> tuple[list[object], list[object]]:
        raw, eng.stats = eng.stats, []
        overlaid = _overlay_obs(raw, eng._pending_rank_observations)
        eng._pending_rank_observations.clear()
        return overlaid, raw

    worker14 = _Worker()
    worker14.engine = obs_engine
    worker14._stats_serializer = lambda row: json.dumps(row[1]) if isinstance(row, tuple) else row
    worker14._fetch_stats_with_raw_entries = lambda: (*_drain_obs(obs_engine), True)
    server14 = ZmqControlServer(worker14, get_unique_ipc_addr(), os.urandom(32))
    h14_1 = server14._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter for r in h14_1.stats] == [8]
    obs_engine.stats.append(json.dumps({"iter": 9, "attentionDpRank": 0}))
    h14_2 = server14._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter for r in h14_2.stats] == [8, 9]
    c14 = server14._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [r.iter for r in c14.stats] == [8, 9]
    h14_3 = server14._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter for r in h14_3.stats] == [8, 9]

    # Same-(iter, rank) full and partial eviction followed by drain with pending observation
    # must preserve evicted rows in history while returning exact drained rows on consume.
    ev_row_a = json.dumps({"iter": 8, "attentionDpRank": 0, "iterLatencyMS": 1.0})
    ev_row_b = json.dumps({"iter": 8, "attentionDpRank": 0, "iterLatencyMS": 2.0})
    ev_engine = SimpleNamespace(
        _num_embeddings=256,
        enable_iter_perf_stats=True,
        max_stats_len=1,
        stats=[ev_row_a],
        stats_lock=threading.Lock(),
        _pending_rank_observations={0: {"kvTransferOutcomes": {"success": 1}}},
        _idle_heartbeat_rows=[],
    )
    ev_engine._peek_iteration_stats_with_heartbeat_tail = lambda: (
        _overlay_obs(ev_engine.stats, ev_engine._pending_rank_observations),
        0,
        list(ev_engine.stats),
    )
    worker15 = _Worker()
    worker15.engine = ev_engine
    worker15.llm_args.iter_stats_max_iterations = 5
    worker15._stats_serializer = lambda row: json.dumps(row[1]) if isinstance(row, tuple) else row
    worker15._fetch_stats_with_raw_entries = lambda: (*_drain_obs(ev_engine), True)
    server15 = ZmqControlServer(worker15, get_unique_ipc_addr(), os.urandom(32))
    h15_1 = server15._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter_latency_ms for r in h15_1.stats] == [1.0]
    ev_engine.stats = [ev_row_b]
    c15 = server15._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [r.iter_latency_ms for r in c15.stats] == [2.0]
    h15_2 = server15._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter_latency_ms for r in h15_2.stats] == [1.0, 2.0]

    # Partial eviction [A, B] -> [B] with pending observation on drain also keeps A in history.
    ev_row_c = json.dumps({"iter": 9, "attentionDpRank": 0, "iterLatencyMS": 3.0})
    ev_row_d = json.dumps({"iter": 9, "attentionDpRank": 0, "iterLatencyMS": 4.0})
    ev_engine.stats = [ev_row_c, ev_row_d]
    ev_engine._pending_rank_observations = {0: {"kvTransferOutcomes": {"success": 2}}}
    h15_3 = server15._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter_latency_ms for r in h15_3.stats] == [1.0, 2.0, 3.0, 4.0]
    ev_engine.stats = [ev_row_d]
    c15_2 = server15._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=True))
    assert [r.iter_latency_ms for r in c15_2.stats] == [4.0]
    h15_4 = server15._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [r.iter_latency_ms for r in h15_4.stats] == [1.0, 2.0, 3.0, 4.0]

    # Legacy compat peek/drain (exact_raw=False) with pending observation must not duplicate
    # unchanged wrapped rows across repeated peeks or peek -> drain.
    compat_engine = SimpleNamespace(
        _num_embeddings=256,
        enable_iter_perf_stats=True,
        max_stats_len=4,
        stats=[json.dumps({"iter": 8, "attentionDpRank": 0})],
        stats_lock=threading.Lock(),
        _pending_rank_observations={0: {"kvTransferOutcomes": {"success": 1}}},
        _idle_heartbeat_rows=[],
    )
    compat_engine.peek_latest_iteration_stats = lambda: _overlay_obs(
        compat_engine.stats, compat_engine._pending_rank_observations
    )
    worker16 = _Worker()
    worker16.engine = compat_engine
    worker16._stats_serializer = lambda row: json.dumps(row[1]) if isinstance(row, tuple) else row
    worker16.fetch_stats = lambda: _drain_obs(compat_engine)[0]
    server16 = ZmqControlServer(worker16, get_unique_ipc_addr(), os.urandom(32))
    assert [
        r.iter
        for r in server16._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False)
        ).stats
    ] == [8]
    assert [
        r.iter
        for r in server16._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False)
        ).stats
    ] == [8]
    assert [
        r.iter
        for r in server16._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True)
        ).stats
    ] == [8]
    assert [
        r.iter
        for r in server16._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False)
        ).stats
    ] == [8]


@pytest.mark.parametrize("max_count", [0, 1])
def test_control_preserves_large_native_kv_event_batch(max_count: int) -> None:
    worker = _Worker()
    count = 65537
    worker.events = [worker_event(event_id)[0] for event_id in range(count)]
    server = ZmqControlServer(worker, get_unique_ipc_addr(), os.urandom(32))
    first = server._get_kv_events(control_pb2.GetKvEventsRequest(max_count=max_count))
    if max_count == 1:
        # Inject fresh worker events while buffered events remain; another partial
        # pull must drain from the buffer without fetching another native batch.
        worker.events = [worker_event(count)[0]]
        second = server._get_kv_events(control_pb2.GetKvEventsRequest(max_count=1))
        assert [event.event_id for event in second.events] == [1]
        assert len(worker.events) == 1
        rest = server._get_kv_events(control_pb2.GetKvEventsRequest())
        assert len(first.events) == 1
        assert not first.truncated and not second.truncated and not rest.truncated
        assert [event.event_id for event in first.events] + [
            event.event_id for event in second.events
        ] + [event.event_id for event in rest.events] == list(range(count + 1))

        # Native ring eviction (gap in event_id) sets KvEventBatch.truncated=True on delivery.
        ring_worker = _Worker()
        ring_worker.events = [worker_event(0)[0], worker_event(1)[0]]
        ring_server = ZmqControlServer(ring_worker, get_unique_ipc_addr(), os.urandom(32))
        b0 = ring_server._get_kv_events(control_pb2.GetKvEventsRequest(max_count=1))
        assert [e.event_id for e in b0.events] == [0] and not b0.truncated
        ring_worker.events = [worker_event(2)[0], worker_event(3)[0]]
        b1 = ring_server._get_kv_events(control_pb2.GetKvEventsRequest(max_count=1))
        assert [e.event_id for e in b1.events] == [1] and not b1.truncated
        # Finite native ring of size 2 evicts event 2 when event 4 arrives.
        ring_worker.events = [worker_event(3)[0], worker_event(4)[0]]
        b_evicted = ring_server._get_kv_events(control_pb2.GetKvEventsRequest())
        assert [e.event_id for e in b_evicted.events] == [3, 4]
        assert b_evicted.truncated is True

        # V2 EventManager shares one monotonic event_id counter across layer groups.
        lg_worker = _Worker()
        lg_worker.events = [
            {
                "event_id": i,
                "window_size": 0,
                "attention_dp_rank": 0,
                "layer_group_id": lg,
                "data": {"type": "created", "num_blocks_per_cache_level": [1]},
            }
            for i, lg in ((0, 0), (1, 1), (2, 0))
        ]
        lg_server = ZmqControlServer(lg_worker, get_unique_ipc_addr(), os.urandom(32))
        lg_batch = lg_server._get_kv_events(control_pb2.GetKvEventsRequest())
        assert [e.event_id for e in lg_batch.events] == [0, 1, 2]
        assert not lg_batch.truncated

        # Multi-rank buffered ADP restricts advertised PULL unless native dropped-event
        # counter is exposed; with counter, cross-rank eviction sets truncated=True even
        # when the evicted rank stays idle, while no-loss multi-rank stays False.
        adp_worker = _Worker()
        adp_worker.engine.enable_kv_cache_events = True
        adp_worker.get_kv_cache_capacity = lambda: {"maxNumBlocks": 18, "tokensPerBlock": 32}
        adp_worker.mapping = SimpleNamespace(enable_attention_dp=True, tp_size=2)
        adp_server = ZmqControlServer(adp_worker, get_unique_ipc_addr(), os.urandom(32))
        assert (
            adp_server._get_info().capabilities.kv.events.mode
            == capabilities_pb2.KV_EVENTS_MODE_NONE
        )
        adp_worker.dropped_event_count = 0
        assert (
            adp_server._get_info().capabilities.kv.events.mode
            == capabilities_pb2.KV_EVENTS_MODE_PULL
        )
        # No-loss multi-rank batch -> truncated=False.
        adp_worker.events = [
            {
                "event_id": 0,
                "window_size": 0,
                "attention_dp_rank": 0,
                "data": {"type": "created", "num_blocks_per_cache_level": [1]},
            },
            {
                "event_id": 0,
                "window_size": 0,
                "attention_dp_rank": 1,
                "data": {"type": "created", "num_blocks_per_cache_level": [1]},
            },
        ]
        no_loss = adp_server._get_kv_events(control_pb2.GetKvEventsRequest())
        assert len(no_loss.events) == 2 and not no_loss.truncated
        # Cross-rank eviction: rank-1 removal evicted by rank-0 events 1 & 2, rank 1 idle.
        adp_worker.dropped_event_count = 1
        adp_worker.events = [
            {
                "event_id": 1,
                "window_size": 0,
                "attention_dp_rank": 0,
                "data": {"type": "created", "num_blocks_per_cache_level": [1]},
            },
            {
                "event_id": 2,
                "window_size": 0,
                "attention_dp_rank": 0,
                "data": {"type": "created", "num_blocks_per_cache_level": [1]},
            },
        ]
        cross_rank_loss = adp_server._get_kv_events(control_pb2.GetKvEventsRequest())
        assert [e.event_id for e in cross_rank_loss.events] == [1, 2]
        assert cross_rank_loss.truncated is True
        # Empty fetch observing dropped_event_count increase must still report truncated=True.
        adp_worker.dropped_event_count = 2
        adp_worker.events = []
        empty_loss = adp_server._get_kv_events(control_pb2.GetKvEventsRequest())
        assert empty_loss.events == [] and empty_loss.truncated is True
        return
    rest = server._get_kv_events(control_pb2.GetKvEventsRequest())
    assert len(first.events) == count
    assert not first.truncated and not rest.truncated
    assert [event.event_id for event in first.events] + [
        event.event_id for event in rest.events
    ] == list(range(count))


def test_control_server_removes_ipc_path() -> None:
    addr = get_unique_ipc_addr()
    path = Path(addr.removeprefix("ipc://"))
    server = ZmqControlServer(_Worker(), addr, os.urandom(32))
    server.start()
    try:
        assert path.is_socket()
    finally:
        server.close()
    assert not path.exists()


def test_control_server_socket_failure_reaches_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = ZmqControlServer(_Worker(), get_unique_ipc_addr(), os.urandom(32))

    def fail_open_socket(kind: int) -> zmq.Socket:
        raise zmq.ZMQError(errno.EMFILE)

    monkeypatch.setattr(control, "_open_socket", fail_open_socket)
    with ThreadPoolExecutor(max_workers=1) as calls:
        try:
            with pytest.raises(zmq.ZMQError):
                calls.submit(server.start).result(timeout=2)
        finally:
            if not server._bound.done():
                server._bound.set_result(None)
            server.close()


def test_control_tampered_frames_are_discarded(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
) -> None:
    worker, addr, key, _ = live_control
    # The tampered frame would stop profiling if it reached the handler.
    worker.profile = {"active": True}
    stop = control_pb2.AdminRequest(stop_profile=control_pb2.StopProfileCommand())
    frame = pack_raw_frame(
        ChannelTag.CONTROL_MESSAGE,
        ControlMethod.ADMIN,
        struct.pack("!Q", 1) + stop.SerializeToString(),
        key,
    )
    with zmq.Context.instance().socket(zmq.DEALER) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(addr)
        socket.send(frame[:-1] + bytes([frame[-1] ^ 1]))
        # A same-connection barrier establishes that the server handled both frames.
        socket.send(
            pack_raw_frame(
                ChannelTag.CONTROL_MESSAGE,
                ControlMethod.HEALTH,
                struct.pack("!Q", 2),
                key,
            )
        )
        assert socket.poll(2000)
        tag, method, payload = unpack_raw_frame(socket.recv(), key)
        assert (tag, method, payload[:9]) == (
            ChannelTag.CONTROL_MESSAGE,
            ControlMethod.HEALTH,
            struct.pack("!QB", 2, 0),
        )
        assert worker.profile == {"active": True}

    tree = ast.parse(Path(control.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(
                alias.name.split(".")[0] not in {"pickle", "_pickle"} for alias in node.names
            )
        if isinstance(node, ast.ImportFrom):
            assert node.module not in {"pickle", "_pickle"}


def test_control_late_reply_does_not_satisfy_next_call(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, _, _, client = live_control
    started, release = threading.Event(), threading.Event()

    def first_capacity() -> dict:
        monkeypatch.setattr(
            worker, "get_kv_cache_capacity", lambda: {"max_num_blocks": 64, "tokens_per_block": 64}
        )
        started.set()
        assert release.wait(5)
        return {"maxNumBlocks": 1, "tokensPerBlock": 1}

    monkeypatch.setattr(worker, "get_kv_cache_capacity", first_capacity)
    request = control_pb2.GetKvCapacityRequest()
    try:
        expired = client.submit(ControlMethod.GET_KV_CAPACITY, request, timeout=0.25)
        assert started.wait(2)
        with pytest.raises(TimeoutError, match="GET_KV_CAPACITY"):
            expired.result(timeout=2)
        fresh = client.submit(ControlMethod.GET_KV_CAPACITY, request)
    finally:
        release.set()
    reply = fresh.result(timeout=2)
    assert isinstance(reply, control_pb2.KvCapacityResponse)
    assert (reply.max_blocks, reply.tokens_per_block, reply.max_tokens) == (64, 64, 4096)


def test_control_call_timeout_in_queue(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, _, _, client = live_control
    started, release = threading.Event(), threading.Event()
    load_called = threading.Event()

    def blocked_capacity() -> dict:
        started.set()
        assert release.wait(5)
        return {}

    def load() -> dict:
        load_called.set()
        return {}

    monkeypatch.setattr(worker, "get_kv_cache_capacity", blocked_capacity)
    monkeypatch.setattr(worker, "get_kv_cache_load", load)
    with ThreadPoolExecutor(max_workers=1) as calls:
        blocked = client.submit(ControlMethod.GET_KV_CAPACITY, control_pb2.GetKvCapacityRequest())
        try:
            assert started.wait(2)
            queued = calls.submit(
                client.call, ControlMethod.GET_LOAD, control_pb2.GetLoadRequest(), timeout=0.05
            )
            with pytest.raises(TimeoutError, match="GET_LOAD"):
                queued.result(timeout=1)
            assert not blocked.done()
        finally:
            release.set()
        blocked.result(timeout=2)
        client.call(ControlMethod.HEALTH, control_pb2.HealthRequest())
    assert not load_called.is_set()


def test_control_admin_is_fifo_while_reads_remain_responsive(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, addr, key, client = live_control
    started, release = threading.Event(), threading.Event()

    def stop_profile() -> None:
        worker.admin_calls.append("stop started")
        started.set()
        assert release.wait(5)
        worker.admin_calls.append("stop completed")

    monkeypatch.setattr(worker, "stop_profile", stop_profile)
    first = client.submit(
        ControlMethod.ADMIN, control_pb2.AdminRequest(stop_profile=control_pb2.StopProfileCommand())
    )
    try:
        assert started.wait(2)
        with control._open_socket(zmq.DEALER) as socket:
            socket.connect(addr)
            for call_id, method, request in (
                (
                    1,
                    ControlMethod.ADMIN,
                    control_pb2.AdminRequest(sleep=control_pb2.SleepCommand(tags=["kv_cache"])),
                ),
                (
                    2,
                    ControlMethod.ADMIN,
                    control_pb2.AdminRequest(wakeup=control_pb2.WakeupCommand(tags=["kv_cache"])),
                ),
                (3, ControlMethod.HEALTH, control_pb2.HealthRequest()),
                (4, ControlMethod.GET_INFO, control_pb2.GetInfoRequest()),
                (5, ControlMethod.GET_KV_CAPACITY, control_pb2.GetKvCapacityRequest()),
                (6, ControlMethod.GET_LOAD, control_pb2.GetLoadRequest()),
                (7, ControlMethod.GET_ITERATION_STATS, control_pb2.GetIterationStatsRequest()),
                (8, ControlMethod.GET_KV_EVENTS, control_pb2.GetKvEventsRequest()),
                (9, ControlMethod.GET_TRANSCEIVER_STATE, control_pb2.GetTransceiverStateRequest()),
            ):
                socket.send(
                    pack_raw_frame(
                        ChannelTag.CONTROL_MESSAGE,
                        method,
                        struct.pack("!Q", call_id) + request.SerializeToString(),
                        key,
                    )
                )
            for expected_id in range(3, 10):
                assert socket.poll(1000)
                _, call_id, body = control._unpack_control(socket.recv(), key)
                assert call_id == expected_id and body.startswith(control._OK)
            assert worker.admin_calls == ["stop started"] and not first.done()

            release.set()
            reply = first.result(timeout=2)
            assert isinstance(reply, control_pb2.AdminResponse)
            assert reply.message == "ok"
            for expected_admin_id in (1, 2):
                assert socket.poll(1000)
                method, call_id, body = control._unpack_control(socket.recv(), key)
                assert (method, call_id) == (ControlMethod.ADMIN, expected_admin_id)
                assert body.startswith(control._OK)
    finally:
        release.set()
    assert worker.admin_calls == [
        "stop started",
        "stop completed",
        ("sleep", ["kv_cache"]),
        ("wakeup", ["kv_cache"]),
    ]


def test_control_close_waits_for_admin_past_drain_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _Worker()
    addr, key = get_unique_ipc_addr(), os.urandom(32)
    started, release, finished, grace_expired = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def stop_profile() -> None:
        started.set()
        assert release.wait(5)
        finished.set()

    def warning(message: str) -> None:
        if "zmq_control_admin is still handling an RPC" in message:
            grace_expired.set()

    monkeypatch.setattr(worker, "stop_profile", stop_profile)
    monkeypatch.setattr(control.logger, "warning", warning)
    server = ZmqControlServer(worker, addr, key, drain_timeout=0.1)
    server.start()
    client = ZmqControlClient(addr, key)
    try:
        client.submit(
            ControlMethod.ADMIN,
            control_pb2.AdminRequest(stop_profile=control_pb2.StopProfileCommand()),
        )
        with ThreadPoolExecutor(max_workers=1) as calls:
            try:
                assert started.wait(2)
                closing = calls.submit(server.close)
                assert grace_expired.wait(2)
                assert not closing.done() and not server._thread.is_alive()
            finally:
                release.set()
            closing.result(timeout=2)
            assert finished.is_set() and not server._admin_thread.is_alive()
    finally:
        release.set()
        client.close()
        server.close()


class _RequestFrames:
    def __init__(self, key: bytes) -> None:
        self.hmac_key = key
        self.frames = []
        self.legacy = []

    def send_raw(self, frame: bytes) -> None:
        self.frames.append(frame)

    def put(self, request: object) -> None:
        self.legacy.append(request)


def _request_frames(proxy: GenerationExecutorProxy) -> _RequestFrames:
    queue = proxy.request_queue
    assert isinstance(queue, _RequestFrames)
    return queue


def _proxy(mode: str, key: bytes) -> GenerationExecutorProxy:
    proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    proxy.workers_started = False
    GenerationExecutor.__init__(proxy, is_llm_executor=True)
    proxy._serve_engine_wire_mode = mode
    proxy.model_world_size = 1
    proxy._num_frontends = 1
    proxy.rpc_client = None
    proxy._results = {}
    proxy._thinking_requests = {}
    proxy._thinking_lock = threading.Lock()
    proxy._engine_dead = False
    proxy._start_dispatch_threads = lambda: None
    proxy.request_queue = _RequestFrames(key)
    result_queue = Queue()
    proxy.result_queue = SimpleNamespace(
        queue=SimpleNamespace(hmac_key=key),
        put=result_queue.put,
        get=result_queue.get,
    )
    return proxy


def test_proxy_control_and_admin(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
) -> None:
    worker, addr, key, client = live_control
    proxy = _proxy("strict", key)
    proxy._connect_control(addr, key)
    try:
        assert proxy.rpc_client is None and proxy.peer_protocol_minor == 5
        assert proxy._engine_max_seq_len == worker.max_seq_len
        assert proxy.get_kv_cache_capacity() == worker.get_kv_cache_capacity()
        load = proxy.get_kv_cache_load()
        assert load["timestampUnixNanos"] == 11101
        assert load["freeKvBlocks"] == 11
        assert load["ranks"][0]["runningRequests"] == 1
        assert proxy.get_data_transceiver_state() == b"\x00opaque\xff"
        proxy.start_profile(
            output_dir=Path("/profiles"),
            num_steps=3,
            start_step=2,
            activities=["cpu"],
            with_stack=True,
            record_shapes=False,
            profile_memory=True,
            profile_prefix="capture",
        )
        assert worker.profile == {
            "output_dir": "/profiles",
            "num_steps": 3,
            "start_step": 2,
            "activities": ["cpu"],
            "with_stack": True,
            "record_shapes": False,
            "profile_memory": True,
            "profile_prefix": "capture",
        }
        with pytest.raises(RequestError, match="already in progress"):
            proxy.start_profile()
        proxy.stop_profile()
        assert worker.profile is None
        with pytest.raises(ValueError, match="non-empty"):
            proxy.start_profile(activities=[])
        assert worker.profile is None
        with pytest.raises(ValueError, match="XPU"):
            proxy.start_profile(activities=["XPU"])
        assert worker.profile is None
        proxy.start_profile()
        assert worker.profile == {
            "output_dir": None,
            "num_steps": None,
            "start_step": 0,
            "activities": None,
            "with_stack": False,
            "record_shapes": True,
            "profile_memory": False,
            "profile_prefix": None,
        }
        proxy.stop_profile()
        assert worker.profile is None
        assert proxy.collective_rpc("sleep", args=(["kv_cache"],)) == [None]
        (future,) = proxy.collective_rpc(
            "wakeup",
            kwargs={"wakeup_tags": ["kv_cache"]},
            non_block=True,
        )
        assert future.result(timeout=2) is None
        assert proxy.collective_rpc("sleep") == [None]
        assert proxy.collective_rpc("wakeup") == [None]
        default_tags = [tag.value for tag in _RUNTIME_MEMORY_TYPES]
        assert worker.admin_calls == [
            ("sleep", ["kv_cache"]),
            ("wakeup", ["kv_cache"]),
            ("sleep", default_tags),
            ("wakeup", default_tags),
        ]

        with pytest.raises(ZmqControlError) as error:
            client.call(
                ControlMethod.ADMIN,
                control_pb2.AdminRequest(update_weights=control_pb2.UpdateWeightsCommand()),
            )
        assert error.value.error.code == common_pb2.ERROR_CODE_UNSUPPORTED
        assert "update_weights" in str(error.value)

        worker.stats = [{"iter": 5, "numQueuedRequests": 0, "isQueueSnapshot": True}]
        assert proxy.get_iteration_stats(0)[0]["numQueuedRequests"] == 0
        worker.events = [{"event_id": 5, "window_size": 0, "data": {"type": "all_cleared"}}]
        assert proxy.get_kv_events(0) == worker_event(5)

        async def read_queues() -> None:
            worker.stats = [{"iter": 6, "isQueueSnapshot": True}]
            worker.events = worker_event(6)
            stats = proxy.aget_stats(0.02)
            events = proxy.aget_kv_events(0.02)
            assert [row async for row in stats] == [{"iter": 6, "isQueueSnapshot": True}]
            assert [row async for row in events] == worker_event(6)

        asyncio.run(read_queues())
    finally:
        proxy.shutdown()


def test_zmq_admin_retains_late_stop_profile_export_failure(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late trace-export failure from a timed-out ZMQ Admin stop_profile is reported on retry."""
    import time

    from tensorrt_llm.executor.request import PROFILE_EXPORT_FAILED, PROFILE_STOP_TIMEOUT
    from tensorrt_llm.executor.zmq_wire.control import _PROFILE_EXPORT_FAILED_PREFIX

    assert _PROFILE_EXPORT_FAILED_PREFIX == PROFILE_EXPORT_FAILED
    worker, _addr, _key, client = live_control
    stop_req = control_pb2.AdminRequest(stop_profile=control_pb2.StopProfileCommand())
    start_req = control_pb2.AdminRequest(start_profile=control_pb2.StartProfileCommand())

    # 1. Timed-out stop_profile whose late reply reports PROFILE_EXPORT_FAILED is retained
    #    even if another RPC drains the stale reply first, and surfaces on the next stop_profile.
    release_first_stop = threading.Event()
    first_stop_entered = threading.Event()
    first_stop_finished = threading.Event()
    call_count = 0

    def slow_export_fail_stop() -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            first_stop_entered.set()
            release_first_stop.wait(timeout=5.0)
            try:
                raise RequestError(f"{PROFILE_EXPORT_FAILED}: disk full")
            finally:
                first_stop_finished.set()

    monkeypatch.setattr(worker, "stop_profile", slow_export_fail_stop)
    with pytest.raises(TimeoutError):
        client.call(ControlMethod.ADMIN, stop_req, timeout=0.05)
    assert first_stop_entered.wait(timeout=2.0)
    # Wait for the client socket thread to record the timed-out call ID before releasing
    # the worker so the late error frame is definitely drained by the subsequent HEALTH RPC.
    timeout_deadline = time.monotonic() + 2.0
    while not client._timed_out_stop_profile_ids and time.monotonic() < timeout_deadline:
        time.sleep(0.01)
    assert client._timed_out_stop_profile_ids
    release_first_stop.set()
    assert first_stop_finished.wait(timeout=2.0)

    # An intervening non-profile RPC drains the stale error frame without dropping it.
    deadline = time.monotonic() + 2.0
    health_calls = 0
    while client._late_stop_profile_error is None and time.monotonic() < deadline:
        health = client.call(ControlMethod.HEALTH, control_pb2.HealthRequest(), timeout=2.0)
        assert health.state == control_pb2.HEALTH_STATE_SERVING
        health_calls += 1
        if client._late_stop_profile_error is None:
            time.sleep(0.01)
    assert health_calls >= 1
    assert client._late_stop_profile_error == f"{PROFILE_EXPORT_FAILED}: disk full"

    # A cancelled async submit() retry must not consume the retained export failure,
    # and both queued and in-flight cancelled futures must still wake wait()/as_completed().
    from concurrent.futures import as_completed, wait

    cancel_entered = threading.Event()
    cancel_release = threading.Event()

    def slow_retry_stop() -> None:
        cancel_entered.set()
        cancel_release.wait(timeout=5.0)

    monkeypatch.setattr(worker, "stop_profile", slow_retry_stop)
    cancelled_retry = client.submit(ControlMethod.ADMIN, stop_req, timeout=2.0)
    assert cancel_entered.wait(timeout=2.0)
    queued_cancelled = client.submit(ControlMethod.HEALTH, control_pb2.HealthRequest(), timeout=2.0)
    assert queued_cancelled.cancel()
    done_queued, pending_queued = wait([queued_cancelled], timeout=2.0)
    assert done_queued == {queued_cancelled} and not pending_queued
    assert list(as_completed([queued_cancelled], timeout=2.0)) == [queued_cancelled]

    assert cancelled_retry.cancel()
    cancel_release.set()
    done_inflight, pending_inflight = wait([cancelled_retry], timeout=2.0)
    assert done_inflight == {cancelled_retry} and not pending_inflight
    assert list(as_completed([cancelled_retry], timeout=2.0)) == [cancelled_retry]

    monkeypatch.setattr(worker, "stop_profile", lambda: None)
    with pytest.raises(RequestError, match=f"{PROFILE_EXPORT_FAILED}: disk full"):
        client.call(ControlMethod.ADMIN, stop_req, timeout=2.0)
    # Consumed once reported: subsequent stop succeeds cleanly.
    client.call(ControlMethod.ADMIN, stop_req, timeout=2.0)

    # Cancelling a queued future while the completion thread is blocked inside another
    # future's done callback must still wake wait() and as_completed() inside that callback.
    first_release = threading.Event()
    blocker_release = threading.Event()
    cb_entered = threading.Event()
    cb_ok = threading.Event()
    cb_calls = 0

    def gated_stop_profile() -> None:
        nonlocal cb_calls
        cb_calls += 1
        if cb_calls == 1:
            first_release.wait(timeout=5.0)
        elif cb_calls == 2:
            blocker_release.wait(timeout=5.0)

    monkeypatch.setattr(worker, "stop_profile", gated_stop_profile)
    first_done = client.submit(ControlMethod.ADMIN, stop_req, timeout=2.0)
    blocker = client.submit(ControlMethod.ADMIN, stop_req, timeout=2.0)
    queued_for_cb = client.submit(ControlMethod.HEALTH, control_pb2.HealthRequest(), timeout=2.0)

    def wait_inside_callback(_fut: object) -> None:
        if threading.current_thread() is not client._completion_thread:
            return
        cb_entered.set()
        done_cb, pending_cb = wait([queued_for_cb], timeout=2.0)
        if (
            done_cb == {queued_for_cb}
            and not pending_cb
            and list(as_completed([queued_for_cb], timeout=2.0)) == [queued_for_cb]
        ):
            cb_ok.set()

    first_done.add_done_callback(wait_inside_callback)
    first_release.set()
    assert cb_entered.wait(timeout=2.0)
    assert queued_for_cb.cancel()
    assert cb_ok.wait(timeout=2.0)
    blocker_release.set()
    blocker.result(timeout=2.0)

    # 2. A subsequent successful start_profile supersedes any retained export failure.
    release_second_stop = threading.Event()
    second_stop_entered = threading.Event()
    second_count = 0

    def slow_fail_then_clear() -> None:
        nonlocal second_count
        second_count += 1
        if second_count == 1:
            second_stop_entered.set()
            release_second_stop.wait(timeout=5.0)
            raise RequestError(f"{PROFILE_EXPORT_FAILED}: stale failure")

    monkeypatch.setattr(worker, "stop_profile", slow_fail_then_clear)
    with pytest.raises(TimeoutError):
        client.call(ControlMethod.ADMIN, stop_req, timeout=0.05)
    assert second_stop_entered.wait(timeout=2.0)
    release_second_stop.set()

    client.call(ControlMethod.ADMIN, start_req, timeout=2.0)
    client.call(ControlMethod.ADMIN, stop_req, timeout=2.0)

    # 3. A late PROFILE_STOP_TIMEOUT (not an export failure) does not poison the retry stop.
    release_third_stop = threading.Event()
    third_stop_entered = threading.Event()
    third_count = 0

    def slow_timeout_then_ok() -> None:
        nonlocal third_count
        third_count += 1
        if third_count == 1:
            third_stop_entered.set()
            release_third_stop.wait(timeout=5.0)
            raise RequestError(PROFILE_STOP_TIMEOUT)

    monkeypatch.setattr(worker, "stop_profile", slow_timeout_then_ok)
    with pytest.raises(TimeoutError):
        client.call(ControlMethod.ADMIN, stop_req, timeout=0.05)
    assert third_stop_entered.wait(timeout=2.0)
    release_third_stop.set()

    client.call(ControlMethod.ADMIN, stop_req, timeout=2.0)


def worker_event(event_id: int) -> list[dict]:
    return [{"event_id": event_id, "window_size": 0, "data": {"type": "all_cleared"}}]


def test_proxy_empty_kv_load(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, addr, key, client = live_control
    monkeypatch.setattr(worker, "get_kv_cache_load", dict)
    load = client.call(ControlMethod.GET_LOAD, control_pb2.GetLoadRequest())
    assert not load.HasField("sampled_at_unix_nanos")
    assert not load.HasField("kv_blocks_free")
    proxy = _proxy("strict", key)
    proxy._connect_control(addr, key)
    try:
        assert proxy.get_kv_cache_load() == {}
    finally:
        proxy.shutdown()


def test_proxy_admin_callback_can_reenter_control(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, addr, key, _ = live_control
    started, release = threading.Event(), threading.Event()
    nested_result = Queue()

    def sleep(tags: list[str] | None) -> None:
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(worker, "sleep", sleep)
    proxy = _proxy("strict", key)
    proxy._connect_control(addr, key)
    try:
        (future,) = proxy.collective_rpc("sleep", non_block=True)
        assert started.wait(2)
        assert proxy.get_kv_cache_capacity() == worker.get_kv_cache_capacity()
        assert not future.done()
        future.add_done_callback(
            lambda _: nested_result.put(
                proxy.collective_rpc("wakeup", kwargs={"wakeup_tags": ["kv_cache"]})
            )
        )
        release.set()
        assert future.result(timeout=2) is None
        assert nested_result.get(timeout=2) == [None]
        assert ("wakeup", ["kv_cache"]) in worker.admin_calls
    finally:
        release.set()
        proxy.shutdown()


def test_proxy_negotiation_failure_closes_control_and_uses_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = Mock()
    client.call.side_effect = TimeoutError("GET_INFO timed out")
    monkeypatch.setattr(control, "ZmqControlClient", lambda *_: client)
    proxy = _proxy("strict", os.urandom(32))
    legacy = Mock()
    legacy.fetch_kv_cache_capacity_async.return_value.remote.return_value = {"maxNumBlocks": 8}
    legacy.fetch_stats_wait_async.return_value.remote.return_value = [{"iter": 1}]
    legacy.sleep.return_value.remote.return_value = None
    proxy.rpc_client = legacy
    proxy._engine_max_seq_len = 128
    try:
        proxy._connect_control(get_unique_ipc_addr(), os.urandom(32))
        client.close.assert_called_once()
        assert proxy._proto_control_client is None and proxy._proto_admin_client is None
        assert proxy.peer_protocol_minor == 1
        assert proxy._engine_max_seq_len == 128
        assert proxy.get_kv_cache_capacity() == {"maxNumBlocks": 8}
        assert proxy.get_stats(0) == [{"iter": 1}]
        assert proxy.collective_rpc("sleep", (["kv_cache"],)) == [None]
        legacy.sleep.assert_called_once_with(["kv_cache"])
    finally:
        proxy.shutdown()


def test_proxy_rejects_incompatible_major(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, addr, key, _ = live_control
    monkeypatch.setattr(control, "PROTOCOL_MAJOR", 2)
    proxy = _proxy("strict", key)
    try:
        with pytest.raises(StrictProtoWireError, match="Unsupported engine protocol major 2"):
            proxy._connect_control(addr, key)
        assert proxy._proto_control_client is None
    finally:
        proxy.shutdown()


@pytest.mark.parametrize("mode", ["strict", "auto"])
def test_proxy_handshake_guards_v12_fields(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    _, addr, key, _ = live_control
    monkeypatch.setattr(control, "PROTOCOL_MINOR", 1)
    proxy = _proxy(mode, key)
    proxy._connect_control(addr, key)
    try:
        assert proxy.peer_protocol_minor == 1 and proxy.rpc_client is None
        features = [
            SamplingParams(max_tokens=8, watermarking=False),
            SamplingParams(max_tokens=8),
            SamplingParams(max_tokens=8),
            SamplingParams(max_tokens=8, embedding_bias=[0.0, 1.0]),
        ]
        features[1]._decoder_output_token_prefix = (7,)
        for index, sampling in enumerate(features):
            request = GenerationRequest([5, 6, 7], sampling)
            if index == 2:
                request._prompt_tail_tokens = 1
            if mode == "strict":
                with pytest.raises(StrictProtoWireError, match=r"require.*protocol v1\.2"):
                    proxy.submit(request)
                assert proxy._results == {}
            else:
                proxy.submit(request)
                assert _request_frames(proxy).legacy[-1] is request
        assert _request_frames(proxy).frames == []
        proxy.submit(GenerationRequest([1], SamplingParams(max_tokens=8)))
        proxy.submit(GenerationRequest([1], SamplingParams(max_tokens=8, use_beam_search=True)))
        assert len(_request_frames(proxy).frames) == 2
        (beam,) = worker_decode_raw_frame(_request_frames(proxy).frames[-1], key)
        assert beam.sampling_params.use_beam_search
    finally:
        proxy.shutdown()


class _Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, **kwargs: object) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], **kwargs: object) -> str:
        return "".join(chr(token) for token in ids)


class _Hook:
    def __call__(self, chunk):
        if chunk.text.endswith("!"):
            return terminate("hook stop")
        if chunk.text.endswith("?"):
            raise ValueError("hook failure")
        return emit(chunk.text_diff)


def _dispatch(
    proxy: GenerationExecutorProxy,
    client_id: int,
    text: str,
    *,
    final: bool = False,
    reason: FinishReason | None = None,
) -> None:
    response = ZmqStepResponse(
        client_id,
        client_id,
        ZmqStepResult(
            output_token_ids=[[ord(token) for token in text]],
            is_final=final,
            is_request_done=final,
            finish_reasons=[
                reason or (FinishReason.LENGTH if final else FinishReason.NOT_FINISHED)
            ],
        ),
    )
    message = encode_step_responses([response], frame_seq=1)
    proxy.result_queue.put(
        RawServeEngineFrame(
            pack_raw_frame(
                ChannelTag.SERVER_MESSAGE,
                0,
                message.SerializeToString(),
                proxy.request_queue.hmac_key,
            )
        )
    )
    assert proxy.dispatch_result_task()


def test_frontend_postprocessing_order_isolation_and_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _Tokenizer())
    monkeypatch.setattr(postproc_worker, "load_post_processor_hook", lambda _: _Hook())
    key = os.urandom(32)
    proxy = _proxy("strict", key)
    proxy._configure_frontend_postproc(PostprocWorkerConfig(2, "tokenizer", "hook"))
    finished_other = threading.Event()
    release_stream = threading.Event()

    def stream(record, args):
        assert isinstance(args.tokenizer, _Tokenizer)
        if args.first_iteration:
            args.first_iteration = False
            assert release_stream.wait(5)
        return record.outputs[0]

    def format_result(record, args):
        finished_other.set()
        return {"text": record.outputs[0].text, "prompt": args.num_prompt_tokens}

    def fail(record, args):
        raise ValueError("formatter failure")

    def submit(processor, *, streaming=False):
        params = PostprocParams(
            post_processor=processor,
            postproc_args=PostprocArgs(
                num_prompt_tokens=2,
            ),
        )
        req = GenerationRequest(
            [80, 81], SamplingParams(max_tokens=8), postproc_params=params, streaming=streaming
        )
        result = proxy.submit(req)
        (decoded,) = worker_decode_raw_frame(_request_frames(proxy).frames[-1], key)
        assert decoded.postproc_params is None
        assert req.postproc_params is result.postproc_params is params
        return result

    try:
        streaming = submit(stream, streaming=True)
        nonstream = submit(format_result)
        formatter_error = submit(fail, streaming=True)
        hook_error = submit(format_result)
        assert streaming.request_id % 2 != nonstream.request_id % 2

        public_stream = RequestOutput._from_generation_result(streaming)
        _dispatch(proxy, streaming.request_id, "a")
        _dispatch(proxy, streaming.request_id, "bc")
        _dispatch(proxy, streaming.request_id, "!")
        _dispatch(proxy, streaming.request_id, "ignored", final=True)
        _dispatch(proxy, formatter_error.request_id, "e")
        _dispatch(proxy, nonstream.request_id, "done", final=True)
        _dispatch(proxy, hook_error.request_id, "?")
        assert finished_other.wait(2)
        assert streaming.queue.empty()
        release_stream.set()

        assert nonstream.result(timeout=2).outputs[0]._postprocess_result == {
            "text": "done",
            "prompt": 2,
        }
        proxy._frontend_postproc_pool.shutdown()
        for diff, token_ids in (("a", [97]), ("bc", [98, 99])):
            output = streaming.queue.get(timeout=2)
            assert isinstance(output, PostprocWorker.Output)
            assert output.res.text_diff == diff
            assert output.res.token_ids_diff == token_ids
            public_stream._handle_response(output)
        final = streaming.queue.get(timeout=2)
        assert final.is_final and final.should_abort
        public_stream._handle_response(final)
        assert public_stream.aborted()
        assert public_stream.outputs[0].finish_reason == "stop"
        assert public_stream.outputs[0].stop_reason == "hook stop"
        assert streaming.queue.empty()

        for failed, match in ((formatter_error, "formatter failure"), (hook_error, "hook failure")):
            with pytest.raises(RequestError, match=match):
                failed.result(timeout=2)
        assert proxy._results == {}
        cancelled = []
        for frame in _request_frames(proxy).frames[4:]:
            (request,) = worker_decode_raw_frame(frame, key)
            assert isinstance(request, CancellingRequest)
            cancelled.append(request.id)
        assert sorted(cancelled) == sorted([streaming.id, formatter_error.id, hook_error.id])
        assert _request_frames(proxy).legacy == []
    finally:
        release_stream.set()
        proxy.shutdown()
    assert not any(thread.name.startswith("frontend_postproc_") for thread in threading.enumerate())


def test_frontend_preserves_prompt_echo_for_pickled_response_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "auto")
    proxy = _proxy("auto", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1))
    request = GenerationRequest(
        [1, 2],
        SamplingParams(max_tokens=8, exclude_input_from_output=False, detokenize=False),
        postproc_params=PostprocParams(
            post_processor=lambda record, _: record.outputs[0].token_ids,
            postproc_args=PostprocArgs(num_prompt_tokens=2),
        ),
    )
    try:
        result = proxy.submit(request)
        assert len(_request_frames(proxy).frames) == 1
        # A mixed batch can deliver a native response for a protobuf request.
        response = LlmResponse(
            request_id=request.id,
            client_id=request.id,
            result=ZmqStepResult(
                output_token_ids=[[97, 98]],
                is_final=True,
                is_request_done=True,
                finish_reasons=[FinishReason.LENGTH],
            ),
        )
        proxy.result_queue.put(PackedResponses([request.id], pickle.dumps([response])))
        assert proxy.dispatch_result_task()
        assert result.result(timeout=2).outputs[0]._postprocess_result == [1, 2, 97, 98]
    finally:
        proxy.shutdown()


def test_frontend_snapshots_streaming_formatter_containers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import OrderedDict, UserList, defaultdict, deque, namedtuple
    from dataclasses import dataclass
    from types import MappingProxyType

    ChunkRow = namedtuple("ChunkRow", ["ids"])

    class TokenHistory(list):
        metadata: MappingProxyType[str, list[int]]

    @dataclass(slots=True)
    class SlottedWrap:
        proxy: object
        out: object

    def _make_complex_wrap(record):
        inner = MappingProxyType({"ids": record.outputs[0].token_ids})
        outer = MappingProxyType({"inner": inner})
        rows = TokenHistory([record.outputs[0].token_ids])
        rows.metadata = inner
        return {
            "nested": defaultdict(list, ids=record.outputs[0].token_ids),
            "proxy": inner,
            "shared": [outer, inner],
            "slotted": SlottedWrap(proxy=inner, out=record.outputs[0]),
            "row": ChunkRow(ids=record.outputs[0].token_ids),
            "history": rows,
            "deque_ids": deque([record.outputs[0].token_ids]),
            "user_list": UserList([record.outputs[0].token_ids]),
            "deque_out": deque([record.outputs[0]]),
        }

    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _Tokenizer())
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1, "tokenizer"))
    dict_request = GenerationRequest(
        [1],
        SamplingParams(max_tokens=8, detokenize=False),
        streaming=True,
        postproc_params=PostprocParams(
            post_processor=lambda record, _: {"ids": record.outputs[0].token_ids},
            postproc_args=PostprocArgs(num_prompt_tokens=1),
        ),
    )
    ordered_request = GenerationRequest(
        [1],
        SamplingParams(max_tokens=8, detokenize=False),
        streaming=True,
        postproc_params=PostprocParams(
            post_processor=lambda record, _: OrderedDict(ids=record.outputs[0].token_ids),
            postproc_args=PostprocArgs(num_prompt_tokens=1),
        ),
    )
    defaultdict_request = GenerationRequest(
        [1],
        SamplingParams(max_tokens=8, detokenize=False),
        streaming=True,
        postproc_params=PostprocParams(
            post_processor=lambda record, _: _make_complex_wrap(record),
            postproc_args=PostprocArgs(num_prompt_tokens=1),
        ),
    )
    namedtuple_request = GenerationRequest(
        [1],
        SamplingParams(max_tokens=8, detokenize=False),
        streaming=True,
        postproc_params=PostprocParams(
            post_processor=lambda record, _: ChunkRow(ids=record.outputs[0].token_ids),
            postproc_args=PostprocArgs(num_prompt_tokens=1),
        ),
    )
    outputs_list_request = GenerationRequest(
        [1],
        SamplingParams(max_tokens=8),
        streaming=True,
        postproc_params=PostprocParams(
            post_processor=lambda record, _: record.outputs,
            postproc_args=PostprocArgs(num_prompt_tokens=1),
        ),
    )
    try:
        dict_result = proxy.submit(dict_request)
        ordered_result = proxy.submit(ordered_request)
        dd_result = proxy.submit(defaultdict_request)
        nt_result = proxy.submit(namedtuple_request)
        out_list_result = proxy.submit(outputs_list_request)
        _dispatch(proxy, dict_request.id, "a")
        _dispatch(proxy, dict_request.id, "b", final=True)
        _dispatch(proxy, ordered_request.id, "a")
        _dispatch(proxy, ordered_request.id, "b", final=True)
        _dispatch(proxy, defaultdict_request.id, "a")
        _dispatch(proxy, defaultdict_request.id, "b", final=True)
        _dispatch(proxy, namedtuple_request.id, "a")
        _dispatch(proxy, namedtuple_request.id, "b", final=True)
        _dispatch(proxy, outputs_list_request.id, "a")
        _dispatch(proxy, outputs_list_request.id, "b", final=True)
        proxy._frontend_postproc_pool.shutdown()
        assert dict_result.queue.get(timeout=2).res == {"ids": [97]}
        assert dict_result.queue.get(timeout=2).res == {"ids": [97, 98]}
        first_ordered = ordered_result.queue.get(timeout=2).res
        second_ordered = ordered_result.queue.get(timeout=2).res
        assert type(first_ordered) is OrderedDict and first_ordered == OrderedDict(ids=[97])
        assert type(second_ordered) is OrderedDict and second_ordered == OrderedDict(ids=[97, 98])
        first_wrap = dd_result.queue.get(timeout=2).res
        second_wrap = dd_result.queue.get(timeout=2).res
        assert isinstance(first_wrap["nested"], defaultdict) and first_wrap["nested"]["ids"] == [97]
        assert isinstance(second_wrap["nested"], defaultdict) and second_wrap["nested"]["ids"] == [
            97,
            98,
        ]
        assert isinstance(first_wrap["proxy"], MappingProxyType) and first_wrap["proxy"]["ids"] == [
            97
        ]
        assert isinstance(second_wrap["proxy"], MappingProxyType) and second_wrap["proxy"][
            "ids"
        ] == [97, 98]
        assert type(first_wrap["row"]) is ChunkRow and first_wrap["row"].ids == [97]
        assert type(second_wrap["row"]) is ChunkRow and second_wrap["row"].ids == [97, 98]
        assert type(first_wrap["history"]) is TokenHistory and first_wrap["history"] == [[97]]
        assert type(second_wrap["history"]) is TokenHistory and second_wrap["history"] == [[97, 98]]
        assert first_wrap["history"].metadata["ids"] == [97]
        assert first_wrap["shared"][0]["inner"] is first_wrap["shared"][1]
        assert first_wrap["slotted"].proxy["ids"] == [97]
        assert first_wrap["slotted"].out.token_ids == [97]
        assert second_wrap["slotted"].out.token_ids == [97, 98]
        assert type(first_wrap["deque_ids"]) is deque and list(first_wrap["deque_ids"]) == [[97]]
        assert type(second_wrap["deque_ids"]) is deque and list(second_wrap["deque_ids"]) == [
            [97, 98]
        ]
        assert type(first_wrap["user_list"]) is UserList and list(first_wrap["user_list"]) == [[97]]
        assert type(second_wrap["user_list"]) is UserList and list(second_wrap["user_list"]) == [
            [97, 98]
        ]
        assert (
            type(first_wrap["deque_out"]) is deque
            and first_wrap["deque_out"][0].token_ids == [97]
            and second_wrap["deque_out"][0].token_ids == [97, 98]
        )
        first_nt = nt_result.queue.get(timeout=2).res
        second_nt = nt_result.queue.get(timeout=2).res
        assert type(first_nt) is ChunkRow and first_nt.ids == [97]
        assert type(second_nt) is ChunkRow and second_nt.ids == [97, 98]
        first_outs = out_list_result.queue.get(timeout=2).res
        second_outs = out_list_result.queue.get(timeout=2).res
        assert first_outs[0].token_ids == [97] and second_outs[0].token_ids == [97, 98]
        assert first_outs[0].text == "a" and second_outs[0].text == "ab"

        # Mutating top-k logprob dicts or additional output dicts on a delivered chunk
        # (both full snapshot and streaming CompletionDelta) must not mutate the producer.
        from tensorrt_llm.executor.logprobs import Logprob
        from tensorrt_llm.llmapi.engine_client.frontend_postproc import (
            _handoff_completion,
            _snapshot_formatter_output,
        )
        from tensorrt_llm.llmapi.engine_client.result import CompletionOutput

        class _PrivateSlotWrap:
            __slots__ = ("__view",)

            def __init__(self, view: object) -> None:
                self.__view = view

            @property
            def view(self) -> object:
                return self.__view

        priv_snap = _snapshot_formatter_output(_PrivateSlotWrap(MappingProxyType({"ids": [97]})))
        assert isinstance(priv_snap, _PrivateSlotWrap) and priv_snap.view["ids"] == [97]

        topk_out = CompletionOutput(
            index=0,
            token_ids=[97],
            logprobs=[{97: Logprob(-0.1, 1), 98: Logprob(-1.2, 2)}],
            prompt_logprobs=[{1: Logprob(-0.5, 1)}],
            additional_generation_outputs={"k": "v"},
        )
        snap1 = _snapshot_formatter_output([topk_out])
        del snap1[0].logprobs[0][98]
        snap1[0].additional_generation_outputs.clear()
        assert set(topk_out.logprobs[0]) == {97, 98}
        assert topk_out.additional_generation_outputs == {"k": "v"}

        handoff_state: dict = {}
        first_handoff = _handoff_completion(handoff_state, 1, 0, topk_out, is_final=False)
        assert isinstance(first_handoff, CompletionOutput)
        topk_out._last_token_ids_len = 1
        topk_out._last_logprobs_len = 1
        topk_out.token_ids.append(98)
        topk_out.logprobs.append({98: Logprob(-0.2, 1), 99: Logprob(-1.5, 2)})
        delta = _handoff_completion(handoff_state, 1, 0, topk_out, is_final=False)
        assert isinstance(delta, PostprocWorker.CompletionDelta)
        del delta.logprobs_delta[0][99]
        delta.prompt_logprobs.clear()
        delta.additional_generation_outputs.clear()
        assert set(topk_out.logprobs[1]) == {98, 99}
        assert len(topk_out.prompt_logprobs) == 1
        assert topk_out.additional_generation_outputs == {"k": "v"}
    finally:
        proxy.shutdown()


def test_legacy_postproc_worker_handle_input_remains_async() -> None:
    response = ZmqStepResponse(
        7, 7, ZmqStepResult(output_token_ids=[[11]], finish_reasons=[FinishReason.LENGTH])
    )
    mock_worker = SimpleNamespace(
        _records={},
        _record_creator=PostprocWorker.default_record_creator,
        _tokenizer=None,
        _post_processor_hook=None,
    )
    output, _, _, _ = asyncio.run(
        PostprocWorker._handle_input(
            mock_worker,
            PostprocWorker.Input(response, SamplingParams(max_tokens=1), streaming=True),
        )
    )
    assert output.token_ids == [11]


def test_frontend_preserves_unformatted_multi_sequence_outputs() -> None:
    proxy = _proxy("strict", os.urandom(32))
    proxy.peer_protocol_minor = 2
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1))
    try:
        request = GenerationRequest(
            [1],
            SamplingParams(n=2, max_tokens=2, temperature=0.8, detokenize=False),
            streaming=True,
        )
        result = proxy.submit(request)
        for seq, token, final in [(1, 21, False), (0, 10, False), (1, 22, True)]:
            response = ZmqStepResponse(
                request.id,
                request.id,
                ZmqStepResult(
                    sequence_index=seq,
                    output_token_ids=[[token]],
                    is_final=final,
                    is_request_done=final,
                    finish_reasons=[FinishReason.LENGTH if final else FinishReason.NOT_FINISHED],
                ),
            )
            proxy.result_queue.put(response)
            assert proxy.dispatch_result_task()
        chunks = [result.queue.get(timeout=2) for _ in range(3)]
        for chunk, expected in zip(
            chunks,
            [
                [[], [21]],
                [[10], [21]],
                [[10], [21, 22]],
            ],
        ):
            result._handle_response(chunk)
            assert [output.token_ids for output in result.outputs] == expected
        assert result.finished
        assert result.outputs[0].token_ids_diff == []
        assert result.outputs[1].token_ids_diff == [22]
    finally:
        proxy.shutdown()


def test_frontend_snapshot_failure_retires_and_wakes_async_waiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import frontend_postproc

    def fail_copy(*args: object) -> None:
        raise RuntimeError("snapshot failed")

    monkeypatch.setattr(frontend_postproc, "deepcopy", fail_copy)
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1))

    async def run() -> None:
        result = proxy.submit(
            GenerationRequest(
                [1],
                SamplingParams(max_tokens=2),
                streaming=True,
                postproc_params=PostprocParams(
                    post_processor=lambda *_: {"snapshot": [1]},
                    postproc_args=PostprocArgs(num_prompt_tokens=1),
                ),
            )
        )
        _dispatch(proxy, result.request_id, "a")
        with pytest.raises(RequestError, match="snapshot failed"):
            await asyncio.wait_for(result.aresult(), timeout=2)
        assert not proxy._results

    try:
        asyncio.run(run())
    finally:
        proxy.shutdown()


@pytest.mark.parametrize("engine_death", [True, False])
def test_frontend_terminal_failure_bypasses_blocked_formatter(
    monkeypatch: pytest.MonkeyPatch,
    engine_death: bool,
) -> None:
    from tensorrt_llm.llmapi.engine_client import frontend_postproc

    entered, release = threading.Event(), threading.Event()
    discarded = Queue()

    def formatter(record, args):
        entered.set()
        assert release.wait(5)
        return "late result"

    monkeypatch.setattr(frontend_postproc, "release_undelivered_response", discarded.put)
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1))
    pool = proxy._frontend_postproc_pool
    assert pool is not None
    monkeypatch.setattr(proxy, "_FRONTEND_POSTPROC_SHUTDOWN_TIMEOUT_S", 0.05)

    async def run() -> None:
        active, queued, idle = [
            proxy.submit(
                GenerationRequest(
                    [1],
                    SamplingParams(max_tokens=2),
                    postproc_params=PostprocParams(
                        post_processor=formatter,
                        postproc_args=PostprocArgs(num_prompt_tokens=1),
                    ),
                )
            )
            for _ in range(3)
        ]
        _dispatch(proxy, active.request_id, "a", final=True)
        assert await asyncio.to_thread(entered.wait, 2)
        _dispatch(proxy, queued.request_id, "b", final=True)

        waiters = [asyncio.create_task(result.aresult()) for result in (active, queued, idle)]
        if engine_death:
            proxy._mark_engine_dead(RuntimeError("worker lost"))
            match = "worker lost"
        else:
            await asyncio.wait_for(asyncio.to_thread(proxy.shutdown), timeout=2)
            assert discarded.get(timeout=1).client_id == queued.request_id
            match = "Frontend shut down"
        for waiter in waiters:
            with pytest.raises(EngineDeadError, match=match):
                await asyncio.wait_for(waiter, timeout=2)
        assert not proxy._results

        release.set()
        if engine_death:
            await asyncio.to_thread(proxy.shutdown)
        await asyncio.to_thread(pool._shards[0].thread.join, 2)
        assert not pool._shards[0].thread.is_alive()
        assert all(result.aqueue.empty() for result in (active, queued, idle))
        discarded_ids = {discarded.get(timeout=1).client_id}
        if engine_death:
            discarded_ids.add(discarded.get(timeout=1).client_id)
            assert queued.request_id in discarded_ids
        assert active.request_id in discarded_ids

    try:
        asyncio.run(run())
    finally:
        release.set()
        proxy.shutdown()
        pool._shards[0].thread.join(timeout=2)


def test_non_streaming_formatter_waits_for_thinking_budget_terminal_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    key = os.urandom(32)
    proxy = _proxy("strict", key)
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1))
    calls = []

    def format_result(record, args):
        calls.append(record._done)
        assert record._done
        return record.outputs[0].token_ids

    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            max_tokens=5,
            detokenize=False,
            logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
        ),
        postproc_params=PostprocParams(
            post_processor=format_result, postproc_args=PostprocArgs(num_prompt_tokens=2)
        ),
        streaming=False,
    )
    try:
        result = proxy.submit(request)
        (initial,) = worker_decode_raw_frame(_request_frames(proxy).frames[-1], key)
        assert initial.streaming
        _dispatch(proxy, request.id, "ab")
        (cancel,) = worker_decode_raw_frame(_request_frames(proxy).frames[-1], key)
        assert isinstance(cancel, CancellingRequest)
        _dispatch(proxy, request.id, "", final=True, reason=FinishReason.CANCELLED)
        (continuation,) = worker_decode_raw_frame(_request_frames(proxy).frames[-1], key)
        assert continuation.id != request.id
        _dispatch(proxy, continuation.id, "c", final=True)
        assert result.result(timeout=2).outputs[0]._postprocess_result == [97, 30, 31, 99]
        assert calls == [True]
        assert not proxy._results and not proxy._thinking_requests
    finally:
        proxy.shutdown()


@pytest.mark.parametrize("peer_minor", [1, 2, 3, 4])
def test_launcher_uses_frontend_postprocessing_when_strict(
    monkeypatch: pytest.MonkeyPatch,
    peer_minor: int,
) -> None:
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(proxy_module, "get_spawn_proxy_process_env", lambda: False)
    session = SimpleNamespace(shutdown=Mock())
    legacy = Mock()
    monkeypatch.setattr(proxy_module, "MpiPoolSession", lambda **_: session)
    monkeypatch.setattr(proxy_module, "RPCClient", lambda *args, **kwargs: legacy)
    monkeypatch.setattr(control, "PROTOCOL_MINOR", peer_minor)
    monkeypatch.setattr(GenerationExecutorProxy, "_error_monitor_loop", lambda self: None)

    worker = _Worker()
    launched = {}
    started_proxy = None
    server = None

    def start_worker(proxy, kwargs):
        nonlocal server, started_proxy
        started_proxy = proxy
        launched.update(kwargs)
        server = ZmqControlServer(worker, kwargs["control_addr"], kwargs["hmac_key"])
        server.start()
        done = Future()
        done.set_result(None)
        proxy.workers_started = True
        proxy.mpi_futures = [done]

    monkeypatch.setattr(GenerationExecutorProxy, "_start_executor_workers", start_worker)
    config = PostprocWorkerConfig(num_postprocess_workers=2)
    args = TorchLlmArgs.model_construct(gen_prompt_tail_tokens=1, max_seq_len=2048)
    try:
        if peer_minor == 1:
            with pytest.raises(ValueError, match=r"gen_prompt_tail_tokens.*protocol v1\.2"):
                GenerationExecutorProxy({"llm_args": args}, postproc_worker_config=config)
            assert started_proxy is not None
            assert started_proxy._proto_control_client is None
            assert not started_proxy.workers_started
            session.shutdown.assert_called_once()
            legacy.close.assert_called_once()
            return
        proxy = GenerationExecutorProxy({"llm_args": args}, postproc_worker_config=config)
        assert proxy.peer_protocol_minor == peer_minor
        assert proxy._engine_max_seq_len == 4096
        assert proxy.postproc_config is config and proxy.num_postprocess_workers == 2
        assert proxy._frontend_postproc_pool is not None
        assert proxy._request_sender is not None
        assert launched["postproc_worker_config"].num_postprocess_workers == 0
        assert proxy.get_kv_cache_capacity()["maxNumBlocks"] == 18
    finally:
        try:
            if started_proxy is not None:
                started_proxy.shutdown()
                # Release closed queues before the launcher's registered
                # exit hook releases the proxy during interpreter teardown.
                del started_proxy.request_queue
                del started_proxy.result_queue
                del started_proxy.worker_init_status_queue
        finally:
            if server is not None:
                server.close()


def test_attached_frontend_installs_pool_and_control(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, addr, key, _ = live_control
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    attach = {
        "request_addr": get_unique_ipc_addr(),
        "result_addrs": [get_unique_ipc_addr(), get_unique_ipc_addr()],
        "hmac_key": key.hex(),
        "control_addr": addr,
        "rpc_hmac_key": key.hex(),
    }
    proxy = GenerationExecutorFrontendProxy(
        attach,
        frontend_id=1,
        postproc_worker_config=PostprocWorkerConfig(2),
    )
    request_queue, result_queue = proxy.request_queue, proxy.result_queue
    try:
        assert proxy._frontend_postproc_pool is not None
        assert proxy.num_postprocess_workers == 2
        assert proxy.rpc_client is None and proxy.peer_protocol_minor == 5
        with ThreadPoolExecutor(max_workers=2) as calls:
            capacity = calls.submit(proxy.get_kv_cache_capacity)
            state = calls.submit(proxy.get_data_transceiver_state)
            assert capacity.result(timeout=2)["maxNumBlocks"] == 18
            assert state.result(timeout=2) == b"\x00opaque\xff"

        async def await_engine_death() -> None:
            # Avoid request I/O to the unbound generation lane.
            proxy._start_dispatch_threads = lambda: None
            proxy._send_request = lambda request: None
            result = proxy.submit(GenerationRequest([1], SamplingParams(max_tokens=8)))
            proxy._mark_engine_dead()
            with pytest.raises(EngineDeadError):
                await asyncio.wait_for(result.aresult(), timeout=2)

        asyncio.run(await_engine_death())
    finally:
        proxy.shutdown()
        request_queue.close()
        result_queue.close()


@pytest.mark.parametrize("num_workers", [0, 1])
def test_attached_shutdown_wakes_pending_waiter(
    monkeypatch: pytest.MonkeyPatch, num_workers: int
) -> None:
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    key = os.urandom(32)
    proxy = GenerationExecutorFrontendProxy(
        {
            "request_addr": get_unique_ipc_addr(),
            "result_addrs": [get_unique_ipc_addr(), get_unique_ipc_addr()],
            "hmac_key": key.hex(),
        },
        frontend_id=1,
        postproc_worker_config=PostprocWorkerConfig(num_workers),
    )
    request_queue, result_queue = proxy.request_queue, proxy.result_queue
    frames = _RequestFrames(key)
    proxy.request_queue = frames
    proxy._request_sender = None
    proxy._start_dispatch_threads = lambda: None
    try:
        assert proxy.peer_protocol_minor == 1
        with pytest.raises(StrictProtoWireError, match=r"require protocol v1\.2"):
            proxy.submit(GenerationRequest([1], SamplingParams(max_tokens=8, watermarking=False)))

        async def wait_for_shutdown() -> None:
            request = GenerationRequest([1], SamplingParams(max_tokens=8))
            result = proxy.submit(request)
            waiter = asyncio.create_task(result.aresult())
            await asyncio.sleep(0)
            await asyncio.to_thread(proxy.shutdown)
            with pytest.raises(EngineDeadError, match="Attached frontend shut down"):
                await asyncio.wait_for(waiter, timeout=2)
            assert not proxy._results
            (cancel,) = worker_decode_raw_frame(frames.frames[-1], key)
            assert isinstance(cancel, CancellingRequest) and cancel.id == request.id

        asyncio.run(wait_for_shutdown())
    finally:
        proxy.shutdown()
        request_queue.close()
        result_queue.close()


def test_proxy_shutdown_does_not_wait_for_blocked_admin_callback(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, addr, key, _ = live_control
    sleep_started, sleep_release = threading.Event(), threading.Event()
    entered, callback_release, exited = threading.Event(), threading.Event(), threading.Event()

    def held_sleep(tags: list[str] | None) -> None:
        sleep_started.set()
        assert sleep_release.wait(10)

    monkeypatch.setattr(worker, "sleep", held_sleep)
    proxy = _proxy("strict", key)
    proxy._connect_control(addr, key)
    completion_thread = None
    shutdown_thread = None
    try:
        (future,) = proxy.collective_rpc(
            "sleep", kwargs={"sleep_tags": ["kv_cache"]}, non_block=True
        )
        completion_thread = proxy._proto_admin_client._completion_thread
        assert sleep_started.wait(2)

        def blocked_callback(_: object) -> None:
            entered.set()
            callback_release.wait(10)
            exited.set()

        future.add_done_callback(blocked_callback)
        sleep_release.set()
        assert entered.wait(2)
        shutdown_done = threading.Event()
        shutdown_thread = threading.Thread(
            target=lambda: (proxy.shutdown(), shutdown_done.set()), daemon=True
        )
        shutdown_thread.start()
        assert shutdown_done.wait(1.0)
        assert not exited.is_set()
        assert proxy._proto_admin_client is None
    finally:
        sleep_release.set()
        callback_release.set()
        exited.wait(2)
        if shutdown_thread is not None:
            shutdown_thread.join(timeout=2)
        if completion_thread is not None:
            completion_thread.join(timeout=2)
        if shutdown_thread is None or not shutdown_thread.is_alive():
            proxy.shutdown()


def test_control_completion_thread_survives_base_exception_callback(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _UnprintableExit(BaseException):
        def __str__(self) -> str:
            raise ValueError("broken __str__")

    worker, addr, key, _ = live_control
    started, release = threading.Event(), threading.Event()

    def held_sleep(tags: list[str] | None) -> None:
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(worker, "sleep", held_sleep)
    proxy = _proxy("strict", key)
    proxy._connect_control(addr, key)
    try:
        for exc_cls in (SystemExit, _UnprintableExit):
            started.clear()
            release.clear()
            (first,) = proxy.collective_rpc(
                "sleep", kwargs={"sleep_tags": ["kv_cache"]}, non_block=True
            )
            assert started.wait(2)
            first.add_done_callback(lambda _, cls=exc_cls: (_ for _ in ()).throw(cls(1)))
            release.set()
            assert first.result(timeout=2) is None
            (second,) = proxy.collective_rpc(
                "wakeup", kwargs={"wakeup_tags": ["kv_cache"]}, non_block=True
            )
            assert second.result(timeout=2) is None
    finally:
        release.set()
        proxy.shutdown()


def test_proxy_explicit_empty_memory_tags_are_noop(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
) -> None:
    worker, addr, key, _ = live_control
    proxy = _proxy("strict", key)
    proxy._connect_control(addr, key)
    try:
        assert proxy.collective_rpc("sleep", kwargs={"sleep_tags": ["kv_cache"]}) == [None]
        assert proxy.collective_rpc("wakeup", kwargs={"wakeup_tags": []}) == [None]
        (future,) = proxy.collective_rpc("wakeup", kwargs={"wakeup_tags": []}, non_block=True)
        assert future.result(timeout=2) is None
        assert proxy.collective_rpc("sleep", ([],)) == [None]
        assert worker.admin_calls == [("sleep", ["kv_cache"])]
        assert proxy.collective_rpc("wakeup", kwargs={"wakeup_tags": ["kv_cache"]}) == [None]
        assert worker.admin_calls == [("sleep", ["kv_cache"]), ("wakeup", ["kv_cache"])]
    finally:
        proxy.shutdown()


def test_frontend_postproc_streaming_deltas_and_beam_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import copy

    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _Tokenizer())
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1, "tokenizer"))
    try:
        stream_req = GenerationRequest(
            [1], SamplingParams(max_tokens=8, detokenize=False, logprobs=1), streaming=True
        )
        stream_res = proxy.submit(stream_req)
        public_stream = RequestOutput._from_generation_result(stream_res)
        lp1 = {97: Logprob(logprob=-0.1, rank=1)}
        lp2 = {98: Logprob(logprob=-0.2, rank=2)}
        lp3 = {99: Logprob(logprob=-0.3, rank=3)}
        lp4 = {100: Logprob(logprob=-0.4, rank=1)}
        for tokens, lps, final in (
            ([97], [lp1], False),
            ([98, 99], [lp2, lp3], False),
            ([100], [lp4], True),
        ):
            proxy.result_queue.put(
                ZmqStepResponse(
                    stream_req.id,
                    stream_req.id,
                    ZmqStepResult(
                        output_token_ids=[tokens],
                        log_probs=[lps],
                        is_final=final,
                        is_request_done=final,
                        finish_reasons=[
                            FinishReason.LENGTH if final else FinishReason.NOT_FINISHED
                        ],
                    ),
                )
            )
            assert proxy.dispatch_result_task()

        # Custom formatter transforming a shallow copy of CompletionOutput stays on snapshot path.
        def reverse_formatter(record, _args):
            out = copy(record.outputs[0])
            out.text = out.text[::-1]
            return out

        def reverse_multi_formatter(record, _args):
            outs = []
            for item in record.outputs:
                copied = copy(item)
                copied.text = copied.text[::-1]
                outs.append(copied)
            return PostprocWorker.SequenceOutputs(tuple(outs))

        fmt_req = GenerationRequest(
            [1],
            SamplingParams(max_tokens=8),
            streaming=True,
            postproc_params=PostprocParams(
                post_processor=reverse_formatter,
                postproc_args=PostprocArgs(num_prompt_tokens=1),
            ),
        )
        fmt_res = proxy.submit(fmt_req)
        public_fmt = RequestOutput._from_generation_result(fmt_res)
        _dispatch(proxy, fmt_req.id, "a")
        _dispatch(proxy, fmt_req.id, "b")
        _dispatch(proxy, fmt_req.id, "c", final=True)

        mfmt_req = GenerationRequest(
            [1],
            SamplingParams(max_tokens=8, n=2, best_of=2, use_beam_search=True),
            streaming=True,
            postproc_params=PostprocParams(
                post_processor=reverse_multi_formatter,
                postproc_args=PostprocArgs(num_prompt_tokens=1),
            ),
        )
        mfmt_res = proxy.submit(mfmt_req)
        public_mfmt = RequestOutput._from_generation_result(mfmt_res)
        for tokens, final in (
            ([[ord("a")], [ord("x")]], False),
            ([[ord("a"), ord("b")], [ord("x"), ord("y")]], False),
            ([[ord("a"), ord("b"), ord("c")], [ord("x"), ord("y"), ord("z")]], True),
        ):
            proxy.result_queue.put(
                ZmqStepResponse(
                    mfmt_req.id,
                    mfmt_req.id,
                    ZmqStepResult(
                        output_token_ids=tokens,
                        is_final=final,
                        is_request_done=final,
                        finish_reasons=[FinishReason.LENGTH if final else FinishReason.NOT_FINISHED]
                        * 2,
                    ),
                )
            )
            assert proxy.dispatch_result_task()

        beam_req = GenerationRequest(
            [1, 2],
            SamplingParams(
                max_tokens=8,
                n=2,
                best_of=2,
                use_beam_search=True,
                exclude_input_from_output=False,
                detokenize=False,
            ),
            streaming=True,
        )
        beam_res = proxy.submit(beam_req)
        public_beam = RequestOutput._from_generation_result(beam_res)
        for tokens, final in (
            ([[97], [107]], False),
            ([[97, 98], [107, 108]], False),
            ([[97, 99], [107, 109]], True),
        ):
            proxy.result_queue.put(
                ZmqStepResponse(
                    beam_req.id,
                    beam_req.id,
                    ZmqStepResult(
                        output_token_ids=tokens,
                        is_final=final,
                        is_request_done=final,
                        finish_reasons=[FinishReason.LENGTH if final else FinishReason.NOT_FINISHED]
                        * 2,
                    ),
                )
            )
            assert proxy.dispatch_result_task()

        proxy._frontend_postproc_pool.shutdown()

        # Append-only streaming uses full snapshot for step 1 and final step,
        # and CompletionDelta for intermediate streaming steps (with logprob deltas).
        step1 = stream_res.queue.get(timeout=2)
        step2 = stream_res.queue.get(timeout=2)
        step3 = stream_res.queue.get(timeout=2)
        assert isinstance(step2.res, PostprocWorker.CompletionDelta)
        assert step2.res.token_ids_delta == [98, 99]
        public_stream._handle_response(step1)
        public_stream._handle_response(step2)
        assert public_stream.outputs[0].token_ids == [97, 98, 99]
        assert public_stream.outputs[0].logprobs == [lp1, lp2, lp3]
        assert public_stream.outputs[0].logprobs_diff == [lp2, lp3]
        public_stream._handle_response(step3)
        assert public_stream.outputs[0].token_ids == [97, 98, 99, 100]
        assert public_stream.outputs[0].logprobs == [lp1, lp2, lp3, lp4]

        # Custom single- and multi-sequence formatters stay on snapshot path so reversed text holds.
        f1 = fmt_res.queue.get(timeout=2)
        f2 = fmt_res.queue.get(timeout=2)
        f3 = fmt_res.queue.get(timeout=2)
        public_fmt._handle_response(f1)
        assert public_fmt.outputs[0].text == "a"
        public_fmt._handle_response(f2)
        assert public_fmt.outputs[0].text == "ba"
        public_fmt._handle_response(f3)
        assert public_fmt.outputs[0].text == "cba"

        for expected in (("a", "x"), ("ba", "yx"), ("cba", "zyx")):
            public_mfmt._handle_response(mfmt_res.queue.get(timeout=2))
            assert (public_mfmt.outputs[0].text, public_mfmt.outputs[1].text) == expected

        # Beam search with prompt echo excludes unchanged prefix on extension and exposes
        # rewritten suffixes on both distinct beams.
        b1 = beam_res.queue.get(timeout=2)
        b2 = beam_res.queue.get(timeout=2)
        b3 = beam_res.queue.get(timeout=2)
        public_beam._handle_response(b1)
        assert public_beam.outputs[0].token_ids == [1, 2, 97]
        assert public_beam.outputs[1].token_ids == [1, 2, 107]
        public_beam._handle_response(b2)
        assert public_beam.outputs[0].token_ids == [1, 2, 97, 98]
        assert public_beam.outputs[0].token_ids_diff == [98]
        assert public_beam.outputs[1].token_ids == [1, 2, 107, 108]
        assert public_beam.outputs[1].token_ids_diff == [108]
        public_beam._handle_response(b3)
        assert public_beam.outputs[0].token_ids == [1, 2, 97, 99]
        assert public_beam.outputs[0].token_ids_diff == [99]
        assert public_beam.outputs[1].token_ids == [1, 2, 107, 109]
        assert public_beam.outputs[1].token_ids_diff == [109]
    finally:
        proxy.shutdown()


def test_frontend_postproc_cancelled_formatter_keeps_shard_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1))

    def cancel_formatter(_record, _args):
        raise asyncio.CancelledError("cancelled in formatter")

    try:
        cancelled_req = GenerationRequest(
            [1],
            SamplingParams(max_tokens=8, detokenize=False),
            postproc_params=PostprocParams(
                post_processor=cancel_formatter,
                postproc_args=PostprocArgs(num_prompt_tokens=1),
            ),
        )
        ok_req = GenerationRequest([1], SamplingParams(max_tokens=8, detokenize=False))
        cancelled_res = proxy.submit(cancelled_req)
        ok_res = proxy.submit(ok_req)
        _dispatch(proxy, cancelled_req.id, "x", final=True)
        _dispatch(proxy, ok_req.id, "y", final=True)

        with pytest.raises(RequestError, match="cancelled in formatter"):
            cancelled_res.result(timeout=2)
        assert ok_res.result(timeout=2).outputs[0].token_ids == [ord("y")]
    finally:
        proxy.shutdown()


def test_frontend_postproc_unexpected_shard_exit_fails_and_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import frontend_postproc

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    released: list[object] = []
    monkeypatch.setattr(frontend_postproc, "release_undelivered_response", released.append)
    entered, release_exit = threading.Event(), threading.Event()
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1))

    def fatal_formatter(_record, _args):
        entered.set()
        assert release_exit.wait(5)
        raise SystemExit(1)

    try:
        fatal_req = GenerationRequest(
            [1],
            SamplingParams(max_tokens=8, detokenize=False),
            postproc_params=PostprocParams(
                post_processor=fatal_formatter,
                postproc_args=PostprocArgs(num_prompt_tokens=1),
            ),
        )
        queued_req = GenerationRequest([1], SamplingParams(max_tokens=8, detokenize=False))
        fatal_res = proxy.submit(fatal_req)
        queued_res = proxy.submit(queued_req)
        _dispatch(proxy, fatal_req.id, "a", final=True)
        assert entered.wait(2)
        _dispatch(proxy, queued_req.id, "b", final=True)
        shard_thread = proxy._frontend_postproc_pool._shards[0].thread
        orig_excepthook = threading.excepthook
        caught_excs: list[threading.ExceptHookArgs] = []

        def capture_shard_exit(args: threading.ExceptHookArgs) -> None:
            if args.thread is shard_thread:
                caught_excs.append(args)
            else:
                orig_excepthook(args)

        monkeypatch.setattr(threading, "excepthook", capture_shard_exit)
        release_exit.set()
        shard_thread.join(timeout=2)
        assert len(caught_excs) == 1 and caught_excs[0].exc_type is SystemExit

        with pytest.raises(EngineDeadError, match="exited unexpectedly"):
            fatal_res.result(timeout=2)
        with pytest.raises(EngineDeadError, match="exited unexpectedly"):
            queued_res.result(timeout=2)
        assert [r.client_id for r in released] == [queued_req.id]

        # Later submission to the dead shard fails immediately without hanging.
        late_req = GenerationRequest([1], SamplingParams(max_tokens=8, detokenize=False))
        late_res = proxy.submit(late_req)
        _dispatch(proxy, late_req.id, "c", final=True)
        with pytest.raises(EngineDeadError, match="exited unexpectedly"):
            late_res.result(timeout=2)
        assert [r.client_id for r in released] == [queued_req.id, late_req.id]
    finally:
        release_exit.set()
        proxy.shutdown()


def test_frontend_postproc_preserves_logits_and_echo_metrics_and_stop_strings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _Tokenizer())
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1, "tokenizer"))
    try:
        # 1. Requested generation and context logits survive frontend postprocessing.
        logits_req = GenerationRequest(
            [1],
            SamplingParams(
                max_tokens=4,
                detokenize=False,
                return_generation_logits=True,
                return_context_logits=True,
            ),
        )
        logits_res = proxy.submit(logits_req)
        gen_logits = torch.tensor([[[1.5, -0.5]]], dtype=torch.float32)
        ctx_logits = torch.tensor([[0.25, 0.75]], dtype=torch.float32)
        proxy.result_queue.put(
            ZmqStepResponse(
                logits_req.id,
                logits_req.id,
                ZmqStepResult(
                    output_token_ids=[[97]],
                    is_final=True,
                    is_request_done=True,
                    finish_reasons=[FinishReason.LENGTH],
                    generation_logits=gen_logits,
                    context_logits=ctx_logits,
                ),
            )
        )
        assert proxy.dispatch_result_task()
        done_logits = logits_res.result(timeout=2)
        assert done_logits.outputs[0].generation_logits is not None
        assert torch.equal(done_logits.outputs[0].generation_logits, gen_logits[0])
        assert done_logits.context_logits is not None
        assert torch.equal(done_logits.context_logits, ctx_logits)

        # 2. Formatted completion metrics exclude echoed prompt tokens.
        echo_fmt_req = GenerationRequest(
            [ord("p"), ord("q")],
            SamplingParams(max_tokens=4, exclude_input_from_output=False, detokenize=False),
            postproc_params=PostprocParams(
                post_processor=lambda record, _: {"len": record.outputs[0].length},
                postproc_args=PostprocArgs(num_prompt_tokens=2),
            ),
        )
        echo_fmt_res = proxy.submit(echo_fmt_req)
        _dispatch(proxy, echo_fmt_req.id, "z", final=True)
        done_echo_fmt = echo_fmt_res.result(timeout=2)
        assert done_echo_fmt.outputs[0]._postprocess_result == {"len": 1}
        assert len(done_echo_fmt.outputs[0].token_ids) == 1

        # 3. Stop-string matching skips the echoed prompt and stops on generated stop string.
        stop_sp = SamplingParams(
            max_tokens=8,
            exclude_input_from_output=False,
            stop=["STOP"],
            include_stop_str_in_output=False,
        )
        stop_sp._setup(_Tokenizer(), None, None)
        stop_req = GenerationRequest(
            [ord("S"), ord("T"), ord("O"), ord("P"), ord(":")],
            stop_sp,
            streaming=True,
        )
        stop_res = proxy.submit(stop_req)
        public_stop = RequestOutput._from_generation_result(stop_res)
        _dispatch(proxy, stop_req.id, "ok")
        _dispatch(proxy, stop_req.id, "STOP")
        proxy._frontend_postproc_pool.shutdown()
        first_chunk = stop_res.queue.get(timeout=2)
        second_chunk = stop_res.queue.get(timeout=2)
        assert not first_chunk.is_final
        public_stop._handle_response(first_chunk)
        assert public_stop.outputs[0].text == "STOP:ok"
        assert public_stop.outputs[0].finish_reason is None
        assert second_chunk.is_final
        public_stop._handle_response(second_chunk)
        assert public_stop.outputs[0].text == "STOP:ok"
        assert public_stop.outputs[0].finish_reason == "stop"
        assert public_stop.outputs[0].stop_reason == "STOP"
    finally:
        proxy.shutdown()


def test_frontend_postproc_non_incremental_prefix_rewrite_uses_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker
    from tensorrt_llm.llmapi.engine_client.result import CompletionOutput

    class _RewritingTokenizer:
        eos_token_id = 2
        pad_token_id = 0

        def decode(self, ids: list[int], **kwargs: object) -> str:
            if ids == [10]:
                return "a\ufffd"
            if ids == [10, 11]:
                return "a\u00e9!"
            if ids == [10, 11, 12]:
                return "a\u00e9!."
            raise AssertionError(f"Unexpected token sequence: {ids}")

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _RewritingTokenizer())
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1, "tokenizer"))
    try:
        req = GenerationRequest([1], SamplingParams(max_tokens=8), streaming=True)
        res = proxy.submit(req)
        public = RequestOutput._from_generation_result(res)
        for token_id, final in ((10, False), (11, False), (12, True)):
            proxy.result_queue.put(
                ZmqStepResponse(
                    req.id,
                    req.id,
                    ZmqStepResult(
                        output_token_ids=[[token_id]],
                        is_final=final,
                        is_request_done=final,
                        finish_reasons=[
                            FinishReason.LENGTH if final else FinishReason.NOT_FINISHED
                        ],
                    ),
                )
            )
            assert proxy.dispatch_result_task()
        proxy._frontend_postproc_pool.shutdown()
        first = res.queue.get(timeout=2)
        second = res.queue.get(timeout=2)
        third = res.queue.get(timeout=2)
        assert isinstance(second.res, CompletionOutput)
        public._handle_response(first)
        assert public.outputs[0].text == "a\ufffd"
        public._handle_response(second)
        assert public.outputs[0].text == "a\u00e9!"
        public._handle_response(third)
        assert public.outputs[0].text == "a\u00e9!."
    finally:
        proxy.shutdown()


def test_control_stats_mm_key_roundtrip_preserves_non_digest_hashes() -> None:
    from tensorrt_llm.executor.zmq_wire.control_stats import (
        kv_event_from_native,
        kv_event_to_native,
    )

    event = {
        "event_id": 10,
        "window_size": 0,
        "data": {
            "type": "stored",
            "parent_hash": None,
            "blocks": [
                {
                    "block_hash": 1,
                    "cache_level": 0,
                    "priority": 0,
                    "tokens": [],
                    "mm_keys": [
                        {"start_offset": 0, "hash": "deadbeef"},
                        {"start_offset": 1, "hash": "DEADBEEF"},
                        {"start_offset": 2, "hash": "de ad"},
                        {"start_offset": 3, "hash": ""},
                        {"start_offset": 4, "hash": "0102", "uuid": "u-4"},
                    ],
                }
            ],
        },
    }
    rebuilt = kv_event_to_native(kv_event_from_native(event))
    mm_keys = rebuilt["data"]["blocks"][0]["mm_keys"]
    assert [(k["start_offset"], k["hash"], k.get("uuid")) for k in mm_keys] == [
        (0, "deadbeef", None),
        (1, "DEADBEEF", None),
        (2, "de ad", None),
        (3, "", None),
        (4, "0102", "u-4"),
    ]
    bad = {
        "event_id": 11,
        "window_size": 0,
        "data": {
            "type": "stored",
            "parent_hash": None,
            "blocks": [
                {
                    "block_hash": 2,
                    "cache_level": 0,
                    "priority": 0,
                    "tokens": [],
                    "mm_keys": [{"start_offset": 0, "hash": "", "uuid": "u-1"}],
                }
            ],
        },
    }
    with pytest.raises(ValueError, match="non-digest hash and a distinct uuid"):
        kv_event_from_native(bad)

    # Native V1 key with 32-byte digest + lowercase uuid4().hex must populate protobuf uuid
    # (not hash!), while native V2 additive 4-tuple preserves both 32-byte digest and uuid.
    import uuid as uuid_mod

    from tensorrt_llm._utils import KVCacheEventSerializer

    digest32 = bytes(range(32))
    lower_uuid = uuid_mod.uuid4().hex

    class KVCacheStoredData:
        def __init__(self, blocks):
            self.parent_hash = None
            self.blocks = blocks

    native_block = SimpleNamespace(
        block_hash=9,
        tokens=[],
        lora_id=7,
        cache_salt=None,
        cache_level=0,
        priority=0,
        mm_keys=[
            (list(digest32), 0, lower_uuid),  # V1 3-tuple: uuid replaces hash
            (list(digest32), 1, lower_uuid, True),  # V2 4-tuple: additive digest + uuid
            (list(digest32), 2, None),  # digest only
        ],
    )
    base_block = SimpleNamespace(
        block_hash=10,
        tokens=[],
        lora_id=None,
        cache_salt=None,
        cache_level=0,
        priority=0,
        mm_keys=[],
    )
    native_event = SimpleNamespace(
        event_id=0,
        window_size=0,
        attention_dp_rank=None,
        data=KVCacheStoredData([native_block, base_block]),
    )
    pb_ev = kv_event_from_native(
        KVCacheEventSerializer.to_json_str(native_event), native_event=native_event
    )
    assert pb_ev.stored.blocks[0].HasField("lora_id") and pb_ev.stored.blocks[0].lora_id == 7
    assert not pb_ev.stored.blocks[1].HasField("lora_id")
    pb_keys = pb_ev.stored.blocks[0].mm_keys
    assert pb_keys[0].hash == b"" and pb_keys[0].HasField("uuid") and pb_keys[0].uuid == lower_uuid
    assert pb_keys[1].hash == digest32 and pb_keys[1].uuid == lower_uuid
    assert pb_keys[2].hash == digest32 and not pb_keys[2].HasField("uuid")
    rt_keys = kv_event_to_native(pb_ev)["data"]["blocks"][0]["mm_keys"]
    assert rt_keys[0] == {"type": "mm_key", "start_offset": 0, "hash": lower_uuid}
    assert rt_keys[1] == {
        "type": "mm_key",
        "start_offset": 1,
        "hash": digest32.hex(),
        "uuid": lower_uuid,
    }
    assert rt_keys[2] == {"type": "mm_key", "start_offset": 2, "hash": digest32.hex()}


def test_control_kv_events_preserve_v2_sha256_hex_hashes(
    live_control: tuple[_Worker, str, bytes, ZmqControlClient],
) -> None:
    from tensorrt_llm._utils import KVCacheEventSerializer

    worker, addr, key, _ = live_control
    parent_hex = bytes(range(32)).hex()
    block_hex = bytes(range(32, 64)).hex()
    token_digest_hex = bytes(range(128, 160)).hex()
    removed_hex = bytes(range(64, 96)).hex()
    updated_hex = bytes(range(96, 128)).hex()

    class KVCacheStoredData:
        def __init__(self, parent_hash, blocks):
            self.parent_hash = parent_hash
            self.blocks = blocks

    class KVCacheRemovedData:
        def __init__(self, block_hashes):
            self.block_hashes = block_hashes

    class KVCacheUpdatedData:
        def __init__(self, block_hash, cache_level, priority):
            self.block_hash = block_hash
            self.cache_level = cache_level
            self.priority = priority

    worker._kv_cache_events_serializer = lambda ev: json.dumps(KVCacheEventSerializer.serialize(ev))
    worker.events = [
        SimpleNamespace(
            event_id=0,
            window_size=0,
            attention_dp_rank=0,
            hash_algo="v2_sha256",
            data=KVCacheStoredData(
                parent_hex,
                [
                    SimpleNamespace(
                        block_hash=block_hex,
                        tokens=[
                            SimpleNamespace(token_id=42, token_extra_id=0),
                            SimpleNamespace(token_id=token_digest_hex, token_extra_id=7),
                        ],
                        cache_salt=None,
                        cache_level=0,
                        priority=50,
                        mm_keys=[],
                    )
                ],
            ),
        ),
        SimpleNamespace(
            event_id=1,
            window_size=0,
            attention_dp_rank=0,
            hash_algo="v2_sha256",
            data=KVCacheRemovedData([removed_hex]),
        ),
        SimpleNamespace(
            event_id=2,
            window_size=0,
            attention_dp_rank=0,
            hash_algo="v2_sha256",
            data=KVCacheUpdatedData(updated_hex, SimpleNamespace(old_value=0, new_value=1), None),
        ),
    ]
    proxy = _proxy("auto", key)
    proxy._connect_control(addr, key)
    try:
        events = proxy.get_kv_events(timeout=2.0)
        assert len(events) == 3
        stored, removed, updated = events
        assert stored["hash_algo"] == "v2_sha256"
        assert stored["data"]["parent_hash"] == parent_hex
        assert stored["data"]["blocks"][0]["block_hash"] == block_hex
        assert stored["data"]["blocks"][0]["tokens"] == [
            {"type": "unique_token", "token_id": 42, "token_extra_id": 0},
            {"type": "unique_token", "token_id": token_digest_hex, "token_extra_id": 7},
        ]
        assert removed["data"]["block_hashes"] == [removed_hex]
        assert updated["data"]["block_hash"] == updated_hex
        assert updated["data"]["cache_level"] == {
            "type": "event_diff",
            "old_value": 0,
            "new_value": 1,
        }
        from tensorrt_llm.executor.zmq_wire.control_stats import kv_event_from_native

        with pytest.raises(ValueError, match="cannot mix 64-bit integer and byte block hashes"):
            kv_event_from_native(
                {
                    "event_id": 3,
                    "window_size": 0,
                    "data": {"type": "removed", "block_hashes": [0, removed_hex]},
                }
            )
    finally:
        proxy.shutdown()


@pytest.mark.parametrize("action", ["suppress", "terminate"])
def test_non_streaming_prompt_echo_hook_withhold_keeps_nonnegative_length(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker
    from tensorrt_llm.llmapi.engine_client.postprocessor_hook import suppress

    class _WithholdHook:
        def __call__(self, chunk):
            return suppress() if action == "suppress" else terminate("blocked")

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _Tokenizer())
    monkeypatch.setattr(postproc_worker, "load_post_processor_hook", lambda _: _WithholdHook())
    proxy = _proxy("strict", os.urandom(32))
    proxy._configure_frontend_postproc(PostprocWorkerConfig(1, "tokenizer", "hook"))
    try:
        req = GenerationRequest(
            [ord("p"), ord("q")],
            SamplingParams(max_tokens=4, exclude_input_from_output=False),
            streaming=False,
        )
        res = proxy.submit(req)
        _dispatch(proxy, req.id, "x", final=True)
        proxy._frontend_postproc_pool.shutdown()
        chunk = res.queue.get(timeout=2)
        assert isinstance(chunk, PostprocWorker.Output)
        assert chunk.num_generated_tokens == 0
        assert chunk.res.length == 0
        assert chunk.res.token_ids == []
    finally:
        proxy.shutdown()


def test_attached_frontend_init_negotiation_failure_cleans_up_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    key = os.urandom(32)
    monkeypatch.setattr(
        GenerationExecutorFrontendProxy,
        "_connect_control",
        lambda self, addr, hmac_key: (_ for _ in ()).throw(
            StrictProtoWireError("negotiation failed")
        ),
    )
    with pytest.raises(StrictProtoWireError, match="negotiation failed"):
        GenerationExecutorFrontendProxy(
            {
                "request_addr": get_unique_ipc_addr(),
                "result_addrs": [get_unique_ipc_addr(), get_unique_ipc_addr()],
                "hmac_key": key.hex(),
                "control_addr": get_unique_ipc_addr(),
                "rpc_hmac_key": key.hex(),
            },
            frontend_id=1,
            postproc_worker_config=PostprocWorkerConfig(1),
        )
    assert not any(t.name.startswith("frontend_postproc_") for t in threading.enumerate())


def test_proxy_submit_resets_wire_generated_only_on_early_exit() -> None:
    from tensorrt_llm.llmapi.thinking_budget import ThinkingBudgetLogitsProcessor

    proxy = _proxy("strict", os.urandom(32))
    req = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            max_tokens=5,
            logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30]),
        ),
    )

    def mark_dead_on_start() -> None:
        proxy._engine_dead = True

    proxy._start_dispatch_threads = lambda: None
    proxy._get_logprob_params = lambda _r: (mark_dead_on_start(), None)[1]
    try:
        with pytest.raises(EngineDeadError):
            proxy.submit(req)
        assert req._wire_generated_only is False
        assert not proxy._results and not proxy._thinking_requests

        # Plain request preserves caller-set _wire_generated_only=True when submit fails.
        proxy._engine_dead = False
        proxy._get_logprob_params = lambda _r: None
        proxy.peer_protocol_minor = 1
        plain = GenerationRequest([1, 2], SamplingParams(max_tokens=5, watermarking=False))
        plain._wire_generated_only = True
        with pytest.raises(StrictProtoWireError, match=r"require protocol v1\.2"):
            proxy.submit(plain)
        assert plain._wire_generated_only is True
    finally:
        proxy.shutdown()


def test_control_get_load_reports_single_worker_active_requests() -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache_load import KvLoadTracker

    class _Manager:
        def get_primary_block_counts(self):
            return 4, 16

    tracker = KvLoadTracker(_Manager(), rank=0, enabled=True)
    tracker.begin_step([object()], attention_dp=False, capacity={"maxNumBlocks": 16})
    worker = _Worker()
    worker.engine.waiting_queue = []
    worker.engine.executor_request_queue = None
    worker.get_kv_cache_load = lambda: tracker.snapshot
    server = ZmqControlServer(worker, get_unique_ipc_addr(), os.urandom(32))
    load = server._get_load()
    assert load.running_requests == 1
    assert load.queued_requests == 0
    assert load.per_dp_rank[0].running_requests == 1
    assert load.kv_blocks_used == 4 and load.kv_blocks_total == 16


@pytest.mark.parametrize("mode", ["auto", "strict"])
def test_proxy_handshake_guards_v15_prompt_embeds_and_pagination(mode: str) -> None:
    """Peer minor < 5 rejects prompt_embeds and uses unpaginated GET_ITERATION_STATS."""
    import torch

    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request

    class _CaptureQueue:
        def __init__(self, key: bytes) -> None:
            self.hmac_key = key
            self.items: list[bytes] = []

        def send_raw(self, raw: bytes) -> None:
            self.items.append(raw)

    key = os.urandom(32)
    q = _CaptureQueue(key)
    token_ids, embeds = build_prompt_embeds(None, torch.ones(2, 4))
    req = GenerationRequest(token_ids, SamplingParams(max_tokens=4), prompt_embeds=embeds).set_id(1)
    dp_req = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=4),
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only",
            first_gen_tokens=[1],
            ctx_request_id=1,
            opaque_state=b"op",
            prompt_embeds=embeds.identity_only(),
        ),
    ).set_id(2)

    reset_global_wire_stats()
    for r in (req, dp_req):
        if mode == "strict":
            with pytest.raises(StrictProtoWireError, match=r"v1\.5"):
                proxy_send_request(q, r, mode=mode, peer_protocol_minor=4)
        else:
            assert proxy_send_request(q, r, mode=mode, peer_protocol_minor=4) is False
            assert q.items == []
    if mode == "auto":
        assert get_global_wire_stats()["pickle_fallbacks"] == 2

    # Plain request still succeeds against a v1.4 peer.
    plain = GenerationRequest([1, 2], SamplingParams(max_tokens=4)).set_id(3)
    assert proxy_send_request(q, plain, mode=mode, peer_protocol_minor=4) is True
    assert len(q.items) == 1 and isinstance(q.items[0], bytes)

    # Legacy v1.4 peer does not send max_count on GET_ITERATION_STATS.
    seen_reqs: list[control_pb2.GetIterationStatsRequest] = []

    class _StubControlClient:
        def call(self, method: ControlMethod, req_msg: object, timeout: float = 1.0) -> object:
            assert method == ControlMethod.GET_ITERATION_STATS
            assert isinstance(req_msg, control_pb2.GetIterationStatsRequest)
            seen_reqs.append(req_msg)
            return control_pb2.GetIterationStatsResponse(stats=[stats_pb2.IterationStats(iter=7)])

        def close(self) -> None:
            pass

    proxy = _proxy(mode, key)
    proxy._proto_control_client = _StubControlClient()
    proxy.peer_protocol_minor = 4
    rows = proxy.get_stats(timeout=1.0)
    assert [r["iter"] for r in rows] == [7]
    assert len(seen_reqs) == 1
    assert seen_reqs[0].consume is True and seen_reqs[0].max_count == 0


def test_control_stats_lazy_conversion_history_and_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy _StatsEntry converts only requested rows while preserving history, tail, ADP, and since_iter."""
    from tensorrt_llm.executor.zmq_wire import control as control_mod

    # 1. Lazy conversion complexity: 10,000 rows, first page max_count=512 converts only 512 rows.
    convert_calls = 0
    orig_convert = control_mod.iteration_stats_from_native

    def _counting_convert(row: dict) -> stats_pb2.IterationStats:
        nonlocal convert_calls
        convert_calls += 1
        return orig_convert(row)

    monkeypatch.setattr(control_mod, "iteration_stats_from_native", _counting_convert)

    worker = _Worker()
    worker.llm_args.iter_stats_max_iterations = 1000
    worker.engine.max_stats_len = -1
    worker.stats = [{"iter": i} for i in range(10_000)]
    server = ZmqControlServer(worker, get_unique_ipc_addr(), os.urandom(32))

    first = server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=512)
    )
    assert len(first.stats) == 512
    assert convert_calls == 512
    assert first.HasField("remaining_count") and first.remaining_count == 9488

    # 2. History ahead of consumption + shared materialization.
    convert_calls = 0
    worker2 = _Worker()
    worker2.llm_args.iter_stats_max_iterations = 3
    worker2.engine.max_stats_len = -1
    worker2.stats = [{"iter": i} for i in range(10)]
    server2 = ZmqControlServer(worker2, get_unique_ipc_addr(), os.urandom(32))

    page1 = server2._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=2)
    )
    assert [s.iter for s in page1.stats] == [0, 1]
    assert page1.remaining_count == 8
    assert convert_calls == 2

    # History peek sees latest 3 rows [7, 8, 9] immediately even before consuming [2..9].
    peek_resp = server2._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [s.iter for s in peek_resp.stats] == [7, 8, 9]
    assert convert_calls == 5  # +3 for [7, 8, 9]

    # Consuming remaining 8 rows only converts [2..6] (5 rows); [7, 8, 9] reuse materialized protos!
    rest = server2._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=8)
    )
    assert [s.iter for s in rest.stats] == [2, 3, 4, 5, 6, 7, 8, 9]
    assert rest.remaining_count == 0
    assert convert_calls == 10

    # 3. Partial tail protection across history-only polls & new native batches, plus ADP siblings.
    worker3 = _Worker()
    worker3.llm_args.iter_stats_max_iterations = 4
    worker3.engine.max_stats_len = 2
    worker3.stats = [
        {"iter": 1, "attentionDpRank": 0},
        {"iter": 1, "attentionDpRank": 1},
        {"iter": 2, "attentionDpRank": 0},
        {"iter": 2, "attentionDpRank": 1},
        {"iter": 3, "attentionDpRank": 0},
    ]
    server3 = ZmqControlServer(worker3, get_unique_ipc_addr(), os.urandom(32))
    p1 = server3._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=2)
    )
    assert [(s.iter, s.rank) for s in p1.stats] == [(1, 0), (1, 1)]
    assert p1.remaining_count == 3

    # Inject new rows and perform history-only poll; pinned tail must NOT be evicted.
    worker3.stats = [{"iter": i, "attentionDpRank": 0} for i in range(4, 12)]
    hist = server3._get_iteration_stats(control_pb2.GetIterationStatsRequest(consume=False))
    assert [s.iter for s in hist.stats] == [8, 9, 10, 11]

    p2 = server3._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=2)
    )
    assert [(s.iter, s.rank) for s in p2.stats] == [(2, 0), (2, 1)]
    assert p2.remaining_count == 1
    p3 = server3._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=1)
    )
    assert [(s.iter, s.rank) for s in p3.stats] == [(3, 0)]
    assert p3.remaining_count == 0

    # 4. since_iter skips large ineligible prefix without materializing it, preserves ADP siblings,
    #    and fetches again when buffered eligible < max_count.
    convert_calls = 0
    worker4 = _Worker()
    worker4.llm_args.iter_stats_max_iterations = 100
    worker4.engine.max_stats_len = -1
    worker4.stats = [{"iter": i, "attentionDpRank": 0} for i in range(50)] + [
        {"iter": 50, "attentionDpRank": 0},
        {"iter": 50, "attentionDpRank": 1},
    ]
    server4 = ZmqControlServer(worker4, get_unique_ipc_addr(), os.urandom(32))
    r_since = server4._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, since_iter=49, max_count=1)
    )
    assert [(s.iter, s.rank) for s in r_since.stats] == [(50, 0)]
    assert not r_since.HasField("remaining_count")
    assert convert_calls == 1

    # Add a new row; next request asks max_count=2 while only 1 eligible is buffered -> fetches!
    worker4.stats = [{"iter": 51, "attentionDpRank": 0}]
    r_since2 = server4._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, since_iter=49, max_count=2)
    )
    assert [(s.iter, s.rank) for s in r_since2.stats] == [(50, 1), (51, 0)]


def test_proxy_stats_finite_snapshot_pagination_and_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Proxy paginates a finite snapshot without looping on continuous producers and honors timeouts."""
    import time

    key = os.urandom(32)

    # 1. Continuous producer: worker appends fresh rows on every drain; proxy stops at initial snapshot.
    worker = _Worker()
    worker.llm_args.iter_stats_max_iterations = 100
    worker.engine.max_stats_len = -1
    next_iter = 0

    def _producing_fetch() -> list[dict]:
        nonlocal next_iter
        if next_iter == 0:
            batch = [{"iter": i} for i in range(1200)]
            next_iter = 1200
            return batch
        batch = [{"iter": next_iter}]
        next_iter += 1
        return batch

    worker.fetch_stats = _producing_fetch
    addr = get_unique_ipc_addr()
    server = ZmqControlServer(worker, addr, key)
    server.start()
    proxy = _proxy("strict", key)
    try:
        proxy._connect_control(addr, key)
        rows = proxy.get_stats(timeout=2.0)
        assert [r["iter"] for r in rows] == list(range(1200))
        # Exact 3 pages (512 + 512 + 176): no extra drain happened for the final partial page!
        assert next_iter == 1200

        # Next call fetches the next batch cleanly.
        rows2 = proxy.get_stats(timeout=0)
        assert [r["iter"] for r in rows2] == [1200]
        rows3 = proxy.get_stats(timeout=None)
        assert [r["iter"] for r in rows3] == [1201]
    finally:
        proxy.shutdown()
        server.close()

    # 2. Empty queue respects timeout=0 / timeout=None (1 poll) and raises TimeoutError on hung page.
    calls: list[tuple[int, float]] = []

    class _TimeoutStubClient:
        def __init__(self, fail_on_call: int | None = None) -> None:
            self._n = 0
            self._fail_on_call = fail_on_call

        def call(self, method: ControlMethod, req_msg: object, timeout: float = 1.0) -> object:
            self._n += 1
            calls.append((req_msg.max_count, timeout))
            if self._fail_on_call == self._n:
                raise TimeoutError("Control RPC GET_ITERATION_STATS timed out")
            if self._fail_on_call == 2 and self._n == 1:
                return control_pb2.GetIterationStatsResponse(
                    stats=[stats_pb2.IterationStats(iter=0)],
                    remaining_count=10,
                )
            return control_pb2.GetIterationStatsResponse(stats=[], remaining_count=0)

        def close(self) -> None:
            pass

    proxy2 = _proxy("strict", key)
    proxy2.peer_protocol_minor = 5
    proxy2._proto_control_client = _TimeoutStubClient()
    assert proxy2.get_stats(timeout=0) == []
    assert proxy2.get_stats(timeout=None) == []
    assert len(calls) == 2

    # Mid-drain failure on page 4 delivers pages 1-3 immediately (zero client row buffering)
    # and replays only page 4's consume_token on the next call.
    class _RecoveringPage4TimeoutStubClient:
        def __init__(self) -> None:
            self._n = 0
            self.tokens: list[int] = []

        def call(self, method: ControlMethod, req_msg: object, timeout: float = 1.0) -> object:
            self._n += 1
            self.tokens.append(int(req_msg.consume_token))
            if self._n == 1:
                return control_pb2.GetIterationStatsResponse(
                    stats=[stats_pb2.IterationStats(iter=10), stats_pb2.IterationStats(iter=11)],
                    remaining_count=6,
                )
            if self._n == 2:
                return control_pb2.GetIterationStatsResponse(
                    stats=[stats_pb2.IterationStats(iter=12), stats_pb2.IterationStats(iter=13)],
                    remaining_count=4,
                )
            if self._n == 3:
                return control_pb2.GetIterationStatsResponse(
                    stats=[stats_pb2.IterationStats(iter=14), stats_pb2.IterationStats(iter=15)],
                    remaining_count=2,
                )
            if self._n == 4:
                raise TimeoutError("Control RPC GET_ITERATION_STATS timed out")
            if self._n == 5:
                return control_pb2.GetIterationStatsResponse(
                    stats=[stats_pb2.IterationStats(iter=16), stats_pb2.IterationStats(iter=17)],
                    remaining_count=0,
                )
            return control_pb2.GetIterationStatsResponse(stats=[], remaining_count=0)

        def close(self) -> None:
            pass

    proxy2._ITERATION_STATS_PAGE_SIZE = 2
    stub_p4 = _RecoveringPage4TimeoutStubClient()
    proxy2._proto_control_client = stub_p4
    first_chunk = proxy2.get_stats(timeout=2.0)
    assert [r["iter"] for r in first_chunk] == [10, 11, 12, 13, 14, 15]
    assert not hasattr(proxy2, "_pending_control_stats")
    second_chunk = proxy2.get_stats(timeout=2.0)
    assert [r["iter"] for r in second_chunk] == [16, 17]
    assert stub_p4.tokens[3] == stub_p4.tokens[4]
    proxy2._ITERATION_STATS_PAGE_SIZE = 512

    # Unified timeout budget across lock acquisition + all pages:
    # (a) Contended lock with timeout=0 returns [] immediately without blocking for holder.
    holder_acquired = threading.Event()
    release_holder = threading.Event()

    def _hold_lock() -> None:
        assert proxy2._control_stats_lock.acquire()
        try:
            holder_acquired.set()
            release_holder.wait(timeout=2.0)
        finally:
            proxy2._control_stats_lock.release()

    holder_t = threading.Thread(target=_hold_lock)
    holder_t.start()
    try:
        assert holder_acquired.wait(timeout=5.0)
        assert proxy2.get_stats(timeout=0) == []
        # Holder still owns _control_stats_lock -> timeout=0 returned immediately without waiting.
        assert not release_holder.is_set()
        assert not proxy2._control_stats_lock.acquire(blocking=False)
    finally:
        release_holder.set()
        holder_t.join(timeout=5.0)

    # (b) Real ZMQ server + client: server consumes page 2 then holds reply past client timeout;
    #     retry replays the exact same consume_token and recovers ALL rows with zero data loss.
    slow_worker = _Worker()
    slow_worker.llm_args.iter_stats_max_iterations = 100
    slow_worker.stats = [{"iter": i} for i in (1, 2, 3, 4)]
    slow_addr = get_unique_ipc_addr()
    slow_server = ZmqControlServer(slow_worker, slow_addr, key)
    orig_send = slow_server._send
    delayed_once = {"done": False}
    send_count = {"n": 0}
    page2_intercepted = threading.Event()
    release_page2 = threading.Event()

    def _delayed_page2_send(socket: object, identity: bytes, reply: bytes) -> None:
        send_count["n"] += 1
        # Call 1 = GET_INFO, Call 2 = page 1 ([1, 2]), Call 3 = page 2 ([3, 4] already consumed!)
        if send_count["n"] == 3 and not delayed_once["done"]:
            delayed_once["done"] = True
            page2_intercepted.set()
            assert release_page2.wait(timeout=5.0)
        orig_send(socket, identity, reply)

    slow_server._send = _delayed_page2_send  # type: ignore[method-assign]
    slow_server.start()
    real_proxy = _proxy("strict", key)
    real_proxy._ITERATION_STATS_PAGE_SIZE = 2
    real_proxy._ITERATION_STATS_RPC_HEADROOM_S = 0.25
    try:
        real_proxy._connect_control(slow_addr, key)
        # Page 1 ([1, 2]) is delivered immediately while page 2 ([3, 4]) times out after server pop.
        delivered_p1 = real_proxy.get_stats(timeout=0.05)
        assert [r["iter"] for r in delivered_p1] == [1, 2]
        assert page2_intercepted.wait(timeout=5.0)
        release_page2.set()
        # Retry with sufficient budget replays page 2's consume_token -> [3, 4] intact!
        real_proxy._ITERATION_STATS_RPC_HEADROOM_S = 1.0
        recovered_real = real_proxy.get_stats(timeout=1.0)
        assert [r["iter"] for r in recovered_real] == [3, 4]
        assert real_proxy.get_stats(timeout=0.0) == []
    finally:
        release_page2.set()
        if real_proxy._proto_control_client is not None:
            real_proxy._proto_control_client.close()
        if real_proxy._proto_admin_client is not None:
            real_proxy._proto_admin_client.close()
        slow_server.close()

    # (c) Repeated consecutive failures after page 1 buffer ZERO rows and always replay page 2's token.
    class _AlwaysFailPage2Client:
        def __init__(self) -> None:
            self._n = 0
            self.tokens: list[int] = []

        def call(self, method: ControlMethod, req_msg: object, timeout: float = 1.0) -> object:
            self._n += 1
            self.tokens.append(int(req_msg.consume_token))
            if self._n == 1:
                return control_pb2.GetIterationStatsResponse(
                    stats=[stats_pb2.IterationStats(iter=1), stats_pb2.IterationStats(iter=2)],
                    remaining_count=10,
                )
            raise TimeoutError("Control RPC GET_ITERATION_STATS timed out")

        def close(self) -> None:
            pass

    proxy_bounded = _proxy("strict", key)
    proxy_bounded.peer_protocol_minor = 5
    proxy_bounded._ITERATION_STATS_PAGE_SIZE = 2
    stub_fail = _AlwaysFailPage2Client()
    proxy_bounded._proto_control_client = stub_fail
    # First call delivers page 1 immediately and records only page 2's token.
    assert [r["iter"] for r in proxy_bounded.get_stats(timeout=0.5)] == [1, 2]
    for _ in range(10):
        with pytest.raises(TimeoutError, match="timed out"):
            proxy_bounded.get_stats(timeout=0.5)
        assert not hasattr(proxy_bounded, "_pending_control_stats")
    # Every retry re-sent the exact same in-flight page-2 consume_token.
    assert len(set(stub_fail.tokens[1:])) == 1

    # (c2) Server replay cache never silently evicts unacknowledged non-empty pages, ignores
    #      empty responses, and rejects the 33rd concurrent unacknowledged client before popping.
    cap_worker = _Worker()
    cap_worker.llm_args.iter_stats_max_iterations = 200
    cap_worker.stats = [{"iter": i} for i in range(40)]
    cap_server = ZmqControlServer(cap_worker, get_unique_ipc_addr(), key)
    resp_a = cap_server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=2, consume_token=1),
        client_id=b"client-a",
    )
    assert [s.iter for s in resp_a.stats] == [0, 1]
    for idx in range(31):
        r = cap_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=10 + idx),
            client_id=f"other-{idx}".encode(),
        )
        assert len(r.stats) == 1
    # 33rd distinct client is rejected BEFORE popping remaining stats [33..39].
    with pytest.raises(RuntimeError, match="replay cache full"):
        cap_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=999),
            client_id=b"overflow-client",
        )
    # Client A's unacknowledged page is still replayable with zero data loss.
    replayed_a = cap_server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=2, consume_token=1),
        client_id=b"client-a",
    )
    assert [s.iter for s in replayed_a.stats] == [0, 1]
    # Once client-a advances past token=1 and drains empty, its slot is released; empty responses
    # never consume cache slots.
    cap_server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=100, consume_token=2),
        client_id=b"client-a",
    )
    empty_a = cap_server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=10, consume_token=3),
        client_id=b"client-a",
    )
    assert list(empty_a.stats) == []
    assert b"client-a" not in cap_server._last_consume_by_client

    # (c3) Departed clients release replay slots (both clean close() and abrupt TTL expiry) while
    #      a live client's pending failed page still replays intact with zero data loss.
    dep_worker = _Worker()
    dep_worker.llm_args.iter_stats_max_iterations = 200
    dep_worker.stats = [{"iter": i} for i in range(100)]
    dep_addr = get_unique_ipc_addr()
    dep_server = ZmqControlServer(dep_worker, dep_addr, key)
    dep_orig_send = dep_server._send
    dep_intercepted = threading.Event()
    dep_release = threading.Event()
    live_client = ZmqControlClient(dep_addr, key, timeout=1.0)
    dep_send_n = {"n": 0}

    def _dep_intercept_live_p2(socket: object, identity: bytes, reply: bytes) -> None:
        dep_send_n["n"] += 1
        # Call 1 = live client page 1 ([0, 1]), Call 2 = live client page 2 ([2, 3] held!).
        if dep_send_n["n"] == 2:
            dep_intercepted.set()
            assert dep_release.wait(timeout=5.0)
        dep_orig_send(socket, identity, reply)

    dep_server._send = _dep_intercept_live_p2  # type: ignore[method-assign]
    dep_server.start()
    try:
        r_live_p1 = live_client.call(
            ControlMethod.GET_ITERATION_STATS,
            control_pb2.GetIterationStatsRequest(consume=True, max_count=2, consume_token=101),
            timeout=1.0,
        )
        assert isinstance(r_live_p1, control_pb2.GetIterationStatsResponse)
        assert [s.iter for s in r_live_p1.stats] == [0, 1]
        # Live client's page 2 times out after the server pops [2, 3] into its replay cache.
        with pytest.raises(TimeoutError):
            live_client.call(
                ControlMethod.GET_ITERATION_STATS,
                control_pb2.GetIterationStatsRequest(consume=True, max_count=2, consume_token=102),
                timeout=0.25,
            )
        assert dep_intercepted.wait(timeout=5.0)
        dep_release.set()

        # 36 distinct short-lived clients each drain non-empty rows and depart cleanly via close().
        for idx in range(36):
            short_client = ZmqControlClient(dep_addr, key, timeout=1.0)
            try:
                r_short = short_client.call(
                    ControlMethod.GET_ITERATION_STATS,
                    control_pb2.GetIterationStatsRequest(
                        consume=True, max_count=1, consume_token=200 + idx
                    ),
                    timeout=1.0,
                )
                assert isinstance(r_short, control_pb2.GetIterationStatsResponse)
                assert len(r_short.stats) == 1
            finally:
                short_client.close()

        # Only the live client's pending slot remains; departed clients did not block capacity.
        wait_deadline = time.monotonic() + 2.0
        while len(dep_server._last_consume_by_client) != 1 and time.monotonic() < wait_deadline:
            time.sleep(0.01)
        assert len(dep_server._last_consume_by_client) == 1
        # Live client retries its failed page 2 token and recovers [2, 3] with zero data loss!
        replayed_live = live_client.call(
            ControlMethod.GET_ITERATION_STATS,
            control_pb2.GetIterationStatsRequest(consume=True, max_count=2, consume_token=102),
            timeout=1.0,
        )
        assert isinstance(replayed_live, control_pb2.GetIterationStatsResponse)
        assert [s.iter for s in replayed_live.stats] == [2, 3]
    finally:
        dep_release.set()
        live_client.close()
        dep_server.close()

    # Abruptly crashed clients (no close()) expire past replay_cache_ttl_s only under capacity
    # pressure: idle live clients still replay past TTL when un-evicted, read-only consume=False
    # queries (even with consume_token set) preserve history & replay slots, and any token actually
    # evicted under TTL capacity pressure raises RequestError rather than silently popping new rows.
    import tensorrt_llm.executor.zmq_wire.control as control_module

    ttl_clock = [1000.0]
    with monkeypatch.context() as mp:
        mp.setattr(control_module.time, "monotonic", lambda: ttl_clock[0])
        ttl_worker = _Worker()
        ttl_worker.llm_args.iter_stats_max_iterations = 200
        ttl_worker.stats = [{"iter": i} for i in range(60)]
        ttl_server = ZmqControlServer(
            ttl_worker, get_unique_ipc_addr(), key, replay_cache_ttl_s=30.0
        )
        live_resp = ttl_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=2, consume_token=77),
            client_id=b"live-client",
        )
        assert [s.iter for s in live_resp.stats] == [0, 1]
        # Read-only history queries (with or without consume_token) never clear pending replay
        # and still return history rows.
        for ro_req in (
            control_pb2.GetIterationStatsRequest(consume=False, max_count=2, consume_token=77),
            control_pb2.GetIterationStatsRequest(consume=False, max_count=2, consume_token=0),
        ):
            ro_resp = ttl_server._get_iteration_stats(ro_req, client_id=b"live-client")
            assert [s.iter for s in ro_resp.stats] == [0, 1]
        # Silent idle live client past TTL still replays intact when cache is not full.
        ttl_clock[0] = 1100.0
        idle_replay = ttl_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=2, consume_token=77),
            client_id=b"live-client",
        )
        assert [s.iter for s in idle_replay.stats] == [0, 1]

        # Fill remaining 31 slots with crashed clients at t=1100s.
        for idx in range(31):
            ttl_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(
                    consume=True, max_count=1, consume_token=500 + idx
                ),
                client_id=f"crashed-{idx}".encode(),
            )
        # Live client refreshes liveness via another control RPC at t=1120s; crashed clients go silent.
        ttl_clock[0] = 1120.0
        ttl_server._dispatch(
            ControlMethod.HEALTH, control_pb2.HealthRequest(), client_id=b"live-client"
        )
        # At t=1135s, crashed clients (age 35s >= 30s) expire under capacity pressure while
        # live-client (age 15s < 30s) stays intact!
        ttl_clock[0] = 1135.0
        new_resp = ttl_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=900),
            client_id=b"fresh-client",
        )
        assert [s.iter for s in new_resp.stats] == [33]
        assert b"live-client" in ttl_server._last_consume_by_client
        live_replay = ttl_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=2, consume_token=77),
            client_id=b"live-client",
        )
        assert [s.iter for s in live_replay.stats] == [0, 1]
        # An evicted crashed client waking up and retrying its expired token fails loudly with
        # RequestError WITHOUT consuming row [34]!
        with pytest.raises(RequestError, match="replay token expired"):
            ttl_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=500),
                client_id=b"crashed-0",
            )
        next_fresh = ttl_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=901),
            client_id=b"fresh-client-2",
        )
        assert [s.iter for s in next_fresh.stats] == [34]

        # Tombstone retention-horizon regression: use small caps and a short TTL with a
        # patched monotonic clock. Tombstones remain strictly bounded and reject retries
        # throughout the retention horizon; once the oldest tombstones cross the horizon,
        # they are purged so new identities are admitted without permanently wedging the
        # cache, while newer tombstones inside the horizon still raise RequestError.
        overflow_worker = _Worker()
        overflow_worker.llm_args.iter_stats_max_iterations = 100
        overflow_worker.stats = [{"iter": i} for i in range(40)]
        overflow_server = ZmqControlServer(
            overflow_worker,
            get_unique_ipc_addr(),
            key,
            replay_cache_ttl_s=10.0,
            tombstone_retention_s=30.0,
        )
        mp.setattr(overflow_server, "_MAX_REPLAY_CLIENTS", 2)
        mp.setattr(overflow_server, "_MAX_EXPIRED_TOMBSTONES", 4)
        ttl_clock[0] = 2000.0
        # t=2000: fill active slots (overflow-0, overflow-1).
        r_first = overflow_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=1),
            client_id=b"overflow-0",
        )
        assert [s.iter for s in r_first.stats] == [0]
        overflow_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=2),
            client_id=b"overflow-1",
        )
        # t=2015: evict overflow-0, overflow-1 into tombstones (evicted_at=2015).
        ttl_clock[0] = 2015.0
        overflow_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=3),
            client_id=b"overflow-2",
        )
        overflow_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=4),
            client_id=b"overflow-3",
        )
        # t=2030: evict overflow-2, overflow-3 into tombstones (evicted_at=2030), hitting cap=4.
        ttl_clock[0] = 2030.0
        overflow_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=5),
            client_id=b"overflow-4",
        )
        overflow_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=6),
            client_id=b"overflow-5",
        )
        assert len(overflow_server._expired_consume_tokens) == 4
        assert b"overflow-0" in overflow_server._expired_consume_tokens
        # t=2041: active entries are past TTL (11s >= 10s), but all 4 tombstones are still
        # within the 30s retention horizon (oldest age 26s < 30s) -> fail closed without
        # dropping any in-horizon tombstone.
        ttl_clock[0] = 2041.0
        with pytest.raises(RuntimeError, match="replay cache full"):
            overflow_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=99),
                client_id=b"overflow-burst",
            )
        with pytest.raises(RequestError, match="replay token expired"):
            overflow_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=1),
                client_id=b"overflow-0",
            )
        # t=2046: oldest tombstones (evicted_at=2015, age 31s >= 30s) cross the retention
        # horizon and are purged; expired active entries are evicted and a new identity is
        # admitted without consuming skipped rows.
        ttl_clock[0] = 2046.0
        admitted = overflow_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=100),
            client_id=b"overflow-admitted",
        )
        assert [s.iter for s in admitted.stats] == [6]
        assert len(overflow_server._expired_consume_tokens) == 4
        assert b"overflow-0" not in overflow_server._expired_consume_tokens
        # Expired token still inside the retention horizon (overflow-2, evicted_at=2030, age 16s)
        # STILL raises RequestError without consuming row [7].
        with pytest.raises(RequestError, match="replay token expired"):
            overflow_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=3),
                client_id=b"overflow-2",
            )
        # Retries after the horizon (overflow-0) are no longer rejected and read row [7].
        post_horizon = overflow_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=1),
            client_id=b"overflow-0",
        )
        assert [s.iter for s in post_horizon.stats] == [7]

    # Backward compatibility: client close() against an older server that replies
    # ERROR_CODE_UNSUPPORTED with matching method & call_id accepts the reply and
    # completes without entering the reply-timeout path or raising.
    old_worker = _Worker()
    old_worker.llm_args.iter_stats_max_iterations = 100
    old_worker.stats = [{"iter": 1}]
    old_addr = get_unique_ipc_addr()
    old_server = ZmqControlServer(old_worker, old_addr, key)
    orig_reply = old_server._reply
    legacy_unsupported_methods: list[int] = []
    unsupported_reply_sent = threading.Event()

    def _legacy_reply(
        method: int, call_id: int, payload: bytes, *, client_id: bytes = b""
    ) -> bytes:
        if method == control_module._METHOD_RELEASE_STATS_REPLAY:
            legacy_unsupported_methods.append(method)
            body = control_module._error(
                common_pb2.ERROR_CODE_UNSUPPORTED,
                f"Unknown ControlService method {method}",
                field="control",
            )
            unsupported_reply_sent.set()
            return control_module.pack_raw_frame(
                control_module.ChannelTag.CONTROL_MESSAGE,
                method,
                control_module._CALL_ID.pack(call_id) + body,
                key,
            )
        return orig_reply(method, call_id, payload, client_id=client_id)

    old_server._reply = _legacy_reply  # type: ignore[method-assign]
    old_server.start()
    legacy_client = ZmqControlClient(old_addr, key, timeout=1.0)
    orig_release = legacy_client._release_stats_replay_on_close
    release_accepted: list[bool] = []
    release_completed = threading.Event()

    def _observe_release(socket: zmq.Socket) -> bool:
        accepted = orig_release(socket)
        release_accepted.append(accepted)
        release_completed.set()
        return accepted

    legacy_client._release_stats_replay_on_close = _observe_release  # type: ignore[method-assign]
    try:
        r_old = legacy_client.call(
            ControlMethod.GET_ITERATION_STATS,
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=1),
            timeout=1.0,
        )
        assert isinstance(r_old, control_pb2.GetIterationStatsResponse)
        assert [s.iter for s in r_old.stats] == [1]
    finally:
        close_err: list[BaseException] = []

        def _close_legacy() -> None:
            try:
                legacy_client.close()
            except BaseException as exc:
                close_err.append(exc)

        closer = threading.Thread(target=_close_legacy, daemon=True)
        closer.start()
        closer.join(timeout=5.0)
        old_server.close()
    assert not closer.is_alive(), "legacy_client.close() did not finish within protective timeout"
    assert not close_err
    assert unsupported_reply_sent.wait(timeout=5.0)
    assert release_completed.wait(timeout=5.0)
    assert control_module._METHOD_RELEASE_STATS_REPLAY in legacy_unsupported_methods
    assert release_accepted == [True]

    import tensorrt_llm.llmapi.engine_client.proxy as proxy_module

    # Client-side retry horizon + server-side consume_deadline_host_clock_ns enforcement:
    # proxy stamps every tokenized consume request with a server-clock deadline anchored to the
    # initial attempt, clamps retry RPC timeouts to the remaining horizon budget, clears inflight
    # state with RequestError when the horizon expires, and the server rejects any delayed
    # in-flight retry arriving past consume_deadline_host_clock_ns without popping fresh rows
    # (even if the tombstone has already expired).
    horizon_tokens: list[int] = []
    horizon_timeouts: list[float] = []
    horizon_deadlines: list[int] = []
    horizon_clock = [500.0]

    class _HorizonStubClient:
        def __init__(self) -> None:
            self._calls = 0

        def call(
            self,
            method: ControlMethod,
            req_msg: control_pb2.GetIterationStatsRequest,
            timeout: float = 1.0,
        ) -> control_pb2.GetIterationStatsResponse:
            self._calls += 1
            horizon_tokens.append(int(req_msg.consume_token))
            horizon_timeouts.append(timeout)
            horizon_deadlines.append(int(req_msg.consume_deadline_host_clock_ns))
            if self._calls <= 2:
                raise TimeoutError("transient control timeout")
            if self._calls == 3:
                # Simulate queuing past the clamped horizon deadline before send.
                horizon_clock[0] = 530.5
                raise TimeoutError("queued past horizon deadline")
            return control_pb2.GetIterationStatsResponse(
                stats=[stats_pb2.IterationStats(iter=99)],
                remaining_count=0,
            )

        def close(self) -> None:
            pass

    proxy_horizon = _proxy("strict", key)
    proxy_horizon.peer_protocol_minor = 5
    proxy_horizon._INFLIGHT_STATS_RETRY_HORIZON_S = 30.0
    proxy_horizon._server_host_clock_offset_ns = 100_000_000_000  # server = client + 100s
    proxy_horizon._proto_control_client = _HorizonStubClient()
    with monkeypatch.context() as mp:
        mp.setattr(proxy_module.time, "monotonic", lambda: horizon_clock[0])
        with pytest.raises(TimeoutError):
            proxy_horizon.get_stats(timeout=0.05)
        # Inside horizon (age 10s < 30s): retries the exact same consume_token and server deadline.
        horizon_clock[0] = 510.0
        with pytest.raises(TimeoutError):
            proxy_horizon.get_stats(timeout=0.05)
        assert len(horizon_tokens) == 2 and horizon_tokens[0] == horizon_tokens[1]
        assert horizon_deadlines[0] == 630_000_000_000
        assert horizon_deadlines[1] == horizon_deadlines[0]
        # Near horizon edge (age 29s, 1s left) with a large caller timeout (90s):
        # retry RPC timeout MUST be clamped to remaining horizon (1.0s), NOT 91.0s;
        # when queuing crosses the horizon deadline, proxy clears inflight state and
        # raises RequestError.
        horizon_clock[0] = 529.0
        with pytest.raises(RequestError, match="retry horizon exceeded"):
            proxy_horizon.get_stats(timeout=90.0)
        assert len(horizon_tokens) == 3 and horizon_tokens[2] == horizon_tokens[0]
        assert horizon_timeouts[2] == pytest.approx(1.0)
        assert horizon_deadlines[2] == horizon_deadlines[0]
        assert proxy_horizon._inflight_stats_page is None
        # Also verify direct pre-call rejection when age >= horizon before calling client.call.
        proxy_horizon._inflight_stats_page = (horizon_tokens[0], 512, 500.0)
        horizon_clock[0] = 530.0
        with pytest.raises(RequestError, match="retry horizon exceeded"):
            proxy_horizon.get_stats(timeout=0.05)
        assert len(horizon_tokens) == 3
        # Subsequent poll starts cleanly with a brand-new token and fresh server deadline.
        recovered_rows = proxy_horizon.get_stats(timeout=0.05)
        assert [r["iter"] for r in recovered_rows] == [99]
        assert len(horizon_tokens) == 4 and horizon_tokens[3] != horizon_tokens[0]
        assert horizon_deadlines[3] == 660_000_000_000

    # Server-side queueing delay past tombstone expiry: even if a retry frame was sent at t=299s
    # and the server only executes it at t=361s (after the tombstone expired at t=360s),
    # consume_deadline_host_clock_ns rejects it with RequestError without consuming fresh rows.
    delayed_clock = [1000.0]
    with monkeypatch.context() as mp:
        mp.setattr(control_module.time, "monotonic", lambda: delayed_clock[0])
        delayed_worker = _Worker()
        delayed_worker.llm_args.iter_stats_max_iterations = 200
        delayed_worker.stats = [{"iter": i} for i in range(60)]
        delayed_server = ZmqControlServer(
            delayed_worker, get_unique_ipc_addr(), key, replay_cache_ttl_s=60.0
        )
        server_info = delayed_server._get_info()
        assert server_info.server.host_clock_ns == 1_000_000_000_000
        delayed_deadline_ns = server_info.server.host_clock_ns + 300_000_000_000
        # t=1000s: client A consumes iter 0, reply lost.
        init_resp = delayed_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(
                consume=True,
                max_count=1,
                consume_token=777,
                consume_deadline_host_clock_ns=delayed_deadline_ns,
            ),
            client_id=b"delayed-client-a",
        )
        assert [s.iter for s in init_resp.stats] == [0]
        # Fill remaining 31 replay slots at t=1050s, then evict client A at t=1060s.
        delayed_clock[0] = 1050.0
        for idx in range(delayed_server._MAX_REPLAY_CLIENTS - 1):
            delayed_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(
                    consume=True, max_count=1, consume_token=idx + 1
                ),
                client_id=f"filler-{idx}".encode(),
            )
        delayed_clock[0] = 1060.0
        delayed_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=999),
            client_id=b"evictor-c",
        )
        # Advance to t=1361s (past tombstone expiry at t=1060+300=1360s): the delayed in-flight
        # retry sent at t=1299s carries consume_deadline_host_clock_ns=1300s and MUST be
        # rejected by the server without popping fresh rows.
        delayed_clock[0] = 1361.0
        with pytest.raises(RequestError, match="expired before server execution"):
            delayed_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(
                    consume=True,
                    max_count=1,
                    consume_token=777,
                    consume_deadline_host_clock_ns=delayed_deadline_ns,
                ),
                client_id=b"delayed-client-a",
            )
        # Verify the next unread row (iter=33) was NOT consumed by the rejected delayed retry.
        fresh_resp = delayed_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=888),
            client_id=b"delayed-client-a",
        )
        assert [s.iter for s in fresh_resp.stats] == [33]

    # Short server protection windows + exact equality boundary:
    # 1. Server advertises stats_replay_horizon_ms via GET_INFO; proxy caps its retry horizon.
    # 2. Server rejects requests whose deadline exceeds its protection window, and rejects at
    #    the exact boundary now == deadline (consistent with tombstone expiry >= retention).
    short_clock = [1000.0]
    with monkeypatch.context() as mp:
        mp.setattr(control_module.time, "monotonic", lambda: short_clock[0])
        short_worker = _Worker()
        short_worker.llm_args.iter_stats_max_iterations = 200
        short_worker.stats = [{"iter": i} for i in range(60)]
        short_addr = get_unique_ipc_addr()
        short_server = ZmqControlServer(
            short_worker,
            short_addr,
            key,
            replay_cache_ttl_s=10.0,
            tombstone_retention_s=30.0,
        )
        short_info = short_server._get_info()
        assert short_info.server.stats_replay_horizon_ms == 40_000
        # Over-long deadline (1300s on a 40s window) is rejected before consuming anything.
        with pytest.raises(RequestError, match="exceeds server replay protection window"):
            short_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(
                    consume=True,
                    max_count=1,
                    consume_token=1,
                    consume_deadline_host_clock_ns=1_300_000_000_000,
                ),
                client_id=b"short-client",
            )
        # Valid 40s deadline: accepted at t=1000s, evicted at t=1010s, rejected at exact
        # boundary t=1040s (now == deadline AND tombstone expiry) without consuming fresh rows.
        short_deadline_ns = 1_040_000_000_000
        s0 = short_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(
                consume=True,
                max_count=1,
                consume_token=101,
                consume_deadline_host_clock_ns=short_deadline_ns,
            ),
            client_id=b"short-a",
        )
        assert [s.iter for s in s0.stats] == [0]
        short_clock[0] = 1005.0
        for idx in range(short_server._MAX_REPLAY_CLIENTS - 1):
            short_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(
                    consume=True, max_count=1, consume_token=idx + 1
                ),
                client_id=f"sf-{idx}".encode(),
            )
        short_clock[0] = 1010.0
        short_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=999),
            client_id=b"short-evictor",
        )
        short_clock[0] = 1040.0
        with pytest.raises(RequestError, match="expired before server execution"):
            short_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(
                    consume=True,
                    max_count=1,
                    consume_token=101,
                    consume_deadline_host_clock_ns=short_deadline_ns,
                ),
                client_id=b"short-a",
            )
        s_next = short_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=1, consume_token=202),
            client_id=b"short-a",
        )
        assert [s.iter for s in s_next.stats] == [33]
        # Verify live proxy _connect_control() adopts stats_replay_horizon_ms == 40.0s.
        short_server.start()
        short_proxy = _proxy("strict", key)
        try:
            short_proxy._connect_control(short_addr, key)
            assert short_proxy._inflight_stats_retry_horizon_s == pytest.approx(40.0)
        finally:
            short_proxy.shutdown()
            short_server.close()

    # (d) Multi-page RPCs with FULL pages share ONE shrinking rpc_deadline and stop when budget ends.

    page_timeouts: list[float] = []
    virtual_now = [100.0]

    class _SlowPagesStubClient:
        def __init__(self) -> None:
            self._n = 0

        def call(self, method: ControlMethod, req_msg: object, timeout: float = 1.0) -> object:
            self._n += 1
            page_timeouts.append(timeout)
            virtual_now[0] += 0.04
            base = (self._n - 1) * 2
            return control_pb2.GetIterationStatsResponse(
                stats=[
                    stats_pb2.IterationStats(iter=base + 1),
                    stats_pb2.IterationStats(iter=base + 2),
                ],
                remaining_count=20,
            )

        def close(self) -> None:
            pass

    proxy3 = _proxy("strict", key)
    proxy3.peer_protocol_minor = 5
    proxy3._ITERATION_STATS_PAGE_SIZE = 2
    proxy3._ITERATION_STATS_RPC_HEADROOM_S = 0.09
    proxy3._proto_control_client = _SlowPagesStubClient()
    with monkeypatch.context() as mp:
        mp.setattr(proxy_module.time, "monotonic", lambda: virtual_now[0])
        bounded_rows = proxy3.get_stats(timeout=0.02)
    # Budget = 0.02 + 0.09 = 0.11s -> 3 pages at timeouts [0.11, 0.07, 0.03], then budget exhausted.
    assert [r["iter"] for r in bounded_rows] == [1, 2, 3, 4, 5, 6]
    assert page_timeouts == pytest.approx([0.11, 0.07, 0.03])
    assert all(b < a for a, b in zip(page_timeouts, page_timeouts[1:]))

    # Concurrent get_stats() calls on the same proxy are serialized by _control_stats_lock.
    in_flight = 0
    max_concurrent = 0
    first_in_call = threading.Event()
    second_contending = threading.Event()
    release_first = threading.Event()

    class _TrackingLock:
        def __init__(self) -> None:
            self._inner = threading.Lock()

        def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
            if first_in_call.is_set() and self._inner.locked():
                second_contending.set()
            return self._inner.acquire(blocking=blocking, timeout=timeout)

        def release(self) -> None:
            self._inner.release()

    class _ConcurrentStubClient:
        def call(self, method: ControlMethod, req_msg: object, timeout: float = 1.0) -> object:
            nonlocal in_flight, max_concurrent
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            try:
                if req_msg.max_count == 512:
                    if not first_in_call.is_set():
                        first_in_call.set()
                        assert release_first.wait(timeout=5.0)
                    return control_pb2.GetIterationStatsResponse(
                        stats=[stats_pb2.IterationStats(iter=1)],
                        remaining_count=1,
                    )
                return control_pb2.GetIterationStatsResponse(
                    stats=[stats_pb2.IterationStats(iter=2)],
                    remaining_count=0,
                )
            finally:
                in_flight -= 1

        def close(self) -> None:
            pass

    proxy2._control_stats_lock = _TrackingLock()  # type: ignore[assignment]
    proxy2._proto_control_client = _ConcurrentStubClient()
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            f1 = pool.submit(proxy2.get_stats, 1.0)
            assert first_in_call.wait(timeout=5.0)
            f2 = pool.submit(proxy2.get_stats, 1.0)
            assert second_contending.wait(timeout=5.0)
            assert in_flight == 1
            release_first.set()
            assert [r["iter"] for r in f1.result(timeout=5.0)] == [1, 2]
            assert [r["iter"] for r in f2.result(timeout=5.0)] == [1, 2]
        finally:
            release_first.set()
    assert max_concurrent == 1


def test_control_stats_malformed_entry_quarantine_preserves_valid_rows_and_history() -> None:
    """Malformed stats entries are quarantined without losing earlier page rows or poisoning history."""
    key = os.urandom(32)
    for label, rows, page_size, expected_valid in (
        ("first_page", [{"iter": -1}, {"iter": 2}, {"iter": 3}], 2, [2, 3]),
        ("middle_page", [{"iter": 1}, {"iter": 2}, {"iter": -1}, {"iter": 4}], 2, [1, 2, 4]),
        ("last_page", [{"iter": 1}, {"iter": 2}, {"iter": 3}, {"iter": -1}], 2, [1, 2, 3]),
    ):
        worker = _Worker()
        worker.llm_args.iter_stats_max_iterations = 100
        worker.stats = list(rows)
        server = ZmqControlServer(worker, get_unique_ipc_addr(), key)

        collected: list[int] = []
        saw_error = False
        for _ in range(6):
            try:
                resp = server._get_iteration_stats(
                    control_pb2.GetIterationStatsRequest(consume=True, max_count=page_size)
                )
            except ValueError:
                saw_error = True
                continue
            if not resp.stats:
                break
            collected.extend(s.iter for s in resp.stats)
        assert saw_error, f"{label}: expected ValueError for malformed row"
        assert collected == expected_valid, f"{label}: valid rows must not be lost"

        # History query succeeds cleanly after quarantine (never permanently poisoned).
        hist = server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
        )
        assert [s.iter for s in hist.stats] == expected_valid

    # Native non-destructive peek path (engine.stats_lock + engine.stats) quarantines BOTH
    # middle and head bad rows without duplicating history on subsequent peeks.
    for rows_case, expected_case in (
        ([{"iter": 1}, {"iter": -1}, {"iter": 3}], [1, 3]),
        ([{"iter": -1}, {"iter": 2}, {"iter": 3}], [2, 3]),
    ):
        peek_worker = _Worker()
        peek_worker.llm_args.iter_stats_max_iterations = 100
        peek_worker.engine.stats_lock = threading.Lock()
        peek_worker.engine.stats = list(rows_case)
        peek_worker.stats = peek_worker.engine.stats
        peek_server = ZmqControlServer(peek_worker, get_unique_ipc_addr(), key)
        with pytest.raises(ValueError):
            peek_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
            )
        for _ in range(2):
            peek_ok = peek_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
            )
            assert [s.iter for s in peek_ok.stats] == expected_case
        consumed_ok = peek_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=10)
        )
        assert [s.iter for s in consumed_ok.stats] == expected_case

    # Copy-returning peeker with a malformed per_rank_dict head row quarantines cleanly on peek
    # and never loses valid subsequent rows on destructive drain.
    from tensorrt_llm.executor.base_worker import BaseWorker

    copy_worker = _Worker()
    copy_worker._stats_serializer = BaseWorker._stats_serializer
    copy_worker.llm_args.iter_stats_max_iterations = 100
    copy_rows = [
        ("per_rank_dict", {"iter": "bad"}),
        ("per_rank_dict", {"iter": 2}),
        ("per_rank_dict", {"iter": 3}),
    ]
    copy_worker.engine.peek_latest_iteration_stats = lambda: [
        (tag, dict(payload)) for tag, payload in copy_rows
    ]
    copy_worker.stats = list(copy_rows)
    copy_server = ZmqControlServer(copy_worker, get_unique_ipc_addr(), key)
    with pytest.raises(TypeError):
        copy_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
        )
    peek_copy = copy_server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
    )
    assert [s.iter for s in peek_copy.stats] == [2, 3]
    consume_copy = copy_server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=10)
    )
    assert [s.iter for s in consume_copy.stats] == [2, 3]

    # Direct destructive consume after an earlier clean peek with a malformed head in the new batch
    # raises once, quarantines the bad head, and preserves all valid drained rows.
    direct_worker = _Worker()
    direct_worker._stats_serializer = BaseWorker._stats_serializer
    direct_worker.llm_args.iter_stats_max_iterations = 100
    direct_state = {
        "rows": [("per_rank_dict", {"iter": 1})],
    }
    direct_worker.engine.peek_latest_iteration_stats = lambda: [
        (tag, dict(payload)) for tag, payload in direct_state["rows"]
    ]
    direct_server = ZmqControlServer(direct_worker, get_unique_ipc_addr(), key)
    first_peek = direct_server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
    )
    assert [s.iter for s in first_peek.stats] == [1]
    direct_worker.stats = [
        ("per_rank_dict", {"iter": "bad"}),
        ("per_rank_dict", {"iter": 2}),
        ("per_rank_dict", {"iter": 3}),
    ]
    with pytest.raises(TypeError):
        direct_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=10)
        )
    recovered_direct = direct_server._get_iteration_stats(
        control_pb2.GetIterationStatsRequest(consume=True, max_count=10)
    )
    assert [s.iter for s in recovered_direct.stats] == [2, 3]

    # Evicted head with unvisited malformed row promoted to head must not duplicate overlapping rows.
    evict_worker = _Worker()
    evict_worker._stats_serializer = BaseWorker._stats_serializer
    evict_worker.llm_args.iter_stats_max_iterations = 100
    evict_rows = [("per_rank_dict", {"iter": v}) for v in (1, "bad", 3)]
    evict_worker.engine.peek_latest_iteration_stats = lambda: [
        (tag, dict(payload)) for tag, payload in evict_rows
    ]
    evict_server = ZmqControlServer(evict_worker, get_unique_ipc_addr(), key)
    assert [
        s.iter
        for s in evict_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False, max_count=1)
        ).stats
    ] == [1]
    evict_rows.pop(0)
    evict_rows.append(("per_rank_dict", {"iter": 4}))
    with pytest.raises(TypeError):
        evict_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
        )
    for _ in range(2):
        assert [
            s.iter
            for s in evict_server._get_iteration_stats(
                control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
            ).stats
        ] == [1, 3, 4]

    # Type-strict quarantine matching: float 1.0 must NEVER quarantine valid int 1, while NaN matches.
    type_worker = _Worker()
    type_worker._stats_serializer = BaseWorker._stats_serializer
    type_worker.llm_args.iter_stats_max_iterations = 100
    type_rows: list[tuple[str, dict]] = [("per_rank_dict", {"iter": 1.0})]
    type_worker.engine.peek_latest_iteration_stats = lambda: [
        (tag, dict(payload)) for tag, payload in type_rows
    ]
    type_worker.fetch_stats = lambda: list(type_rows)
    type_server = ZmqControlServer(type_worker, get_unique_ipc_addr(), key)
    with pytest.raises(TypeError):
        type_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
        )
    type_rows[:] = [("per_rank_dict", {"iter": 1}), ("per_rank_dict", {"iter": 2})]
    assert [
        s.iter
        for s in type_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
        ).stats
    ] == [1, 2]
    assert [
        s.iter
        for s in type_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=10, consume_token=1)
        ).stats
    ] == [1, 2]

    # When the only overlapping row between prev and current is unconvertible,
    # structural suffix-prefix matching must prevent double-promoting it and evicting valid history.
    bad_overlap_worker = _Worker()
    bad_overlap_worker._stats_serializer = BaseWorker._stats_serializer
    bad_overlap_worker.llm_args.iter_stats_max_iterations = 5
    bad_overlap_rows: list[tuple[str, dict]] = [
        ("per_rank_dict", {"iter": v}) for v in (1, 2, "bad")
    ]
    bad_overlap_worker.engine.peek_latest_iteration_stats = lambda: [
        (tag, dict(payload)) for tag, payload in bad_overlap_rows
    ]
    bad_overlap_worker.fetch_stats = lambda: (
        [bad_overlap_rows.pop(0) for _ in range(len(bad_overlap_rows))]
    )
    bad_overlap_server = ZmqControlServer(bad_overlap_worker, get_unique_ipc_addr(), key)
    assert [
        s.iter
        for s in bad_overlap_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False, max_count=1)
        ).stats
    ] == [1]
    bad_overlap_rows[:] = [("per_rank_dict", {"iter": v}) for v in ("bad", 4, 5)]
    with pytest.raises(TypeError):
        bad_overlap_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=10)
        )
    assert [
        s.iter
        for s in bad_overlap_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=True, max_count=10)
        ).stats
    ] == [4, 5]
    assert [
        s.iter
        for s in bad_overlap_server._get_iteration_stats(
            control_pb2.GetIterationStatsRequest(consume=False, max_count=10)
        ).stats
    ] == [1, 2, 4, 5]


def test_control_stats_codec_differential_fidelity() -> None:
    """Optimized control_stats codec matches reference descriptor-walk codec byte-for-byte."""
    import json
    import math
    from datetime import datetime

    from google.protobuf.descriptor import FieldDescriptor

    from tensorrt_llm.executor.zmq_wire.control_stats import (
        _ENUM_PREFIX,
        _NATIVE_STATS_NAMES,
        iteration_stats_from_native,
        iteration_stats_to_native,
    )

    def _ref_native_name(msg: object, field: FieldDescriptor) -> str:
        return _NATIVE_STATS_NAMES.get(msg.DESCRIPTOR.name, {}).get(field.name, field.json_name)

    def _ref_encode_fields(msg: object, row: dict) -> dict:
        extras = row.copy()
        for field in msg.DESCRIPTOR.fields:
            key = _ref_native_name(msg, field)
            value = row.get(key)
            if value is None:
                continue
            if field.message_type is not None:
                child = getattr(msg, field.name)
                if field.is_repeated:
                    remainder = [_ref_encode_fields(child.add(), item) for item in value]
                else:
                    child.SetInParent()
                    remainder = _ref_encode_fields(child, value)
                if any(remainder):
                    extras[key] = remainder
                    continue
            else:
                if field.enum_type is not None and isinstance(value, str):
                    enum_value = field.enum_type.values_by_name.get(
                        _ENUM_PREFIX[field.name] + value.upper()
                    )
                    if enum_value is None:
                        continue
                    value = enum_value.number
                setattr(msg, field.name, value)
                if not field.has_presence and value == field.default_value:
                    continue
            extras.pop(key)
        return extras

    def _ref_from_native(row: dict) -> stats_pb2.IterationStats:
        msg = stats_pb2.IterationStats()
        extras = _ref_encode_fields(msg, row)
        timestamp = row.get("timestamp")
        if timestamp:
            try:
                try:
                    dt = datetime.fromisoformat(timestamp)
                except ValueError:
                    dt = datetime.strptime(timestamp, "%m-%d-%Y %H:%M:%S.%f")
                msg.wall_time_unix_ms = int(dt.timestamp() * 1000)
            except (ValueError, OverflowError, OSError):
                pass
        if "rank" not in row and row.get("attentionDpRank") is not None:
            msg.rank = row["attentionDpRank"]
        kv_stats = extras.pop("kvIterStats", None)
        if kv_stats is not None:
            msg.kv_iter_stats_json = json.dumps(
                kv_stats, separators=(",", ":"), sort_keys=True
            ).encode()
        if extras:
            msg.native_extra_json = json.dumps(
                extras, separators=(",", ":"), sort_keys=True
            ).encode()
        return msg

    class _IntSub(int):
        pass

    class _FloatSub(float):
        pass

    samples = [
        {
            "iter": 0,
            "timestamp": "12-04-2026 07:05:01.123456",
            "iterLatencyMS": 0.0,
            "numActiveRequests": 0,
            "numQueuedRequests": 0,
            "attentionDpRank": 0,
            "kvCacheStats": {"maxNumBlocks": 100, "freeNumBlocks": 0, "usedNumBlocks": 100},
            "inflightBatchingStats": {},
            "specDecodingStats": {"numDraftTokens": 0, "acceptanceLength": 1.5},
            "schedulerMode": "overlap",
            "requestStats": [
                {
                    "id": 42,
                    "stage": "GENERATION_IN_PROGRESS",
                    "numGeneratedTokens": 0,
                    "scheduled": True,
                    "paused": False,
                    "customExtra": {"k": [1, 2]},
                }
            ],
            "kvIterStats": {"32": {"alloc": 4}},
            "unknownScalar": "hello",
        },
        {
            "iter": 9,
            "timestamp": "2026-12-04T07:05:01.654321+00:00",
            "rank": 2,
            "schedulerMode": "non_overlap",
            "requestStats": [{"id": 7, "stage": "CONTEXT_IN_PROGRESS"}],
        },
        {
            "iter": 10,
            "timestamp": "not-a-timestamp",
            "attentionDpRank": 3,
        },
        # Edge cases: -0.0, pre-epoch negative timestamp, missing fractional seconds,
        # empty repeated, None values, and scalar subclasses.
        {
            "iter": _IntSub(0),
            "timestamp": "12-04-1960 07:05:01.123",
            "iterLatencyMS": -0.0,
            "hostStepTimeMS": _FloatSub(0.0),
            "numActiveRequests": None,
            "requestStats": [],
        },
        {
            "iter": 11,
            "timestamp": "12-04-2026 07:05:01",
            "iterLatencyMS": 0,
        },
    ]

    def _ref_decode_fields(msg: object, extras: dict) -> dict:
        row = extras.copy()
        for field, value in msg.ListFields():
            key = _ref_native_name(msg, field)
            if field.type == FieldDescriptor.TYPE_MESSAGE:
                if field.is_repeated:
                    extra_items = row.get(key)
                    if extra_items is None:
                        row[key] = [_ref_decode_fields(item, {}) for item in value]
                    else:
                        row[key] = [
                            _ref_decode_fields(item, extra)
                            for item, extra in zip(value, extra_items)
                        ]
                else:
                    row[key] = _ref_decode_fields(value, row.get(key, {}))
            elif field.enum_type is not None:
                enum_val = field.enum_type.values_by_number.get(value)
                if enum_val is not None:
                    short = enum_val.name.removeprefix(_ENUM_PREFIX[field.name])
                    row.setdefault(key, short if field.name == "stage" else short.lower())
            elif field.type != FieldDescriptor.TYPE_BYTES:
                row.setdefault(key, value)
        return row

    def _ref_to_native(msg: stats_pb2.IterationStats) -> dict:
        extras = json.loads(msg.native_extra_json) if msg.HasField("native_extra_json") else {}
        row = _ref_decode_fields(msg, extras)
        if msg.HasField("kv_iter_stats_json"):
            row["kvIterStats"] = json.loads(msg.kv_iter_stats_json)
        if "attentionDpRank" in row:
            row.pop("rank", None)
        return row

    for row in samples:
        expected_proto = _ref_from_native(row)
        actual_proto = iteration_stats_from_native(row)
        assert actual_proto.SerializeToString(
            deterministic=True
        ) == expected_proto.SerializeToString(deterministic=True)
        assert actual_proto.wall_time_unix_ms == expected_proto.wall_time_unix_ms
        if isinstance(row.get("iterLatencyMS"), float):
            assert math.copysign(1.0, actual_proto.iter_latency_ms) == math.copysign(
                1.0, expected_proto.iter_latency_ms
            )
        decoded = iteration_stats_to_native(actual_proto)
        expected_decoded = _ref_to_native(expected_proto)
        assert decoded == expected_decoded
        for key, expected in row.items():
            if expected is None or expected == []:
                continue
            assert key in decoded, f"missing key {key!r}"

    # Non-string truthy timestamp preserves reference TypeError.
    with pytest.raises(TypeError):
        iteration_stats_from_native({"iter": 12, "timestamp": 123})
