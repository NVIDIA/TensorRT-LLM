# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor side of the context head split (runtime_hooks.HeadSplitSink).

With a sink, every attention-DP rank adds its forwarded chunks' row to the batch-size all-gather of ``_can_queue`` (no
new collective), and right before the model forward hands the sink the plan built from the last gathered rows. Without a
sink the all-gather payload and the forward are today's."""

import inspect
import types
from collections import Counter

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.head_split_plan import (
    ROW_FIELDS,
    ROW_LAYOUT_ID,
    build_plan,
    chunk_pairs,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only


CAP, STG, OCAP = 512 << 20, 1536 << 20, 128 << 20
# the gathered constants, FUSE ratio 1.0, kept ratio 1.0, no kept-count mask, planner greedy, push_path 0 (_Sink has
# none), the row-layout id
CONSTS = (16, CAP, STG, OCAP, 1000, 1000, 0, 0, 0, ROW_LAYOUT_ID)


class _Sink:
    num_kv_heads = 16
    rx_cap, stg_cap, o_cap = CAP, STG, OCAP

    def share_kv_bytes(self, new_len, prefix_len):
        return 2 * -(-(prefix_len + new_len) // 32) * 4096

    def o_bytes(self, new_len):
        return -(-(new_len * 2048) // 4096) * 4096

    def __init__(self):
        self.plans = []

    def fuse_takes(self, q_lens, kv_lens, pure_context):
        return pure_context

    def rx_bytes(self, new_len, prefix_len):
        return 256 * (prefix_len + new_len) + 1024 * new_len

    def set_plan(self, plan):
        self.plans.append(plan)


def _req(rid, d, n):
    return types.SimpleNamespace(
        py_request_id=rid, context_current_position=d, context_chunk_size=n, is_dummy=False
    )


def _peer_rows():
    """Ranks 1-7: shallow 4 k chunks (rank 0 is the caller)."""
    return [(200 + r, 4096, 0, 1, chunk_pairs(4096, 0), 4096) + CONSTS for r in range(1, 8)]


def _deep_row():
    return (100, 2048, 500_000, 1, chunk_pairs(2048, 500_000), 2048) + CONSTS


class _Dist:
    rank = 0

    def __init__(self, peers):
        self.peers, self.sent = peers, []

    def tp_allgather_int64(self, values):
        self.sent.append(list(values))
        width = len(values)
        rows = [list(values)] + [([1] + list(p))[:width] for p in self.peers]
        return np.asarray(rows, dtype=np.int64)


def _executor(sink):
    ex = object.__new__(PyExecutor)
    ex.enable_attention_dp = True
    ex._head_split = sink
    ex._head_split_rows = None
    ex._head_split_step = 0
    ex._head_split_logged = 0
    ex._head_split_stats = Counter()
    ex._head_split_report_t = 0.0
    ex.dist = _Dist(_peer_rows())
    ex.kv_connector_manager = types.SimpleNamespace(
        capacity_only=False
    )  # served: Mooncake moves KV
    return ex


def test_can_queue_gathers_the_forwarded_chunks_row_with_the_batch_size():
    ex = _executor(_Sink())
    batch = types.SimpleNamespace(batch_size=1, context_requests=[_req(100, 500_000, 2048)])
    assert PyExecutor._can_queue(ex, batch) == (True, True)
    assert ex.dist.sent == [[1] + list(_deep_row())]
    assert ex._head_split_rows[0] == list(_deep_row())
    assert [tuple(r) for r in ex._head_split_rows[1:]] == _peer_rows()


def test_without_a_sink_the_gather_payload_is_the_batch_size_alone():
    ex = _executor(None)
    batch = types.SimpleNamespace(batch_size=2, context_requests=[_req(100, 500_000, 2048)])
    assert PyExecutor._can_queue(ex, batch) == (True, True)
    assert ex.dist.sent == [[2]]
    assert ex._head_split_rows is None


def test_the_plan_comes_from_the_last_gathered_rows_and_consumes_them():
    sink = _Sink()
    ex = _executor(sink)
    batch = types.SimpleNamespace(batch_size=1, context_requests=[_req(100, 500_000, 2048)])
    # the first call sees a deep chunk the KV connector then takes out (it parks on a prefix load): no plan
    PyExecutor._can_queue(ex, batch)
    PyExecutor._can_queue(
        ex, types.SimpleNamespace(batch_size=1, context_requests=[_req(5, 0, 4096)])
    )
    assert PyExecutor._take_head_split_plan(ex) is None and ex._head_split_step == 1
    PyExecutor._can_queue(ex, batch)  # before the KV connector's take
    PyExecutor._can_queue(ex, batch)  # the last call before the forward
    rows = ex._head_split_rows
    plan = PyExecutor._take_head_split_plan(ex)
    assert plan == build_plan(2, rows, sink) and plan is not None
    assert [c.owner_rank for c in plan.chunks] == [0]
    assert ex._head_split_rows is None and ex._head_split_step == 2
    # a forward without gathered rows gets no plan and does not count as a step
    assert PyExecutor._take_head_split_plan(ex) is None and ex._head_split_step == 2


def test_a_forward_with_a_generation_request_cannot_own_a_split():
    ex = _executor(_Sink())
    batch = types.SimpleNamespace(
        batch_size=2, context_requests=[_req(100, 500_000, 2048)], generation_requests=[object()]
    )
    PyExecutor._can_queue(ex, batch)
    assert ex.dist.sent[-1][4] == 0  # fuse_ok: not a pure context forward
    assert PyExecutor._take_head_split_plan(ex) is None


def test_without_a_kv_connector_there_is_no_plan():
    ex = _executor(_Sink())
    ex.kv_connector_manager = None  # the only _can_queue then runs before prepare_resources
    PyExecutor._can_queue(
        ex, types.SimpleNamespace(batch_size=1, context_requests=[_req(100, 500_000, 2048)])
    )
    assert PyExecutor._take_head_split_plan(ex) is None and ex._head_split_step == 1


def test_a_rank_with_no_context_work_still_takes_the_plan_as_a_helper():
    sink = _Sink()
    ex = _executor(sink)
    ex.dist = _Dist([_deep_row()] + _peer_rows()[1:])
    PyExecutor._can_queue(ex, types.SimpleNamespace(batch_size=1, context_requests=[]))
    assert ex.dist.sent == [[1, -1, 0, 0, 0, 0, 0] + list(CONSTS)]
    assert len(ex.dist.sent[0]) == 1 + len(ROW_FIELDS)
    plan = PyExecutor._take_head_split_plan(ex)
    assert [c.owner_rank for c in plan.chunks] == [1]
    assert 0 in {s.helper_rank for s in plan.shares}  # the emptiest rank has the most room


def test_the_sink_gets_the_plan_first_in_the_forward_step():
    # first: nothing that can fail on one rank runs before the step counter advances (the digest needs it on every rank)
    src = inspect.getsource(PyExecutor._forward_step)
    plan = src.index("head_split.set_plan(self._take_head_split_plan())")
    assert (
        plan
        < src.index("_log_ctx_pairs")
        < src.index("forward_rows.before_forward(scheduled_requests)")
        < src.index("self.model_engine.forward(")
    )
    assert src.count("set_plan(") == 1


def test_the_engagement_line_counts_plans_owners_shares_and_declines(monkeypatch):
    """Also: steps where an above-mean rank's deepest chunk is not worth splitting, and owners charged a ratio > 1."""
    lines = []
    monkeypatch.setattr(py_executor_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
    clock = [100.0]
    monkeypatch.setattr(py_executor_module.time, "monotonic", lambda: clock[0])
    ex = _executor(_Sink())
    ex._head_split_report_t = 100.0
    deep = types.SimpleNamespace(batch_size=1, context_requests=[_req(100, 500_000, 2048)])
    for _ in range(3):
        PyExecutor._can_queue(ex, deep)
        PyExecutor._take_head_split_plan(ex)
    # one more split whose owner's call runs FUSE at a predicted 1.25x: charged (the deep step's gain survives it)
    ex._head_split.fuse_ratio = lambda q_lens, kv_lens: 1.25
    PyExecutor._can_queue(ex, deep)
    assert PyExecutor._take_head_split_plan(ex) is not None
    del ex._head_split.fuse_ratio
    # the deep rank's call is declined: no plan, counted as declined
    ex._head_split.fuse_takes = lambda q_lens, kv_lens, pure_context: False
    PyExecutor._can_queue(ex, deep)
    assert PyExecutor._take_head_split_plan(ex) is None
    ex._head_split.fuse_takes = lambda q_lens, kv_lens, pure_context: pure_context
    # the deep rank's deepest chunk is 1 k: not worth splitting, counted as skipped
    PyExecutor._can_queue(
        ex, types.SimpleNamespace(batch_size=1, context_requests=[_req(100, 900_000, 1024)])
    )
    assert PyExecutor._take_head_split_plan(ex) is None
    assert not [m for m in lines if m.startswith("context head split over")]
    clock[0] = 161.0
    PyExecutor._can_queue(
        ex, types.SimpleNamespace(batch_size=1, context_requests=[_req(5, 0, 4096)])
    )
    PyExecutor._take_head_split_plan(ex)
    report = [m for m in lines if m.startswith("context head split over")]
    deep_rows = [list(_deep_row())] + [list(r) for r in _peer_rows()]
    shares = len(build_plan(1, deep_rows, _Sink()).shares)
    assert report == [
        f"context head split over 61 s: forwards 7, plans built 4, owners 4, shares "
        f"{4 * shares}, declined 1 "
        "(a rank above the mean with a call the fused kernel may not run), skipped 1 "
        "(a rank above the mean "
        "whose deepest chunk is not worth splitting), owners charged a ratio > 1: 1 (mean 1.250)"
    ]
    assert ex._head_split_stats == Counter() and ex._head_split_report_t == 161.0
