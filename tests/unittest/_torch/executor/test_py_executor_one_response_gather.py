# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_ADP_CTX_ONE_RESPONSE_GATHER: one response gather per overlap-loop iteration on a context-only server.

Each attention-DP response gather (`_enqueue_responses` -> safe_gather: an MPI_Allgather of the payload lengths, then
Gatherv) is a full barrier of the ranks, and a context iteration of the served overlap loop had three: the first-token
responses before the forward (none on a context-only server), the pending-transfer flush after it, and the iteration's
response gather in `_handle_responses`. With the knob on, the
first two are held and go out with the third; the requests the transfer flush would terminate are terminated right after
that gather published their responses.

The served-construction test drives `PyExecutor._executor_loop_overlap` itself on eight attention-DP ranks in eight
threads whose `tp_gather` is a lockstep exchange (a rank that issues a different number of gathers breaks the barrier):
the loop's own control flow and its own response sites run (`_call_holding_responses` -> the real
`_handle_first_token_response`, the real `_flush_pending_transfer_responses_in_loop`, the real `_enqueue_responses` /
merge / publish / terminate); every other method the loop calls is mocked, found from the loop's source so a new call
site cannot slip past the harness. The iteration's `_handle_responses` gather is `_process_previous_batch`'s single
`_enqueue_responses`, as in the served code."""

import inspect
import re
import threading
import types
from collections import Counter
from contextlib import nullcontext
from unittest.mock import MagicMock, Mock

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.py_executor import ONE_RESPONSE_GATHER_ENV, PyExecutor

pytestmark = pytest.mark.cpu_only

R = 8
ITERS = 5
#: The response path under test: run for real by the harness.
UNDER_TEST = {
    "_call_holding_responses",
    "_handle_first_token_response",
    "_flush_pending_transfer_responses_in_loop",
    "_flush_pending_transfer_responses",
    "_enqueue_responses",
}


def _loop_calls():
    """Every `self.<method>(` the overlap loop calls (its own source)."""
    return set(
        re.findall(r"self\.([A-Za-z_]+)\(", inspect.getsource(PyExecutor._executor_loop_overlap))
    )


class _Group:
    def __init__(self, n):
        self.n, self.slots, self.barrier = n, [None] * n, threading.Barrier(n, timeout=30)

    def gather(self, rank, value):
        self.slots[rank] = value
        self.barrier.wait()
        out = list(self.slots)
        self.barrier.wait()
        return out


class _Dist:
    """Attention-DP ranks of one instance; tp_gather is the lockstep exchange, root 0, and every call is logged."""

    def __init__(self, group, rank, events):
        self.group, self.rank, self.tp_rank, self.world_size, self.tp_size = (
            group,
            rank,
            rank,
            group.n,
            group.n,
        )
        self.mapping = types.SimpleNamespace(tp_group=list(range(group.n)))
        self.events = events

    def tp_gather(self, obj, root=0):
        self.events.append(("gather", list(obj)))
        out = self.group.gather(self.rank, obj)
        return out if self.rank == root else None


class _LoopStub(PyExecutor):
    """A PyExecutor without __init__ (as test_py_executor_f3_veto builds it)."""

    @property
    def disagg(self):
        return self.__dict__["_test_disagg"]

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=name)
        object.__setattr__(self, name, value)
        return value


def _arm(ex, on):
    """The state __init__ sets for the knob (on = TLLM_ADP_CTX_ONE_RESPONSE_GATHER=1 with attention DP and overlap)."""
    ex._one_response_gather = on
    ex._response_hold = []
    ex._defer_response_gather = False
    ex._one_gather_stats = Counter()
    ex._one_gather_report_t = float("inf")  # no 60-s line (its own test sets the clock)
    ex._one_gather_skipped_t = None
    ex._pending_transfer_responses = []
    ex._pending_response_terminations = []


class _Resp:
    """A response object the first-token path can annotate."""

    def __init__(self, tag):
        self.tag, self.result = tag, types.SimpleNamespace()

    def __repr__(self):
        return f"<{self.tag}>"


def _first_token_request(rid):
    req = MagicMock(name=f"gen{rid}")
    req.py_decoding_iter, req.py_request_id, req.py_batch_idx = 1, rid, None
    req.create_response = Mock(return_value=_Resp(f"first{rid}"))
    return req


def _executor(rank, group, on, events, early=False):
    ex = object.__new__(_LoopStub)
    ex.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    ex._profiler = Mock(return_value=profiler)
    ex.hang_detector = MagicMock()
    for flag in (
        "enable_iter_perf_stats",
        "_resource_governor_enabled",
        "_is_kv_manager_v2",
        "_mm_encoder_item_scheduling_enabled",
        "is_benchmark_disagg",
        "_kv_defer_close_armed",
        "has_previous_draft_tokens",
        "use_spec_decode",
        "gather_all_responses",
    ):
        setattr(ex, flag, False)
    ex.enable_early_first_token_response = early
    ex.kv_cache_transceiver = MagicMock(
        name="transceiver"
    )  # a disaggregated server: the first-token site runs
    ex.kv_connector_manager = None
    ex.drafter = ex.speculation_gate = ex.guided_decoder = None
    ex._test_disagg = MagicMock(name="disagg")
    ex.enable_attention_dp = True
    ex.dist = _Dist(group, rank, events)
    ex.responses, ex.response_cv, ex.result_wait_queues = {}, threading.Condition(), {}
    ex.previous_batch = None
    ex.iter_counter = 0
    ex.perf_manager = MagicMock(name="perf_manager")
    ex.perf_manager.create_timing_events.return_value = (None, None, None)
    _arm(ex, on)
    calls = _loop_calls()
    assert {
        "_call_holding_responses",
        "_flush_pending_transfer_responses_in_loop",
        "_process_previous_batch",
        "_enqueue_responses",
    } <= calls, "the overlap loop's response sites"
    for name in sorted(calls - UNDER_TEST):
        setattr(ex, name, Mock(name=name, return_value=None))
    # _step_loop_stream is the loop's stream context (the thread's own stream without the runtime hook)
    ex._step_loop_stream = Mock(name="_step_loop_stream", side_effect=nullcontext)
    ex._profiler = Mock(return_value=profiler)
    ex._can_queue = Mock(return_value=(True, True))
    ex._check_benchmark_disagg_gate = Mock(return_value=(True, False))
    ex._veto_drain_due = Mock(return_value=False)
    ex._forward_step = Mock(return_value=MagicMock(name="batch_outputs"))
    ex._sample_async = Mock(return_value=MagicMock(name="sample_state"))
    ex._step_scope = Mock(return_value=MagicMock(name="scope"))
    ex._has_prepended_logits = Mock(return_value=False)
    ex._maybe_record_hang_diagnostic_phase = Mock()
    ex._terminate_request = Mock(side_effect=lambda req: events.append(("terminate", req)))

    scheduled = [0]  # the loop counts its own iterations (iter_counter)

    def schedule():
        it = scheduled[0]
        scheduled[0] += 1
        assert it == ex.iter_counter
        if it >= ITERS:
            return None, None
        if (
            rank == 3 and it == 2
        ):  # a rank-divergent path buffered a terminal response (e.g. a transfer error)
            ex._pending_transfer_responses.append((9003, "transfer-9003"))
            ex._pending_response_terminations.append("req-9003")
        gens = [_first_token_request(7005)] if rank == 5 and it == 1 else []
        batch = types.SimpleNamespace(
            encoder_requests=[],
            paused_requests=[],
            generation_requests=gens,
            context_requests=[f"ctx{rank}"],
            scheduled_mm_encoder_items=[],
            num_context_requests=1,
            batch_size=1,
            all_requests=lambda: [],
        )
        return batch, None

    ex._prepare_and_schedule_batch = Mock(side_effect=schedule)
    # _handle_responses' one gather: this rank's finished context requests of the previous batch (iterations 1..)
    ex._process_previous_batch = Mock(
        side_effect=lambda: ex._enqueue_responses(
            [(1000 * rank + ex.iter_counter, f"ctx-{rank}-{ex.iter_counter}")]
        )
    )
    return ex


def _run_ranks(monkeypatch, on, early=False):
    monkeypatch.setattr(py_executor_module.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(py_executor_module.cudart, "cudaSetDevice", Mock())
    monkeypatch.setattr(py_executor_module, "CUASSERT", Mock())
    group = _Group(R)
    events = [[] for _ in range(R)]
    exs = [_executor(r, group, on, events[r], early) for r in range(R)]
    errors = []

    def run(ex):
        try:
            PyExecutor._executor_loop_overlap(ex)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append((ex.dist.rank, exc))
            group.barrier.abort()

    threads = [threading.Thread(target=run, args=(ex,)) for ex in exs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    return exs, events


@pytest.mark.parametrize("early", [False, True], ids=["served", "early_first_token"])
@pytest.mark.parametrize("on", [False, True], ids=["off", "on"])
def test_the_overlap_loop_issues_one_response_gather_per_iteration(monkeypatch, on, early):
    exs, events = _run_ranks(monkeypatch, on, early)
    gathers = [sum(1 for e in ev if e[0] == "gather") for ev in events]
    # identical on every rank (else the lockstep barrier would have broken); the loop's exit flush adds one
    assert len(set(gathers)) == 1, gathers
    per_iter = 1 if on else 3 + int(early)
    assert gathers[0] == per_iter * ITERS + 1, (gathers[0], per_iter)
    # every response reached rank 0, once
    got = {rid: v for rid, v in exs[0].responses.items()}
    want = {1000 * r + i for r in range(R) for i in range(1, ITERS)} | {9003, 7005}
    assert set(got) == want, sorted(set(got) ^ want)
    assert all(len(v) == 1 for v in got.values())
    assert got[9003] == ["transfer-9003"] and repr(got[7005]) == "[<first7005>]"
    # the buffered request is terminated only after a gather carried its response (as the flush did)
    ev3 = events[3]
    t = ev3.index(("terminate", "req-9003"))
    carried = [i for i, e in enumerate(ev3) if e[0] == "gather" and (9003, "transfer-9003") in e[1]]
    assert carried and carried[0] < t
    if on:
        # rank 5's first-token response rode with the iteration's response gather, ahead of that iteration's own
        payload = next(
            e[1] for e in events[5] if e[0] == "gather" and any(rid == 7005 for rid, _ in e[1])
        )
        assert [rid for rid, _ in payload][0] == 7005 and len(payload) == 2
        assert all(ex._one_gather_stats["iterations"] == ITERS for ex in exs)
        assert exs[5]._one_gather_stats["held_first_token"] == 1
        assert (
            exs[3]._one_gather_stats["merged_transfer"] == 1
            and exs[3]._one_gather_stats["terminated_after"] == 1
        )
        assert exs[3]._one_gather_stats["delayed_gathers"] == 1
        assert all(not ex._response_hold and not ex._pending_transfer_responses for ex in exs)


def _unit(on):
    ex = object.__new__(_LoopStub)
    events = []
    ex.enable_attention_dp, ex.gather_all_responses = True, False
    ex.dist = types.SimpleNamespace(
        rank=0,
        world_size=R,
        mapping=types.SimpleNamespace(tp_group=list(range(R))),
        tp_gather=lambda obj, root=0: events.append(("gather", list(obj)))
        or [list(obj)] + [[]] * (R - 1),
    )
    ex.responses, ex.response_cv, ex.result_wait_queues = {}, threading.Condition(), {}
    ex._maybe_record_hang_diagnostic_phase = Mock()
    ex._terminate_request = Mock(side_effect=lambda req: events.append(("terminate", req)))
    _arm(ex, on)
    return ex, events


def test_held_responses_and_buffered_terminations_go_out_with_the_next_gather():
    ex, events = _unit(True)
    ex._call_holding_responses(ex._enqueue_responses, [(1, "first")])
    ex._pending_transfer_responses.append((2, "transfer"))
    ex._pending_response_terminations.append("req-2")
    ex._flush_pending_transfer_responses_in_loop()
    assert events == [] and ex._response_hold == [(1, "first")]
    ex._enqueue_responses([(3, "ctx")])
    assert events == [
        ("gather", [(1, "first"), (2, "transfer"), (3, "ctx")]),
        ("terminate", "req-2"),
    ]
    assert ex.responses == {1: ["first"], 2: ["transfer"], 3: ["ctx"]}


def test_off_is_the_old_path():
    ex, events = _unit(False)
    ex._call_holding_responses(ex._enqueue_responses, [(1, "first")])
    ex._pending_transfer_responses.append((2, "transfer"))
    ex._pending_response_terminations.append("req-2")
    ex._flush_pending_transfer_responses_in_loop()
    ex._enqueue_responses([(3, "ctx")])
    assert events == [
        ("gather", [(1, "first")]),
        ("gather", [(2, "transfer")]),
        ("terminate", "req-2"),
        ("gather", [(3, "ctx")]),
    ]


def test_an_exception_inside_a_held_step_leaves_the_next_gather_ungated():
    ex, events = _unit(True)

    def boom(_):
        ex._enqueue_responses([(1, "first")])
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        ex._call_holding_responses(boom, None)
    assert ex._defer_response_gather is False
    ex._enqueue_responses([])  # e.g. the error path's gather
    assert events == [("gather", [(1, "first")])]


def test_the_60_s_line_states_the_gathers_per_iteration(monkeypatch):
    ex, _ = _unit(True)
    ex._one_gather_report_t = 0.0
    lines = []
    monkeypatch.setattr(py_executor_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
    monkeypatch.setattr(py_executor_module.time, "monotonic", lambda: 61.0)
    for i in range(4):
        ex._flush_pending_transfer_responses_in_loop()
        ex._enqueue_responses([(i, "ctx")])
    assert len(lines) == 1 and lines[0].startswith(
        "ctx response gathers per iteration: 1.00 over 61 s"
    ), lines
    assert (
        f"({ONE_RESPONSE_GATHER_ENV})" in lines[0]
        and "loop iterations 1, response gathers 1" in lines[0]
    )
    # the line cleared the counters at the first gather; the three later iterations are counted for the next line
    assert ex._one_gather_report_t == 61.0
    assert +ex._one_gather_stats == Counter({"iterations": 3, "gathers": 3})


def test_the_constructor_decides_after_the_transceiver_is_known():
    """__init__ runs the decision (_init_one_response_gather) after it stored the KV cache transceiver (a
    first version read a name __init__ does not have, invisible to executors built without __init__)."""
    src = inspect.getsource(PyExecutor.__init__)
    assert src.count("self._init_one_response_gather()") == 1
    assert src.index("self.kv_cache_transceiver = kv_cache_transceiver") < src.index(
        "self._init_one_response_gather()"
    )
    assert src.index("self.enable_attention_dp = ") < src.index("self._init_one_response_gather()")
    assert src.index("self.disable_overlap_scheduler = ") < src.index(
        "self._init_one_response_gather()"
    )


def _decide(monkeypatch, knob="1", role="ctx", adp=True, overlap=True, transceiver=True):
    """Run the constructor's decision method for real on an executor with the attributes __init__ set before it."""
    for key, value in (
        (ONE_RESPONSE_GATHER_ENV, knob),
        (py_executor_module.DEPLOYMENT_ROLE_ENV, role),
    ):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    errors, infos = [], []
    monkeypatch.setattr(py_executor_module.logger, "error", lambda msg, *a, **k: errors.append(msg))
    monkeypatch.setattr(py_executor_module.logger, "info", lambda msg, *a, **k: infos.append(msg))
    ex = object.__new__(_LoopStub)
    _arm(ex, False)
    ex.enable_attention_dp, ex.disable_overlap_scheduler = adp, not overlap
    ex.kv_cache_transceiver = MagicMock(name="transceiver") if transceiver else None
    PyExecutor._init_one_response_gather(ex)
    return ex._one_response_gather, errors, infos


def test_the_knob_acts_only_on_a_context_server(monkeypatch):
    on, errors, infos = _decide(monkeypatch)
    assert (
        on
        and not errors
        and infos
        and infos[0].startswith("ctx response gathers per iteration: 1 (")
    )
    for kwargs, why in (
        (dict(role="gen"), "not ctx"),
        (dict(role=None), "<unset>"),
        (dict(role="agg"), "not ctx"),
        (dict(adp=False), "attention DP is off"),
        (dict(overlap=False), "overlap loop is off"),
        (dict(transceiver=False), "not a disaggregated server"),
    ):
        on, errors, infos = _decide(monkeypatch, **kwargs)
        assert not on and len(errors) == 1 and why in errors[0] and not infos, (kwargs, errors)
    on, errors, infos = _decide(monkeypatch, knob=None)
    assert not on and not errors and not infos
    on, errors, infos = _decide(monkeypatch, knob="0")
    assert not on and not errors and not infos
