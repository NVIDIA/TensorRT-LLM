# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP padding reserve pads first, an idle rank included (TRTLLM_ADP_PAD_RESERVE on, KVCacheManagerV2).

A rank whose batch is empty while another rank has work must forward a padding dummy, or ``_can_queue``'s allgather
vetoes the forward on every rank. A fresh dummy needs ``KvCache::resume``, which KVCM v2 refuses while the pool is above
``max_util_for_resume``: on a pool full of held KV the fresh dummy fails exactly when the rank must pad. The
pre-schedule pad of ``_prepare_and_schedule_batch`` therefore leaves a generation pad to the reserve
(``_adp_pad_due``), and the post-schedule pad uses the reserve before it would allocate anything -- also on a rank with
no active request, which the post-schedule pad used to skip.

Covered, with the stub executors of test_py_executor.py and test_py_executor_f3_veto.py (no GPU):

* an idle rank on a full pool pads with a use of the reserve and allocates nothing; without the deferral (the
  pipeline-parallel loop's pre-schedule pad) it pads as before, and so does a rank with the reserve off;
* with the reserve on but not held, the pre-schedule dummy is tried and, if it fails, the post-schedule pad tries again;
* ``PyExecutor._executor_loop_overlap`` itself, idle rank, full pool, the forward of each iteration still in flight
  while the next one pads (overlap), some iterations vetoed by a peer: every iteration's batch carries a use of the
  reserve, no dummy allocation is ever tried, the reserve is never found busy, and each use gives its sequence slot
  back;
* the pad counts ("attention-DP pads" line) and the "reserve busy" count of a use left open.
"""

import importlib.util
import types
from collections import Counter, OrderedDict
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only

_spec = importlib.util.spec_from_file_location(
    "_tpe_stub_idle", Path(__file__).with_name("test_py_executor.py")
)
_tpe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tpe)
_GEN = _tpe._STATE_GENERATION_IN_PROGRESS
RESERVE = pe.ADP_PAD_RESERVE_REQUEST_ID
DUMMY = pe.ATTENTION_DP_DUMMY_REQUEST_ID
DRAFT = 7  # the served DFlash max_draft_len


@pytest.fixture(autouse=True)
def reserve_on(monkeypatch):
    monkeypatch.setenv(pe.ADP_PAD_RESERVE_ENV, "1")  # the reserve on
    return monkeypatch


def _wire(stub):
    """The stub's KV manager allocates every dummy (its own allocations included) until ``_full_pool``."""
    for helper in (
        "_count_schedulable_active_requests",
        "_get_non_overlap_adp_forward_intent",
        "_has_adp_dummy_kv_capacity",
        "_should_skip_dummy_for_benchmark_disagg",
    ):
        setattr(stub, helper, types.MethodType(getattr(PyExecutor, helper), stub))
    stub._is_kv_manager_v2 = True
    stub.seq_slots = Mock()
    stub.resource_manager.resource_managers = OrderedDict(
        [
            (ResourceManagerType.SEQ_SLOT_MANAGER, stub.seq_slots),
            (ResourceManagerType.KV_CACHE_MANAGER, stub.kv_cache_manager),
        ]
    )
    stub.max_total_draft_tokens = DRAFT
    return stub


def _idle_rank():
    """A generation rank with no active request while another rank has work (expected_num_active_requests 1)."""
    stub = _wire(_tpe._StubADPExecutor(enable_non_overlap_adp_forward_intent=False))
    stub.active_requests = []
    stub.expected_num_active_requests = 1
    return stub


def _full_pool(stub):
    """Every new allocation fails (KVCM v2's resume gate above max_util_for_resume); the reserve, held, is untouched."""
    real = stub.kv_cache_manager.add_dummy_requests.side_effect

    def add(**kwargs):
        if kwargs["prepare_resource"]:
            stub.add_dummy_calls.append(kwargs)
            return None
        return real(**kwargs)

    stub.kv_cache_manager.add_dummy_requests.side_effect = add


def _allocations(stub, rid):
    return [
        c
        for c in stub.add_dummy_calls
        if c["request_ids"] == [rid] and c["prepare_resource"] is True
    ]


def _iteration_pads(stub, defer=True):
    """One iteration's padding as ``_prepare_and_schedule_batch`` runs it; the scheduler schedules nothing."""
    PyExecutor._acquire_adp_pad_reserve(stub)
    PyExecutor._pad_attention_dp_dummy_request(stub, defer_gen_pad_to_reserve=defer)
    scheduled = ScheduledRequests()
    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)
    return scheduled


def test_an_idle_rank_on_a_full_pool_pads_with_the_reserve_and_allocates_nothing():
    stub = _idle_rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    assert stub._adp_pad_reserve is not None
    _full_pool(stub)

    PyExecutor._pad_attention_dp_dummy_request(stub, defer_gen_pad_to_reserve=True)
    assert stub._adp_pad_due is True and stub.active_requests == []  # left to the post-schedule pad
    scheduled = ScheduledRequests()
    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)

    assert [r.py_request_id for r in scheduled.generation_requests] == [RESERVE]
    assert scheduled.generation_requests[0].py_from_adp_pad_reserve is True
    assert _allocations(stub, DUMMY) == []  # not even tried
    assert stub._adp_pads == Counter({"reserve": 1})


def test_without_the_deferral_an_idle_rank_on_a_full_pool_cannot_pad():
    """The pipeline-parallel loop's pre-schedule pad (no post-schedule pad there) and the earlier loop: the fresh
    dummy is refused, and the post-schedule pad skips a rank with no active request -- the fleet-wide veto."""
    stub = _idle_rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    _full_pool(stub)

    scheduled = _iteration_pads(stub, defer=False)

    assert scheduled.batch_size == 0
    assert len(_allocations(stub, DUMMY)) == 1 and stub._adp_pad_due is False
    assert stub._adp_pads == Counter({"none": 1})


def test_with_the_reserve_off_an_idle_rank_pads_as_before(reserve_on):
    reserve_on.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
    stub = _idle_rank()

    scheduled = _iteration_pads(stub)

    assert scheduled.batch_size == 0  # padded before scheduling, as before
    assert [r.py_request_id for r in stub.active_requests] == [DUMMY] and len(
        _allocations(stub, DUMMY)
    ) == 1
    assert stub._adp_pad_due is False


def test_with_the_reserve_on_but_not_held_the_post_schedule_pad_tries_again():
    stub = _idle_rank()
    _full_pool(stub)  # the reserve itself cannot be allocated either

    scheduled = _iteration_pads(stub)

    assert getattr(stub, "_adp_pad_reserve", None) is None
    assert scheduled.batch_size == 0
    assert len(_allocations(stub, DUMMY)) == 2  # pre-schedule, then post-schedule
    assert stub._adp_pads == Counter({"none": 1})  # one rank-iteration without a pad, counted once


def test_a_busy_reserve_is_counted_and_the_pad_falls_back_to_a_fresh_dummy():
    stub = _idle_rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    left_open = PyExecutor._take_adp_pad_reserve_as_dummy(stub)
    assert left_open is not None

    scheduled = _iteration_pads(stub)

    assert [r.py_request_id for r in scheduled.generation_requests] == [DUMMY]
    assert stub._adp_pads["reserve_busy"] == 1 and stub._adp_pads["fresh"] == 1


def test_the_pad_count_line_reports_the_window_and_the_totals(monkeypatch):
    stub = _idle_rank()
    lines = []
    monkeypatch.setattr(pe.logger, "info", lambda msg, *a, **k: lines.append(msg))
    clock = iter([0.0, 1.0, 61.0, 62.0])
    monkeypatch.setattr(pe, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    for kind in ("reserve", "reserve", "reserve", "fresh"):
        PyExecutor._note_adp_pad(stub, kind)
    pad_lines = [line for line in lines if line.startswith("attention-DP pads")]
    assert len(pad_lines) == 1
    assert pad_lines[0].startswith(
        "attention-DP pads in 61 s: reserve 3, fresh 0, none 0, reserve_busy 0, "
        "warn_suppressed 0; in all: reserve 3, fresh 0"
    )


# ---------------------------------------------------------------------------------------------------------- the loop
class _LoopRank(PyExecutor):
    """A PyExecutor without __init__: any attribute the loop reads and the test did not set is a MagicMock."""

    @property
    def disagg(self):
        return self.__dict__["_test_disagg"]

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=name)
        object.__setattr__(self, name, value)
        return value


def _loop_rank(peer_rows, record):
    """An idle generation rank in the overlap loop, KV pool full; ``peer_rows[i]``: the other rank's batch size in
    iteration i (0 vetoes the forward). Every iteration's scheduled batch is appended to ``record``."""
    pads = _idle_rank()
    PyExecutor._acquire_adp_pad_reserve(pads)
    assert pads._adp_pad_reserve is not None
    _full_pool(pads)

    ex = object.__new__(_LoopRank)
    # Pad state and helpers: those of the padding stub, so its KV manager and resource managers serve the loop.
    for name in (
        "kv_cache_manager",
        "resource_manager",
        "scheduler",
        "adp_router",
        "seq_slots",
        "add_dummy_calls",
        "enable_attention_dp",
        "kv_cache_transceiver",
        "is_warmup",
        "_benchmark_fill_phase_active",
        "active_requests",
        "expected_num_active_requests",
        "max_num_active_requests",
        "max_total_draft_tokens",
        "max_num_tokens",
        "_adp_dummy_is_gen",
        "_pending_adp_dummy_request",
        "_enable_adp_dummy_fixes",
        "_enable_scheduler_aware_adp_dummy",
        "_enable_non_overlap_adp_forward_intent",
        "_adp_pad_reserve",
        "_adp_pad_reserve_in_use",
        "_adp_pad_reserve_on",
        "_is_kv_manager_v2",
    ):
        setattr(ex, name, getattr(pads, name))
    ex._adp_rank_request_cap = ex.max_num_active_requests  # no attention-DP prefetch seats
    ex._adp_pad_reserve_takeovers = 0
    ex._adp_pad_reserve_logged = True
    for helper in (
        "_count_schedulable_active_requests",
        "_has_adp_dummy_kv_capacity",
        "_should_skip_dummy_for_benchmark_disagg",
    ):
        setattr(ex, helper, types.MethodType(getattr(PyExecutor, helper), ex))
    ex.kv_cache_transceiver = None  # the loop's disaggregated hand-off paths are not under test
    ex.kv_cache_manager.arm_deferred_close.return_value = False
    for name, value in (
        ("_adp_pad_due", False),
        ("_adp_pads", Counter()),
        ("_adp_pad_report_t", None),
        ("_kv_pool_gen", None),
        ("_context_admission", None),
        ("_kv_step_guard", False),
        ("_head_split", None),
        ("_kv_hooks", None),
        ("_host_timer", None),
        ("_ht_cur", None),
        ("_gc_aligned", None),
        ("_adp_pad_pending_load", False),
        ("_landing_gate", None),
        ("_kv_pool_restart_pending", False),
        ("kv_connector_manager", None),
        ("model_engine", None),
        ("drafter", None),
        ("speculation_gate", None),
        ("guided_decoder", None),
        ("has_previous_draft_tokens", False),
        ("use_spec_decode", False),
        ("enable_iter_perf_stats", False),
        ("_resource_governor_enabled", False),
        ("_mm_encoder_item_scheduling_enabled", False),
        ("is_benchmark_disagg", False),
        ("enable_early_first_token_response", False),
        ("_native_watchdog_s", 0.0),
        ("_adp_verdict_report_s", 0.0),
        ("_veto_streak", 0),
        ("_veto_drain_iters", 0),
        ("iter_counter", 0),
        ("previous_batch", None),
        ("device_id", 0),
    ):
        setattr(ex, name, value)
    ex._test_disagg = MagicMock(name="disagg")
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    ex._profiler = Mock(return_value=profiler)
    ex.hang_detector = MagicMock()
    ex.perf_manager = MagicMock(enabled=False)
    ex.perf_manager.create_timing_events.return_value = (None, None, None)
    ex.dist = Mock(rank=0, cp_config={})
    rows = iter(peer_rows)
    ex.dist.tp_allgather_int64.side_effect = lambda row: np.array(
        [list(row), [next(rows)] + list(row[1:])], dtype=np.int64
    )
    ex._can_pause_for_rebalance = Mock(return_value=False)
    ex._check_benchmark_disagg_gate = Mock(return_value=(True, False))
    # The work the loop calls around the padding (not under test): no-ops.
    for name in (
        "_terminate_recompute_paused_requests",
        "_prepare_disagg_gen_transmission_complete",
        "_handle_dynamic_draft_len",
        "_maybe_record_hang_diagnostic_phase",
        "_l1_scheduling_gate",
        "_kv_connector_start_batch",
        "_maybe_prefetch_next_iter_mm_encoders",
        "_kv_pool_after_launch",
        "_update_requests_settling_landings",
        "_send_kv_async",
        "_flush_pending_transfer_responses_in_loop",
        "_pause_recompute_paused_requests",
        "_handle_guided_decoder_errors",
        "_commit_kv_cache_stats",
        "_process_previous_batch",
        "_enqueue_responses",
        "_flush_iter_stats_synced",
        "_update_generation_requests_that_will_complete_next_iteration",
        "_take_pending_new_active_requests",
        "_kv_connector_terminate_requests",
    ):
        setattr(ex, name, Mock(name=name))
    ex._step_scope = MagicMock(name="_step_scope")
    ex._forward_step = Mock(return_value={"logits": None})
    ex._sample_async = Mock(side_effect=lambda batch, outputs: Mock(name="sample_state"))
    iterations = len(peer_rows)

    def prepare_and_schedule():
        if len(record) == iterations:
            return None, None
        scheduled = _iteration_pads(ex)
        # The previous iteration's pad use must be over by now: its forward may still run on the GPU (overlap), but
        # the request was terminated in its own iteration, after sampling.
        record.append((scheduled, [r.py_request_id for r in ex.active_requests]))
        return scheduled, None

    ex._prepare_and_schedule_batch = Mock(side_effect=prepare_and_schedule)
    return ex


def _run_loop(ex, monkeypatch):
    monkeypatch.setattr(pe.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(pe.cudart, "cudaSetDevice", Mock())
    monkeypatch.setattr(pe, "CUASSERT", Mock())
    PyExecutor._executor_loop_overlap(ex)


def test_overlap_loop_an_idle_rank_on_a_full_pool_pads_every_iteration_from_the_reserve(
    monkeypatch,
):
    peer_rows = [
        1,
        1,
        0,
        1,
        1,
        1,
        0,
        0,
        1,
        1,
    ]  # the peer rank's batch: 0 = it vetoes that iteration
    record = []
    ex = _loop_rank(peer_rows, record)

    _run_loop(ex, monkeypatch)

    assert len(record) == len(peer_rows)
    for n, (scheduled, _) in enumerate(record):
        assert [r.py_request_id for r in scheduled.generation_requests] == [RESERVE], n
    assert _allocations(ex, DUMMY) == []  # the pad never fell back to a fresh dummy
    forwarded = sum(1 for rows in peer_rows if rows)
    assert ex._forward_step.call_count == forwarded
    assert ex._adp_pads == Counter({"reserve": len(peer_rows)})  # never busy, never none
    assert ex._adp_pad_reserve_in_use is False and ex.active_requests == []
    assert ex.seq_slots.free_resources.call_count == len(
        peer_rows
    )  # every use, committed or rolled back, ended
    ex.kv_cache_manager.free_resources.assert_not_called()  # the reserve's KV cache is never freed


# ------------------------------------------------------------------------------------------------- warning rate limit
def test_the_per_iteration_pad_warning_is_rate_limited_and_counted(reserve_on, monkeypatch):
    """A rank that cannot pad hits "Cannot allocate ADP pad dummy" every iteration: at most TLLM_ADP_PAD_WARN_PER_MIN
    (default 6) a minute are logged, the rest counted as warn_suppressed (the "attention-DP pads" line)."""
    reserve_on.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
    stub = _idle_rank()
    _full_pool(stub)
    warned = []
    monkeypatch.setattr(pe.logger, "warning", lambda msg, *a, **k: warned.append(msg))
    clock = {"t": 1000.0}
    monkeypatch.setattr(pe, "time", types.SimpleNamespace(monotonic=lambda: clock["t"]))
    for _ in range(20):
        PyExecutor._pad_attention_dp_dummy_request(stub)
        clock["t"] += 0.02
    pad_warnings = [w for w in warned if w.startswith("Cannot allocate ADP pad dummy")]
    assert len(pad_warnings) == 6 and "at most 6 such warnings a minute" in pad_warnings[-1]
    assert stub._adp_pads["warn_suppressed"] == 14 and stub._adp_pads["none"] == 20
    clock["t"] += 60.0  # a new minute
    PyExecutor._pad_attention_dp_dummy_request(stub)
    assert len([w for w in warned if w.startswith("Cannot allocate ADP pad dummy")]) == 7


def test_the_pad_warning_limit_is_configurable(reserve_on, monkeypatch):
    reserve_on.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
    reserve_on.setenv(pe.ADP_PAD_WARN_PER_MIN_ENV, "0")
    stub = _idle_rank()
    _full_pool(stub)
    warned = []
    monkeypatch.setattr(pe.logger, "warning", lambda msg, *a, **k: warned.append(msg))
    for _ in range(5):
        PyExecutor._pad_attention_dp_dummy_request(stub)
    assert not [w for w in warned if w.startswith("Cannot allocate ADP pad dummy")]
    assert stub._adp_pads["warn_suppressed"] == 5
