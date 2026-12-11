# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests: two-phase context admission (TRTLLM_MOONCAKE_STORE_ADMIT_DEFER_PASSES): rank-identical deferral rule."""

from types import SimpleNamespace

from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as S

CTX_INIT = 1


def _req(rid, first=True, state=CTX_INIT):
    return SimpleNamespace(py_request_id=rid, is_first_context_chunk=first, state_value=state)


def _sched(passes=1, prefetch=True):
    s = object.__new__(S.KVCacheV2Scheduler)
    s._admit_defer_passes = passes
    s._admit_seen = {}
    s._admit_deferred = []
    s._admit_defer_counts = [0, 0, 0]
    s._admit_defer_log_at = 0.0
    s._context_init_state_value = CTX_INIT
    s._store_prefetch_worker = SimpleNamespace(lookup_prefetch_count=2) if prefetch else False
    s.kv_cache_manager = SimpleNamespace(_connector_may_serve=lambda req: True)
    return s


def test_lone_new_request_is_not_deferred():
    s = _sched()
    assert s._admission_deferrals([_req(1)]) == set()
    assert s._admit_defer_counts[1] == 1  # bypassed: the step would otherwise be empty


def test_new_request_next_to_other_work_waits_exactly_one_pass():
    s = _sched()
    running = _req(9, first=False)  # a started prefill's next chunk
    assert s._admission_deferrals([running, _req(1)]) == {1}
    assert [r.py_request_id for r in s._admit_deferred] == [1]
    assert s._admission_deferrals([running, _req(1)]) == set()  # second pass: admitted
    s._note_admitted_after_deferral([_req(1)])
    assert s._admit_defer_counts[2] == 1 and 1 not in s._admit_seen


def test_a_second_new_request_counts_as_other_work_once_the_first_is_due():
    s = _sched()
    running = _req(9, first=False)
    s._admission_deferrals([running, _req(1)])
    # Pass 2: request 1 is due (admittable), so the newcomer 2 is deferred without the running chunk.
    assert s._admission_deferrals([_req(1), _req(2)]) == {2}


def test_decisions_depend_on_scheduler_state_only():
    a, b = _sched(), _sched()
    a._store_prefetch_worker.extra = "rank0"  # different rank-local prefetch state
    seq = [[_req(9, first=False), _req(1)], [_req(1), _req(2)], [_req(2)]]
    assert [a._admission_deferrals(p) for p in seq] == [b._admission_deferrals(p) for p in seq]


def test_off_without_prefetch_or_knob():
    assert _sched(passes=0)._admission_deferrals([_req(9, first=False), _req(1)]) == set()
    s = _sched(prefetch=False)
    assert s._admission_deferrals([_req(9, first=False), _req(1)]) == set()
    assert s._admit_defer_passes == 0
