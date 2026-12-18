# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP padding reserve of PyExecutor (attention DP and KVCacheManagerV2; on with
TRTLLM_ADP_PAD_RESERVE=1; unset it is off, the stock pad -- except where the KV
pool's generation side holds pages, write-back pull or pull_lazy: on there unless 0).

A rank whose pool cannot allocate its empty-batch padding dummy schedules an empty batch, and ``_can_queue`` then vetoes
the forward on every attention-DP rank. Each rank therefore allocates that very dummy's KV cache once, under
``ADP_PAD_RESERVE_REQUEST_ID``, and holds it for good; the empty-batch pad uses it whenever it cannot allocate its own.
Covered here, with the stub executor of test_py_executor.py:

* the reserve is the pad whenever it is held and free: the batch carries a fresh use of it and no dummy is allocated,
  so a full pool, a full speculative pool or a failed capacity pre-check cannot refuse the pad; the reserve stays held;
* every use ends -- committed (``_terminate_request``) or rolled back (``_finalize_adp_dummy_allocation(False)``) --
  giving back only what the use took (its sequence slot), never the KV cache; a repeated termination is a no-op;
  consecutive pads keep using it;
* the reserve is acquired only when it can be allocated, outside warmup, once, and never enters active_requests; it is
  off without attention DP, with the env off, with the V1 KV manager or with a manager that keeps KV under the id;
* reserve off, the padding calls are the stock ones.
No GPU required (the real-manager tests are in test_py_executor_adp_pad_reserve_real_manager.py).
"""

import importlib.util
import types
from collections import OrderedDict
from pathlib import Path
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import NoFreeSlotsError, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only

_spec = importlib.util.spec_from_file_location(
    "_tpe_stub", Path(__file__).with_name("test_py_executor.py")
)
_tpe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tpe)
_GEN = _tpe._STATE_GENERATION_IN_PROGRESS
RESERVE = pe.ADP_PAD_RESERVE_REQUEST_ID
DUMMY = pe.ATTENTION_DP_DUMMY_REQUEST_ID


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setenv(pe.ADP_PAD_RESERVE_ENV, "1")  # on; the default (off) has its own test
    return monkeypatch


def _rank(**kwargs):
    stub = _tpe._StubADPExecutor(**kwargs)
    for helper in (
        "_count_schedulable_active_requests",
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
    stub.active_requests = [_tpe._make_adp_request(_GEN)]
    stub.expected_num_active_requests = 1
    return stub


def _full_pool(stub):
    """The dummy's own allocation fails; the reserve, already allocated, is untouched."""
    real = stub.kv_cache_manager.add_dummy_requests.side_effect

    def add(**kwargs):
        if kwargs["request_ids"] == [DUMMY]:
            stub.add_dummy_calls.append(kwargs)
            return None
        return real(**kwargs)

    stub.kv_cache_manager.add_dummy_requests.side_effect = add


def _calls(stub, rid, prepare=None):
    return [
        c
        for c in stub.add_dummy_calls
        if c["request_ids"] == [rid] and (prepare is None or c["prepare_resource"] is prepare)
    ]


def _pad(stub):
    scheduled = ScheduledRequests()
    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)
    return scheduled


def test_the_reserve_is_the_empty_batch_dummy_allocated_once_outside_active_requests():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    PyExecutor._acquire_adp_pad_reserve(stub)
    assert len(_calls(stub, RESERVE)) == 1
    call = _calls(stub, RESERVE)[0]
    assert (
        call["is_gen"] is True and call["token_nums"] is None and call["prepare_resource"] is True
    )
    assert call["max_num_draft_tokens"] == stub.max_total_draft_tokens
    assert stub._adp_pad_reserve is not None and stub._adp_pad_reserve_in_use is False
    assert all(r.py_request_id != RESERVE for r in stub.active_requests)


def test_no_reserve_when_it_cannot_be_allocated_in_warmup_without_attention_dp_or_with_the_env_off(
    clean_env,
):
    failed = _rank()
    failed.kv_cache_manager.add_dummy_requests.side_effect = lambda **kw: None
    PyExecutor._acquire_adp_pad_reserve(failed)
    warm = _rank(is_warmup=True)
    PyExecutor._acquire_adp_pad_reserve(warm)
    no_adp = _rank(enable_attention_dp=False)
    PyExecutor._acquire_adp_pad_reserve(no_adp)
    v1 = _rank()
    v1._is_kv_manager_v2 = False  # V1's prepare_resources would grow one cache shared by every pad
    PyExecutor._acquire_adp_pad_reserve(v1)
    draft = _rank()
    draft.resource_manager.resource_managers[ResourceManagerType.DRAFT_KV_CACHE_MANAGER] = Mock()
    PyExecutor._acquire_adp_pad_reserve(draft)
    clean_env.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
    off = _rank()
    PyExecutor._acquire_adp_pad_reserve(off)
    for stub in (failed, warm, no_adp, v1, draft, off):
        assert getattr(stub, "_adp_pad_reserve", None) is None
    for stub in (warm, no_adp, v1, draft, off):
        assert _calls(stub, RESERVE) == []


def test_a_full_rank_pads_its_empty_batch_with_a_use_of_the_reserve():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    reserve = stub._adp_pad_reserve
    _full_pool(stub)

    scheduled = _pad(stub)

    assert _calls(stub, DUMMY) == []  # the reserve first: no allocation is tried
    assert scheduled.batch_size == 1
    use = scheduled.generation_requests[0]
    assert (
        use.py_request_id == RESERVE and use is not reserve and use.py_from_adp_pad_reserve is True
    )
    assert _calls(stub, RESERVE, prepare=False)[0]["is_gen"] is True  # built without an allocation
    assert use.is_attention_dp_dummy is True and use in stub.active_requests
    assert (
        stub._adp_pad_reserve is reserve and stub._adp_pad_reserve_in_use is True
    )  # held, not handed over
    assert stub._pending_adp_dummy_request is use
    stub.kv_cache_manager.free_resources.assert_not_called()


def test_a_full_speculative_pool_is_padded_with_the_reserve_and_its_slot():
    stub = _rank()
    spec = Mock()
    stub.resource_manager.get_resource_manager.return_value = spec
    PyExecutor._acquire_adp_pad_reserve(stub)
    spec.add_dummy_requests.side_effect = NoFreeSlotsError("slots full")

    scheduled = _pad(stub)

    assert [r.py_request_id for r in scheduled.generation_requests] == [RESERVE]
    stub.kv_cache_manager.free_resources.assert_not_called()  # no dummy was allocated, the reserve is kept
    assert spec.add_dummy_requests.call_count == 1  # the reserve's own slot (acquire); none per use


def test_a_failed_capacity_pre_check_is_padded_with_the_reserve():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    stub.kv_cache_manager.get_num_available_tokens.return_value = 0

    scheduled = _pad(stub)

    assert _calls(stub, DUMMY) == []  # no allocation attempted, as before
    assert [r.py_request_id for r in scheduled.generation_requests] == [RESERVE]


def test_a_rolled_back_use_gives_back_its_slot_and_keeps_the_reserve():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    reserve = stub._adp_pad_reserve
    _full_pool(stub)
    use = _pad(stub).generation_requests[0]

    PyExecutor._finalize_adp_dummy_allocation(stub, False)  # another rank still could not queue

    assert use not in stub.active_requests and stub._pending_adp_dummy_request is None
    assert stub._adp_pad_reserve is reserve and stub._adp_pad_reserve_in_use is False
    stub.seq_slots.free_resources.assert_called_once_with(use)
    stub.kv_cache_manager.free_resources.assert_not_called()


def test_a_committed_use_ends_in_termination_without_freeing_the_kv_cache_and_only_once():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    _full_pool(stub)
    use = _pad(stub).generation_requests[0]
    PyExecutor._finalize_adp_dummy_allocation(stub, True)

    PyExecutor._terminate_request(stub, use)
    PyExecutor._terminate_request(
        stub, use
    )  # e.g. a second teardown path: must not free a later use's slot

    stub.seq_slots.free_resources.assert_called_once_with(use)
    stub.kv_cache_manager.free_resources.assert_not_called()
    assert stub._adp_pad_reserve_in_use is False


def test_consecutive_pads_keep_using_the_reserve():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    reserve = stub._adp_pad_reserve
    _full_pool(stub)
    uses = []
    for n in range(6):
        scheduled = _pad(stub)
        assert scheduled.batch_size == 1, n
        use = scheduled.generation_requests[0]
        uses.append(use)
        if n % 2:
            PyExecutor._finalize_adp_dummy_allocation(stub, False)
        else:
            PyExecutor._finalize_adp_dummy_allocation(stub, True)
            stub.active_requests.remove(use)
            PyExecutor._terminate_request(stub, use)
        assert stub._adp_pad_reserve is reserve and stub._adp_pad_reserve_in_use is False
    assert len({id(u) for u in uses}) == 6 and {u.py_request_id for u in uses} == {RESERVE}
    assert stub.seq_slots.free_resources.call_count == 6
    stub.kv_cache_manager.free_resources.assert_not_called()


def test_an_open_use_is_not_handed_out_twice():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    first = PyExecutor._take_adp_pad_reserve_as_dummy(stub)
    assert first is not None and PyExecutor._take_adp_pad_reserve_as_dummy(stub) is None


def test_without_a_reserve_a_full_rank_degrades_as_before():
    stub = _rank()
    _full_pool(stub)
    scheduled = _pad(stub)
    assert scheduled.batch_size == 0 and stub._pending_adp_dummy_request is None


def test_with_room_the_reserve_still_pads_and_reserve_off_pads_as_the_baseline(clean_env):
    def padding(env):
        clean_env.setenv(pe.ADP_PAD_RESERVE_ENV, env)
        stub = _rank()
        PyExecutor._acquire_adp_pad_reserve(stub)
        scheduled = _pad(stub)
        dummy = scheduled.generation_requests[0]
        return len(_calls(stub, DUMMY)), scheduled.batch_size, dummy.py_request_id

    assert padding("1") == (0, 1, RESERVE)  # no page taken for the pad even with room
    assert padding("0") == (1, 1, DUMMY)  # off: a fresh dummy


def test_the_reserve_id_is_distinct_from_every_other_permanent_id():
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm

    ids = {RESERVE, DUMMY, kvm.CUDA_GRAPH_DUMMY_REQUEST_ID, kvm._GUARD_PAGE_REQUEST_ID}
    assert len(ids) == 4
    assert RESERVE < kvm.CUDA_GRAPH_DUMMY_REQUEST_ID - (1 << 20)


def test_unset_the_reserve_is_off_as_in_the_baseline(clean_env):
    """With TRTLLM_ADP_PAD_RESERVE unset there is no padding reserve: nothing is allocated for it."""
    clean_env.delenv(pe.ADP_PAD_RESERVE_ENV, raising=False)
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    assert getattr(stub, "_adp_pad_reserve", None) is None


@pytest.mark.parametrize(
    "env,writeback,on",
    [
        ("", "pull", True),
        ("", "pull_lazy", True),  # the KV pool's generation side holds pages: on by default
        ("", "d2h", False),
        ("", None, False),  # it does not (or no pool): off, as before
        ("0", "pull", False),
        ("0", "pull_lazy", False),  # 0 keeps it off there too
        ("1", None, True),
        ("1", "d2h", True),  # 1: on, as before
    ],
)
def test_unset_the_reserve_is_on_where_the_kv_pool_holds_pages(clean_env, env, writeback, on):
    """Held pages may fill a rank's pool (pull and pull_lazy hold finished requests' pages for their write-back), and
    a pad dummy short of its drafter block trips DFlash's device check: unset, the reserve is on there."""
    if env:
        clean_env.setenv(pe.ADP_PAD_RESERVE_ENV, env)
    else:
        clean_env.delenv(pe.ADP_PAD_RESERVE_ENV, raising=False)
    stub = _rank()
    stub._kv_pool_gen = None if writeback is None else types.SimpleNamespace(writeback=writeback)
    assert PyExecutor._adp_pad_reserve_enabled(stub) is on
    PyExecutor._acquire_adp_pad_reserve(stub)
    assert (getattr(stub, "_adp_pad_reserve", None) is not None) is on
