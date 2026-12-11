# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_KV_CONNECTOR_PAGE_DELTA (default 0): the connector's page report from the published rows, exactly.

Against a real two-group (sliding + full attention) manager, in every cache state the tests can reach:

1. `get_page_indices_by_layer_group` read from the rows (mode 1) equals the full query (mode 0), and
   `get_page_indices_by_layer_group_from(request, starts)` equals the full query sliced at ``starts`` for starts
   before, at and past the end of each group;
2. the rows path really answers from the rows where they publish every live ordinal, and falls back to the full
   query, still exact, where a row publishes no slot at a live ordinal or is short;
3. mode 2 (verify) counts a group whose rows answer differs and returns the full query's answer; a mock FAIL (a
   corrupted published slot) is caught by the comparison of (1);
4. the connector's `update_and_build_data` reports the same RequestData with the delta as without, step by step.
"""

import gc

import numpy as np
import pytest
import torch
from test_kv_connector_v2_prefix_real_manager import (
    VSWA_OFFER,
    VSWA_PROMPT_LEN,
    VSWA_WINDOW,
    FakeConnectorManager,
    _sliding_and_full,
    make_request,
    make_vswa_manager,
    run,
    schedule,
)

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as K
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX, AttnLifeCycle, CudaStream

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)


@pytest.fixture
def mgr():
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    manager = make_vswa_manager(FakeConnectorManager(num_matched=VSWA_OFFER))
    yield manager
    manager.shutdown()
    del manager
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def counts(monkeypatch):
    c = [0, 0, 0, 0]
    monkeypatch.setattr(kvm, "_PAGE_DELTA_COUNTS", c)
    return c


def _full(manager, request, monkeypatch):
    monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", 0)
    return manager.get_page_indices_by_layer_group(request)


def _start_sets(full):
    n = max((len(indices) for indices in full), default=0)
    points = sorted({0, 1, max(n // 2, 0), max(n - 1, 0), n, n + 3})
    return [[], [0], [0, 0]] + [[a, b] for a in points for b in points]


def _diffs(manager, request, monkeypatch, mode=1):
    """Every question the rows path answers, against the full query; returns the ones that differ."""
    full = _full(manager, request, monkeypatch)
    monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", mode)
    out = []
    got = manager.get_page_indices_by_layer_group(request)
    if got != full:
        out.append(("full", None, got, full))
    for starts in _start_sets(full):
        got = manager.get_page_indices_by_layer_group_from(request, starts)
        want = [indices[(starts[g] if g < len(starts) else 0) :] for g, indices in enumerate(full)]
        if got != want:
            out.append(("from", starts, got, want))
    monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", 0)
    return out


def _scheduled(manager):
    request = make_request(prompt_len=VSWA_PROMPT_LEN)
    assert schedule(manager, request)
    run(manager, request)
    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert kv_cache.history_length == VSWA_OFFER, (
        "the prefix was not honoured in full; the states below assume it"
    )
    sliding, _ = _sliding_and_full(manager)
    stale = manager._stale_block_range(sliding, kv_cache.history_length)
    assert stale[1] > stale[0], (
        "the sliding window must have passed a block for the mask to be exercised"
    )
    return request, kv_cache


class _RowsProxy:
    """The request's cache with `get_base_page_indices` replaced (everything else delegated)."""

    def __init__(self, cache, row_fn):
        self._cache = cache
        self._row_fn = row_fn

    def get_base_page_indices(self, layer_group_id, *args):
        return self._row_fn(self._cache, layer_group_id)

    def __getattr__(self, name):
        return getattr(self._cache, name)


def _with_rows(manager, request, row_fn):
    rid = request.py_request_id
    real = manager.kv_cache_map[rid]
    manager.kv_cache_map[rid] = _RowsProxy(real, row_fn)
    return real


def test_rows_answer_equals_the_full_query_in_every_reachable_state(mgr, monkeypatch, counts):
    request, kv_cache = _scheduled(mgr)
    num_groups = len(mgr.impl.layer_grouping)
    assert num_groups == 2

    # A: after the served prefix, the sliding group's first blocks are out of window.
    assert _diffs(mgr, request, monkeypatch) == []
    assert counts[1] > counts[2], (
        "the rows answered no group by themselves: the fast path was not exercised"
    )

    # B: history moved forward inside the capacity: more blocks fall out of window (their pages unlock).
    kv_cache.history_length = kv_cache.capacity - 1
    assert _diffs(mgr, request, monkeypatch) == []

    # C: the capacity grew by two blocks: the rows publish the new pages.
    before = kv_cache.num_blocks
    assert kv_cache.resize(kv_cache.capacity + 2 * mgr.tokens_per_block)
    assert kv_cache.num_blocks > before
    assert _diffs(mgr, request, monkeypatch) == []

    # D: suspended: pages stay attached without locks; whatever the rows publish, the answer is exact. Resumed after.
    kv_cache.suspend()
    assert _diffs(mgr, request, monkeypatch) == []
    assert kv_cache.resume(CudaStream(torch.cuda.current_stream().cuda_stream))
    assert _diffs(mgr, request, monkeypatch) == []

    # E: released: one empty list per group, from either path and every start.
    mgr.free_resources(request)
    assert _diffs(mgr, request, monkeypatch) == []
    monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", 1)
    assert mgr.get_page_indices_by_layer_group_from(request, [3, 0]) == [[], []]


def test_sinks_stay_live_on_the_rows_path(mgr, monkeypatch, counts):
    sliding, _ = _sliding_and_full(mgr)
    life_cycles = list(mgr._life_cycle_by_layer_group())
    life_cycles[sliding] = AttnLifeCycle.make(
        VSWA_WINDOW, mgr.tokens_per_block, mgr.tokens_per_block
    )
    mgr._connector_life_cycle_by_group = life_cycles
    request, _ = _scheduled(mgr)
    assert _diffs(mgr, request, monkeypatch) == []
    monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", 1)
    by_group = mgr.get_page_indices_by_layer_group(request)
    assert by_group[sliding][0] != BAD_PAGE_INDEX  # the sink block
    assert by_group[sliding][1] == BAD_PAGE_INDEX  # a passed, non-sink block


def test_unpublished_or_short_rows_fall_back_to_the_full_query(mgr, monkeypatch, counts):
    request, _ = _scheduled(mgr)

    def all_bad(cache, g):
        return np.full(cache.num_blocks, BAD_PAGE_INDEX, dtype=np.int64)

    real = _with_rows(mgr, request, all_bad)
    try:
        assert _diffs(mgr, request, monkeypatch) == []
        assert counts[2] > 0, "an unpublished live ordinal must send the group to the full query"
    finally:
        mgr.kv_cache_map[request.py_request_id] = real

    def short(cache, g):
        return np.asarray(cache.get_base_page_indices(g))[: cache.num_blocks - 1]

    fallbacks = counts[2]
    real = _with_rows(mgr, request, short)
    try:
        assert _diffs(mgr, request, monkeypatch) == []
        assert counts[2] > fallbacks
    finally:
        mgr.kv_cache_map[request.py_request_id] = real


def _corrupted(cache, g):
    """A published row with its last live slot changed: the rows path then answers wrong without falling back."""
    row = np.array(np.asarray(cache.get_base_page_indices(g))[: cache.num_blocks], dtype=np.int64)
    live = np.flatnonzero(row != BAD_PAGE_INDEX)
    row[live[-1]] += 1000
    return row


def test_mock_fail_a_corrupted_row_is_caught(mgr, monkeypatch, counts):
    request, _ = _scheduled(mgr)
    real = _with_rows(mgr, request, _corrupted)
    try:
        assert _diffs(mgr, request, monkeypatch) != []
    finally:
        mgr.kv_cache_map[request.py_request_id] = real


def test_verify_mode_counts_a_wrong_row_and_returns_the_full_query(mgr, monkeypatch, counts):
    request, _ = _scheduled(mgr)
    assert _diffs(mgr, request, monkeypatch, mode=2) == []
    assert counts[3] == 0
    real = _with_rows(mgr, request, _corrupted)
    try:
        assert (
            _diffs(mgr, request, monkeypatch, mode=2) == []
        )  # verify returns the full query's answer
        assert counts[3] > 0
    finally:
        mgr.kv_cache_map[request.py_request_id] = real


def test_connector_reports_the_same_request_data_step_by_step(mgr, monkeypatch, counts):
    request, kv_cache = _scheduled(mgr)
    off, on = K.KvCacheConnectorSchedulerOutputRequest(), K.KvCacheConnectorSchedulerOutputRequest()

    def step():
        out = []
        for mode, obj in ((0, off), (1, on)):
            monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", mode)
            d = obj.update_and_build_data(request, mgr)
            out.append(
                (
                    list(d.new_tokens),
                    list(d.new_block_ids),
                    [list(g) for g in d.new_block_ids_by_layer_group],
                    d.computed_position,
                    d.num_scheduled_tokens,
                )
            )
        monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", 0)
        assert out[0] == out[1]
        assert off.block_ids_by_layer_group == on.block_ids_by_layer_group
        return out[1]

    first = step()
    assert any(first[2]), "the first report carries the request's pages"
    calls = counts[0]
    assert step()[2] == [[], []]  # nothing new
    assert counts[0] > calls, "mode 1 must have used the rows path"
    assert kv_cache.resize(kv_cache.capacity + 2 * mgr.tokens_per_block)
    grown = step()
    assert all(len(g) >= 1 for g in grown[2])  # each group reports only its new blocks
    kv_cache.history_length = kv_cache.capacity - 1
    step()


def test_mode_line_is_printed_on_the_first_call_and_on_a_mismatch(mgr, monkeypatch, counts):
    lines = {"info": [], "error": []}
    monkeypatch.setattr(kvm.logger, "info", lambda msg, *a, **k: lines["info"].append(msg))
    monkeypatch.setattr(kvm.logger, "error", lambda msg, *a, **k: lines["error"].append(msg))
    request, _ = _scheduled(mgr)
    monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", 1)
    mgr.get_page_indices_by_layer_group_from(request, [0, 0])
    assert [m for m in lines["info"] if m.startswith("KV_PAGE_DELTA ")][0].startswith(
        "KV_PAGE_DELTA mode=1 calls=1 groups=2 fallbacks="
    )
    monkeypatch.setattr(kvm, "_PAGE_DELTA_MODE", 2)
    real = _with_rows(mgr, request, _corrupted)
    try:
        mgr.get_page_indices_by_layer_group_from(request, [0, 0])
    finally:
        mgr.kv_cache_map[request.py_request_id] = real
    assert len(lines["error"]) == 1 and lines["error"][0].startswith(
        "KV_PAGE_DELTA mode=2 calls=2 groups=4 "
    )


def test_every_nvtx_probe_target_exists():
    """TRTLLM_MC_NVTX wraps what `_TARGETS` names; a renamed method would drop its range in silence (the install line
    lists it as not found). Checked without installing, which would patch the classes for the whole process."""
    import importlib

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import nvtx_probe

    missing = []
    for module_name, class_name, method, _label in nvtx_probe._TARGETS:
        cls = getattr(importlib.import_module(module_name), class_name, None)
        if cls is None or method not in cls.__dict__:
            missing.append(f"{class_name}.{method}")
    new = {
        "_accept_connector_prefix_reservations",
        "_adopt_allocation_stream",
        "_publish_sparse_metadata",
        "get_page_indices_by_layer_group",
        "get_page_indices_by_layer_group_from",
        "update_and_build_data",
    }
    print(f"NVTX targets not found (all rows): {missing or 'none'}")
    assert [m for m in missing if m.split(".", 1)[1] in new] == []
    labels = [label for *_, label in nvtx_probe._TARGETS]
    assert len(labels) == len(set(labels))
    for label in (
        "kv_accept_reservations",
        "kv_adopt_stream",
        "kv_publish_sparse",
        "kv_page_indices",
        "kv_page_indices_from",
        "conn_update_build",
    ):
        assert label in labels
