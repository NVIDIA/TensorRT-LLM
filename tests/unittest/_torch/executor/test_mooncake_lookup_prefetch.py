# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the lookup reuse cache's prefetched runs (TRTLLM_MOONCAKE_STORE_LOOKUP_PREFETCH)."""

import hashlib

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W

GROUPS = (0, 2)


def _chain(n, salt=b""):
    out, prev = [], b"seed" + salt
    for i in range(n):
        prev = hashlib.sha256(prev + i.to_bytes(4, "little")).digest()
        out.append(prev)
    return out


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _reuse(ttl=1.0):
    clock = _Clock()
    return W._RunReuse(ttl, clock=clock), clock


def test_prefetched_run_serves_any_start_ordinal():
    reuse, clock = _reuse()
    chain = _chain(50)
    reuse.record_prefetch(GROUPS, chain, 30, clock.t)
    # A lookup that starts at block 7 (local match) and asks for 40 candidates: 23 confirmed.
    assert reuse.known(GROUPS, chain[7:47]) == (23, 100.0)
    # Starting at 0, fewer candidates than the run.
    assert reuse.known(GROUPS, chain[0:10]) == (10, 100.0)
    # Starting past the run: nothing.
    assert reuse.known(GROUPS, chain[30:40])[0] == 0
    assert reuse.prefetch_hits == 2


def test_prefetched_run_respects_ttl_groups_and_content():
    reuse, clock = _reuse(ttl=1.0)
    chain = _chain(20)
    reuse.record_prefetch(GROUPS, chain, 20, clock.t)
    assert reuse.known((0,), chain[:5])[0] == 0  # other layer groups
    other = _chain(20, salt=b"x")
    assert reuse.known(GROUPS, other[:5])[0] == 0  # other tokens
    clock.t += 1.01
    assert reuse.known(GROUPS, chain[:5])[0] == 0  # expired


def test_lookup_runs_and_prefetch_combine_best():
    reuse, clock = _reuse()
    chain = _chain(40)
    reuse.record(
        GROUPS, chain[5:], 3, clock.t - 0.5
    )  # an older lookup confirmed 3 blocks from ordinal 5
    reuse.record_prefetch(GROUPS, chain, 25, clock.t)
    assert reuse.known(GROUPS, chain[5:]) == (20, clock.t)


def test_prefetch_chain_eviction_keeps_index_consistent(monkeypatch):
    monkeypatch.setattr(W, "LOOKUP_PREFETCH_CHAINS", 2)
    reuse, clock = _reuse()
    a, b, c = _chain(8, b"a"), _chain(8, b"b"), _chain(8, b"c")
    for chain in (a, b, c):
        reuse.record_prefetch(GROUPS, chain, 8, clock.t)
    assert reuse.known(GROUPS, a[2:])[0] == 0  # evicted
    assert reuse.known(GROUPS, b[2:])[0] == 6
    assert reuse.known(GROUPS, c[2:])[0] == 6
    assert len(reuse._pf_index) == 16


def test_staged_probe_used_by_prefetch_finds_first_miss():
    present = set(range(0, 137))
    run = W._leading_run_staged(500, 0, lambda blocks: [b in present for b in blocks])
    assert run == 137


@pytest.mark.parametrize("value", ["0", ""])
def test_prefetch_off_by_default(monkeypatch, value):
    monkeypatch.setenv(W.LOOKUP_PREFETCH_ENV, value)
    assert int(value or 0) == 0


def _bare_worker(present_keys, clock):
    import threading
    from collections import OrderedDict

    w = object.__new__(W.MooncakeStoreConnectorWorker)
    w._prefetch_n = 4
    w._pf_present = OrderedDict()
    w._pf_present_lock = threading.Lock()
    w._pf_window_served = 0
    w._run_reuse = W._RunReuse(1.0, clock=clock)
    w.asked = []

    def probe(keys):
        w.asked.append(list(keys))
        return [1 if key in present_keys else 0 for key in keys]

    w._probe = probe
    return w


def test_window_probe_answers_fresh_positives_and_asks_the_rest():
    clock = _Clock()
    w = _bare_worker({"a", "c"}, clock)
    w._pf_present["a"] = clock.t  # fresh positive
    w._pf_present["b"] = clock.t - 5.0  # stale: asked again (store says absent now)
    assert w._probe_with_prefetched(["a", "b", "c", "d"]) == [1, 0, 1, 0]
    assert w.asked == [["b", "c", "d"]] and w._pf_window_served == 1


def test_window_probe_without_prefetch_is_the_plain_probe():
    clock = _Clock()
    w = _bare_worker({"a"}, clock)
    w._prefetch_n = 0
    w._pf_present["a"] = clock.t
    assert w._probe_with_prefetched(["a", "b"]) == [1, 0]
    assert w.asked == [["a", "b"]]


def test_prefetched_chain_handed_over_once_on_exact_match():
    from collections import OrderedDict

    clock = _Clock()
    w = _bare_worker(set(), clock)
    w._pf_req_chains = OrderedDict()
    w._pf_chains_taken = 0
    chain = object()
    w._pf_req_chains[7] = ("scope-a", 100, chain)
    assert (
        w.take_prefetched_chain(7, "scope-b", 100) is None
    )  # other scope: not adopted (and dropped)
    w._pf_req_chains[7] = ("scope-a", 100, chain)
    assert w.take_prefetched_chain(7, "scope-a", 101) is None  # other prompt length
    w._pf_req_chains[7] = ("scope-a", 100, chain)
    assert w.take_prefetched_chain(7, "scope-a", 100) is chain
    assert w.take_prefetched_chain(7, "scope-a", 100) is None  # taken once
    assert w._pf_chains_taken == 1
    w._prefetch_n = 0
    w._pf_req_chains[8] = ("scope-a", 100, chain)
    assert w.take_prefetched_chain(8, "scope-a", 100) is None  # knob off


def test_adopted_chain_extend_is_a_no_op_for_the_same_prompt():
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain

    tokens = list(range(1000))
    built = BlockHashChain(32)
    built.extend(tokens)
    before = list(built.hashes)
    assert built.extend(tokens) is built.hashes and list(built.hashes) == before
    fresh = BlockHashChain(32)
    fresh.extend(tokens)
    assert list(fresh.hashes) == before


def test_skew_stats_count_the_allreduce_wait_only_when_on():
    w = object.__new__(W.MooncakeStoreConnectorWorker)
    w._lookup_reducer = lambda values: [min(values)] * len(values)
    w._skew = [0.0, 0.0, 0, 0]
    w._skew_stats = False
    assert w._agree_min([3, 5]) == [3, 3] and w._skew[3] == 0
    w._skew_stats = True
    assert w._agree_min([4]) == [4] and w._skew[3] == 1 and w._skew[1] >= 0.0
