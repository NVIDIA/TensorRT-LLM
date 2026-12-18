# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_KV_POOL_EARLY_LOOKUP=1, the executor's half: a request entering the shared waiting queue of an attention-DP
context server with late binding is looked up by the rank predicted to bind it (the pool's half -- the gate's chain
check and counters -- is T19 in kv_pool/test_kv_pool_ctx_side.py).

Covered, CPU only:
* predict_bind_ranks: among ranks with late-bind room, least active tokens, then fewest requests, ties by id; each
  prediction takes its tokens and a room; no room anywhere -> every rank is a candidate;
* the queue item's chain is the connector's: the same BlockHashChain in the same scope as the connector's _reuse_scope
  gives a text-only request; LoRA, multimodal and token-less items are not hashed;
* _issue_early_lookups: every rank records the same predicted owners, only the owner looks up, unhashable items are
  counted; _settle_early_owners: a request bound elsewhere is counted on the binding rank and dropped on the owner.
"""

from collections import OrderedDict
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain, ReuseScope
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import _reuse_scope
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import RankState, predict_bind_ranks

pytestmark = pytest.mark.cpu_only

TPB = 32


def _states(tokens, counts=None):
    counts = counts or [0] * len(tokens)
    return [
        RankState(rank=r, num_active_requests=c, num_active_tokens=t)
        for r, (t, c) in enumerate(zip(tokens, counts))
    ]


def test_the_prediction_follows_the_balance_key_and_the_room():
    states = _states([400, 100, 100, 900], counts=[1, 2, 1, 3])
    assert predict_bind_ranks(states, None, [(7, 50)]) == {7: 2}  # 100 tokens, 1 request
    # each prediction takes its tokens: 2 (100 -> 600), then 1 (100 -> 110), then 1 again (110 < 400)
    assert predict_bind_ranks(states, None, [(7, 500), (8, 10), (9, 10)]) == {7: 2, 8: 1, 9: 1}
    # rank 3 has the one room; then no rank has any: every rank is a candidate again
    assert predict_bind_ranks(states, [0, 0, 0, 1], [(7, 50), (8, 50)]) == {7: 3, 8: 2}
    even = _states([0, 0, 0, 0])
    assert [predict_bind_ranks(even, None, [(i, 0)])[i] for i in (2, 5, 8, 15)] == [
        2,
        1,
        0,
        3,
    ]  # ties by id
    # a rank that took one is no longer tied: 2 -> 2, then 6 -> 3 (count 0, first after 2), then 10 -> 0
    assert predict_bind_ranks(even, None, [(2, 0), (6, 0), (10, 0)]) == {2: 2, 6: 3, 10: 0}


def _item(item_id, tokens, *, lora=None, mm=None, urid=None, salt=None):
    params = SimpleNamespace(disagg_request_id=urid) if urid is not None else None
    return SimpleNamespace(
        id=item_id,
        request=SimpleNamespace(
            input_token_ids=tokens,
            lora_config=lora,
            multimodal_input=mm,
            cache_salt=salt,
            py_disaggregated_params=params,
        ),
    )


@pytest.mark.parametrize("salt", [None, "tenant-a"])
def test_the_queue_items_chain_is_the_connectors(salt):
    tokens = list(range(1000, 1000 + 5 * TPB + 7))
    hashes, max_end, urid = pe._queue_item_chain(_item(3, tokens, urid=9003, salt=salt), TPB)
    bound = SimpleNamespace(
        lora_task_id=None,
        multimodal_hashes=None,
        multimodal_positions=None,
        multimodal_lengths=None,
        cache_salt=salt,
    )
    scope = _reuse_scope(bound)  # what the connector hashes the bound request in
    assert hashes == list(BlockHashChain(TPB, scope=scope).extend(tokens)) and len(hashes) == 5
    assert (max_end, urid) == ((len(tokens) - 1) // TPB, 9003)
    assert scope == ReuseScope(cache_salt=salt)


def test_items_whose_scope_or_tokens_the_queue_item_does_not_tell_are_not_hashed():
    tokens = list(range(3 * TPB))
    assert pe._queue_item_chain(_item(1, tokens, lora=object()), TPB) is None
    assert pe._queue_item_chain(_item(1, tokens, mm=object()), TPB) is None
    assert pe._queue_item_chain(_item(1, []), TPB) is None
    assert pe._queue_item_chain(SimpleNamespace(id=1, request=None), TPB) is None


class _Pool:
    tokens_per_block = TPB

    def __init__(self):
        self.early, self.dropped, self.skipped, self.misbound = [], [], 0, 0

    def early_lookup(self, rid, urid, hashes, max_end):
        self.early.append((rid, urid, len(hashes), max_end))
        return True

    def drop_early(self, rid):
        self.dropped.append(rid)
        return True

    def note_early_skipped(self, n=1):
        self.skipped += n

    def note_early_misbound(self, n=1):
        self.misbound += n


def _rank(me, monkeypatch):
    pool = _Pool()
    monkeypatch.setattr(ctx_side, "active", lambda: pool)
    return SimpleNamespace(
        dist=SimpleNamespace(tp_rank=me), _early_owner=OrderedDict(), _EARLY_OWNER_CAP=8
    ), pool


def test_only_the_predicted_rank_looks_up_and_every_rank_records_the_same_owners(monkeypatch):
    states = _states([0, 0, 0, 0])
    items = [_item(i, list(range(2 * TPB + 1)), urid=500 + i) for i in (4, 5, 6)] + [
        _item(9, [1] * TPB, lora=1)
    ]
    owners = None
    for me in range(4):
        ex, pool = _rank(me, monkeypatch)
        PyExecutor._issue_early_lookups(ex, items, states, None)
        assert owners is None or dict(ex._early_owner) == owners
        owners = dict(ex._early_owner)
        assert [e[0] for e in pool.early] == [i for i, r in owners.items() if r == me and i != 9]
        assert pool.skipped == (1 if owners[9] == me else 0)
    assert owners == {4: 0, 5: 1, 6: 2, 9: 3}  # idle ranks: ties by id, each taking a room
    ex, pool = _rank(1, monkeypatch)
    PyExecutor._issue_early_lookups(ex, items, states, None)
    assert pool.early == [(5, 505, 2, 2)]


def test_a_request_bound_elsewhere_is_counted_where_bound_and_dropped_where_predicted(monkeypatch):
    for me, misbound, dropped in ((1, 1, [10]), (0, 1, []), (2, 0, [11]), (3, 0, [])):
        ex, pool = _rank(me, monkeypatch)
        ex._early_owner.update({10: 1, 11: 2, 12: 3})
        placed = {
            0: [SimpleNamespace(id=10)],
            1: [SimpleNamespace(id=11)],
            3: [SimpleNamespace(id=12)],
        }
        PyExecutor._settle_early_owners(ex, placed)
        assert (pool.misbound, pool.dropped) == (misbound, dropped) and not ex._early_owner


def test_the_owner_table_is_bounded(monkeypatch):
    ex, pool = _rank(0, monkeypatch)
    items = [_item(i, []) for i in range(20)]
    PyExecutor._issue_early_lookups(ex, items, _states([0, 0, 0, 0]), None)
    assert list(ex._early_owner) == list(range(12, 20))
