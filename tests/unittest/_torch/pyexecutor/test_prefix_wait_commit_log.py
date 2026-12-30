# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PrefixWaitPlanner root/tail fast checks and binary search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.scheduler.prefix_wait_planner import (
    MIN_GAIN_BLOCKS,
    PREFIX_UNIT_BLOCKS,
    PrefixWaitPlanner,
)


@dataclass
class _StubRequest:
    py_request_id: int
    tokens: np.ndarray
    context_remaining_length: int
    is_first_context_chunk: bool = True
    is_dummy_request: bool = False
    multimodal_hashes: Optional[List[bytes]] = None
    py_prompt_embeds: Optional[object] = None
    lora_task_id: Optional[int] = None
    cache_salt: Optional[str] = None
    py_conversation_params: Optional[object] = None

    def get_tokens_view(self, beam: int) -> np.ndarray:
        del beam
        return self.tokens


class _CountingDict(dict):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.lookups = 0

    def __contains__(self, key: object) -> bool:
        self.lookups += 1
        return super().__contains__(key)

    def get(self, key: object, default: object = None) -> object:
        self.lookups += 1
        return super().get(key, default)


class _StubKVCacheManager:
    def __init__(self, tokens_per_block: int = 32) -> None:
        self.tokens_per_block = tokens_per_block
        self.kv_cache_map: Dict[int, object] = {}
        self.reusable_by_req: Dict[int, int] = {}
        self.limit_by_req: Dict[int, int] = {}
        self.probe_calls = 0

    def probe_context_reuse(self, req: _StubRequest, max_depth: Optional[int] = None) -> int:
        self.probe_calls += 1
        reusable = self.reusable_by_req.get(req.py_request_id, 0)
        return reusable if max_depth is None else min(reusable, max_depth)

    def context_reuse_claim_limit(self, req: _StubRequest) -> Optional[int]:
        return self.limit_by_req.get(req.py_request_id)

    def request_prefix_snapshot(self, owner: _StubRequest, shared: int) -> bool:
        del owner
        return shared > 0


def _make_req(req_id: int, units: List[int], unit_tokens: int = 256) -> _StubRequest:
    arr = np.concatenate(
        [np.full(unit_tokens, u, dtype=np.int32) for u in units]
        + [np.array([999999], dtype=np.int32)]
    )
    return _StubRequest(py_request_id=req_id, tokens=arr, context_remaining_length=len(arr))


@pytest.mark.cpu_only
def test_prefix_wait_planner_root_tail_and_binary_search_parity() -> None:
    mgr = _StubKVCacheManager(tokens_per_block=32)
    planner = PrefixWaitPlanner(mgr)
    unit_tokens = PREFIX_UNIT_BLOCKS * 32
    total_units = 64

    base_units = list(range(1, total_units + 1))
    owner = _make_req(10, base_units, unit_tokens)
    planner.plan([owner])
    mgr.kv_cache_map[10] = object()
    planner.add_owner(owner)

    counting = _CountingDict(planner._owners_by_digest)
    planner._owners_by_digest = counting

    # Disjoint prefix: root check rejects in 1 lookup and skips probe_context_reuse.
    miss = _make_req(20, [5000 + i for i in range(total_units)], unit_tokens)
    counting.lookups = 0
    assert planner.plan([miss]) == {}
    assert counting.lookups == 1
    assert mgr.probe_calls == 0

    # Complete prefix match (differing only in final recomputed token): root + tail = 2 lookups.
    full = _make_req(21, list(base_units), unit_tokens)
    counting.lookups = 0
    assert planner.plan([full]) == {21: None}
    assert counting.lookups == 2
    # A wait is decided by the walk capped at the shared prefix, then confirmed by the full walk.
    assert mgr.probe_calls == 2

    # Partial prefix match above MIN_GAIN_BLOCKS: O(log B) lookups and exact wait decision.
    min_units = MIN_GAIN_BLOCKS // PREFIX_UNIT_BLOCKS
    for shared_units in (min_units - 1, min_units, 27, total_units - 1):
        cand_units = base_units[:shared_units] + [
            8000 + i for i in range(total_units - shared_units)
        ]
        cand = _make_req(100 + shared_units, cand_units, unit_tokens)
        before_probes = mgr.probe_calls
        counting.lookups = 0
        res = planner.plan([cand])
        assert counting.lookups <= 9
        if shared_units < min_units:
            assert res == {}
            assert mgr.probe_calls == before_probes
        else:
            assert res == {cand.py_request_id: None}
            assert mgr.probe_calls == before_probes + 2


@pytest.mark.cpu_only
def test_prefix_wait_planner_tie_breaking_and_pass_owner_registration() -> None:
    mgr = _StubKVCacheManager(tokens_per_block=32)
    planner = PrefixWaitPlanner(mgr)
    unit_tokens = PREFIX_UNIT_BLOCKS * 32
    base_units = list(range(1, 20))

    # Two live owners sharing the same prefix: lowest request ID wins.
    owner_hi = _make_req(30, base_units, unit_tokens)
    owner_lo = _make_req(12, base_units, unit_tokens)
    planner.plan([owner_hi])
    mgr.kv_cache_map[30] = object()
    planner.add_owner(owner_hi)
    planner._fingerprints_of(owner_lo)
    mgr.kv_cache_map[12] = object()
    planner.add_owner(owner_lo)

    picked, depth = planner._deepest_owner(planner._fingerprints_of(owner_lo))
    assert picked is owner_lo and depth == 19

    # Live owner wins ties at equal depth over a provisional pass_owner, while a deeper
    # provisional pass_owner overrides the shallower live owner.
    ext_units = base_units + [901, 902, 903, 904, 905, 906, 907, 908]
    mgr.reusable_by_req[40] = len(base_units) * unit_tokens
    prov = _make_req(40, ext_units, unit_tokens)
    waiter_same = _make_req(41, base_units + [777], unit_tokens)
    waiter_deep = _make_req(42, ext_units, unit_tokens)
    waits = planner.plan([prov, waiter_same, waiter_deep])
    assert waits[41] is None
    assert waits[42] == 40
