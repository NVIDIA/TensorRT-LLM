# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rank paths tested on one rank of the flow deployment (tests/test_trtllm_flow.py): what a rank does with a move it
can no longer serve, and how a snapshot set's borrow evicts ahead."""
import collections
import os
import sys
import types

import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P


def _deployment(**kw):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from test_trtllm_flow import Deployment

    return Deployment(**kw)


def test_a_move_of_blocks_no_longer_held_is_refused_quietly():
    """A demotion ordered for FA blocks this rank already let go (its own drop crossed the order): the move is refused
    (DONE not ok, counted move_failed and move_not_held) and logged as info, not as an error."""
    d = _deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r = d.ctx(0)
    logs = []
    r._log = lambda level, msg: logs.append((level, msg))
    sent = []
    send = r.ch.send
    r.ch.send = lambda m: (sent.append(m), send(m))[1]
    not_held = np.asarray([12345, 12346], np.int64)  # (slots this rank never held)
    dst = P.global_slot(int(r.own_arena), np.asarray([0, 1], np.int64))
    r._start_move({"id": 424242, "kind": "fa", "src_slots": P.pack(not_held), "dst_slots": P.pack(dst), "dst": 0,
                   "reason": "demote"})
    assert r.counters["move_not_held"] == 1 and r.counters["move_failed"] == 1
    assert [lv for lv, m in logs if "424242" in m] == ["info"]
    assert any(m.get("t") == P.DONE and m.get("id") == 424242 and m.get("ok") is False for m in sent)


def test_a_snapshot_set_borrow_counts_the_pages_it_evicted_ahead():
    """The rank asks the backend to evict ahead before it borrows a snapshot set (``evict_ahead_window``, a no-op
    unless TRTLLM_ATRIUM_PREFREE_READY=1) and counts the borrows that evicted and the pages; the set's event is kept
    for its first copy as before. A backend without the call borrows as before."""
    for ahead, n_ahead, pages in ((lambda n: 5, 1, 5), (lambda n: 0, 0, 0), (None, 0, 0)):
        be = types.SimpleNamespace(borrow_window=lambda n, stream=None: ([7, 8], np.asarray([3, 4])))
        if ahead is not None:
            be.evict_ahead_window = ahead
        stub = types.SimpleNamespace(be=be, counters=collections.Counter(), _set_ev={}, _record_on=lambda bs: "ev")
        got = AtriumRank._borrow_set(stub, 2)
        assert got[0] == [7, 8] and stub._set_ev == {7: "ev"}
        assert stub.counters["snap_borrow_evicted_ahead"] == n_ahead
        assert stub.counters["snap_borrow_evicted_pages"] == pages
