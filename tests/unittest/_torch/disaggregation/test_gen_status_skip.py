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
"""The generation-side idle status-round skip of KvCacheTransceiverV2.

The transceiver is built without ``__init__``; ``_gen_allgather`` is a fake TP group whose peers
echo this rank's payload, or report the busy bit the test gives them.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.disaggregation import transceiver as tx
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

pytestmark = pytest.mark.cpu_only

WORLD = 8


def _make(monkeypatch, *, force_every=None, tp=WORLD, attention_dp=False):
    if force_every is not None:
        monkeypatch.setattr(tx, "_GEN_STATUS_SKIP_FORCE_EVERY", force_every)
    t = object.__new__(KvCacheTransceiverV2)
    t._mapping = SimpleNamespace(
        rank=0, world_size=tp, tp_size=tp, pp_size=1, cp_size=1, enable_attention_dp=attention_dp
    )
    t._gen_need_sync = tp > 1 and not attention_dp
    t._recv_sessions = {}
    t.calls = 0
    t.peer_busy = False

    def allgather(payload):
        t.calls += 1
        if isinstance(payload, tuple):
            peer = (payload[0], list(payload[1]), t.peer_busy)
            return [payload] + [peer] * (tp - 1)
        return [payload] * tp

    t._gen_allgather = allgather
    t._init_status_skip()
    return t


def _round(t):
    """One at-least-0 status call as check_gen_transfer_status takes it: True when its round ran."""
    before = t.calls
    if t._status_skip and t._status_skip_now():
        return False
    t._gen_consensus([])
    return t.calls > before


@pytest.mark.parametrize("kw", [dict(tp=1), dict(attention_dp=True)], ids=["tp1", "adp"])
def test_engaged_only_on_tensor_parallel_generation(monkeypatch, kw):
    assert _make(monkeypatch)._status_skip
    t = _make(monkeypatch, **kw)
    assert not t._status_skip


def test_admission_reenables_rounds_until_every_rank_is_quiet(monkeypatch):
    t = _make(monkeypatch)
    assert _round(t)  # the first round runs and arms (nobody busy)
    assert not _round(t)
    t.note_gen_admission()
    t._recv_sessions = {1: object()}  # this rank receives
    assert _round(t) and _round(t)
    t._recv_sessions = {}
    t.peer_busy = True  # a peer still receives
    assert _round(t) and _round(t)
    t.peer_busy = False
    assert _round(t)  # a quiet round arms
    assert not _round(t)


def test_pending_publication_counts_as_busy(monkeypatch):
    t = _make(monkeypatch)
    t.note_gen_admission()
    t.set_gen_pending_publication(True)
    assert _round(t) and _round(t)
    t.set_gen_pending_publication(False)
    assert _round(t)
    assert not _round(t)


def test_a_forced_round_runs_every_n_calls_and_disarms_on_a_busy_peer(monkeypatch):
    t = _make(monkeypatch, force_every=4)
    assert _round(t)  # call 1 (disarmed) arms
    assert [_round(t) for _ in range(4)] == [False, False, True, False]  # call 4 is forced
    t = _make(monkeypatch, force_every=2)
    assert _round(t)
    t.peer_busy = True  # a receive started without an admission
    assert _round(t)  # call 2 is forced, sees it busy and disarms
    assert _round(t)


def test_mixed_builds_raise_and_consensus_ids_are_unchanged(monkeypatch):
    t = _make(monkeypatch)
    assert t._gen_consensus([3, 5]) == [3, 5]
    t._gen_allgather = lambda payload: [payload] + [[]] * (WORLD - 1)
    with pytest.raises(RuntimeError, match="busy bit"):
        t._gen_consensus([])
