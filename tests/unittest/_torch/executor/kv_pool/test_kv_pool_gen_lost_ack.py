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
"""TRTLLM_KV_POOL_GEN_LOST_ACK (gen_side.LOST_ACK_ENV, off by default), on CPU: a request the rank gives
up -- refused at its receipt after the copy path broke, given up live or held (unnamed) at the break, or at its take
-- keeps its pages until the directory answered its `lost` (asked as a request; the directory answers once it gave
the request up), or lost_hold_s passed (counted gen_lost_held_timeout); an `unknown` answer is never that answer.
Freed before (`gen_lost_frees_before_ack`, the behaviour without the switch), the pages go while the directory still
counts them as the rank's (FakeKvManager's `early`: the directory still needed them). GenWorld: the real Directory,
movers and pools; `hold_async` keeps the rank's `lost` from the directory until `answer_async`."""

__extra_import_path__ = ["."]

import pytest

pytest.importorskip("xxhash")
from gen_fakes import GEN_MACHINE, GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        kw.setdefault("lost_ack", True)
        w = GenWorld(pages_per_step=2, lead_s=0.0, readable=False, **kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def break_copy_path(pool):
    with pool._lock:
        pool._break_copy_path_locked("test: the copy thread's context is gone")
        pool._cv.notify_all()


def given_up_at_receipt(w):
    """Request 1 handed to rank 0 after its copy path broke (not pooled: `lost` at once, held by the client), then its
    end. Returns the request."""
    break_copy_path(w.pool)
    req = w.request(1, 4, max_new=8)
    w.clients[0].hold_async = True
    w.receive(req)
    w.step(1)  # the pool thread asks its `lost`
    assert w.pool.counts["not_pooled_copy_path_broken"] == 1 and len(w.clients[0].async_held) == 1
    w.terminate(req)
    return req


def test_a_request_refused_at_receipt_keeps_its_pages_until_its_lost_is_answered(world):
    w = world()
    given_up_at_receipt(w)
    w.step(5)
    assert 1 not in w.freed_rids and w.pool.holds_pages() and w.pool.counts["gen_lost_held"] == 1
    assert w.needed("1", 0)  # the directory has not heard: the pages are still the rank's to it
    assert w.clients[0].answer_async() == 1
    w.step(1)
    c = w.pool.counts
    assert 1 in w.freed_rids and not w.kvms[0].early and not w.pool.holds_pages()
    assert (
        c["lost_answered"] == 1 and c["gen_lost_released"] == 1 and "gen_lost_held_timeout" not in c
    ), c


def test_freed_before_the_answer_the_pages_go_while_the_directory_still_needs_them(world):
    """gen_lost_frees_before_ack: freed at its end, as without the switch (its `lost` still asked)."""
    w = world(pool_ablate=("gen_lost_frees_before_ack",))
    given_up_at_receipt(w)
    assert (
        1 in w.freed_rids and w.kvms[0].early
    )  # freed while the directory still counted them as the rank's
    assert "gen_lost_held" not in w.pool.counts and w.pool.counts["lost_asked"] == 1


def test_a_live_request_given_up_at_the_break_waits_for_the_answer_at_its_end(world):
    w = world()
    req = w.request(1, 4, max_new=8)
    w.receive(req)
    w.step(1)
    w.clients[0].hold_async = True
    break_copy_path(w.pool)
    w.step(1)  # its `lost` asked
    assert len(w.clients[0].async_held) == 1
    w.terminate(req)
    w.step(3)
    assert 1 not in w.freed_rids and w.needed("1", 0)
    w.clients[0].answer_async()
    w.step(1)
    assert 1 in w.freed_rids and not w.kvms[0].early


def test_a_held_unnamed_request_given_up_at_the_break_waits_for_the_answer(world):
    w = world()
    w.movers[GEN_MACHINE].hold = True  # its pre-copy never lands: held at its end
    req = w.request(1, 4, max_new=8)
    w.receive(req)
    w.step(3)
    assert not w.terminate(req)
    w.step(1)
    assert w.pool._held[1].named_pages == 0
    w.clients[0].hold_async = True
    break_copy_path(w.pool)
    w.step(3)
    assert 1 not in w.freed_rids and w.pool.counts["lost_asked"] == 1
    w.clients[0].answer_async()
    w.step(2)
    assert 1 in w.freed_rids and not w.kvms[0].early


def test_a_request_given_up_at_its_take_waits_for_the_answer(world):
    w = world()
    req = w.request(1, 4, max_new=8)
    w.receive(req)
    w.step(1)
    w.clients[0].hold_async = True
    req.py_kv_transfer_timed_out = True  # its take gives it up (transfer_timeout)
    assert not w.terminate(req)
    w.step(3)
    assert 1 not in w.freed_rids and w.pool.counts["free_transfer_timeout"] == 1
    w.clients[0].answer_async()
    w.step(2)
    assert 1 in w.freed_rids and not w.kvms[0].early


def test_an_unknown_answer_is_never_the_answer_the_pages_go_after_lost_hold_s_counted(world):
    w = world(lost_hold_s=1.0)
    given_up_at_receipt(w)
    w.clients[0].answer_hook = (
        lambda op, answer: {"status": "unknown", "why": "timeout"} if op == "lost" else answer
    )
    w.clients[0].answer_async()
    w.step(5)
    assert 1 not in w.freed_rids and w.pool.counts["lost_answer_unknown"] == 1
    w.until(lambda: 1 in w.freed_rids, steps=40)  # lost_hold_s: 20 steps
    assert w.pool.counts["gen_lost_held_timeout"] == 1 and "lost_answered" not in w.pool.counts


def test_the_directory_answers_a_lost_asked_at_once_the_pages_go_at_the_end(world):
    """No client hold: the directory takes the `lost` at once and answers it; the request is freed at its end."""
    w = world()
    break_copy_path(w.pool)
    req = w.request(1, 4, max_new=8)
    w.receive(req)
    w.step(1)
    assert w.pool.counts["lost_answered"] == 1 and not w.needed("1", 0)
    assert w.terminate(req) and not w.kvms[0].early and "gen_lost_held" not in w.pool.counts
    assert w.pool.stats()["lost_ack"]["on"] is True


def test_off_by_default_a_lost_is_a_message_and_the_pages_go_at_once(world, monkeypatch):
    w = world(lost_ack=False)
    break_copy_path(w.pool)
    req = w.request(1, 4, max_new=8)
    w.receive(req)
    w.step(1)
    assert w.clients[0].ops("lost") and "lost_asked" not in w.pool.counts
    assert w.terminate(req) and w.pool.stats()["lost_ack"]["on"] is False
    monkeypatch.delenv(gs.LOST_ACK_ENV, raising=False)
    assert not gs.lost_ack_on()
    monkeypatch.setenv(gs.LOST_ACK_ENV, "1")
    assert gs.lost_ack_on()


def test_the_ablation_name_is_known():
    assert "gen_lost_frees_before_ack" in gs.GEN_ABLATIONS
