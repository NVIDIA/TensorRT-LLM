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
"""A ctx rank never lets a request starve while this GPU holds pages atrium could give back.

The failure this prevents: the directory ran its ctx VRAM pool (--set ctx_pool=1) while READY told the ranks it was off
(the flag followed a command-line flag only), so no rank claimed the pages lent to the pool's units: a 777k-token miss waited an
hour on a rank whose GPU lent 49.7 GiB, and the warm-up, which waits for every primer, stopped.

- one switch: --set ctx_pool=1 (or the service's ctx_pool argument) turns the ctx pool on for the core, READY and the
  ranks alike;
- a rank whose GPU holds lent pages claims for its waiting requests whatever READY said;
- the starvation guard: a request schedulable and not started for ctx_starve_s while the page budget refuses it claims
  what it needs at once (its prompt, the budget's reserve, what started prompts still allocate) from the pages held
  here, lent or at rest.

The scenarios run on the fake_clock fixture (conftest.py): FREE reports, waits and the guard's timers read a clock that
moves only when the test says so.
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_kvcm import FA, PAGE_BYTES, TPB, WIN  # noqa: E402
from test_trtllm_ctx_wedge import _admit, _chunk  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402


def _pooled(clock, arena_slots=None, **switch):
    """A ctx rank whose GPU took at-rest units from a full host (pages lent outside the reuse tree)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, arena_slots=arena_slots or {FA: 30, WIN: 12},
                   gpu_slots={FA: 400, WIN: 200}, clock=clock, **switch)
    r, g = d.ctx(0), d.gen(0)
    convs = [toks(900 + i, 23) for i in range(8)]
    for rnd in range(3):
        for i, conv in enumerate(convs):
            rid, ref, c, m = d.ctx_request(r, conv, expect_gen=True)
            grid, gc = d.handoff(r, c, g, ref, conv)
            d.ctx_free(r, rid, c)
            d.gen_end(g, grid, gc)
            d.hub.tick()
            d.pump()
            d.check()
            convs[i] = conv + toks(1000 * rnd + i, 4)
    return d, r, g


def _summary(d, r):
    keys = ("lent_fa_blocks", "lent_snaps", "drop_fa_lent", "ready_hit", "ready_miss", "claims_sent")
    svc = ("move_pull_sent", "move_demote_sent", "claims_as_demand")
    return {k: r.counters[k] for k in keys}, {k: d.svc.counters[k] for k in svc}, len(r._fa_lent)


def test_ctx_pool_by_the_argument_or_set_is_one_switch(capfd, fake_clock):
    """The service's ctx_pool argument alone and --set ctx_pool=1 alone: the core and READY see the same switch, the
    service says where it came from, and the same traffic runs the same way."""
    runs = {}
    for name, switch in (("arg", dict(ctx_pool=True)), ("set", dict(sets={"ctx_pool": True}))):
        d, r, g = _pooled(fake_clock, **switch)
        out = capfd.readouterr().out
        assert d.svc.ctx_pool and d.svc.core.pc.ctx_pool, name
        assert f"ctx pool on (source: {'argument' if name == 'arg' else '--set'})" in out, out
        assert ("; --set 1: ctx_pool=True" if name == "set" else "; --set 0: ") in out, out  # (the policy receipt)
        runs[name] = _summary(d, r)
    assert runs["arg"] == runs["set"]
    assert runs["arg"][2] > 0 and runs["arg"][0]["lent_fa_blocks"] > 0
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, clock=fake_clock)
    assert not d.svc.ctx_pool
    out = capfd.readouterr().out
    assert "ctx pool on" not in out
    assert "[atrium-svc] policy value: ladder False, fork_snapshots False, dedupe False, victim_sample 0, " in out, out


def _claims(r):
    """The claims rank r sends from now on (FREE shortfalls, bytes)."""
    sent = []
    send = r.ch.send

    def record(msg):
        if msg.get("t") == P.FREE and msg.get("shortfall"):
            sent.append(float(msg["shortfall"]))
        send(msg)

    r.ch.send = record
    return sent


def _adds(r):
    """FA pages a claim adds to a head's prompt: the page budget's reserve and the head's snapshot."""
    return r.ctx_claim_reserve_tokens // TPB + r.win_blocks * PAGE_BYTES[WIN] // PAGE_BYTES[FA]


def test_lent_pages_are_claimed_for_a_waiting_miss_whatever_ready_said(fake_clock):
    """The GPU lent pages to its units (the rank does not consult READY's ctx_pool); a miss whose prompt does not
    fit the free pages waits (the engine admits a first chunk only when the whole prompt fits). The rank claims, the
    directory demotes the units, and the prompt fits."""
    d, r, g = _pooled(fake_clock, sets={"ctx_pool": True})
    r.cfg.free_report_s = 0.0
    lent0 = len(r._fa_lent)
    free_pages = r.be.free_bytes()[FA] // PAGE_BYTES[FA]
    extra = (lent0 - _adds(r)) // 2
    assert extra > 0 and free_pages < 400
    n = (free_pages + extra) * TPB  # more than the free pages, less than free + lent
    claims0 = r.counters["claims_sent"]
    rid = _admit(d, r, toks(7700, n + 1), "big")
    assert r._ctx[rid].state == "ready"
    for _ in range(5):
        d.hub.tick()
        d.pump()
    assert r.counters["claims_sent"] > claims0
    assert len(r._fa_lent) < lent0, "the directory took units off this GPU"
    assert r.be.free_bytes()[FA] // PAGE_BYTES[FA] >= n // TPB + 1, "the prompt fits now"
    d.check()


def test_a_starving_request_claims_what_the_page_budget_needs(fake_clock):
    """The starvation guard on a GPU whose pages are claimed only when a request starves (held at rest: no regular
    claim here): a miss whose own prompt fits the free pages, behind a started prompt the engine's page budget
    reserves the rest of, is refused pass after pass. ctx_starve_s after it became schedulable (and refused), the rank
    claims its prompt + the started prompt's rest + the budget's reserve; the directory frees pages until both fit.
    Counted (starve_claims, the longest wait) on the stats line."""
    d, r, g = _pooled(fake_clock, sets={"ctx_pool": True})
    r._ctx_claim_need = lambda count=True: 0.0  # (a GPU with pages held at rest only: no regular claim)
    r.cfg.free_report_s = 0.0
    r.ctx_claim_reserve_tokens = 0
    r.ctx_starve_s = 5.0
    lent0 = len(r._fa_lent)
    free_pages = r.be.free_bytes()[FA] // PAGE_BYTES[FA]
    assert lent0 > 8
    # a started prompt that will take all but 4 of the free pages: two thirds of it ran (the FA pool is the tight one)
    long_blocks = free_pages - 4
    long_tokens = toks(7800, long_blocks * TPB + 1)
    lrid = _admit(d, r, long_tokens, "long")
    c = r.be.k.new_cache(np.asarray(long_tokens, np.int64), len(long_tokens) - 1)
    pos = 0
    while pos < 2 * long_blocks // 3 * TPB:
        pos += 3 * TPB
        _chunk(r, lrid, c, long_tokens, pos)
    owed = r._owed(r._ctx[lrid])
    # a miss that fits the free pages alone, not with the started prompt's rest
    wrid = _admit(d, r, toks(7900, 6 * TPB + 1), "waits")
    st = r._ctx[wrid]
    sent = _claims(r)
    d.pump()
    assert r.counters["starve_claims"] == 0 and not sent  # not starving yet
    r.exec_ctx_pass({wrid: "page_refused"})
    st.ready_t -= 6.0  # schedulable for 6 s, refused just now
    for _ in range(5):
        d.hub.tick()
        d.pump()
    head = (st.prompt_len + r.ctx_claim_reserve_tokens) * PAGE_BYTES[FA] / TPB + r.win_blocks * PAGE_BYTES[WIN] + owed
    assert r.counters["starve_claims"] > 0 and r._starve_max_s >= 6.0 and sent and sent[0] == head
    assert len(r._fa_lent) < lent0
    assert r.be.free_bytes()[FA] >= owed + 7 * PAGE_BYTES[FA], "the waiting prompt fits next to the started one"
    assert f"starve {r.counters['starve_claims']} claims max " in r.stats_line()
    r.be.k.close(c)


def test_a_flood_of_starving_requests_claims_for_its_head_within_the_gpu(fake_clock):
    """Seen on hardware: a warm-up's primer flood left dozens of requests starving, and the guard claimed their
    prompts summed (80-88 GiB of a 66.8 GiB pool), which evicted every unit. Each claim is for the head alone now (the
    earliest ready, the one the page budget admits first), the regular claim and the guard alike, and never more than
    the GPU could free (its free pages + the pages lent and held here)."""
    d, r, g = _pooled(fake_clock, sets={"ctx_pool": True})
    r.cfg.free_report_s = 0.0
    r.ctx_starve_s = 5.0
    page = PAGE_BYTES[FA]
    lent0 = len(r._fa_lent)
    free0 = r.be.free_bytes()[FA] // page
    ceiling = (free0 + lent0 + r._held_blocks) * page
    head_blocks = free0 + (lent0 - _adds(r)) // 2  # the head needs some of the lent pages
    sent = _claims(r)
    rids = [_admit(d, r, toks(8000, head_blocks * TPB + 1), "head")]
    fake_clock.advance(0.01)
    for i in range(30):  # the flood behind it: 30 x 20 blocks, more than the GPU (400) on their own
        rids.append(_admit(d, r, toks(8001 + i, 20 * TPB + 1), f"p{i}"))
    assert sum(r._ctx[x].prompt_len for x in rids) // TPB > 400
    for st in (r._ctx[x] for x in rids):
        st.ready_t -= 6.0
    r.exec_ctx_pass({x: "page_refused" for x in rids})
    head = (r._ctx[rids[0]].prompt_len + r.ctx_claim_reserve_tokens) * page / TPB + r.win_blocks * PAGE_BYTES[WIN]
    assert r._ctx_starving(fake_clock()) == head == r._ctx_claim_need()  # all 31 starve; the claim is the head's
    for _ in range(3):
        d.hub.tick()
        d.pump()
    assert sent and set(sent) == {head}, (sent, head)
    assert max(sent) <= ceiling <= 400 * page
    assert r.counters["claim_unfit"] == 0
    assert r.be.free_bytes()[FA] >= head - r.win_blocks * PAGE_BYTES[WIN], "the head fits"
    d.check()


def test_a_head_larger_than_what_the_gpu_could_free_claims_nothing(fake_clock):
    """A head whose prompt does not fit even with every page atrium holds here given back is not the pool's to solve:
    no claim (it would only evict the pool's units), counted as claim_unfit."""
    d, r, g = _pooled(fake_clock, sets={"ctx_pool": True})
    r.cfg.free_report_s = 0.0
    r.ctx_starve_s = 5.0
    page = PAGE_BYTES[FA]
    lent0 = len(r._fa_lent)
    free0 = r.be.free_bytes()[FA] // page
    sent = _claims(r)
    rid = _admit(d, r, toks(8100, (free0 + lent0 + r._held_blocks + 1) * TPB + 1), "huge")
    r._ctx[rid].ready_t -= 6.0
    r.exec_ctx_pass({rid: "page_refused"})
    for _ in range(3):
        d.hub.tick()
        d.pump()
    assert not sent and r.counters["claim_unfit"] > 0 and len(r._fa_lent) == lent0
    assert f"unfit {r.counters['claim_unfit']} |" in r.stats_line()


def test_no_starvation_claim_without_refusal_or_while_passes_run(fake_clock):
    """A request schedulable for a while but not refused for pages (another reason, passes running) claims nothing;
    with no scheduler pass for 2 s (the engine idles) it counts as starving."""
    d, r, g = _pooled(fake_clock, sets={"ctx_pool": True})
    r.ctx_claim_reserve_tokens = 0
    r.ctx_starve_s = 5.0
    wrid = _admit(d, r, toks(7950, 6 * TPB + 1), "waits")
    st = r._ctx[wrid]
    st.ready_t -= 60.0
    now = fake_clock()
    r.exec_ctx_pass({wrid: "token_budget"})
    assert r._ctx_starving(fake_clock()) == 0.0
    r._t_ctx_pass = now - 3.0  # no pass for 3 s
    assert r._ctx_starving(fake_clock()) > 0.0
    r.ctx_starve_s = 0.0  # off
    assert r._ctx_starving(fake_clock()) == 0.0
