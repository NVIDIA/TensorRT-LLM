# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A rank's wait for a peer's export on its pool thread (adapters/trtllm/stores.py ``_ask_peer``: the PEER round trip
of the NIC warm-up, or of a first read of a new peer), with the CPU fakes of test_trtllm_flow and the real service:

- every other message it receives meanwhile waits in its backlog, in its order, those after the export in the same
  poll too (a real channel's poll returns every message queued; they were dropped);
- the next pump handles them at once: the pool thread does not block on its channel while its backlog holds any;
- the flow harness (``Deployment.pump``) pumps until every rank handled them: the NIC warm-up's step comes at a
  wall-clock moment, and a plan its round trip held back in the pump that brought it is acted on in that same call
  (once the harness returned with it unhandled: a scenario's next step found its request still waiting)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from test_trtllm_flow import TPB, Deployment, _prefill, _turn, toks  # noqa: E402

pytest.importorskip("msgpack")


def test_the_messages_around_the_export_wait_in_the_backlog_in_their_order():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    rc, g = d.ctx(0), d.gen(0)
    before, after = {"t": "marker_before"}, {"t": "marker_after"}
    rc.ch.inbox.append(before)
    send = rc.ch.send

    def send_then_more(m):
        send(m)  # (the loopback service answers at once: the export is in the inbox now)
        if m.get("t") == P.PEER:
            rc.ch.inbox.append(after)  # (queued right behind it: the same poll returns both)

    rc.ch.send = send_then_more
    m = rc._ask_peer(g.loc)
    assert m is not None and m["t"] == P.PEER_EXPORT and int(m["loc"]) == g.loc
    assert rc._backlog == [before, after] and not rc.ch.inbox
    rc.ch.send = send
    rc.pump(0)
    assert not rc._backlog and rc.counters["msg_unknown_marker_before"] == 1
    assert rc.counters["msg_unknown_marker_after"] == 1


def test_the_pool_thread_does_not_wait_on_its_channel_while_its_backlog_holds_messages():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    rc = d.ctx(0)
    assert not rc.busy() and rc._wait_s() > 0  # (idle: it waits for a message or its next report)
    rc._backlog.append({"t": "marker"})
    assert rc._wait_s() == 0.0


def test_a_plan_the_nic_warm_ups_round_trip_held_back_is_handled_in_the_same_harness_pump():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    r0, g = d.ctx(0), d.gen(0)
    x = toks(81, 25)  # an earlier turn: 6 blocks on r0 and g
    _turn(d, r0, g, x)
    # the warm-up's next step falls on the pump that brings the plan: g's GPU not warmed (as after its new READY)
    r0._warmed.discard(g.loc)
    r0._warm_tries[g.loc], r0._warm_inflight, r0._t_warm = 0, None, 0.0
    r0._stores.pop(("vram", g.loc), None)
    held = []
    ask = r0._ask_peer
    r0._ask_peer = lambda loc, timeout_s=30.0: (lambda m: held.append([x["t"] for x in r0._backlog]) or m)(
        ask(loc, timeout_s))
    a = x + toks(82, 9)
    d.rid += 1
    rid = d.rid
    d.remember(np.asarray(a, np.int64))
    r0.exec_admit(rid, "A", np.asarray(a, np.int64), len(a), None, None, True)
    d.pump()
    assert held and held[0] == [P.PLAN], held  # the warm-up's round trip ran in that pump and held the plan back
    assert not r0.exec_pending([rid]) and not r0._backlog
    c, m = _prefill(d, r0, rid, a)
    assert m == (len(x) - 1) // TPB
    d.check()
