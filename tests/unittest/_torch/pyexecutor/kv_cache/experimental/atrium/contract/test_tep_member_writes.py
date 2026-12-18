# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A member of an attention-TP gen instance posts its move parts at a lockstep point, later than its ORDERS came
(lockstep.py: a part waits for its move's mark). With TRTLLM_ATRIUM_OWNER_BOOT=1 it records, on arrival, the identity
of each other process's arena the part writes (export, NIC registration, boot) and refuses the part at posting if a
READY since gave one of them to another process (its allocator may have handed the part's slots out again): nothing
is posted and the part is reported failed like any failed part. Without the switch nothing is recorded or checked."""
import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
from tp_harness import TepDeployment


def _part_into_another_process(d, r):
    """A part (of instance move 77, not marked yet) that writes 2 FA blocks of the member into a ctx rank's arena."""
    other = next(i for i, a in r.arenas.items() if a.get("owner", "").startswith("ctx-"))
    host = next(lc for lc, node in r.host_locs.items() if node == int(r.arenas[other]["node"]))
    return other, {"id": 9001, "mv": 77, "kind": "fa", "reason": "spill", "src": r.loc, "dst": host,
                   "src_slots": P.pack(np.arange(2)), "dst_slots": P.pack(P.global_slot(other, np.arange(2)))}


def _replaced(r, idx):
    """The member applies a READY in which arena ``idx`` belongs to a new process (another export, NIC, boot)."""
    m = r.svc_ready
    arenas = []
    for a in m["arenas"]:
        a = dict(a)
        if int(a["idx"]) == idx:
            a.update(blob=b"another export", nic=b"another registration", boot="a new process")
        arenas.append(a)
    r._on_ready(dict(m, arenas=arenas))


@pytest.mark.parametrize("on", [True, False])
def test_a_ready_that_replaces_the_destination_owner_before_the_lockstep_start_refuses_the_part(monkeypatch, on):
    if on:
        monkeypatch.setenv("TRTLLM_ATRIUM_OWNER_BOOT", "1")
    sent_ready = {}
    orig = TepDeployment._rank

    def rank(self, *a, **kw):  # (keep each member's last READY, to replay it changed)
        r = orig(self, *a, **kw)
        on_ready = r._on_ready

        def keep(m):
            r.svc_ready = m
            on_ready(m)
        r._on_ready = keep
        return r

    monkeypatch.setattr(TepDeployment, "_rank", rank)
    d = TepDeployment(members=4, instance_main="gen")
    r = d.members[1]
    idx, part = _part_into_another_process(d, r)
    ls = r.lockstep  # (a READY makes the rank a new MemberLockstep on this tree: the part waits in this one)
    ls.intercept({"t": P.ORDERS, "moves": [part]})
    assert ls.parts == [part] and ("_targets" in part) == on
    if on:
        assert part["_targets"] == {idx: (r.arenas[idx].get("blob"), r.arenas[idx].get("nic"),
                                          r.arenas[idx].get("boot"))}
        assert r._write_replaced(part) is None, "nothing changed yet"
    _replaced(r, idx)
    done = []
    send = r.ch.send
    r.ch.send = lambda msg: done.append(msg) or send(msg)
    copies, nic = d.world.copies, dict(d.world.nic_bytes)
    with ls.lock:
        ls.marked.add(77)  # (the leader's mark: the part starts)
    ls.start_parts()
    assert not ls.parts
    if on:
        assert r.counters["write_refused_replaced"] == 1 and r.counters["move_failed"] == 1
        assert not r._moves and d.world.copies == copies and dict(d.world.nic_bytes) == nic, "nothing was posted"
        assert [m for m in done if m.get("t") == P.DONE] == [{"t": P.DONE, "id": 9001, "ok": False}]
    else:
        assert not r.counters["write_refused_replaced"]
