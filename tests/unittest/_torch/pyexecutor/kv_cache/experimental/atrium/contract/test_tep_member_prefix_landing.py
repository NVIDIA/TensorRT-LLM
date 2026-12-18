# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix streaming on an attention-TP generation instance (C4), through the real rank agents and directory service over
the fakes (tests/tp_harness.py): the members hold head slices and each has slot ids of its own (no deterministic
slots). A generation landing writes whole-head copies, so it does not engage on a member (caps.SWITCHES): no member
gives its engine a lander or declares gen_prefix_landing, the service refuses to stage toward the instance's node, and
every request takes its whole prompt in the hand-off, whatever slots its members' engines hold for its prefix."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adapters", "trtllm"))

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
import fake_prefix_stream as fps  # noqa: E402
from fake_kvcm import TPB  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402
from tp_harness import TepDeployment  # noqa: E402

SEAMS = frozenset({"prefix_stream", "prefix_lander"})


@pytest.mark.parametrize("members", [2, 4])
def test_members_with_their_own_slot_ids_stay_idle_and_take_the_whole_prompt(members):
    d = TepDeployment(members=members, deterministic=False, max_lag=3)
    mods = []
    for r in d.members:
        r.cfg.caps = C.Capabilities("gen", "instance", "split", members, C.LOCKSTEP_HOOKS | SEAMS)
        mod = fps.Module()
        assert r.ps_attach(mod, env={"TRTLLM_ATRIUM_GEN_LANDING": "1"}) == "off"
        assert mod.get_lander() is None and not r._gl_on and P.CAP_GEN_PREFIX_LANDING not in r._ps_caps()
        mods.append(mod)
    on, idle = C.engaged(d.members[0].cfg.caps, {"TRTLLM_ATRIUM_GEN_LANDING": "1"})
    assert not on and "whole KV heads" in idle[0]
    # a ctx stages toward the instance's node: the service refuses it (its gens are attention-TP members)
    rc = d.ctx(0)
    rid, ref, c, m = d.ctx_request(rc, toks(30, 41), expect_gen=True)
    host = d.members[0].cfg.host
    d.svc.parts[rc.cfg.name].capabilities[P.CAP_PREFIX_RELEASE] = True  # (as a ctx that declares it)
    out = d.svc.handle(rc.cfg.name, {"t": P.STAGE, "req": ref, "gen_node": host, "a": 0, "b": 4}, 0.0)
    assert d.svc.counters["stage_refused_gen"] == 1
    assert [m for _, m in out if m["t"] == P.STAGED] == [{"t": P.STAGED, "req": ref, "ok": False, "k": 0}]
    grid, cid = d.handoff(rc, c, None, ref, toks(30, 41))
    d.ctx_free(rc, rid, c)
    d.gen_end(grid)
    # requests until the members' slot ids drift apart: each member's engine holds a request's prefix in slots of its
    # own; with no lander, every one takes its whole prompt in the hand-off
    drift = False
    for i in range(12):
        conv = toks(31 + i, 41)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, cid = d.handoff(rc, c, None, ref, conv)
        k = (len(conv) - 1) // TPB
        slots = [np.asarray(g.fa[:k]) for g in d.inst.caches[cid]]
        drift |= any(not np.array_equal(slots[0], s) for s in slots[1:])
        d.ctx_free(rc, rid, c)
        d.gen_end(grid)
        d.inst.tick(2)
        d.pump()
        d.check()
        if drift:
            break
    assert drift, "the members' slot ids should differ (no deterministic slots)"
    assert not any(v for r in d.members for name, v in r.counters.items() if name.startswith("gen_land"))
    assert all(mod.get_lander() is None for mod in mods)
