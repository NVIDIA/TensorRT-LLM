# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU probes of a partial group landing, request release, member loss and bounded renewal."""

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
from fake_participants import BUFS, World, hello, keys_of
from test_ctx_groups import stage, world


def pending_read(w):
    keys = keys_of(1, 8)
    w.turn("s0", "gen0", "seed", keys)
    w.admit("s0", "request", keys)
    return w.svc.reqs["request"].lease


def test_ctx_free_after_one_failed_member_must_keep_the_other_members_lease():
    """The failed leader retires while another member reads; CTX_FREE must retain the lease until its LANDED."""
    w = world()
    lease = pending_read(w)
    w.landed("s0", "request", ok=False, members=2)
    assert not lease.released
    w.send("s0", {"t": P.CTX_FREE, "req": "request", "expect_gen": True})
    assert not lease.released, "CTX_FREE released sources that another member still reads"
    assert w.svc.counters["landed_member_wait"] == 1
    assert w.svc.counters["landed"] == 0
    w.landed("s1", "request", ok=True, members=2)
    assert lease.released
    w.core.check()


@pytest.mark.parametrize("landed_first", [False, True])
def test_member_loss_releases_a_partial_landing_in_either_order(landed_first):
    """A member leaves before or after a partial LANDED; group loss must release the outstanding lease."""
    w = world()
    lease = pending_read(w)
    if landed_first:
        w.landed("s1", "request", ok=False, members=2)
        assert not lease.released
    w.send("s0", {"t": P.BYE})
    assert lease.released
    w.landed("s1", "request", ok=False, members=2)
    assert all(w.svc.parts[name].lost for name in ("s0", "s1"))
    w.core.check()


def test_a_member_that_never_lands_does_not_renew_the_lease_forever():
    """One member never reports LANDED; the declared renewal bound must eventually release its lease."""
    members = [stage(0), stage(1)]
    for member in members:
        member["capabilities"][P.CAP_LONG_QUEUES] = 20.0
    w = World([*members, hello("gen0", "gen", "b", 0, kv_bufs=BUFS)],
              gen_pool=True, lease_timeout_s=10.0, rank_timeout_s=0)
    lease = pending_read(w)
    w.landed("s0", "request", ok=False, members=2)
    for _ in range(50):
        w.tick(0.5)
    assert not lease.released
    for _ in range(30):
        w.tick(0.5)
    assert lease.released
    assert w.svc.counters["queued_lease_renewal_ended"] == 1
    w.core.check()
