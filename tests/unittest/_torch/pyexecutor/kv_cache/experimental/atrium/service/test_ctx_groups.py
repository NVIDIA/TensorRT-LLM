"""A context server of several processes, each holding a part of every block (pipeline stages: the layers of their
stage), as a group of the instance machinery (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.instance), with fake participants:

- the group is one ctx location (capacity: the members' common slot count x the whole block), led by its member 0;
  lookups do not read it, nothing moves out of it, and its members' READY name their group;
- every member lands its own part of a plan and reports it: the sources stay leased until all did, failed or not;
- the members' KV buffers are disjoint, and each one's are on every gen;
- lost together, the group comes back, empty, once every member has said hello again."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import BUFS, PB, World, hello, keys_of  # noqa: E402

HALVES = (dict(list(BUFS.items())[:2]), dict(list(BUFS.items())[2:]))
PRIVATE = {P.CAP_PRIVATE_COPIES: True, P.CAP_SLICES: P.SLICES_LAYERS}


def stage(i, boot=None, bufs=None):
    return hello(f"s{i}", "ctx", "a", i, slots=100, pb=PB // 2, caps=PRIVATE, kv_bufs=HALVES[i] if bufs is None else bufs,
                 instance={"name": "p0", "member": i, "members": 2}, boot=boot)


def world():
    w = World([stage(0), stage(1), hello("gen0", "gen", "b", 0, kv_bufs=BUFS),
               hello("gen1", "gen", "b", 1, kv_bufs=BUFS)], gen_pool=True)
    return w


def test_a_ctx_group_is_one_location_led_by_its_member_0():
    w = world()
    svc = w.svc
    loc = w.loc("s0")
    assert loc is w.loc("s1") and loc.name == "p0" and loc.role == "ctx" and loc.device is None
    assert loc.sealed and loc.readable and loc.uncounted and loc in svc._unread()
    assert w.core.ls[loc].cap["lg0"] == 100 * PB and not w.core._targets[w.core.ls[loc]]
    assert svc.by_loc[loc.id].name == "s0"
    for i in range(2):
        r = w.to(f"s{i}", P.READY)[-1]
        assert r["loc"] == loc.id and r["instance"] == {"name": "p0", "member": i, "members": 2, "leader": "s0",
                                                        "gang": None, "claims": False}
    assert ("ctx_group@p0", "on") in [(f, s) for f, s, _ in svc.features]


def test_every_member_lands_its_part_before_the_lease_goes():
    w = world()
    k = keys_of(1, 8)
    w.turn("s0", "gen0", "r0", k)  # (its prompt stays on gen0: the gen pool)
    plan = w.admit("s0", "r1", k)
    assert plan["q"] == 8 and plan["loads"]
    lease = w.svc.reqs["r1"].lease
    w.landed("s1", "r1", member=1, members=2)
    assert not lease.released and w.svc.counters["landed_member_wait"] == 1
    w.landed("s0", "r1", member=0, members=2)
    assert lease.released and w.svc.counters["landed"] == 1 and not w.svc.counters["landed_failed"]
    # one member's failure does not release the sources while another member still reads them: the lease ends with
    # the last report, failed
    w.admit("s0", "r2", k)
    lease = w.svc.reqs["r2"].lease
    w.landed("s1", "r2", ok=False, member=1, members=2)
    assert not lease.released and not w.svc.counters["landed_failed"]
    w.landed("s0", "r2", member=0, members=2)
    assert lease.released and w.svc.counters["landed_failed"] == 1 and w.svc.counters["landed"] == 2
    w.core.check()


@pytest.mark.parametrize("end", ["ctx_free", "ctx_free_expect_gen", "admit_again", "lost"])
def test_a_requests_end_does_not_end_the_lease_before_every_member_reported(end):
    """A member's failed report, then the request's end (its CTX_FREE: the engine aborted it on the failing stage; or
    a new admission of it): the other member still reads the plan's sources, so the lease stays until its report, or
    until the group is lost."""
    w = world()
    k = keys_of(1, 8)
    w.turn("s0", "gen0", "r0", k)
    w.admit("s0", "r1", k)
    lease = w.svc.reqs["r1"].lease
    w.landed("s0", "r1", ok=False, member=0, members=2)
    assert not lease.released
    if end == "admit_again":
        w.admit("s0", "r1", k)
    else:
        w.ctx_free("s0", "r1", expect_gen=end == "ctx_free_expect_gen")
        assert "r1" not in w.svc.reqs, "the request ended"
    assert not lease.released and w.svc.counters["landing_kept_past_end"] == 1
    w.core.check()
    if end == "lost":
        w.send("s1", {"t": P.BYE})
    else:
        w.landed("s1", "r1", member=1, members=2)
        assert w.svc.counters["landed_failed"] == 1 and w.svc.counters["landed"] == 1
    assert lease.released and not w.svc._landing
    if end == "admit_again":  # (the new plan's lease is its own: its members' reports end it)
        lease2 = w.svc.reqs["r1"].lease
        assert lease2 is not lease and not lease2.released
        w.landed("s0", "r1", member=0, members=2)
        w.landed("s1", "r1", member=1, members=2)
        assert lease2.released
    w.core.check()


def test_a_plan_replaced_before_any_report_keeps_its_lease_until_its_members_reported():
    """The same request admitted again before any member reported its plan's landing: the old plan's lease stays until
    its members' reports (the oldest plan not yet reported by a member takes that member's report), then the new
    plan's reports end its own. A plan that reads nothing (a miss) keeps nothing."""
    w = world()
    k = keys_of(1, 8)
    w.turn("s0", "gen0", "r0", k)
    w.admit("s0", "r1", k)
    old = w.svc.reqs["r1"].lease
    w.admit("s0", "r1", k)
    new = w.svc.reqs["r1"].lease
    assert new is not old and not old.released and w.svc.counters["landing_kept_past_end"] == 1
    for m in range(2):
        w.landed(f"s{m}", "r1", members=2)
    assert old.released and not new.released
    for m in range(2):
        w.landed(f"s{m}", "r1", members=2)
    assert new.released and not w.svc._landing
    miss = keys_of(9, 8)
    w.admit("s0", "r2", miss)
    w.admit("s0", "r2", miss)
    assert w.svc.counters["landing_kept_past_end"] == 1 and not w.svc._landing
    w.core.check()


def test_with_plan_ids_a_report_ends_the_lease_of_the_plan_it_names():
    """Members that declare plan_id (protocol CAP_PLAN_ID): every PLAN carries a new id, and a report names it. The
    request admitted again while its first plan's parts are in flight; the second plan fails at the leader, which
    reports it whole: that ends the second plan's lease only, and the first plan's parts end its own. Without the ids
    the leader's report went to the oldest plan it had not reported (the first: its lease ended under the other
    member's reads) and the first plan's parts then went to the second."""
    caps = {**PRIVATE, P.CAP_PLAN_ID: True}
    w = World([hello(f"s{i}", "ctx", "a", i, slots=100, pb=PB // 2, caps=caps, kv_bufs=HALVES[i],
                     instance={"name": "p0", "member": i, "members": 2}) for i in range(2)]
              + [hello("gen0", "gen", "b", 0, kv_bufs=BUFS), hello("gen1", "gen", "b", 1, kv_bufs=BUFS)], gen_pool=True)
    k = keys_of(1, 8)
    w.turn("s0", "gen0", "r0", k)
    a = w.admit("s0", "r1", k)
    lease_a = w.svc.reqs["r1"].lease
    b = w.admit("s0", "r1", k)
    lease_b = w.svc.reqs["r1"].lease
    assert a["q"] and b["q"] and b["plan_id"] > a["plan_id"] and lease_b is not lease_a
    w.landed("s0", "r1", ok=False, plan_id=b["plan_id"])
    assert lease_b.released and not lease_a.released
    for m in range(2):
        w.landed(f"s{m}", "r1", member=m, members=2, plan_id=a["plan_id"])
    assert lease_a.released and not w.svc._landing and w.svc.counters["landed_failed"] == 1
    w.landed("s1", "r1", plan_id=a["plan_id"])  # (a report of a plan whose lease ended: nothing)
    assert w.svc.counters["landed_plan_gone"] == 1 and w.svc.counters["landed"] == 2
    w.core.check()
    assert "plan_id" not in world().admit("s0", "r1", k)  # (members that do not declare it: no id)


def test_the_members_buffers_are_disjoint_and_on_every_gen():
    w = World([stage(0), hello("gen0", "gen", "b", 0, kv_bufs=BUFS), hello("gen1", "gen", "b", 1, kv_bufs=BUFS),
               stage(1)])
    assert w.core is not None
    w2 = World([stage(0), hello("gen0", "gen", "b", 0, kv_bufs=BUFS), hello("gen1", "gen", "b", 1, kv_bufs=BUFS),
                stage(1, bufs=dict(HALVES[1], **{"kv.0": 16}))])
    assert w2.core is None and "s1" not in w2.svc.parts
    assert "member of group p0" in w2.to("s1", P.REFUSED)[0]["why"]


def test_a_group_lost_together_comes_back_once_every_member_said_hello_again():
    w = world()
    k = keys_of(2, 8)
    w.turn("s0", "gen0", "r0", k)
    loc = w.loc("s0")
    w.send("s1", {"t": P.BYE})
    assert w.svc.parts["s0"].lost and w.svc.parts["s1"].lost and w.core.ls[loc].lost
    assert [m["t"] for _, m in w.send("s0", {"t": P.ADMIT, "req": "r1", "keys": k})] == [P.RESET]
    out = w.send("s0", stage(0, boot="s0-2"))
    assert [m["t"] for _, m in out] == [P.WELCOME] and w.svc.parts["s0"].lost  # (waits for its other member)
    out = w.send("s1", stage(1, boot="s1-2"))
    assert {n for n, m in out if m["t"] == P.READY} == {"s0", "s1", "gen0", "gen1"}
    assert not w.svc.parts["s0"].lost and not w.core.ls[loc].lost and w.svc.counters["group_rejoined"] == 1
    assert w.loc("s1") is loc and w.svc.by_loc[loc.id] is w.svc.parts["s0"]
    assert w.admit("s0", "r1", k)["q"] == 8  # (its prompt rests on gen0; the group reads it again)
    w.core.check()


@pytest.mark.parametrize("caps", [{P.CAP_PRIVATE_COPIES: True}, {P.CAP_PRIVATE_COPIES: True, P.CAP_SLICES: "experts"}])
def test_a_ctx_group_whose_members_do_not_declare_layers_is_refused(caps):
    """A ctx group says how its members split a block (CAP_SLICES); a member that does not, or with a split this
    directory does not serve, is refused at its hello instead of being taken for a pipeline stage."""
    def bad(i):
        return hello(f"s{i}", "ctx", "a", i, slots=100, pb=PB // 2, caps=caps, kv_bufs=HALVES[i],
                     instance={"name": "p0", "member": i, "members": 2})
    w = World([bad(0), bad(1), hello("gen0", "gen", "b", 0, kv_bufs=BUFS)], gen_pool=True)
    assert w.core is None and set(w.svc.parts) == {"gen0"}
    for i in range(2):
        assert w.to(f"s{i}", P.REFUSED)[0]["why"].startswith(f"ctx group p0: s{i} declares slices")


def test_a_members_report_counts_once():
    """A stage that reports its landing twice (a retransmit) does not stand for the other stage: the sources stay
    leased until the other one reported too. "members" is at most the group's size."""
    w = world()
    k = keys_of(3, 8)
    w.turn("s0", "gen0", "r0", k)
    w.admit("s0", "r1", k)
    lease = w.svc.reqs["r1"].lease
    w.landed("s1", "r1", member=1, members=2)
    w.landed("s1", "r1", member=1, members=2)
    w.landed("s1", "r1", member=0, members=2)  # (the "member" field is not read: the sender's record is)
    assert not lease.released and w.svc.counters["landed_member_wait"] == 3
    w.landed("s0", "r1", member=0, members=5)
    assert lease.released and w.svc.counters["landed"] == 1
    w.core.check()


@pytest.mark.parametrize("first", ["the group", "the decode rank"])
def test_a_decode_rank_whose_page_is_not_the_groups_whole_block_is_refused_at_its_hello(first):
    """A decode rank with a KV buffer the stages do not hold (a draft pool on decode only, say): its page is not the
    group's whole block. The later of the two is refused at its hello, with why, instead of every build failing."""
    extra = dict(BUFS, **{"draft.kv.0": 64})
    gen = hello("gen0", "gen", "b", 0, kv_bufs=extra, pb=PB + 64)
    order = [stage(0), stage(1), gen] if first == "the group" else [gen, stage(0), stage(1)]
    w = World(order, gen_pool=True)
    refused = [n for n in ("gen0", "s0") if any(m["t"] == P.REFUSED for m in w.to(n, P.REFUSED))]
    assert refused == (["gen0"] if first == "the group" else ["s0"])
    why = w.to(refused[0], P.REFUSED)[-1]["why"]
    assert "whole block" in why and "gen0" in why
