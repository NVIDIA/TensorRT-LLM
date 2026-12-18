"""Placement over several host arenas (core switches made for another engine, off by default): the host memory of a
node without GPUs as a gen's demotion target (gen_demote_targets with host_nogpu), room made by dropping the least
valuable unit among all of a location's targets (evict_global), and flips of a main copy back onto a host's copy at a
request's end (flip_at_finish), onto any host (flip_anywhere) and onto a copy that readers lease (flip_leased)."""
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, CoreConfig, LifeCycle, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB


def arena_world(host_mib=40, **policy):
    """FA only, LRU; node 0: ctx0 and host0; node 1: gen0 and host1; node 2: gen1 and host2; node 9: host9 alone (no
    GPU). Hosts demote nowhere; gens to their own host and host9."""
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=0)
    pc = cfg.policy
    pc.kind, pc.gen_finish = "lru", "stay"
    pc.demote_targets = {CTX: ("host",), GEN: ("host_same_node",), NONE: ()}
    pc.gen_demote_targets = ("host_same_node", "host_nogpu")
    for k, v in policy.items():
        setattr(pc, k, v)
    locs = [Location(GPU, 0, 0, CTX, 200 * MiB), Location(GPU, 1, 0, GEN, 100 * MiB),
            Location(GPU, 2, 0, GEN, 100 * MiB)] + [Location(HOST, n, None, NONE, host_mib * MiB) for n in (0, 1, 2, 9)]
    d = Directory(cfg, locs)
    return d, {l.name: l for l in locs}


def test_a_gen_demotes_to_its_own_host_and_to_the_host_of_a_node_without_gpus():
    d, L = arena_world()
    assert [t.loc.name for t in d._targets[d.ls[L["gen1.0"]]]] == ["host1", "host9"]
    assert [t.loc.name for t in d._targets[d.ls[L["gen2.0"]]]] == ["host2", "host9"]
    d0, L0 = arena_world(gen_demote_targets=())
    assert [t.loc.name for t in d0._targets[d0.ls[L0["gen1.0"]]]] == ["host1"]
    # (a node whose GPUs run without atrium declares its role: its host is no host_nogpu target)
    cfg = d.cfg
    d1 = Directory(cfg, [Location(GPU, 1, 0, GEN, 100 * MiB), Location(HOST, 1, None, NONE, MiB),
                         Location(HOST, 9, None, NONE, MiB)], node_roles={9: GEN})
    assert [t.loc.name for t in d1._targets[d1.states[0]]] == ["host1"]


def full_targets(**policy):
    """host9 holds the oldest chain, host1 a younger one; a 20-block prompt at rest on gen0 must leave, and neither
    host has room for it."""
    d, L = arena_world(**policy)
    d.publish_fa(list(range(1000, 1030)), 0, 30, L["host9"], now=0.0)
    d.publish_fa(list(range(2000, 2030)), 0, 30, L["host1"], now=10.0)
    d.publish_fa(list(range(3000, 3020)), 0, 20, L["gen1.0"], now=20.0)
    d.check()
    return d, L


def resident(d, first):
    return first in d.index


def test_make_room_without_evict_global_turns_over_the_cheapest_target_alone():
    d, L = full_targets()
    out = d.report_free(L["gen1.0"], 2 * MiB, now=30.0)
    (mv,) = [o for o in out if hasattr(o, "dst")]
    assert mv.dst is L["host1"]
    assert resident(d, 1000) and not resident(d, 2000)  # (the younger chain went, the oldest one stays)
    d.check()


def test_make_room_with_evict_global_drops_the_oldest_among_all_targets():
    d, L = full_targets(evict_global=True)
    out = d.report_free(L["gen1.0"], 2 * MiB, now=30.0)
    (mv,) = [o for o in out if hasattr(o, "dst")]
    assert mv.dst is L["host9"]
    assert not resident(d, 1000) and resident(d, 2000)
    d.check()


def spill(**policy):
    """The same, but the prompt is a request's that ends on gen0 with gen_finish spill."""
    d, L = arena_world(gen_finish="spill", **policy)
    d.publish_fa(list(range(1000, 1030)), 0, 30, L["host9"], now=0.0)
    d.publish_fa(list(range(2000, 2030)), 0, 30, L["host1"], now=10.0)
    k = list(range(3000, 3020))
    d.acquire(d.lookup(k, 20.0), L["ctx0.0"], "a", 20.0)
    d.publish_fa(k, 0, 20, L["ctx0.0"], req="a", now=20.0)
    d.transfer_main("a", L["gen1.0"], 20.0)
    out = d.finish("a", 30.0)
    d.check()
    return d, L, [o for o in out if hasattr(o, "dst")]


def test_spill_without_evict_global_turns_over_the_cheapest_target_alone():
    d, L, (mv,) = spill()
    assert mv.dst is L["host1"] and resident(d, 1000) and not resident(d, 2000)


def test_spill_with_evict_global_drops_the_oldest_among_all_targets():
    d, L, (mv,) = spill(evict_global=True)
    assert mv.dst is L["host9"] and not resident(d, 1000) and resident(d, 2000)


def copies_world(**policy):
    """Secondary copies on gens and hosts. A prompt's main copy is on host1; a request on ctx0 reads it and hands off
    to `gen` (its whole prefix's main copy goes there; host1 keeps a secondary copy)."""
    d, L = arena_world(host_mib=400, copies=True, copies_at=("gen", "host"), **policy)
    k = list(range(20))
    d.publish_fa(k, 0, 20, L["host1"], now=0.0)
    return d, L, k


def run_on(d, L, k, ref, gen, t, finish=True):
    keys = k + [100 + int(t)]
    lease = d.acquire(d.lookup(keys, t), L["ctx0.0"], ref, t)
    d.release(lease)
    d.publish_fa(keys, 20, 21, L["ctx0.0"], req=ref, now=t)
    d.transfer_main(ref, L[gen], t)
    out = d.finish(ref, t + 1) if finish else []
    d.check()
    return out


def mains(d, k):
    """Where the main copies of the prompt's blocks are (the request's own new block stays on its gen)."""
    return {c.loc.loc.name for c in d.index[k[0]].ext if c.main and c.a < len(k)}


def test_flip_at_finish_puts_the_prefix_back_onto_the_hosts_copy():
    for on, where in ((False, "gen1.0"), (True, "host1")):
        d, L, k = copies_world(flip_at_finish=on)
        run_on(d, L, k, "a", "gen1.0", 1.0)
        assert mains(d, k) == {where}  # (no bytes moved either way)
        assert d.counters["flip_bytes"] == (20 * MiB if on else 0)


def test_flip_anywhere_reaches_a_host_that_is_no_target_of_the_gen():
    # (gen2's targets are host2 and host9; the prefix's copy is on host1)
    for on, where in ((False, "gen2.0"), (True, "host1")):
        d, L, k = copies_world(flip_at_finish=True, flip_anywhere=on)
        run_on(d, L, k, "a", "gen2.0", 1.0)
        assert mains(d, k) == {where}


def test_flip_leased_goes_onto_a_hosts_copy_that_a_queued_plan_reads():
    for on, where in ((False, "gen1.0"), (True, "host1")):
        d, L, k = copies_world(flip_at_finish=True, flip_leased=on)
        run_on(d, L, k, "a", "gen1.0", 1.0, finish=False)
        lease = d.acquire(d.lookup(k + [9999], 2.0), L["ctx0.0"], "b", 2.0)  # (queued: it reads host1's copy later)
        assert {s.loc.name for _r, _a, _b, s in lease.ranges} == {"host1"}
        d.finish("a", 3.0)
        d.check()
        assert mains(d, k) == {where}
        d.release(lease)
        d.check()



def test_a_gen_demotes_to_the_host_of_a_ctx_node():
    """host_ctx: the host memory of each node whose role is ctx (its GPUs are ctx GPUs, or a role declared so): node 0
    holds ctx0, node 9 is declared ctx; the gens' own hosts and host9-as-a-gen-node are not taken."""
    d, L = arena_world(gen_demote_targets=("host_same_node", "host_ctx"))
    assert [t.loc.name for t in d._targets[d.ls[L["gen1.0"]]]] == ["host1", "host0"]
    d9 = Directory(d.cfg, [Location(GPU, 0, 0, CTX, 100 * MiB), Location(GPU, 1, 0, GEN, 100 * MiB)] + [
        Location(HOST, n, None, NONE, MiB) for n in (0, 1, 9, 10)], node_roles={9: CTX, 10: GEN})
    assert [t.loc.name for t in d9._targets[d9.states[1]]] == ["host1", "host0", "host9"]


def test_host_ctx_takes_a_node_only_when_every_gpu_there_is_a_ctx_gpu():
    """host_ctx does not depend on which GPU of a node comes first: a node with a ctx and a gen GPU is no ctx node."""
    cfg = arena_world()[0].cfg
    cfg.policy.gen_demote_targets = ("host_ctx",)
    for order in ((CTX, GEN), (GEN, CTX)):
        locs = [Location(GPU, 0, i, role, 100 * MiB) for i, role in enumerate(order)] + [
            Location(GPU, 1, 0, CTX, 100 * MiB), Location(GPU, 2, 0, GEN, 100 * MiB)] + [
            Location(HOST, n, None, NONE, MiB) for n in (0, 1, 2)]
        d = Directory(cfg, locs)
        assert [t.loc.name for t in d._targets[d.ls[locs[3]]]] == ["host1"], order


def test_host_same_node_takes_the_host_locations_of_a_gpus_machine():
    """Location.machine: a machine split into several nodes (one host location per arena) is still one machine for
    host_same_node; a location without one keeps its node's host."""
    cfg = arena_world()[0].cfg
    cfg.policy.gen_demote_targets = ("host_same_node",)
    m = ("machine", 1)
    locs = [Location(GPU, 1, 0, GEN, 100 * MiB, machine=m), Location(GPU, 5, 1, GEN, 100 * MiB)] + [
        Location(HOST, n, None, NONE, MiB, machine=m if n in (1, 3, 4) else None) for n in (1, 3, 4, 5, 6)]
    d = Directory(cfg, locs)
    assert [t.loc.name for t in d._targets[d.ls[locs[0]]]] == ["host1", "host3", "host4"]
    assert [t.loc.name for t in d._targets[d.ls[locs[1]]]] == ["host5"]
