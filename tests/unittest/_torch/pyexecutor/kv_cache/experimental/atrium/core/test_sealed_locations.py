"""Sealed and exclusive locations in the core: an attention-TP instance (its member GPUs hold head slices) and its
host domain.

- A sealed location's units go only to a location exclusive to it: the instance spills and demotes to its own host
  domain, never to another host or to a ctx GPU; units in the domain (sealed too) have nowhere to go and are dropped
  when room is needed.
- An exclusive location takes no other location's units: ctx demotions never land in the instance's domain.
- A lookup can exclude locations (not only GPU roles): the plan stops before the first block whose only main copy is
  in an excluded location, as for an excluded role.
- Without sealed or exclusive locations nothing changes (the rest of the suite and the replay check that)."""

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_cfg


def world(gen_finish="spill", inst_mib=200, domain_mib=60, ctx_mib=40, host_mib=400):
    cfg = small_cfg(gen_finish=gen_finish)
    ctx = Location(GPU, 0, 0, CTX, ctx_mib * MiB)
    host0 = Location(HOST, 0, None, NONE, host_mib * MiB)
    inst = Location(GPU, 1, None, GEN, inst_mib * MiB, name="tep0", sealed=True)
    domain = Location(HOST, 1, None, NONE, domain_mib * MiB, name="host1", sealed=True, exclusive=inst)
    d = Directory(cfg, [ctx, host0, inst, domain])
    return d, ctx, host0, inst, domain


def serve(d, keys, ctx, gen, ref, t):
    p = d.lookup(keys, t)
    lease = d.acquire(p, ctx, ref, t)
    for mv in lease.loads:
        d.complete(mv, t)
    d.release(lease)
    d.publish_fa(keys, p.resume_blocks, len(keys), ctx, req=ref, now=t)
    d.publish_snapshot(keys, len(keys), ctx, now=t)
    if gen is not None:
        d.transfer_main(ref, gen, t)
    out = d.finish(ref, t + 1)
    for o in out:
        if hasattr(o, "dst"):
            d.complete(o, t + 1)
    d.check()
    return p, out


def main_locs(d):
    out = {}
    for r in d.lru_runs:
        for c in r.ext:
            if c.main:
                out[c.loc.loc.name] = out.get(c.loc.loc.name, 0) + c.b - c.a
    return out


def test_target_lists():
    d, ctx, host0, inst, domain = world()
    names = lambda loc: [t.loc.name for t in d._targets[d.ls[loc]]]  # noqa: E731
    assert names(inst) == ["host1"]
    assert "host1" not in names(ctx) and "host0" in names(ctx)
    assert names(domain) == []


def test_the_instance_spills_to_its_own_domain_only():
    d, ctx, host0, inst, domain = world()
    p, out = serve(d, list(range(20)), ctx, inst, "a", 0.0)
    spills = [o for o in out if hasattr(o, "dst")]
    assert spills and all(o.dst is domain for o in spills)
    assert main_locs(d) == {"host1": 20}


def test_a_full_domain_drops_instead_of_moving_out():
    d, ctx, host0, inst, domain = world(domain_mib=30)
    t = 0.0
    for i in range(6):  # 6 conversations of 20 blocks: the 30 MiB domain holds one at a time
        serve(d, [1000 * i + j for j in range(20)], ctx, inst, f"r{i}", t)
        for o in d.tick(t + 2):
            if hasattr(o, "dst"):
                d.complete(o, t + 2)
        t += 10.0
    locs = main_locs(d)
    assert set(locs) <= {"host1"}, locs
    assert locs.get("host1", 0) <= 30
    d.check()


def test_ctx_demotions_never_land_in_the_domain():
    d, ctx, host0, inst, domain = world(ctx_mib=30)
    t = 0.0
    for i in range(5):  # ctx-only requests (no gen): their main copies start on the ctx and are demoted
        serve(d, [5000 * i + j for j in range(20)], ctx, None, f"c{i}", t)
        for o in d.tick(t + 2):
            if hasattr(o, "dst"):
                assert o.dst is not domain
                d.complete(o, t + 2)
        t += 10.0
    assert "host1" not in main_locs(d)
    d.check()


def test_lookup_excludes_locations():
    d, ctx, host0, inst, domain = world()
    keys = list(range(20))
    serve(d, keys, ctx, inst, "a", 0.0)  # its FA is now in the domain, its snapshot on the ctx
    assert d.lookup(keys + [99], 5.0).resume_blocks == 20
    p = d.lookup(keys + [99], 5.0, exclude_roles=(inst, domain))
    assert p.resume_blocks == 0
    # excluding a role works as before
    assert d.lookup(keys + [99], 5.0, exclude_roles=("gen",)).resume_blocks == 20
