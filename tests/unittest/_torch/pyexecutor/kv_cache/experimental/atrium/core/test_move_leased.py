"""Leased copies moved under their readers (PolicyConfig.move_leased, a core switch made for another engine): a gen
GPU short of pages whose at-rest copies are all leased by queued plans demotes them anyway; once the move lands, a
reader that has not started is pointed at the new copy (readers_of, lease_add) and its lease on the gen ends
(lease_remove), so the gen's pages go then; a reader that had started keeps the gen's copy until it is done."""
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CoreConfig, LifeCycle
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_locs


def queued(move_leased):
    """A prompt at rest on gen0 (gen_finish stay) that the plan of a request queued at ctx1 leases (not read yet);
    then gen0 runs short of pages."""
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=0)
    cfg.policy.gen_finish, cfg.policy.move_leased = "stay", move_leased
    cfg.paths.gen_read_via_nic = True
    locs = small_locs()
    d = Directory(cfg, locs)
    ctx = [l for l in locs if l.role == "ctx"]
    gen = [l for l in locs if l.role == "gen"]
    host = next(l for l in locs if l.kind == "host" and l.node == gen[0].node)
    k = list(range(20))
    p = d.lookup(k, 0.0)
    d.release(d.acquire(p, ctx[0], "a", 0.0))
    d.publish_fa(k, 0, 20, ctx[0], req="a", now=0.0)
    d.transfer_main("a", gen[0], 0.0)
    d.finish("a", 1.0)
    lease = d.acquire(d.lookup(k + [99], 2.0, exclude_roles=()), ctx[1], "b", 2.0)
    assert [mv.src for mv in lease.loads] == [gen[0]]
    out = d.report_free(gen[0], 5 * MiB, now=3.0)
    d.check()
    return d, k, gen[0], host, lease, out


def test_off_a_leased_copy_stays_and_the_gen_gets_no_room():
    d, k, gen, host, lease, out = queued(False)
    assert out == []
    run = d.index[k[0]]
    assert [c.loc.loc for c in run.ext if c.main] == [gen]


def test_on_a_reader_that_has_not_started_follows_the_copy_and_the_gen_pages_go():
    d, k, gen, host, lease, out = queued(True)
    (mv,) = out
    assert mv.src is gen and mv.dst is host and mv.reason == "demote"
    run = d.index[k[0]]
    d.complete(mv, 4.0)
    d.check()
    assert [c.loc.loc for c in run.ext if c.main] == [host]
    assert d.readers_of(run, 0, 20, gen) == [(lease, 0, 20)]
    assert d.readers_of(run, 0, 20, host) == []
    # the reader is pointed at the host's copy: its lease holds both until it answers
    assert d.lease_add(lease, run, 0, 20, host) == [(0, 20)]
    d.check()
    assert d.readers_of(run, 0, 20, host) == [(lease, 0, 20)]
    # it switched: the lease on gen0's copy ends, and gen0's pages go
    drops = d.lease_remove(lease, run, 0, 20, gen)
    assert [(o.loc, o.a, o.b, o.reason) for o in drops] == [(gen, 0, 20, "moved")]
    assert not any(c.loc.loc is gen for c in run.ext)
    d.check()
    assert d.release(lease) == [] and d.check()


def test_on_a_reader_that_had_started_keeps_the_gen_copy_until_it_is_done():
    d, k, gen, host, lease, out = queued(True)
    (mv,) = out
    run = d.index[k[0]]
    d.complete(mv, 4.0)
    d.lease_add(lease, run, 0, 20, host)
    assert d.lease_remove(lease, run, 0, 20, host) == []  # (the host's copy is the main one: it stays)
    d.check()
    assert any(c.loc.loc is gen and c.leases for c in run.ext)
    drops = d.release(lease)
    assert [(o.loc, o.reason) for o in drops] == [(gen, "read_done")]
    d.check()


def test_a_released_lease_takes_no_copy():
    d, k, gen, host, lease, out = queued(True)
    (mv,) = out
    run = d.index[k[0]]
    d.complete(mv, 4.0)
    d.release(lease)
    assert d.lease_add(lease, run, 0, 20, host) == [] and d.lease_remove(lease, run, 0, 20, gen) == []
    d.check()
