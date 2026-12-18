"""planned_apart (PolicyConfig): the working copies a plan's loads make at a location count apart, as planned, until
the lease's release or the request's end; room decisions there count them only as far as the location's reported
demand reaches, and the engine's other holdings are derived without them."""
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory

from conftest import MiB, small_cfg, small_locs


def world(on):
    cfg = small_cfg(gen_finish="spill")
    cfg.policy.planned_apart = on
    locs = small_locs()
    d = Directory(cfg, locs)
    ctx = [l for l in locs if l.role == "ctx"]
    gen = [l for l in locs if l.role == "gen"]
    keys = list(range(8))
    # a first turn on ctx 0, handed to a gen and spilled to a host at its end: its 8 blocks rest on that host
    d.release(d.acquire(d.lookup(keys, 0.0), ctx[0], "a", 0.0))
    d.publish_fa(keys, 0, 8, ctx[0], slots=list(range(8)), req="a", now=0.0)
    d.publish_snapshot(keys, 8, ctx[0], req="a", now=0.0)
    d.transfer_main("a", gen[0], 0.1, slots=list(range(50, 58)))
    for m in [o for o in d.finish("a", 0.2) if hasattr(o, "dst")]:
        d.complete(m, 0.3, slots=list(range(70 + m.a, 70 + m.b)))
    return d, ctx, keys + [100, 101, 102, 103]


def _plan(d, ctx, k2, ref="b"):
    p = d.lookup(k2, 1.0)
    assert p.resume_blocks == 8
    return d.acquire(p, ctx[1], ref, 1.0)


def test_a_planned_landing_counts_apart_until_its_lease_is_released():
    d, ctx, k2 = world(True)
    st = d.ls[ctx[1]]
    used0 = sum(st.used.values())
    lease = _plan(d, ctx, k2)
    assert lease.loads
    added = sum(st.used.values()) - used0  # (its working copies: 8 FA blocks and the snapshot it loads)
    assert added >= 8 * MiB and sum(st.planned.values()) == pytest.approx(added)
    d.check()
    # the engine has not allocated them: its free bytes include them; 10 MiB it holds of its own are external
    p = next(iter(st.cap))
    cap = st.cap[p]
    d.report_free(ctx[1], cap - (st.used[p] - st.planned[p]) - 10 * MiB, now=1.1)
    assert st.external[p] == pytest.approx(10 * MiB)
    pool, f, c = st.tight()
    assert f == pytest.approx(cap - (st.used[p] - st.planned[p]) - 10 * MiB)  # (no demand reported: none counted)
    d.report_free(ctx[1], cap - (st.used[p] - st.planned[p]) - 10 * MiB, shortfall=4 * MiB, now=1.2)
    assert st.tight()[1] == pytest.approx(cap - (st.used[p] - st.planned[p]) - 10 * MiB - 4 * MiB)
    d.release(lease)  # (the landing reported)
    assert not any(st.planned.values()) and d.reqs["b"].planned is None
    assert st.tight()[1] == pytest.approx(cap - st.used[p] - 10 * MiB)
    d.check()


def test_a_request_that_ends_before_its_landing_leaves_nothing_planned():
    d, ctx, k2 = world(True)
    st = d.ls[ctx[1]]
    _plan(d, ctx, k2)
    assert any(st.planned.values())
    d.finish("b", 1.5)
    assert not any(st.planned.values())
    d.check()


def test_off_nothing_is_planned_and_external_counts_as_before():
    d, ctx, k2 = world(False)
    st = d.ls[ctx[1]]
    lease = _plan(d, ctx, k2)
    assert not any(st.planned.values()) and d.reqs["b"].planned is None
    p = next(iter(st.cap))
    planned = st.used[p] - 0.0
    d.report_free(ctx[1], st.cap[p] - 10 * MiB, now=1.1)  # (the engine: its own 10 MiB, the landing not allocated)
    assert st.external[p] == max(0.0, 10 * MiB - planned)  # (the working copies hide what the engine holds)
    d.release(lease)
    d.check()
