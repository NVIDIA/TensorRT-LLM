"""Per-rule ablation: every eviction and placement rule has a scenario whose check passes with the rule and FAILS with
that rule alone switched off, so no rule is dead weight and each one's reason can be checked.

A rule is switched off by its own knob where it has one (ladder parts, green line, ctx pool reserve, gen finish,
victim sample, the backend's resume floor) and by `PolicyConfig.ablate` where it has none
(superseded_first, dead_after_h, value_order). `test_rule_holds` runs every scenario with the rule on;
`test_switching_the_rule_off_is_seen` requires each scenario to fail with it off.

Where a scenario stubs the learned reuse survival (`stats.p_reuse`), it fixes the model at a state it reaches
online (p near the floor after a few hundred observed reuses); the rule under test is what changes."""
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_cfg
from test_pool_policies import run_all, turn, world

RULES = {}


def rule(name):
    def deco(f):
        RULES[name] = f
        return f
    return deco


def chain(base, n):
    return [base + k for k in range(n)]


def victim_root(g):
    r = g.run if g.kind != "snap" else g.snap.run
    while r.parent is not None:
        r = r.parent
    return r


# ------------------------------------------------------------------------------------------------- reclaim order
@rule("superseded_first[value-d3]")
def superseded_first_value(off):
    """A superseded window snapshot (its chain moved on) serves no resume point its successor does not serve better:
    it goes before everything, even before chains idle beyond H."""
    d, ctx, gen, _ = world(reclaim_order="d3", ladder=True, host_mib=4000,
                           ablate=("superseded_first",) if off else ())
    for i in range(10):
        turn(d, chain(10000 * (i + 1), 4), ctx[0], gen[0], f"o{i}", float(i), snap_at=False)  # dead by t = 1001
    x = chain(0, 8)
    turn(d, x[:4], ctx[0], gen[1], "x1", 1000.0, snap_at=False)
    turn(d, x, ctx[0], gen[1], "x2", 1000.5, snap_at=False)
    sup = [s for s in d.index[x[0]].snaps.values() if s.succ]
    g = d._global_victim(1001.0)
    assert g.kind == "snap" and g.snap is sup[0], (g.kind, round(g.age))


@rule("superseded_first[lru]")
def superseded_first_lru(off):
    """The same under LRU: young superseded snapshots are never reached by LRU age (in simulation plain LRU kept ~4 TiB
    of them and collapsed)."""
    d, ctx, gen, _ = world(kind="lru", host_mib=4000, ablate=("superseded_first",) if off else ())
    for i in range(10):
        turn(d, chain(10000 * (i + 1), 4), ctx[0], gen[0], f"o{i}", float(i), snap_at=False)
    x = chain(0, 8)
    turn(d, x[:4], ctx[0], gen[1], "x1", 100.0, snap_at=False)
    turn(d, x, ctx[0], gen[1], "x2", 101.0, snap_at=False)
    sup = [s for s in d.index[x[0]].snaps.values() if s.succ]
    g = d._global_victim(102.0)
    assert g.kind == "snap" and g.snap is sup[0], (g.kind, round(g.age))


@rule("dead_after_h")
def dead_after_h(off):
    """d3: a chain idle beyond H (probably dead) goes before a live one, whatever their values: a deep chain idle
    500 s before a shallow one idle 100 s that saves less per byte. (With the ladder, H is its dead age and the dead
    chain's value also carries x dead_factor; here H is the learned reuse quantile, ladder off.)"""
    d, ctx, gen, _ = world(reclaim_order="d3", host_mib=4000, gen_mib=2000, ablate=("dead_after_h",) if off else ())
    turn(d, chain(100000, 1000), ctx[0], gen[0], "deep", 0.0, snap_at=False)
    turn(d, chain(200000, 4), ctx[1], gen[1], "live", 400.0, snap_at=False)
    d.stats.H = 200.0  # the learned survival: H and p(age) near its floor
    d.stats.p_reuse = lambda age: 0.01 if age > 200.0 else 0.02
    g = d._global_victim(500.0)
    assert victim_root(g).keys[0] == 100000, round(g.age)


@rule("value_order")
def value_order(off):
    """Among live units, the lowest saved recompute per byte goes first (not the oldest): a short chain before a
    deep one that saves more milliseconds per byte."""
    d, ctx, gen, _ = world(reclaim_order="d3", ladder=True, host_mib=4000, gen_mib=2000,
                           ablate=("value_order",) if off else ())
    turn(d, chain(100000, 1000), ctx[0], gen[0], "deep", 50.0, snap_at=False)
    turn(d, chain(200000, 4), ctx[1], gen[1], "short", 60.0, snap_at=False)
    g = d._global_victim(100.0)
    assert victim_root(g).keys[0] == 200000, round(g.age)


# ------------------------------------------------------------------------------------------------- age ladder
@rule("ladder.hot_window")
def ladder_hot_window(off):
    """A GPU demotes young at-rest units last (they are the likeliest to be resumed in place): an old deep chain goes
    to the host before a 5 s old short one, although the short one is worth less per byte."""
    d, ctx, gen, _ = world(gen_finish="stay", gen_read_via_nic=True, reclaim_order="d3", ladder=True,
                           hot_window_s=0.0 if off else 5.0, gen_mib=400, host_mib=4000)
    turn(d, chain(100000, 200), ctx[0], gen[0], "old", 0.0, snap_at=False)
    turn(d, chain(200000, 4), ctx[1], gen[0], "young", 95.0, snap_at=False)
    st = d.ls[gen[0]]
    f, _ = st.free()
    out = d.report_free(gen[0], f, shortfall=f + 1 * MiB, now=100.0)
    first = [o for o in out if hasattr(o, "dst")][0]
    r = first.run
    while r.parent is not None:
        r = r.parent
    assert r.keys[0] == 100000, r.keys[:1]


@rule("ladder.dead_factor")
def ladder_dead_factor(off):
    """Beyond the idle cap + margin a unit is probably dead (p x dead_factor): a deep chain idle 500 s goes before a
    shallow live one. (Under reclaim_order d3 the dead_after_h tier already does this; the factor decides under
    reclaim_order "value" and orders the dead among themselves.)"""
    d, ctx, gen, _ = world(reclaim_order="value", ladder=True, dead_factor=1.0 if off else 0.05, host_mib=4000,
                           gen_mib=2000)
    turn(d, chain(100000, 1000), ctx[0], gen[0], "dead", 0.0, snap_at=False)
    turn(d, chain(200000, 4), ctx[1], gen[1], "live", 400.0, snap_at=False)
    d.stats.p_reuse = lambda age: d.stats.floor
    g = d._global_victim(500.0)
    assert victim_root(g).keys[0] == 100000, round(g.age)


@rule("ladder.cap_return")
def ladder_cap_return(off):
    """A session that came back after capped idle gaps before is held at
    cap_return_p as its idle time nears the cap; a session without that history goes first."""
    # (a 150 s idle cap, held from 120 s: the timeline below)
    d, ctx, gen, _ = world(reclaim_order="d3", ladder=True, max_idle_s=150.0, idle_margin_s=15.0, cap_lead_s=30.0,
                           cap_return_p=0.0 if off else 0.5, host_mib=4000, gen_mib=2000)
    turn(d, chain(100000, 40), ctx[0], gen[0], "plain", 0.0, snap_at=False)
    turn(d, chain(200000, 4), ctx[1], gen[1], "capped", 0.0, snap_at=False)
    d.index[200000].long_idle = 1  # its lineage was resumed after a capped idle gap
    d.stats.p_reuse = lambda age: 0.05
    g = d._global_victim(130.0)
    assert victim_root(g).keys[0] == 100000, round(g.age)


# ------------------------------------------------------------------------------------------------- VRAM pools
@rule("ctx_pool_reserve")
def ctx_pool_reserve(off):
    """A ctx takes at-rest units from a full host only while it keeps ctx_pool_reserve above its high watermark, so
    its own next claims (a prefill's pages, 4 % of its HBM each) do not push them straight out again (bytes moved
    twice). Hosts other than the gen's are full; the gen's host has to make 40 MiB of room."""
    cfg = small_cfg()
    cfg.policy.ctx_pool, cfg.policy.reclaim_order = True, "d3"
    cfg.policy.ctx_pool_reserve = 0.0 if off else 0.05
    cfg.__post_init__()
    locs = [Location(GPU, 0, 0, CTX, 60 * MiB), Location(GPU, 1, 0, CTX, 60 * MiB),
            Location(GPU, 2, 0, GEN, 400 * MiB), Location(GPU, 3, 0, GEN, 400 * MiB)]
    locs += [Location(HOST, i, None, NONE, m * MiB) for i, m in enumerate((1, 1, 100, 1))]
    d = Directory(cfg, locs)
    ctx, g, h = locs[:2], locs[2], locs[6]
    t = 0.0
    for i in range(9):
        turn(d, chain(1000 * (i + 1), 10), ctx[i % 2], g, f"r{i}", t)
        run_all(d, d.tick(t + 0.5), t + 0.5)
        t += 1.0
    f, _ = d.ls[h].free()
    out = d.report_free(h, f, shortfall=f + 40 * MiB, now=t)
    assert any(hasattr(m, "dst") and m.dst in ctx for m in out)  # the host overflows into ctx HBM
    run_all(d, out, t)
    back = 0
    for _ in range(3):
        t += 1.0
        for c in ctx:
            f, cap = d.ls[c].free()
            o2 = d.report_free(c, f, shortfall=0.04 * cap, now=t)
            back += sum(m.nbytes for m in o2 if not hasattr(m, "dst") or m.src is c)
            run_all(d, o2, t)
    d.check()
    assert back == 0, back / MiB


# ------------------------------------------------------------------------------------------------- gen pool
@rule("gen_stay")
def gen_stay(off):
    """The gen keeps the prompt FA in its HBM after decode (no C2C spill at decode end); the next turn reads it from
    the gen over the NIC."""
    d, ctx, gen, _ = world(gen_finish="spill" if off else "stay", gen_read_via_nic=True, host_mib=4000)
    a = list(range(30))
    _, _, out = turn(d, a, ctx[0], gen[0], "a", 0.0)
    assert not [o for o in out if hasattr(o, "dst")]  # nothing moved at decode end
    p = d.lookup(a + [100, 101], 5.0)
    lease = d.acquire(p, ctx[1], "b", 5.0)
    assert {mv.src for mv in lease.loads if mv.kind == "fa"} == {gen[0]}


# ------------------------------------------------------------------------------------------------- random sample
@rule("victim_sample")
def victim_sample(off):
    """The oldest-first scans see only the `victim_scan` oldest units; a young unit that saves the least per byte (a
    short chain whose bytes are mostly its window snapshot) is a candidate only through the random sample."""
    d, ctx, gen, _ = world(victim_sample=0 if off else 128, host_mib=4000, gen_mib=1000)
    for i in range(40):
        turn(d, chain(10000 * (i + 1), 20), ctx[i % 2], gen[i % 2], f"w{i}", float(i), snap_at=False)
    turn(d, chain(900000, 2), ctx[0], gen[0], "young", 60.0, snap_at=False)
    g = d._global_victim(61.0)
    assert victim_root(g).keys[0] == 900000


# ------------------------------------------------------------------------------------------------- engine seam
@rule("resume_floor")
def resume_floor(off):
    """KVCM v2 resumes no cache while a pool group is above max_util_for_resume (0.95): the backend reports free
    pages less that floor, so a gen at 95.9 % used is full for the directory (on hardware 7,408 of 182,272 pages
    free refused a 1,131-block hand-off and the pad dummy)."""
    from types import SimpleNamespace as NS

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend import KvcmBackend

    st = [NS(free=7000, evictable=408, total=182272)]
    me = NS(mgr=NS(get_storage_statistics=lambda level: st), resume_util=1.0 if off else 0.95,
            layout=NS(groups=[NS(pool_group=0, layer_group_id=1, page_bytes=1 << 20)]))
    assert KvcmBackend.free_bytes(me)[1] == 0


@pytest.mark.parametrize("name", sorted(RULES))
def test_rule_holds(name):
    RULES[name](off=False)


@pytest.mark.parametrize("name", sorted(RULES))
def test_switching_the_rule_off_is_seen(name):
    with pytest.raises(AssertionError):
        RULES[name](off=True)
