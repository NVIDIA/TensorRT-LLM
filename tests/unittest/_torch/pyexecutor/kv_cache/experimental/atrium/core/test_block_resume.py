"""Resume at block granularity for layouts without window lifecycles (full attention, MLA): every resident FA block is
a resume point, so a request that shares part of a published chain resumes at the longest resident prefix. With a
window lifecycle (today's hybrid models) a resume point is still only where a window snapshot serves it."""
import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, CoreConfig, LifeCycle, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_cfg, small_locs


def fa_only_cfg(rewind_tokens=128, tpb=64):
    """A full-attention-only layout: one lifecycle, 1 MiB per block."""
    return CoreConfig(tokens_per_block=tpb, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=rewind_tokens)


def mla_cfg(tpb=64):
    """An MLA-like layout: the compressed latent and an indexer's key cache, two full-attention lifecycles of
    different page sizes, no window, no rewind tail."""
    return CoreConfig(tokens_per_block=tpb, lifecycles=(LifeCycle("latent", None, MiB // 2),
                                                        LifeCycle("index", None, MiB // 8)), rewind_tokens=0)


def world(cfg, **mib):
    cfg.policy.reuse_min_samples = 20
    locs = small_locs(**mib)
    d = Directory(cfg, locs)
    ctx = [l for l in locs if l.role == CTX]
    gen = [l for l in locs if l.role == GEN]
    hosts = [l for l in locs if l.kind == HOST]
    return d, ctx, gen, hosts


def serve(d, keys, ctx, gen, ref, t, snap=False):
    """One request: lookup, acquire, its prefill, the hand-off and its end (spills landed)."""
    p = d.lookup(keys, t)
    lease = d.acquire(p, ctx, ref, t)
    for mv in lease.loads:
        d.complete(mv, t)
    d.release(lease)
    d.publish_fa(keys, p.resume_blocks, len(keys), ctx, req=ref, now=t)
    if snap:
        d.publish_snapshot(keys, len(keys), ctx, now=t)
    d.transfer_main(ref, gen, t)
    for o in d.finish(ref, t + 1):
        if hasattr(o, "dst"):
            d.complete(o, t + 1)
    d.check()
    return p


@pytest.mark.parametrize("make", [fa_only_cfg, mla_cfg], ids=["fa_only", "mla"])
def test_a_partial_prefix_resumes_at_the_longest_resident_prefix(make):
    d, ctx, gen, hosts = world(make())
    assert d.block_resume
    a = list(range(100))
    serve(d, a, ctx[0], gen[0], "a", 0.0)
    b = a[:50] + list(range(1000, 1050))  # shares 50 of 100 published blocks
    p = d.lookup(b, 5.0)
    assert p.matched_blocks == 50 and p.resume_blocks == 50
    assert p.snapshot_source is None
    assert sum(y - x for _, x, y in p.fa_sources) == 50
    assert p.est_cost == pytest.approx(d.cfg.cost_ms(50, 50))
    # the load moves the FA bytes of every lifecycle, nothing else
    lease = d.acquire(p, ctx[1], "b", 5.0)
    assert sum(mv.nbytes for mv in lease.loads) == 50 * d.cfg.fa_block_bytes
    assert all(mv.kind == "fa" for mv in lease.loads)
    d.check()


def test_with_a_window_lifecycle_a_resume_point_needs_a_snapshot():
    """The hybrid layout is unchanged: without a snapshot that serves block 50, the same chain resumes at 0."""
    d, ctx, gen, hosts = world(small_cfg())
    assert not d.block_resume
    a = list(range(100))
    serve(d, a, ctx[0], gen[0], "a", 0.0, snap=True)
    p = d.lookup(a[:50] + list(range(1000, 1050)), 5.0)
    assert p.matched_blocks == 50 and p.resume_blocks == 0
    p = d.lookup(a, 5.0)
    assert p.resume_blocks == 100 and p.snapshot_source is not None


def test_a_full_match_and_a_divergence_inside_a_block_run():
    d, ctx, gen, hosts = world(fa_only_cfg())
    a = list(range(40))
    serve(d, a, ctx[0], gen[0], "a", 0.0)
    assert d.lookup(a, 2.0).resume_blocks == 40
    assert d.lookup(a + [500, 501], 2.0).resume_blocks == 40
    assert d.lookup(a[:1] + [900], 2.0).resume_blocks == 1
    assert d.lookup([900, 901], 2.0).resume_blocks == 0  # (chain keys: a chain that leaves at block 0 shares none)


def test_a_layout_without_windows_takes_no_snapshot():
    d, ctx, gen, hosts = world(fa_only_cfg())
    a = list(range(20))
    p = d.lookup(a, 0.0)
    d.acquire(p, ctx[0], "a", 0.0)
    d.publish_fa(a, 0, 20, ctx[0], req="a", now=0.0)
    assert d.publish_snapshot(a, 20, ctx[0], now=0.0) == []
    assert d.counters["snapshot_without_window"] == 1 and d.n_snap == 0
    d.check()


def test_branches_resume_where_they_leave_each_other():
    """A tree of conversations: every branch resumes at the block where it leaves the chain it shares."""
    d, ctx, gen, hosts = world(fa_only_cfg())
    trunk = list(range(30))
    serve(d, trunk, ctx[0], gen[0], "t", 0.0)
    for i, cut in enumerate((5, 12, 29)):
        br = trunk[:cut] + list(range(1000 * (i + 1), 1000 * (i + 1) + 10))
        p = serve(d, br, ctx[i % 2], gen[i % 2], f"b{i}", 1.0 + i)
        assert p.resume_blocks == cut, (cut, p.resume_blocks)
    # a branch of a branch resumes inside the branch
    br = trunk[:12] + list(range(2000, 2006)) + [2999]
    assert d.lookup(br, 9.0).resume_blocks == 18


def test_fa_tails_are_valued_by_what_their_recompute_costs():
    """Without windows no FA is dead weight: a tail's value is its recompute after the prefix that stays, so a longer
    chain outranks a shorter one at the same age, and capacity drops whole tails (prefix closed)."""
    d, ctx, gen, hosts = world(fa_only_cfg())
    serve(d, list(range(10)), ctx[0], gen[0], "short", 0.0)
    serve(d, list(range(100, 150)), ctx[0], gen[0], "long", 0.0)
    short = d.index[9]
    long_ = d.index[149]
    us, ul = d._tail_unit(short, 10.0), d._tail_unit(long_, 10.0)
    assert us.v > 0 and ul.v > us.v
    assert us.a == 0 and us.nbytes == 10 * d.cfg.fa_block_bytes


def test_a_tail_stops_at_a_branch_and_the_prefix_still_resumes():
    """Capacity: dropping a run's tail leaves its prefix resumable at the cut (no snapshot needed)."""
    d, ctx, gen, hosts = world(fa_only_cfg())
    trunk = list(range(30))
    serve(d, trunk, ctx[0], gen[0], "t", 0.0)
    serve(d, trunk[:10] + list(range(500, 520)), ctx[1], gen[1], "b", 1.0)
    run = d.index[trunk[29]]
    u = d._tail_unit(run, 5.0)
    assert u is not None and u.a == 10  # (the branch's parent prefix [0, 10) stays)
    d._drop_unit(u, "capacity")
    d.check()
    assert d.lookup(trunk, 6.0).resume_blocks == 10
    assert d.lookup(trunk[:10] + list(range(500, 520)), 6.0).resume_blocks == 30


def test_eviction_under_pressure_keeps_the_index_resumable():
    """Many conversations on a small pool: every lookup resumes exactly at its resident prefix, and the invariants
    hold after every capacity drop."""
    d, ctx, gen, hosts = world(fa_only_cfg(), ctx_mib=60, gen_mib=60, host_mib=80)
    rng = np.random.default_rng(3)
    convs = []
    for i in range(60):
        if convs and rng.random() < 0.6:
            base = convs[int(rng.integers(len(convs)))]
            cut = int(rng.integers(1, len(base) + 1))
            keys = base[:cut] + [10_000 * (i + 1) + j for j in range(int(rng.integers(1, 12)))]
        else:
            keys = [10_000 * (i + 1) + j for j in range(int(rng.integers(5, 30)))]
        p = d.lookup(keys, float(i))
        assert p.resume_blocks == p.matched_blocks == d._match(keys, len(keys))
        serve(d, keys, ctx[i % 2], gen[i % 2], f"r{i}", float(i))
        convs.append(keys)
    assert d.counters["fa_blocks_dropped"] > 0


def test_in_flight_dedupe_waits_up_to_where_the_chains_part():
    """In-flight dedupe: a request computing the same chain lets a waiter resume where their chains part, not only
    at the computing request's snapshots."""
    cfg = fa_only_cfg()
    cfg.policy.dedupe = True
    d, ctx, gen, hosts = world(cfg)
    a = list(range(40))
    serve(d, a[:10], ctx[0], gen[0], "p", 0.0)  # a resident prefix of 10 blocks
    p = d.lookup(a, 1.0)
    d.acquire(p, ctx[0], "a", 1.0)  # computing [10, 40)
    w = d.lookup(a[:25] + list(range(900, 910)), 1.5)
    assert w.resume_blocks == 10 and w.pending_ref == "a" and w.pending_blocks == 15


def _locs_one_node():
    return [Location(GPU, 0, 0, CTX, 100 * MiB), Location(GPU, 1, 0, GEN, 100 * MiB),
            Location(HOST, 0, None, NONE, 200 * MiB), Location(HOST, 1, None, NONE, 200 * MiB)]


def test_an_excluded_location_cuts_the_resume_at_its_first_block():
    """`exclude_roles`: the resume stops before the first block only an excluded GPU holds."""
    cfg = fa_only_cfg()
    cfg.policy.gen_finish = "stay"
    d = Directory(cfg, _locs_one_node())
    ctx, gen = d.states[0].loc, d.states[1].loc
    a = list(range(20))
    serve(d, a[:8], ctx, gen, "x", 0.0)  # [0, 8) stays on the gen
    p = d.lookup(a, 1.0)
    d.acquire(p, ctx, "y", 1.0)
    d.publish_fa(a, 8, 20, ctx, req="y", now=1.0)
    d.finish("y", 2.0)
    d.check()
    assert d.lookup(a, 3.0).resume_blocks == 20
    assert d.lookup(a, 3.0, exclude_roles=(GEN,)).resume_blocks == 0


# ------------------------------------------------------------------------------------------- engine flow
pytest.importorskip("msgpack")


def _fa_only_fakes():
    """The fake KV manager and backend of a layout without window layers."""
    from fake_kvcm import FA, POOLS, PAGE_BYTES, TPB, Cache, FakeBackend, FakeKvcm, _Rs

    class FaOnlyKvcm(FakeKvcm):
        def match(self, tokens, n_tokens):
            nb, m = n_tokens // TPB, 0
            while m < nb and (FA, self.bkey(tokens, m)) in self.tree:
                m += 1
            return m

        def new_cache(self, tokens, match_tokens):
            c = Cache(next(self.cids), np.asarray(tokens), [], [])
            m = self.match(tokens, match_tokens) if match_tokens else 0
            for j in range(m):
                s = self.tree[(FA, self.bkey(tokens, j))]
                self._hold(FA, s)
                c.fa.append(s)
                c.win.append(-1)
            c.history = m * TPB
            c.committed = m
            return c

        def grow(self, c, n_blocks, history=None):
            if history is not None:
                c.history = max(c.history, history)
            while len(c.fa) < n_blocks:
                c.fa.append(self._alloc(FA))
                c.win.append(-1)

    class FaOnlyBackend(FakeBackend):
        win_lg = None
        window = None

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.window_blocks = 0

        def groups_desc(self):
            return [{"lg": FA, "window": None, "page_bytes": self.pb[FA], "num_slots": self.k.num_slots[FA],
                     "tpb": TPB}]

        def kv_logical(self):
            return {FA: PAGE_BYTES[FA]}

        def kv_buffers(self):
            return {FA: [[((FA, p), 8 * self.k.words)] for p in range(POOLS[FA])]}

        def receive_alloc(self, scope, tokens, end, rewind, match_end=None):
            k = self.k
            rs = _Rs()
            c = k.new_cache(tokens, end if match_end is None else match_end)
            rs.cache = c
            rs.local = len(c.fa) * TPB
            c.history = max(rs.local, end - rewind)
            lb = len(c.fa)
            k.grow(c, end // TPB)
            rs.slots = {FA: np.asarray(c.fa[lb:end // TPB], np.int64)}
            rs.first_block = {FA: lb}
            return rs

        def borrow_window(self, n, stream=None):
            raise AssertionError("a layout without window layers borrows no window pages")

    return FaOnlyKvcm, FaOnlyBackend


def test_an_engine_without_window_layers_resumes_a_shared_prefix(monkeypatch):
    """End to end (ranks, service, directory) on a fake engine with one full-attention layer group: the second
    conversation shares half of the first one's prompt, resumes there, and lands those FA blocks from the gen node's
    host; the engine's cache then holds the right bytes. The service plans no snapshot."""
    import test_trtllm_flow as flow
    from fake_kvcm import FA, TPB

    kv, be = _fa_only_fakes()
    monkeypatch.setattr(flow, "FakeKvcm", kv)
    monkeypatch.setattr(flow, "FakeBackend", be)
    d = flow.Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 400}, arena_slots={FA: 400})
    assert d.svc.win_lg is None and not d.svc.core.cfg.win
    g = d.gen(0)

    def turn(rc, conv):  # (flow._turn; its deployment check counts window arenas, which this layout has none of)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        d.svc.core.check()
        return m

    a = flow.toks(10, 81)  # 20 blocks
    assert turn(d.ctx(0), a) == 0
    b = a[:10 * TPB] + flow.toks(11, 40)  # shares 10 blocks
    m = turn(d.ctx(1), b)
    assert m == 10, m
    assert d.svc.counters["plan_hit_blocks"] == 10 and d.svc.counters["snap_without_slots"] == 0
    assert d.svc.core.counters["snapshot_without_window"] == 0  # (the ranks send none)
    assert d.verified_pages >= 10
    # the whole first prompt again, on the first rank: a full resume
    assert turn(d.ctx(0), a) == (len(a) - 1) // TPB
