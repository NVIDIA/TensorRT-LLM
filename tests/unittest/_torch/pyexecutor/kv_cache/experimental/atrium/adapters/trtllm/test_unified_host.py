"""Unified host arena: FA blocks and window snapshots share one host pool per arena.

- SlotStore.host_like(..., unified=chunk) lays every group out in one byte range (block s of group lg at
  s * page_bytes[lg], its pools inside it); extents with such strides copies exactly what a per-block, per-pool
  reference copies, in both directions, merging runs only where a side is contiguous.
- ChunkAllocator: random allocations and releases of both groups never give two live blocks overlapping bytes; its
  counts and fragmentation numbers stay consistent; everything released means every chunk free again."""
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.slots import SlotStore, extents
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.hostslots import ChunkAllocator

# Muse Spark's layout scaled down: FA 1 pool of 8 bytes, window 2 pools of 23 + 5 bytes (1 MiB : 3.5 MiB), chunk 56
FA, WIN = 1, 0
LAYOUT = NS(groups=[NS(layer_group_id=WIN, pools=[NS(slot_bytes=23), NS(slot_bytes=5)]),
                    NS(layer_group_id=FA, pools=[NS(slot_bytes=8)])])
PAGE = {FA: 8, WIN: 28}
CHUNK = 56


def _ranges(store, lg, slots):
    """(address, bytes) of every pool of every block, the slow way."""
    out = []
    for s in slots:
        for base, sb in store.groups[lg]:
            out.append((base + store.step(lg, sb) * int(s), sb))
    return out


def test_unified_layout_addresses_and_bytes():
    st, used = SlotStore.host_like(LAYOUT, 1000, {FA: 7 * 4, WIN: 2 * 4}, unified=CHUNK)
    assert used == 4 * CHUNK and st.stride == {FA: 8, WIN: 28}
    assert _ranges(st, FA, [3]) == [(1000 + 24, 8)]
    assert _ranges(st, WIN, [1]) == [(1000 + 28, 23), (1000 + 28 + 23, 5)]
    # FA slot 7 * c + i and window slot 2 * c + j are inside chunk c
    for c in range(4):
        for i in range(7):
            (a, n), = _ranges(st, FA, [7 * c + i])
            assert 1000 + c * CHUNK <= a and a + n <= 1000 + (c + 1) * CHUNK
        for j in range(2):
            for a, n in _ranges(st, WIN, [2 * c + j]):
                assert 1000 + c * CHUNK <= a and a + n <= 1000 + (c + 1) * CHUNK
    with pytest.raises(ValueError):
        SlotStore.host_like(LAYOUT, 0, {FA: 7, WIN: 2}, unified=60)  # 28-byte blocks do not tile 60


@pytest.mark.parametrize("seed", range(30))
def test_extents_with_strides_copy_what_the_reference_copies(seed):
    rnd = random.Random(seed)
    gpu, used_g = SlotStore.host_like(LAYOUT, 0, {FA: 64, WIN: 16})  # pool-major, as the GPU pools
    host, used_h = SlotStore.host_like(LAYOUT, 0, {FA: 7 * 12, WIN: 2 * 12}, unified=CHUNK)
    gmem = np.frombuffer(rnd.randbytes(used_g), np.uint8).copy()
    hmem = np.frombuffer(rnd.randbytes(used_h), np.uint8).copy()
    for direction in ("to_host", "to_gpu"):
        lg = rnd.choice([FA, WIN])
        n = rnd.randint(1, 10)
        gs = rnd.sample(range(gpu.num_slots[lg]), n)
        if rnd.random() < 0.5:  # a descending run, as KVCM v2 hands out slots
            g0 = rnd.randint(n, gpu.num_slots[lg])
            gs = list(range(g0 - 1, g0 - 1 - n, -1))
        hs = rnd.sample(range(host.num_slots[lg]), n)
        if rnd.random() < 0.5:
            h0 = rnd.randint(n, host.num_slots[lg])
            hs = list(range(h0 - 1, h0 - 1 - n, -1))
        if direction == "to_host":
            dst, dmem, ds, src, smem, ss = host, hmem, hs, gpu, gmem, gs
        else:
            dst, dmem, ds, src, smem, ss = gpu, gmem, gs, host, hmem, hs
        want = dmem.copy()
        for (da, n_), (sa, _) in zip(_ranges(dst, lg, ds), _ranges(src, lg, ss)):
            want[da:da + n_] = smem[sa:sa + n_]
        got = dmem.copy()
        d, s, nb = extents(dst, {lg: ds}, src, {lg: ss})
        for a, b, k in zip(d.tolist(), s.tolist(), nb.tolist()):
            got[a:a + k] = smem[b:b + k]
        assert np.array_equal(got, want), (direction, lg, ds, ss)
        if lg == FA and ds == list(range(ds[0], ds[0] - n, -1)) and ss == list(range(ss[0], ss[0] - n, -1)):
            assert nb.size == 1, "an FA run stays one range on both sides"


def _check(ca, live):
    """No two live blocks share a byte; counts and fragmentation agree with the live set."""
    spans = sorted((s * PAGE[lg], (s + 1) * PAGE[lg], lg, s) for lg, ss in live.items() for s in ss)
    for (a0, b0, *_), (a1, b1, *_) in zip(spans, spans[1:]):
        assert b0 <= a1, ("overlap", spans)
    per_chunk = {}
    for lg, ss in live.items():
        for s in ss:
            c = s // ca.per[lg]
            assert ca.owner[c] == lg
            per_chunk[c] = per_chunk.get(c, 0) + 1
    for c in range(ca.n_chunks):
        assert ca.used[c] == per_chunk.get(c, 0)
        assert (ca.owner[c] == -1) == (ca.used[c] == 0)
    free_chunks = sum(1 for c in range(ca.n_chunks) if ca.used[c] == 0)
    assert ca.chunks.free == free_chunks
    for lg in ca.per:
        part = {c: ca.per[lg] - ca.used[c] for c in range(ca.n_chunks) if ca.owner[c] == lg and ca.used[c] < ca.per[lg]}
        assert set(ca.part[lg]) == set(part) and ca.partial_free[lg] == sum(part.values())
        assert ca.free(lg) == free_chunks * ca.per[lg] + ca.partial_free[lg]


@pytest.mark.parametrize("seed", range(40))
def test_chunk_allocator_random(seed):
    rnd = random.Random(seed)
    ca = ChunkAllocator(rnd.randint(3, 40), {FA: 7, WIN: 2})
    live = {FA: set(), WIN: set()}
    for _ in range(400):
        lg = rnd.choice([FA, FA, WIN])
        if rnd.random() < 0.55:
            n = rnd.choice([1, 2, 3, 7, 9, 15, 30])
            got = ca.alloc(lg, n)
            if got is None:
                assert n > ca.free(lg)
            else:
                assert got.size == n and not (set(got.tolist()) & live[lg])
                live[lg] |= set(got.tolist())
        elif live[lg]:
            xs = sorted(live[lg])
            if rnd.random() < 0.5:  # a run (a chain's tail: short, or long over whole chunks), else scattered blocks
                i = rnd.randrange(len(xs))
                drop = xs[i:i + rnd.choice([rnd.randint(1, 12), rnd.randint(7, 40)])]
            else:
                drop = rnd.sample(xs, min(len(xs), rnd.randint(1, 6)))
            ca.release(lg, drop)
            live[lg] -= set(drop)
        _check(ca, live)
    for lg in (FA, WIN):
        ca.release(lg, sorted(live[lg]))
    assert ca.chunks.free == ca.n_chunks and not any(ca.part[lg] for lg in ca.per)
    with pytest.raises(ValueError):
        ca.release(FA, [0])  # a block that is not allocated


def test_chunk_allocator_release_refuses_double_frees_and_changes_nothing():
    """A slot twice in one call, a slot of a free chunk, of the other group's chunk, or already free in a partly
    used chunk: ValueError, and the allocator is as it was (whole chunks of the same call are not released)."""
    ca = ChunkAllocator(6, {FA: 7, WIN: 2})
    a = ca.alloc(FA, 16)  # 2 whole chunks + 2 slots in a third
    w = ca.alloc(WIN, 2)  # one window chunk
    part = next(iter(ca.part[FA]))
    free_in_part = ca.part[FA][part][0]
    whole = sorted(a.tolist())[:7]
    snap = (ca.owner.copy(), ca.used.copy(), {lg: dict(p) for lg, p in ca.part.items()}, ca.chunks.free)
    free_chunk = int(np.flatnonzero(ca.owner == -1)[0])
    win_chunk = int(w[0]) // 2
    for bad in ([int(a[0]), int(a[0])], whole + [free_in_part], whole + [7 * free_chunk], whole + [7 * win_chunk]):
        with pytest.raises(ValueError):
            ca.release(FA, bad)
        assert (ca.owner == snap[0]).all() and (ca.used == snap[1]).all() and ca.chunks.free == snap[3]
        assert {lg: dict(p) for lg, p in ca.part.items()} == snap[2]
    ca.release(FA, a)
    ca.release(WIN, w)
    assert ca.chunks.free == 6 and not any(ca.part[lg] for lg in ca.per)


def test_chunk_allocator_whole_chunks_for_runs_and_remainders_in_partly_used_ones():
    """A run takes whole chunks (consecutive slots); a remainder fills a partly used chunk before it opens a new one;
    a chunk emptied by its group serves the other group."""
    ca = ChunkAllocator(6, {FA: 7, WIN: 2})
    a = ca.alloc(FA, 16)  # 2 whole chunks + 2 in a third
    assert sorted(a.tolist()) == list(range(min(a), min(a) + 14)) + sorted(a.tolist())[14:]
    assert len(ca.part[FA]) == 1 and ca.partial_free[FA] == 5
    b = ca.alloc(FA, 3)  # into the partly used chunk
    assert len(ca.part[FA]) == 1 and ca.partial_free[FA] == 2 and ca.chunks.free == 3
    ca.release(FA, a.tolist() + b.tolist())
    assert ca.chunks.free == 6
    w = ca.alloc(WIN, 12)  # every chunk, now windows
    assert w.size == 12 and ca.chunks.free == 0 and ca.alloc(FA, 1) is None


# ------------------------------------------------------------------------------------------- the deployment, unified
def _deployment(**kw):
    from test_trtllm_flow import Deployment

    return Deployment(unified=True, **kw)


def test_unified_arenas_reach_the_service_as_one_shared_host_pool():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import SHARED

    d = _deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    for ar in d.svc.arenas:
        assert ar.chunks is not None and ar.unified == {"chunk": 48}
    for node, loc in d.svc.host_locs.items():
        st = d.svc.core.ls[loc]
        assert list(st.cap) == [SHARED] and st.cap[SHARED] == sum(ar.cap_bytes(d.svc.page_bytes)
                                                                  for ar in d.svc.arenas_of_node[node])
    d.check()


@pytest.mark.parametrize("gen_host_path", ["nic", "fabric"])
def test_unified_turns_spill_land_and_demote_through_one_pool(gen_host_path):
    """Turns whose chains spill to the gen node's host (FA) and whose snapshots go to hosts (window), read back by
    the next turns: every landing verified byte for byte (checksum 1 in 1), and after every step the allocator's live
    slots are exactly the directory's host copies, none sharing a byte (Deployment.check)."""
    from test_trtllm_flow import _turn, toks

    d = _deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_host_path=gen_host_path,
                    gpu_slots={FA: 120, WIN: 200}, watermarks={"ctx": (0.7, 0.85), "gen": (0.7, 0.85)})
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    convs = [toks(3100 + i, 41) for i in range(14)]  # (14 x 10 blocks: more than the gen's 120 FA slots)
    for conv in convs:
        _turn(d, r0, g, conv)
        d.check()
    hits = 0
    for i, conv in enumerate(convs):
        hits += _turn(d, r1 if i % 2 else r0, g, conv + toks(3200 + i, 9)) > 0
        d.check()
    host_fa = sum(c.b - c.a for run in d.svc.core.lru_runs for c in run.ext if c.loc.loc.kind == "host")
    host_snaps = sum(1 for sn in d.svc.core.lru_snaps if sn.loc.loc.kind == "host")
    assert hits >= 10 and host_fa > 0, (hits, host_fa, host_snaps)
    assert not any(r.counters.get("checksum_bad") for r in d.ranks.values())
    frag = d.svc.stats().get("host_frag")
    assert frag is None or all(k.startswith("host_frag_") for c in frag.values() for k in c)


def test_unified_one_arena_holds_fa_and_snapshots_at_once():
    """One process per node: the ctx node's arena takes the ctx's window snapshots (demoted under its watermarks)
    and FA units the full gen host moves to it (host -> host over the NIC): both groups in one arena's chunks, every
    landing verified, the allocator always matching the directory (Deployment.check after every turn), and its
    fragmentation reported (host_frag_* per node, the host's external bytes in the core)."""
    from test_trtllm_flow import _turn, toks

    d = _deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gpu_slots={FA: 120, WIN: 200}, ctx_pool=True,
                    sets={"ctx_hold": True}, gen_arena_slots={FA: 40, WIN: 10}, watermarks={"ctx": (0.95, 0.99), "gen": (0.95, 0.99)})
    rc, g = d.ctx(0), d.gen(0)
    mixed = False
    convs = [toks(3300 + i, 41) for i in range(14)]
    for conv in convs:
        _turn(d, rc, g, conv)
        for r in d.ranks.values():
            r._send_free()
        d.hub.tick()
        d.pump()
        d.check()
        ca = d.svc.arenas_of_node[d.svc.parts[rc.cfg.name].node][0].chunks
        mixed = mixed or ((ca.owner == FA).any() and (ca.owner == WIN).any())
    assert mixed, "the ctx node's arena held both groups"
    for i, conv in enumerate(convs[-4:]):
        _turn(d, rc, g, conv + toks(3400 + i, 9))
        d.check()
    assert not any(r.counters.get("checksum_bad") for r in d.ranks.values())
    for _ in range(10):
        d.hub.tick()
        d.pump()
        if not d.svc.moves:
            break
    out = []
    d.svc._host_frag(d.hub.clock(), out)  # (what the tick does first)
    quiet = not d.svc.moves  # nothing in flight: the core's used bytes are the allocator's live blocks
    d.hub.deliver(out)
    frag = d.svc.stats()["host_frag"]
    assert set(frag) == {str(n) for n in d.svc.host_locs}
    for node, loc in d.svc.host_locs.items():
        st = d.svc.core.ls[loc]
        (pool,) = st.cap
        part = sum(v for k, v in frag[str(node)].items() if k.startswith("host_frag_bytes_"))
        assert quiet and abs(st.external[pool] - part) < 1, (node, quiet, st.external, frag[str(node)])
        f, _ = st.free()
        whole = sum(ar.chunks.chunks.free for ar in d.svc.arenas_of_node[node]) * 48
        assert abs(f - whole) < 1, "the core sees exactly the whole free chunks as free"
