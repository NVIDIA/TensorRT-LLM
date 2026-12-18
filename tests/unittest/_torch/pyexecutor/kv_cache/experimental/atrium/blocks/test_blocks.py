"""Properties of tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.blocks: conversions between the physical layouts of one logical KV block.

For random layouts of one compat class (layers with different head counts and row sizes, 1-16 TP members including
members sharing a head, pools, HND / NHD piece orders, packed host copies):
- a round trip src -> dst -> src gives back the source bytes, byte for byte;
- a direct conversion equals the one through any intermediate layout;
- every plan is maximally merged (no two segments of one store pair are contiguous on both sides);
- the layout-independent digest of a block is the same in every layout;
- ``addresses`` (what a mover gets) moves the same bytes as the reference executor;
- pools of one layer and role each (an engine keeping K and V as separate tensors), with a value row of another size
  than the key's, convert like any other layout;
- ``Layout.validate`` accepts every layout built here and names what is wrong with one that does not hold whole
  blocks; documents without the optional fields keep their form.
And the Muse Spark shapes the design relies on (measured on the engine: one FA pool of 128 KiB per TEP8 rank, window
pools of 368 + 80 KiB; the hand-off's 256 head slices of 4 KiB per FA block)."""

import dataclasses
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.blocks import (LayerKV, Layout, MemberSpec, Pool, addresses, apply, canonical, full_layout,  # noqa: E402
                           heads_of, logical_digest, packed, plan, staged, tp_layout)


def random_layers(rng):
    n = int(rng.integers(1, 5))
    heads = int(rng.choice([2, 4, 8, 16]))
    out = []
    for i in range(n):
        h = heads if rng.random() < 0.7 else int(rng.choice([2, 4, 8]))
        out.append(LayerKV(int(10 * i + rng.integers(0, 3)), h, int(rng.choice([16, 32, 48])),
                           ("K", "V") if rng.random() < 0.8 else ("latent",)))
    return out


def random_layout(rng, layers, tpb):
    heads = sorted({l.heads for l in layers})
    choices = [m for m in (1, 2, 4, 8, 16) if all(m % h == 0 or h % m == 0 for h in heads)]
    members = int(rng.choice(choices))
    ids = [l.layer for l in layers]
    if len(ids) > 1 and rng.random() < 0.5:
        cut = int(rng.integers(1, len(ids)))
        pools = [ids[:cut], ids[cut:]]
    else:
        pools = [ids]
    lay = tp_layout(layers, tpb, members, pools, order=str(rng.choice(["LRHT", "LRTH"])))
    return packed(lay) if rng.random() < 0.25 else lay


def stores(layout, nslots, rng=None):
    """Memory of every store of a layout: [nslots, slot bytes] each (random bytes when rng is given)."""
    out = {}
    for (m, p) in layout.stores:
        shape = (nslots, layout.slot_bytes(m, p))
        out[(m, p)] = rng.integers(0, 256, shape, dtype=np.uint8) if rng is not None else np.zeros(shape, np.uint8)
    return out


def fill_consistent(layout, nslots, rng):
    """Random logical blocks written into a layout (replicated heads hold equal bytes on every member)."""
    can = canonical(layout)
    src = stores(can, nslots, rng)
    dst = stores(layout, nslots)
    apply(plan(can, layout), src, np.arange(nslots), dst, np.arange(nslots))
    return dst


@pytest.mark.parametrize("seed", range(40))
def test_round_trip_direct_and_via_intermediate(seed):
    rng = np.random.default_rng(seed)
    layers = random_layers(rng)
    tpb = int(rng.choice([1, 4, 32]))
    a, b, c = (random_layout(rng, layers, tpb) for _ in range(3))
    n = 3
    slots = np.arange(n)
    ma = fill_consistent(a, n, rng)
    mb, mc, back, direct = stores(b, n), stores(c, n), stores(a, n), stores(c, n)
    apply(plan(a, b), ma, slots, mb, slots)
    apply(plan(b, c), mb, slots, mc, slots)
    apply(plan(c, a), mc, slots, back, slots)
    for k in ma:
        assert np.array_equal(ma[k], back[k]), (a.name, b.name, c.name, k)
    apply(plan(a, c), ma, slots, direct, slots)
    for k in mc:
        assert np.array_equal(mc[k], direct[k])
    # the same logical block in every layout
    assert logical_digest(a, ma, slots) == logical_digest(b, mb, slots) == logical_digest(c, mc, slots)


@pytest.mark.parametrize("seed", range(20))
def test_plans_are_maximally_merged(seed):
    rng = np.random.default_rng(100 + seed)
    layers = random_layers(rng)
    a, b = random_layout(rng, layers, 8), random_layout(rng, layers, 8)
    t = plan(a, b)
    key = np.stack([t.src_member, t.src_pool, t.dst_member, t.dst_pool], 1)
    for i in range(t.segments - 1):
        if (key[i] == key[i + 1]).all():
            joinable = (t.src_off[i] + t.nbytes[i] == t.src_off[i + 1]) and (
                t.dst_off[i] + t.nbytes[i] == t.dst_off[i + 1])
            assert not joinable, (a.name, b.name, i)
    # every destination byte written exactly once per holder
    covered = {}
    for i in range(t.segments):
        k = (int(t.dst_member[i]), int(t.dst_pool[i]))
        covered[k] = covered.get(k, 0) + int(t.nbytes[i])
    for (m, p) in b.stores:
        assert covered.get((m, p), 0) == b.slot_bytes(m, p)


@pytest.mark.parametrize("seed", range(10))
def test_addresses_move_what_the_reference_executor_moves(seed):
    """Flat address space: every store at its own base; the mover's (dst, src, bytes) triples reproduce apply()."""
    rng = np.random.default_rng(200 + seed)
    layers = random_layers(rng)
    a, b = random_layout(rng, layers, 4), random_layout(rng, layers, 4)
    nslots = 6
    src_slots, dst_slots = rng.permutation(nslots)[:4], rng.permutation(nslots)[:4]
    ma = fill_consistent(a, nslots, rng)
    ref = stores(b, nslots)
    apply(plan(a, b), ma, src_slots, ref, dst_slots)
    flat = np.zeros(1 << 20, np.uint8)
    base, cur = {}, 0
    for side, lay, mem in (("s", a, ma), ("d", b, None)):
        for (m, p) in lay.stores:
            sb = lay.slot_bytes(m, p)
            base[(side, m, p)] = cur
            if mem is not None:
                flat[cur:cur + nslots * sb] = mem[(m, p)].ravel()
            cur += nslots * sb
    sbase = {m: {p: base[("s", m, p)] for (mm, p) in a.stores if mm == m} for (m, _) in a.stores}
    sstr = {m: {p: a.slot_bytes(m, p) for (mm, p) in a.stores if mm == m} for (m, _) in a.stores}
    dbase = {m: {p: base[("d", m, p)] for (mm, p) in b.stores if mm == m} for (m, _) in b.stores}
    dstr = {m: {p: b.slot_bytes(m, p) for (mm, p) in b.stores if mm == m} for (m, _) in b.stores}
    da, sa, nb = addresses(plan(a, b), sbase, sstr, src_slots, dbase, dstr, dst_slots)
    for d, s, n in zip(da.tolist(), sa.tolist(), nb.tolist()):
        flat[d:d + n] = flat[s:s + n].copy()
    for (m, p) in b.stores:
        sb = b.slot_bytes(m, p)
        got = flat[base[("d", m, p)]:base[("d", m, p)] + nslots * sb].reshape(nslots, sb)
        assert np.array_equal(got[dst_slots], ref[(m, p)][dst_slots])


def test_heads_of_follows_the_engines_split():
    assert [heads_of(16, m, 8) for m in range(8)] == [(2 * m, 2 * m + 2) for m in range(8)]
    assert [heads_of(8, m, 8) for m in range(8)] == [(m, m + 1) for m in range(8)]
    # more ranks than heads: consecutive ranks share a head (replicated)
    assert [heads_of(8, m, 16) for m in range(16)] == [(m // 2, m // 2 + 1) for m in range(16)]
    assert heads_of(16, 0, 1) == (0, 16)


def test_different_contents_are_not_convertible():
    a = full_layout([LayerKV(0, 16, 64)], 32)
    b = full_layout([LayerKV(0, 16, 128)], 32)  # another head dim / dtype
    with pytest.raises(ValueError):
        plan(a, b)


# --------------------------------------------------------------------------- the Muse Spark shapes
FA = [LayerKV(l, 16, 64) for l in range(1, 62, 4)]  # 16 full-attention layers, FP8, head dim 64
SWA = [LayerKV(l, 16, 64) for l in range(62) if (l - 1) % 4]  # 46 sliding-window layers
DRAFT = [LayerKV(62 + i, 8, 256) for i in range(5)]  # the DFlash drafter: 8 heads, BF16, head dim 128
WIN_POOLS = [[l.layer for l in SWA], [l.layer for l in DRAFT]]


def test_muse_spark_slot_sizes_match_the_engine():
    dep, tep8 = full_layout(FA, 32), tp_layout(FA, 32, 8)
    assert dep.slot_bytes(0, 0) == 1 << 20 and tep8.slot_bytes(0, 0) == 128 << 10
    wd, wt = full_layout(SWA + DRAFT, 32, WIN_POOLS), tp_layout(SWA + DRAFT, 32, 8, WIN_POOLS)
    assert (wd.slot_bytes(0, 0), wd.slot_bytes(0, 1)) == (3014656, 655360)
    assert (wt.slot_bytes(0, 0), wt.slot_bytes(0, 1)) == (376832, 81920)
    assert wt.stored_bytes == wd.stored_bytes == wd.logical_bytes
    # TP16: the drafter's 8 heads are held twice (pairs of ranks share one)
    w16 = tp_layout(SWA + DRAFT, 32, 16, WIN_POOLS)
    assert w16.stored_bytes == wd.logical_bytes + 5 * 2 * 8 * 32 * 256


def test_muse_spark_handoff_and_landing_shapes():
    dep, tep8 = full_layout(FA, 32), tp_layout(FA, 32, 8)
    handoff = plan(dep, tep8)
    assert handoff.segments == 256 and handoff.min_segment == handoff.max_segment == 4096
    assert len(handoff.pairs()) == 8
    assert staged(handoff, min_direct=256 << 10)
    # the gen's own spill keeps its order: one 128 KiB piece per member and block
    spill = plan(tep8, packed(tep8))
    assert spill.segments == 8 and spill.min_segment == 128 << 10
    # same format: one segment, the whole slot
    assert plan(dep, dep).segments == 1 and not staged(plan(dep, dep), 256 << 10)


# --------------------------------------------------------------------------- pools per layer and role, validation
def split_layout(layers, tpb, members, order="LRTH"):
    """`members` TP ranks, each keeping K and V of every layer as separate tensors: one pool per (layer, role), named
    by its key."""
    base = tp_layout(layers, tpb, members)
    pools = tuple(Pool((l.layer,), order, (r,), f"{r}{l.layer}") for l in layers for r in l.roles)
    return dataclasses.replace(base, members=tuple(dataclasses.replace(m, pools=pools) for m in base.members),
                               name=f"split{members}")


def role_layers(rng):
    """Random layers, some with a value row of another size than the key's."""
    return [dataclasses.replace(l, role_bytes=(("V", int(rng.choice([16, 64]))),))
            if "V" in l.roles and rng.random() < 0.6 else l for l in random_layers(rng)]


@pytest.mark.parametrize("seed", range(20))
def test_pools_per_layer_and_role_convert_like_any_layout(seed):
    rng = np.random.default_rng(300 + seed)
    layers = role_layers(rng)
    tpb = int(rng.choice([1, 4, 32]))
    a = random_layout(rng, layers, tpb)
    b = split_layout(layers, tpb, len(a.members), str(rng.choice(["LRHT", "LRTH"])))
    for lay in (a, b):
        assert lay.validate() is lay
    assert b.logical_bytes == a.logical_bytes == sum(l.heads * tpb * l.head_token_bytes for l in layers)
    for m, ms in enumerate(b.members):
        for p, pl in enumerate(ms.pools):
            l = b.layer(pl.layers[0])
            h0, h1 = ms.head_range(l.layer)
            assert b.pool_bytes(m, p) == (h1 - h0) * tpb * l.bytes_of(pl.roles[0])
    n, slots = 3, np.arange(3)
    ma = fill_consistent(a, n, rng)
    mb, back = stores(b, n), stores(a, n)
    apply(plan(a, b), ma, slots, mb, slots)
    apply(plan(b, a), mb, slots, back, slots)
    for k in ma:
        assert np.array_equal(ma[k], back[k])
    assert logical_digest(a, ma, slots) == logical_digest(b, mb, slots)


def test_a_value_pool_in_token_order_holds_the_rows_where_the_engine_keeps_them():
    """One layer of 4 heads, 2 tokens per block, key rows of 2 bytes and value rows of 3, on 2 ranks: rank 1's value
    pool is ``[token][its 2 heads][3 bytes]``."""
    layer = LayerKV(0, 4, 2, role_bytes=(("V", 3),))
    can = full_layout([layer], 2)
    split = split_layout([layer], 2, 2)
    src = {(0, 0): np.arange(can.slot_bytes(0, 0), dtype=np.uint8)[None, :]}
    dst = stores(split, 1)
    apply(plan(can, split), src, [0], dst, [0])
    v0 = 4 * 2 * 2  # the canonical block's value rows start after the key rows: [head][token][row]
    want = [v0 + (h * 2 + t) * 3 + b for t in range(2) for h in (2, 3) for b in range(3)]
    assert split.members[1].pools[1].key == "V0" and dst[(1, 1)][0].tolist() == want


def test_a_row_size_per_role_is_part_of_the_contents():
    same = LayerKV(0, 16, 64, role_bytes=(("V", 64),))
    other = LayerKV(0, 16, 64, role_bytes=(("V", 128),))
    base = full_layout([LayerKV(0, 16, 64)], 32)
    assert full_layout([same], 32).compat() == base.compat()  # (an override equal to the row size changes nothing)
    assert full_layout([other], 32).compat() != base.compat()
    assert full_layout([other], 32).logical_bytes == 16 * 32 * (64 + 128)
    with pytest.raises(ValueError, match="compat class"):
        plan(base, full_layout([other], 32))


def test_documents_without_the_optional_fields_keep_their_form():
    lay = tp_layout(FA, 32, 8)
    doc = lay.to_doc()
    assert all(len(l) == 4 for l in doc["layers"]) and all(len(p) == 2 for m in doc["members"] for p in m["pools"])
    for x in (lay, split_layout([dataclasses.replace(l, role_bytes=(("V", 128),)) for l in FA], 32, 8)):
        assert Layout.from_doc(json.loads(json.dumps(x.to_doc()))) == x


def test_validate_accepts_replicated_heads_and_rejects_a_partial_overlap():
    w16 = tp_layout(SWA + DRAFT, 32, 16, WIN_POOLS)  # the drafter's 8 heads held by pairs of ranks
    assert w16.validate(kv_logical=w16.logical_bytes) is w16
    with pytest.raises(ValueError, match="engine declares"):
        w16.validate(kv_logical=w16.stored_bytes)
    l = [LayerKV(0, 4, 16)]
    pool = (Pool((0,)),)
    ok = Layout(1, tuple(l), (MemberSpec(((0, 0, 2),), pool), MemberSpec(((0, 0, 2),), pool),
                              MemberSpec(((0, 2, 4),), pool)))
    assert ok.validate() is ok
    with pytest.raises(ValueError, match="partly overlap"):
        Layout(1, tuple(l), (MemberSpec(((0, 0, 3),), pool), MemberSpec(((0, 2, 4),), pool))).validate()


def _broken(change):
    """A two-member TP layout of two layers with one pool per (layer, role), changed by ``change(layers, members)``."""
    lay = split_layout([LayerKV(0, 4, 16), LayerKV(1, 4, 16)], 4, 2)
    layers, members = list(lay.layers), [list(m.pools) for m in lay.members]
    heads = [list(m.heads) for m in lay.members]
    change(layers, heads, members)
    return Layout(lay.tpb, tuple(layers), tuple(MemberSpec(tuple(h), tuple(p)) for h, p in zip(heads, members)))


@pytest.mark.parametrize("change, why", [
    (lambda L, H, P: H[1].__setitem__(0, (0, 2, 3)), "held by no member"),
    (lambda L, H, P: H[1].__setitem__(0, (0, 1, 4)), "partly overlap"),
    (lambda L, H, P: H[0].__setitem__(0, (0, 0, 5)), "not one range"),
    (lambda L, H, P: H[0].append((9, 0, 2)), "not one range"),
    (lambda L, H, P: P[0].pop(), "no pool holds"),
    (lambda L, H, P: P[0].append(Pool((0,), "LRTH", ("K",), "again")), "in two"),
    (lambda L, H, P: P[0].append(Pool((0, 1), "LRTH", ("Q",))), "in no pool"),
    (lambda L, H, P: P[0].__setitem__(1, dataclasses.replace(P[0][1], key=P[0][0].key)), "named"),
    (lambda L, H, P: P[0].__setitem__(0, dataclasses.replace(P[0][0], order="HLRT")), "piece order"),
    (lambda L, H, P: L.append(L[0]), "listed twice"),
    (lambda L, H, P: L.__setitem__(0, dataclasses.replace(L[0], role_bytes=(("Q", 8),))), "row bytes"),
], ids=["missing-head", "partial-overlap", "range-out-of-layer", "unknown-layer", "role-in-no-pool", "role-in-two-pools",
        "unknown-role", "duplicate-key", "unknown-order", "layer-twice", "unknown-role-bytes"])
def test_validate_names_what_is_wrong(change, why):
    assert _broken(lambda L, H, P: None).validate()
    with pytest.raises(ValueError, match=why):
        _broken(change).validate()
