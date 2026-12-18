"""Whole-head ctx ranks landing head slices (atrium/adapters/trtllm/gather.py): the TensorRT-LLM buffer layouts of an
attention-TP instance and of a reader, the conversion plan between them, and landings from an instance's host domain
through the real ranks and service (staging chunks, digests, a failed NIC read, a reader that cannot convert)."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.gather import reader_layout, tp_layouts  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.blocks import Layout, apply, plan  # noqa: E402
from fake_kvcm import TPB  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402
from tp_harness import TepDeployment  # noqa: E402

FA, WIN = 1, 0


def muse_buffers(members):
    """Muse Spark's pools on one rank of `members`: FA 16 layers x K, V of 16 FP8 heads, dim 64; the
    window group's two pools: 46 SWA layers like FA, 5 draft layers x K, V of 8 BF16 heads, dim 128."""
    h = lambda heads: heads // members * 32  # noqa: E731  (tokens per block 32)
    fa = [[((l, r), h(16) * 64) for l in range(16) for r in ("K", "V")]]
    win = [[((100 + l, r), h(16) * 64) for l in range(46) for r in ("K", "V")],
           [((200 + l, r), h(8) * 256) for l in range(5) for r in ("K", "V")]]
    return {FA: fa, WIN: win}


@pytest.mark.parametrize("members", [2, 4, 8])
def test_member_slices_gather_back_into_whole_pages(members):
    src = tp_layouts(muse_buffers(members), members)
    whole = muse_buffers(1)
    rng = np.random.default_rng(members)
    for lg in (FA, WIN):
        doc = src[lg].to_doc()
        assert Layout.from_doc(doc) == src[lg]
        rd = reader_layout(src[lg], whole, lg)
        t = plan(src[lg], rd)
        # one segment per buffer per member, each the member's whole part of that buffer
        nbuf = sum(len(p) for p in whole[lg])
        assert t.segments == nbuf * members
        assert sorted(set(t.nbytes.tolist())) == sorted({nb for p in muse_buffers(members)[lg] for _, nb in p})
        # whole pages -> slices -> whole pages, byte for byte; member m's part is bytes [m S, (m + 1) S) of a buffer
        n = 3
        pages = {(0, p): rng.integers(0, 256, (n, rd.pool_bytes(0, p)), dtype=np.uint8)
                 for p in range(len(whole[lg]))}
        slices = {(m, p): np.zeros((n, src[lg].pool_bytes(m, p)), np.uint8)
                  for m in range(members) for p in range(len(whole[lg]))}
        apply(plan(rd, src[lg]), pages, np.arange(n), slices, np.arange(n))
        k0, nb0 = whole[lg][0][0]
        part = nb0 // members
        for m in range(members):
            assert np.array_equal(slices[(m, 0)][:, :part], pages[(0, 0)][:, m * part:(m + 1) * part])
        back = {k: np.zeros_like(v) for k, v in pages.items()}
        apply(t, slices, np.arange(n), back, np.arange(n))
        for k in pages:
            assert np.array_equal(back[k], pages[k])


def test_a_reader_with_other_buffers_is_refused():
    src = tp_layouts(muse_buffers(8), 8)
    other = muse_buffers(1)
    other[FA][0][3] = (other[FA][0][3][0], other[FA][0][3][1] // 2)
    with pytest.raises(ValueError, match="not a whole one"):
        reader_layout(src[FA], other, FA)
    missing = muse_buffers(1)
    missing[FA][0].pop()
    with pytest.raises(ValueError, match="not here"):
        reader_layout(src[FA], missing, FA)


# ------------------------------------------------------------------------------ through the ranks and service
def turns(d, n_turns=3, seed=0, rank_of=lambda t: t % 2):
    """One conversation (ctx -> instance -> end, next turn); yields (turn, resumed blocks, previous turn's blocks)."""
    conv = toks(100 + seed, 37)
    for t in range(n_turns):
        rc = d.ctx(rank_of(t))
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, _ = d.handoff(rc, c, None, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(grid)
        d.hub.tick()
        d.pump()
        d.check()
        yield t, m, (len(conv) - 1) // TPB
        conv = conv + toks(200 + 10 * seed + t, 19)


def ctx_ranks(d):
    return [r for r in d.ranks.values() if r.role == "ctx"]


def total(d, key):
    return sum(r.counters[key] for r in ctx_ranks(d))


@pytest.mark.parametrize("stage_blocks", [1, 3, 1000])
def test_landings_from_the_domain_go_through_staging_chunks(stage_blocks):
    d = TepDeployment(members=4, checksum=1, instance_main="gen")
    for r in ctx_ranks(d):  # staging room for `stage_blocks` blocks (4 member slices each)
        r.gang.stage_bytes = stage_blocks * 4 * (r.be.k.words * 8 // 4)
    expected = None
    for t, m, k in turns(d, n_turns=4):
        if t:
            assert m == expected
        expected = k
    assert d.world.gathers > 0 and total(d, "gather_landings_done") == 3
    chunks = total(d, "gather_chunks")
    sizes = [s for r in ctx_ranks(d) for s in r.be.stage_sizes]
    assert chunks == len(sizes) and max(sizes) <= max(4, 4 * stage_blocks)
    if stage_blocks == 1:
        assert set(sizes) == {4} and chunks > 3  # one block (4 member slices) per chunk
    elif stage_blocks == 1000:
        assert chunks == 3  # one chunk per landing
    assert total(d, "checksum_bad") == 0 and total(d, "landed_bad") == 0


def test_a_failed_slice_read_fails_the_landing_and_the_turn_computes():
    d = TepDeployment(members=2, instance_main="gen")
    g = turns(d, n_turns=3)
    next(g)
    next(g)  # turn 1 resumes from the domain
    for r in ctx_ranks(d):
        be = r.be
        real = be.nic_state

        def failing(h, real=real, be=be):
            st = real(h)
            return "ERR" if st == "DONE" and be.world.mem.get(("stage", be.k.name)) is not None else st
        be.nic_state = failing
    t, m, _ = next(g)
    assert m < 13  # the landing failed: the request resumes from what its own rank has (turn 0's 9 blocks), no more
    assert total(d, "gather_landings_failed") == 1 and total(d, "nic_read_failed") > 0
    assert all(r.gang.owner is None for r in ctx_ranks(d))  # the staging store was given back
    assert d.svc.stats()["reqs_open"] == 0


def test_a_reader_that_cannot_convert_computes():
    d = TepDeployment(members=2, instance_main="gen")
    for r in ctx_ranks(d):
        r.gang._buffers = {lg: [[(("other", p), 64)] for p, _ in enumerate(pools)]
                           for lg, pools in r.be.kv_buffers().items()}
    got = [(m, k) for _, m, k in turns(d, n_turns=3)]
    # every later turn computes what it would have gathered: it resumes from its own rank's tree only (rank 1: nothing;
    # rank 0: its turn-0 blocks)
    assert [m for m, _ in got] == [0, 0, got[0][1]]
    assert total(d, "gather_unusable") > 0 and total(d, "landing_start_failed") > 0
    assert d.svc.stats()["reqs_open"] == 0


# ------------------------------------------------------------------------------ the real backend's address math
def test_the_real_backends_gather_and_member_arenas_address_the_right_bytes():
    """KvcmBackend.gather / stage_store's carving / a member arena's carving (``_PoolsLike``), without a GPU: the
    copier's ranges are applied to one flat byte array holding a staging store and a whole-head pool store; the result
    must equal the reference executor's."""
    B = pytest.importorskip("tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend")
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.slots import SlotStore

    members, n = 4, 3
    src = tp_layouts(muse_buffers(members), members)
    whole = muse_buffers(1)
    rng = np.random.default_rng(7)
    mem = np.zeros(64 << 20, np.uint8)
    for lg in (FA, WIN):
        rd = reader_layout(src[lg], whole, lg)
        t = plan(src[lg], rd)
        spools = [src[lg].pool_bytes(0, p) for p in range(len(whole[lg]))]
        stage, used = SlotStore.host_like(B._PoolsLike({str(lg): spools}), 1 << 20, {lg: members * n}, kind="gpu")
        dpools = [rd.pool_bytes(0, p) for p in range(len(whole[lg]))]
        dst, _ = SlotStore.host_like(B._PoolsLike({lg: dpools}), (1 << 20) + used + 4096, {lg: 8}, kind="gpu")
        stage_slots = {m: np.arange(m * n, (m + 1) * n) for m in range(members)}
        dst_slots = np.asarray([5, 2, 7])
        # staged slices: random bytes at their store addresses
        for (base, sb) in stage.groups[lg]:
            mem[base:base + sb * members * n] = rng.integers(0, 256, sb * members * n, dtype=np.uint8)
        ranges = []

        class Copier:
            def copy_ranges(self, d, s, nb, stream):
                ranges.append((np.asarray(d), np.asarray(s), np.asarray(nb)))

        stub = type("Stub", (), {"copier": Copier(), "stream": 0})()
        B.KvcmBackend.gather(stub, dst, {lg: dst_slots}, stage, {lg: stage_slots}, {lg: t})
        for d, s_, nb in ranges:
            for a, b, k in zip(d.tolist(), s_.tolist(), nb.tolist()):
                mem[a:a + k] = mem[b:b + k]
        # the reference: the same plan over per-store arrays
        smem = {(m, p): np.stack([mem[b + sb * s: b + sb * (s + 1)] for s in stage_slots[m]])
                for m in range(members) for p, (b, sb) in enumerate(stage.groups[lg])}
        ref = {(0, p): np.zeros((3, sb), np.uint8) for p, (b, sb) in enumerate(dst.groups[lg])}
        apply(t, smem, {m: np.arange(n) for m in range(members)}, ref, np.arange(3))
        for p, (b, sb) in enumerate(dst.groups[lg]):
            for i, s in enumerate(dst_slots.tolist()):
                assert np.array_equal(mem[b + sb * s: b + sb * (s + 1)], ref[(0, p)][i]), (lg, p, s)
