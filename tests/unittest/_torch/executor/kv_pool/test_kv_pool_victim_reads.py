# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reads of victim pages: a bind's `victim_reads` / `victim_win` -- blocks
and a window in a lender's lent KV pages -- pulled by this machine's mover into the reader's landing pad with every
slot's generation word read before and after the pages (I29: both must equal the answered generation, else the pull is
"void": nothing of it checked or used, the request recomputes), then checked against the writers' signatures, and only
then copied H2D.

- the mover's pull of lent slots (a stand-in source; NixlPullSource's three transfers against a stand-in of NIXL's
  API, and against a real NIXL agent pair -- DRAM loopback over UCX -- when NIXL Python is importable);
- the reader's rule ablated: a slot taken back before its pages were read is then caught by the signatures alone;
- the context rank's loads of victim blocks and of a lent window through the pad (the real CtxPool, Mover and
  Directory of ctx_fakes.World, the bind answers' victim rows made at the directory boundary).
"""

__extra_import_path__ = ["."]

import ctypes
import os
import time

import numpy as np
import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import (  # noqa: E402  (after the xxhash importorskip)
    FA,
    SEG,
    WIN,
    Device,
    FakeGenSource,
    World,
    chain,
    mover_config,
    page_data,
    small_layout,
    xxh3,
)
from dataplane_fakes import load_kv_pool  # noqa: E402
from test_kv_pool_ctx_side import landed, second_turn, tun  # noqa: E402
from test_kv_pool_mover_pull import _real_nixl, agent_desc, fake_nixl, ucx_unset  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import victim as kv  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

PAGE = {FA: 64 << 10, WIN: 64 << 10}  # the small layout's pages (two regions each)


class FakeLenderSource(FakeGenSource):
    """FakeGenSource with lenders' lent slots: per (instance, rank) a Device whose page at index s of a group is what
    slot s holds, and per (instance, rank, group) the generation words. `taken`: slots the lender's allocation takes
    back after the words before were read and before the pages are (their word +1, their bytes the new owner's)."""

    def __init__(self):
        super().__init__()
        self.words = {}
        self.taken = set()
        self.victim_reads = []

    def lend(self, instance, rank, group, slot, data, generation):
        device = self.hbm.setdefault((instance, rank), Device(64))
        device.write(group, slot, data)
        self.words.setdefault((instance, rank, group), {})[slot] = generation

    def read_victim(self, instance, rank, group, slots, dsts, timeout_s):
        self.victim_reads.append((instance, int(rank), int(group), list(slots)))
        if self.fail:
            self.fail -= 1
            raise RuntimeError("an injected NIC read failure")
        words = self.words.setdefault((instance, int(rank), int(group)), {})
        before = [words.get(s, 0) for s in slots]
        device = self.hbm[(instance, int(rank))]
        for s in self.taken & set(slots):  # an allocation of the lender, while this read runs
            words[s] = words.get(s, 0) + 1
            device.write(group, s, b"\x5a" * PAGE[group])
        self.taken = set()
        for slot, spans in zip(slots, dsts):
            data, done = device.read(group, int(slot)), 0
            for address, n in spans:
                n = min(int(n), len(data) - done)
                if n <= 0:
                    break
                ctypes.memmove(address, data[done : done + n], n)
                done += n
        return before, [words.get(s, 0) for s in slots]


# ---------------------------------------------------------------------------------------------------------------
# the mover


def rig(source, pad_grains=4):
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    export = km.hello_export(arena, mover_config(2, 2, pad_grains=pad_grains))
    mover = km.Mover(
        arena, small_layout(), threads=1, gen_source=source, pull_areas=km.pad_areas(export)
    )
    return arena, export, mover


def victim_pull(export, slots, *, group=FA, runs=None, land=False):
    """A pull of lent slots [(slot, generation), ...] of lender ctx:m1:0/0's layer group `group` into the first pad
    grains, one grain a page."""
    numa, seg, off, _count = km.pad_areas(export)[0]
    runs = runs or [[[numa, seg, off + j, 1]] for j in range(len(slots))]
    h = {
        "kind": "pull",
        "group": group,
        "rid": "r1",
        "version": 0,
        "machine": "m0",
        "pages": runs,
        "source": {
            "kind": "victim",
            "instance": "ctx:m1:0",
            "rank": 0,
            "group": group,
            "slots": [list(x) for x in slots],
        },
        "timeout_s": 5.0,
        "meta": {"grants": [7], "stage": "pad"},
    }
    if land:
        h["land"] = True
    return h


def lent(source, slots, group=FA, generation=3, seed=60):
    data = {s: page_data(group, seed + s) for s in slots}
    for s, b in data.items():
        source.lend("ctx:m1:0", 0, group, s, b, generation)
    return data, km.pack_sigs([xxh3(data[s]) for s in slots])


def pad_bytes(arena, export, index, group=FA):
    numa, seg, off, _count = km.pad_areas(export)[0]
    return ctypes.string_at(arena.address(Grains("m0", numa, seg, off + index, 1)), PAGE[group])


@pytest.mark.parametrize("group", [FA, WIN])
def test_a_victim_pull_reads_the_words_around_the_pages_then_is_checked_like_any_pull(group):
    source = FakeLenderSource()
    arena, export, mover = rig(source)
    try:
        data, sigs = lent(source, (5, 9), group)
        op, fields, _ = mover.run(
            victim_pull(export, [(5, 3), (9, 3)], group=group), sigs, timeout=10
        )
        assert (
            op == "verified"
            and fields["ok"]
            and fields["pull"] == "read"
            and fields["mismatch_pages"] == 0
        )
        assert [pad_bytes(arena, export, i, group) for i in (0, 1)] == [data[5], data[9]]
        assert source.victim_reads == [("ctx:m1:0", 0, group, [5, 9])] and not source.reads
        assert (
            mover.stats()["pulls"]["read"] == 1
            and mover.stats()["pulls"]["bytes"] == 2 * PAGE[group]
        )
    finally:
        mover.close()
        arena.close()


def test_a_slot_lent_again_since_the_answer_or_taken_back_during_the_read_voids_the_pull_unchecked():
    source = FakeLenderSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = lent(source, (1, 2))
        _, again, _ = mover.run(
            victim_pull(export, [(1, 2), (2, 3)]), sigs, timeout=10
        )  # slot 1: answered at 2
        source.taken = {2}
        _, raced, _ = mover.run(victim_pull(export, [(1, 3), (2, 3)]), sigs, timeout=10)
        for fields, slot in ((again, 1), (raced, 2)):
            assert (
                not fields["ok"] and fields["pull"] == "void" and f"slot {slot}:" in fields["error"]
            )
            assert (
                "mismatch_pages" not in fields
            )  # nothing was checked: the lender's slot, not a bad byte
        assert (
            "read 3 before / 3 after" in again["error"]
            and "read 3 before / 4 after" in raced["error"]
        )
        assert mover.stats()["pulls"]["void"] == 2 and mover.stats()["pulls"]["read"] == 0
    finally:
        mover.close()
        arena.close()


def test_with_the_readers_rule_ablated_a_slot_taken_back_is_caught_by_the_signatures_alone(
    monkeypatch,
):
    """I29's ablation at the mover: the word read after the pages is ignored -- the new owner's bytes go on to the
    check, which only the writers' signatures stop."""
    monkeypatch.setattr(
        km,
        "read_usable",
        lambda published, before, after, ok: kv.read_usable(
            published, before, after, ok, ablate={"I29"}
        ),
    )
    source = FakeLenderSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = lent(source, (4, 6))
        source.taken = {6}
        _, fields, _ = mover.run(victim_pull(export, [(4, 3), (6, 3)]), sigs, timeout=10)
        assert fields["pull"] == "read" and not fields["ok"] and fields["mismatch"] == [1]
    finally:
        mover.close()
        arena.close()


def test_a_victim_pull_is_refused_outside_a_pad_for_another_group_or_as_a_land_pull():
    source = FakeLenderSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = lent(source, (1,))
        ring = export["rank_areas"]["0"]["ring"][0]
        numa, seg, off, _count = km.pad_areas(export)[0]
        bad_group = victim_pull(export, [(1, 3)])
        bad_group["source"]["group"] = WIN
        cases = {
            "landing pad": victim_pull(export, [(1, 3)], runs=[[[ring[0], ring[1], ring[2], 1]]]),
            "checked as group": bad_group,
            "landing pad ": victim_pull(export, [(1, 3)], land=True),
            "lent slots into": victim_pull(export, [(1, 3), (2, 3)], runs=[[[numa, seg, off, 1]]]),
        }
        for why, header in cases.items():
            _, fields, _ = mover.run(header, sigs, timeout=10)
            assert (
                not fields["ok"] and fields["pull"] == "refused" and why.strip() in fields["error"]
            ), (why, fields)
        assert not source.victim_reads
    finally:
        mover.close()
        arena.close()


def test_the_server_connects_the_lenders_sources_and_never_tells_the_directory_of_a_void_pull(
    tmp_path,
):
    import threading

    source = FakeLenderSource()
    arena, export, mover = rig(source)
    told = []
    server = km.MoverServer(
        mover, str(tmp_path / "mover.sock"), directory=lambda op, f, p: told.append((op, f))
    )
    link = km.MoverLink(
        str(tmp_path / "mover.sock"), fingerprint=mover.fingerprint, rank=0, role="ctx"
    )
    try:
        server.on_directory({"op": "hello", "victim_sources": {"ctx:m1:0/0": {"kind": "fake"}}})
        deadline = time.monotonic() + 10
        while "ctx:m1:0/0" not in source.connected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (
            source.connected == {"ctx:m1:0/0": {"kind": "fake"}}
            and server.counts["victim_sources"] == 1
        )
        assert not server.counts.get("ignored")
        _data, sigs = lent(source, (1, 2))
        answers, done = [], threading.Semaphore(0)
        for taken in (set(), {2}):
            source.taken = taken
            link.post(
                victim_pull(export, [(1, 3), (2, 3)]),
                sigs,
                on_result=lambda op, f, p: (answers.append(f), done.release()),
            )
            assert done.acquire(timeout=10)
        assert [f["pull"] for f in answers] == ["read", "void"]
        while (
            not told and time.monotonic() < deadline
        ):  # (the ok verdict merged, sent by the poll loop: _OkVerdicts)
            time.sleep(0.01)
        assert [(op, f["ok"], f["tasks"]) for op, f in told] == [
            ("verified", True, 1)
        ]  # a void pull: the reader's
    finally:
        link.close()
        server.close()
        mover.close()
        arena.close()


# ---------------------------------------------------------------------------------------------------------------
# NixlPullSource.read_victim


def lender_published(name, regions, gens, spans=(), chunks=()):
    return {
        "kind": "nixl",
        "name": name,
        "desc": agent_desc(name.encode(), chunks).hex(),
        "spans": list(spans),
        "regions": {str(g): rs for g, rs in regions.items()},
        "page_bytes": {str(g): PAGE[g] for g in regions},
        "gens": {str(g): list(x) for g, x in gens.items()},
    }


def test_a_nixl_victim_read_is_three_transfers_words_pages_words_into_a_word_block_registered_once():
    base, words = 1 << 40, 3 << 40
    mod, box = fake_nixl()
    src = km.NixlPullSource("kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod)
    agent = box[0]
    src.connect(
        {
            "ctx:m1:0/0": lender_published(
                "kvpool-lend-m1-0",
                {FA: [[base, PAGE[FA], PAGE[FA]]], WIN: [[base + (1 << 30), PAGE[WIN], PAGE[WIN]]]},
                {FA: (words, 64), WIN: (words + 4096, 32)},
                spans=[[base, 1 << 31, 2]],
            )
        }
    )
    assert len(agent.registered) == 1  # the pads only, until a victim read
    before, after = src.read_victim(
        "ctx:m1:0", 0, WIN, [3, 7], [[(0x1000, PAGE[WIN])], [(0x1000 + PAGE[WIN], PAGE[WIN])]], 5.0
    )
    w1, pages, w2 = agent.xfers
    assert [x.remote[0] for x in (w1, pages, w2)] == ["DRAM", "VRAM", "DRAM"]
    assert (
        w1.remote[1] == w2.remote[1] == [(words + 4096 + 8 * 3, 8, 0), (words + 4096 + 8 * 7, 8, 0)]
    )
    assert pages.remote[1] == [
        (base + (1 << 30) + 3 * PAGE[WIN], PAGE[WIN], 2),
        (base + (1 << 30) + 7 * PAGE[WIN], PAGE[WIN], 2),
    ]
    ((mem, (wbase, wbytes, _d, _s)),) = [(m, d[0]) for m, d in agent.registered[1:]]
    first = [a for a, _n, _d in w1.local[1]]
    assert (
        mem == "DRAM"
        and wbase <= first[0]
        and first[-1] + 8 <= wbase + wbytes
        and first[1] == first[0] + 8
    )
    assert [a for a, _n, _d in w2.local[1]] == [
        a + 16 for a in first
    ]  # the words after, beside the words before
    assert (
        before == after == [(1 << 64) - 1] * 2
    )  # nothing wrote the stand-in's words: never mistaken for a word
    src.read_victim("ctx:m1:0", 0, FA, [1], [[(0x1000, PAGE[FA])]], 5.0)
    assert len(agent.registered) == 2 and src.counts["victim_reads"] == 2  # registered once
    with pytest.raises(ValueError):
        src.read_victim(
            "ctx:m1:0", 0, FA, [64], [[(0x1000, PAGE[FA])]], 5.0
        )  # not one of its slots
    with pytest.raises(LookupError):
        src.read_victim("ctx:m1:9", 0, FA, [1], [[(0x1000, PAGE[FA])]], 5.0)


def test_a_victim_read_through_a_real_nixl_agent_returns_the_words_around_the_pages(monkeypatch):
    mod = _real_nixl()
    ucx_unset(monkeypatch)
    monkeypatch.setenv("UCX_TLS", os.environ.get("KVPOOL_TEST_UCX_TLS", "tcp,sm,self"))
    pool = np.random.default_rng(3).integers(0, 0x7F, 8 * PAGE[FA], dtype=np.uint8)
    words = np.arange(100, 108, dtype=np.uint64)
    pad = np.zeros(2 * PAGE[FA], dtype=np.uint8)
    bp, bw, bpad = (int(x.ctypes.data) for x in (pool, words, pad))
    holder = mod.nixl_agent(
        f"kvpool-lend-test-{os.getpid()}", mod.nixl_agent_config(backends=["UCX"])
    )
    holder.register_memory([(bp, pool.nbytes, 0, ""), (bw, words.nbytes, 0, "")], "DRAM")
    published = {
        "kind": "nixl",
        "name": holder.name,
        "desc": agent_desc(holder.get_agent_metadata()).hex(),
        "spans": [[bp, pool.nbytes, 0]],
        "regions": {str(FA): [[bp, PAGE[FA], PAGE[FA]]]},
        "page_bytes": {str(FA): PAGE[FA]},
        "gens": {str(FA): [bw, 8]},
    }
    src = km.NixlPullSource(
        f"kvpool-mover-test-{os.getpid()}",
        [(bpad, pad.nbytes)],
        fa_group=FA,
        nixl=mod,
        remote_mem="DRAM",
    )
    try:
        src.connect({"ctx:m1:0/0": published})
        before, after = src.read_victim(
            "ctx:m1:0", 0, FA, [2, 5], [[(bpad, PAGE[FA])], [(bpad + PAGE[FA], PAGE[FA])]], 10.0
        )
        assert before == after == [102, 105]
        assert (
            pad.tobytes()
            == pool[2 * PAGE[FA] : 3 * PAGE[FA]].tobytes()
            + pool[5 * PAGE[FA] : 6 * PAGE[FA]].tobytes()
        )
        words[5] += 1  # given back since
        assert src.read_victim("ctx:m1:0", 0, FA, [5], [[(bpad, PAGE[FA])]], 10.0) == ([106], [106])
    finally:
        src.close()


# ---------------------------------------------------------------------------------------------------------------
# the context rank's reads


def victim_held(w, monkeypatch, source, data, blocks, *, window=False, generation=3, slot_base=10):
    """Victim pages made at the directory boundary (the integrated world's directory has no lender): a bind answer's
    `reads` rows of the segments holding any of `blocks` become `victim_reads` rows -- those blocks in lent slots of
    lender ctx:m1:0/0, their bytes the truth (`data`) -- and with `window` its `win` the `victim_win`; the writers'
    signatures move after the others, FA blocks then window pages."""
    handle = w.d.handle
    slots = iter(range(slot_base, 64))

    def inject(msg, payload=b""):
        out = []
        for dest, m, p in handle(msg, payload):
            if (
                msg.get("op") == "bind"
                and "re" in m
                and (m.get("reads") or (window and m.get("win")))
            ):
                sigs, i, reads, rsigs, vreads, vsigs = kp.unpack_u64(p), 0, [], [], [], []
                for row in m.get("reads") or ():
                    first, count = int(row[0]), int(row[1])
                    mine, i = sigs[i : i + count], i + count
                    if any(first <= b < first + count for b in blocks):
                        rows = []
                        for k in range(count):
                            s = next(slots)
                            source.lend("ctx:m1:0", 0, FA, s, data[(FA, first + k)], generation)
                            rows.append([s, generation])
                        vreads.append([first, count, "ctx:m1:0", 0, rows])
                        vsigs += mine
                    else:
                        reads.append(row)
                        rsigs += mine
                wsigs, vwin, win = [], None, m.get("win")
                if win:
                    n = int(win[3])
                    wsigs, i = sigs[i : i + n], i + n
                    if window:
                        rows = []
                        for k, b in enumerate(sorted(b for (g, b) in data if g == WIN)[-n:]):
                            s = next(slots)
                            source.lend("ctx:m1:0", 0, WIN, s, data[(WIN, b)], generation)
                            rows.append([s, generation])
                        vwin, win = [win[0], "ctx:m1:0", 0, rows], None
                rest = sigs[i:]
                m = dict(m, reads=reads, win=win, victim_reads=vreads, victim_win=vwin)
                p = kp.pack_u64(
                    rsigs + ([] if window else wsigs) + rest + vsigs + (wsigs if window else [])
                )
            out.append((dest, m, p))
        return out

    monkeypatch.setattr(w.d, "handle", inject)


def test_a_load_pulls_victim_blocks_through_the_pad_and_copies_them_h2d_only_once_checked(
    monkeypatch,
):
    source = FakeLenderSource()
    w = World(pad_grains=4, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 41)
        data = w.store(hashes, 12)
        victim_held(w, monkeypatch, source, data, range(4, 12))
        result, placed = second_turn(w, 1, hashes, 12, urid=601, window=False)
        w.mover.join()
        assert result.ok and all(landed(w, data, placed)), result
        assert sorted(r[3] for r in source.victim_reads) == [[10, 11], [12, 13], [14, 15], [16, 17]]
        pads = [(h, f) for h, f, _p in w.mover.ops("verified") if h["meta"].get("stage") == "pad"]
        assert len(pads) == 4 and all(
            f["ok"] and f["pull"] == "read" and h["source"]["kind"] == "victim" for h, f in pads
        )
        c = w.pool.counts
        assert (c["victim_read_pieces"], c["victim_read_pages"], c["gen_read_pieces"]) == (4, 8, 0)
        assert w.pool.pad.in_use() == 0 and w.pool.verdict(1).ok
    finally:
        w.close()


def test_a_victim_slot_taken_back_is_a_miss_nothing_of_it_copied_and_the_request_offered_again(
    monkeypatch,
):
    source = FakeLenderSource()
    w = World(pad_grains=4, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 42)
        data = w.store(hashes, 12)
        victim_held(w, monkeypatch, source, data, range(4, 8))
        for b in range(4, 8):
            w.device.write(
                FA, b, b"\x33" * len(data[(FA, b)])
            )  # what the pages hold before the load
        source.taken = {10}  # the lender's allocation takes the first slot during its read
        result, _placed = second_turn(w, 2, hashes, 12, urid=602, window=False)
        assert not result.ok and result.reoffer and "victim_read_void" in result.reason
        assert all(
            w.device.read(FA, b) == b"\x33" * len(data[(FA, b)]) for b in (4, 5)
        )  # never H2D
        assert w.pool.counts["victim_read_void"] == 1 and w.pool.pad.in_use() == 0
        w.pump()
        assert "verified_bad" not in w.d.counts  # a void pull is never the directory's to judge
    finally:
        w.close()


def test_a_lent_window_is_pulled_through_the_pad_into_the_window_pages(monkeypatch):
    source = FakeLenderSource()
    w = World(pad_grains=4, gen_source=source, tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES))
    try:
        hashes = chain(14, 43)
        data = w.store(hashes, 12)
        victim_held(w, monkeypatch, source, data, (), window=True)
        result, placed = second_turn(w, 3, hashes, 12, urid=603, window=True)
        w.mover.join()
        assert result.ok and all(landed(w, data, placed)), result
        wins = [r for r in source.victim_reads if r[2] == WIN]
        assert len(wins) >= 1 and sum(len(r[3]) for r in wins) == len(
            [p for p in placed if p[0] == WIN]
        )
        assert w.pool.counts["victim_read_pages"] == len([p for p in placed if p[0] == WIN])
    finally:
        w.close()
