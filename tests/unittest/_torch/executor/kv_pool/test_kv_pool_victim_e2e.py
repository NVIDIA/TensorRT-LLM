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
"""Victim pages end to end on the CPU: the real Directory with victim pages on,
the real CtxPool of context rank 0 loading through the real Mover of its machine, and the real VictimLender of a
second context rank of the same machine on a stand-in of the KV cache manager's external pages whose KV pool is real
memory (ctx_fakes.Device). Copy mode, so a turn leaves its whole unit -- FA segments and window -- in m0's arena.
A unit the host arena would evict moves into the lender's lent slots -- its bytes copied
from m0's arena by the lender's own copier --, the directory releases the host copies, and the next turn reads the
unit back: the reader's mover pulls the lent slots (each slot's generation word read before and after the pages),
checks them against the writers' signatures, and the rank copies them into its own pages -- byte for byte what was
stored. A slot the lender's allocation takes back during the read is a miss: nothing of it copied, the request offered
again, the unit void once the lender reports the slot lost.
"""

__extra_import_path__ = ["."]

import ctypes

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import CTX_MACHINE, FA, WIN, Device, FakeGenSource, World, chain  # noqa: E402
from dataplane_fakes import StreamOrderedCopies, load_kv_pool  # noqa: E402
from test_kv_pool_ctx_side import landed, second_turn, tun  # noqa: E402
from test_kv_pool_victim_lender import FakeKVCM, FakeManager, FakeSource  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import victim_lender as vl  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

PAGE = 64 << 10  # the small layout's pages, both groups: one grain each


class GpuStream(StreamOrderedCopies):
    """The lender's copy stream: what it queued has run by the next poll (a GPU stream has, a step later)."""

    def query(self, mark):
        self.wait(mark)
        return True


class PoolKVCM(FakeKVCM):
    """FakeKVCM whose KV pool is real memory: slot s of a group is page s of `device`; a revoked slot gets the new
    owner's bytes."""

    def __init__(self, device):
        super().__init__({FA: 64, WIN: 64}, {FA: PAGE, WIN: PAGE})
        self.device = device

    def regions(self, g, slot):
        return self.device.regions(g, slot)

    def _revoke(self, t):
        g, i = self.tags[t]
        super()._revoke(t)
        self.device.write(g, i, b"\x5a" * PAGE)


class LenderReads(FakeGenSource):
    """The reader's mover's source of lent slots: a lender's live generation words and its KV pool; `taken`: slots its
    allocation takes back between the words read before and the pages."""

    def __init__(self):
        super().__init__()
        self.lenders = {}
        self.taken = set()
        self.victim_reads = []

    def read_victim(self, instance, rank, group, slots, dsts, timeout_s):
        self.victim_reads.append((instance, int(rank), int(group), list(slots)))
        lend = self.lenders[(instance, int(rank))]
        words = lend.kvcm.words[int(group)]
        before = [int(words[s]) for s in slots]
        for s in self.taken & set(slots):
            lend.kvcm.revoke(1, only=(int(group), int(s)))
        self.taken = set()
        for slot, spans in zip(slots, dsts):
            data, done = lend.device.read(int(group), int(slot)), 0
            for address, n in spans:
                n = min(int(n), len(data) - done)
                if n <= 0:
                    break
                ctypes.memmove(address, data[done : done + n], n)
                done += n
        return before, [int(words[s]) for s in slots]


class LendingRank:
    """Context rank 1 of m0 lending its free KV pages: the real VictimLender, its directory link through the World's
    router (one hello, its name ctx:m0:1: the key of its source), its KV pool a Device in real memory."""

    def __init__(self, w, source):
        self.w, self.peer = w, "lend1"
        self.device = Device(64)
        self.kvcm = PoolKVCM(self.device)
        self.manager = FakeManager(self.kvcm)
        source.lenders[("ctx:m0:1", 1)] = self
        self.stream = GpuStream()
        self.copier = kr.BatchCopier(3, engine=self.stream, events=self.stream, max_inflight=64)
        w.router.peers[self.peer] = lambda msg, payload: self.lender.pushed(msg)
        w.post(
            {
                "op": "hello",
                "peer": self.peer,
                "role": "ctx",
                "machine": CTX_MACHINE,
                "numa": 0,
                "fingerprint": w.fp,
                "rank": 1,
                "name": "ctx:m0:1",
            }
        )
        self.lender = vl.VictimLender(
            send=lambda op, **f: w.post({"op": op, "peer": self.peer, **f}),
            rank=1,
            groups=(FA, WIN),
            grains_per_page={FA: 1, WIN: 1},
            page_bytes={FA: PAGE, WIN: PAGE},
            copier=self.copier,
            stream=7,
            host_spans=lambda runs: [
                (w.m0.address(Grains(CTX_MACHINE, *(int(x) for x in r))), int(r[3]) * GRAIN_BYTES)
                for r in runs
            ],
            slot_regions=self.kvcm.regions,
            source=lambda m, **kw: FakeSource(m, **kw),
            clock=lambda: w.t,
            log=lambda m: None,
            p99_min=1,
            offer_min_s=0.0,
        )

    def tick(self, n=2):
        for _ in range(n):
            self.lender.tick(self.manager, 0)


def victim_world():
    source = LenderReads()
    w = World(
        pad_grains=4,
        gen_source=source,
        tunables=tun(gen_piece_bytes=2 * GRAIN_BYTES),
        victim=True,
        victim_watermark=1.0,
        mode="copy",
    )  # copy mode: the whole unit, FA and window, in m0's arena
    lend = LendingRank(w, source)
    lend.lender.start(lend.manager)  # at the pool's start, before serving
    lend.tick()
    assert lend.lender.state == "lending" and "lend1" in w.d.victims.lenders, lend.lender.stats()
    return w, lend, source


def move_victims(w, lend, rounds=4):
    for _ in range(rounds):
        w.t += 0.1
        w.router.tick()
        lend.tick()


def test_a_stored_unit_moves_into_lent_slots_and_the_next_turn_reads_it_back_byte_for_byte():
    w, lend, source = victim_world()
    try:
        hashes = chain(14, 51)
        data = w.store(hashes, 12)
        move_victims(w, lend)
        c = w.d.counts
        moves = [m for d, m in w.router.log if d == "lend1" and m.get("op") == "victim_move"]
        assert [sorted((o["kind"], o["pages"]) for o in m["objects"]) for m in moves] == [
            [("seg", 4), ("seg", 4), ("seg", 4), ("win", 4)]
        ]  # the whole unit: its three segments and its window
        assert c.get("victim_units_in") == 1 and lend.lender.stats().get("landed") == 1, (
            dict(c),
            lend.lender.stats(),
        )
        assert all(
            s.owner == kp.VICTIM and s.host is None for s in w.d.segs.values()
        )  # the host copies released
        assert (
            lend.kvcm.queue and not lend.stream.violations
        )  # lent, revocable; the copies read m0's arena
        result, placed = second_turn(w, 1, hashes, 12, urid=701, window=True)
        w.mover.join()
        assert result.ok and all(landed(w, data, placed)), result
        assert w.pool.counts.get("victim_read_pieces") and source.victim_reads
        assert {r[2] for r in source.victim_reads} == {FA, WIN}
    finally:
        w.close()


def test_a_lent_slot_taken_back_during_the_read_is_a_miss_then_its_unit_is_void():
    w, lend, source = victim_world()
    try:
        hashes = chain(14, 52)
        w.store(hashes, 12)
        move_victims(w, lend)
        assert w.d.counts.get("victim_units_in"), dict(w.d.counts)
        source.taken = {min(i for g, i in lend.kvcm.tags.values() if g == FA)}
        result, _placed = second_turn(w, 2, hashes, 12, urid=702, window=True)
        assert not result.ok and result.reoffer and "victim_read_void" in result.reason, result
        lend.tick()  # its next iteration reports the slot lost
        w.router.tick()
        assert w.d.counts.get("victim_units_lost"), dict(w.d.counts)
    finally:
        w.close()
