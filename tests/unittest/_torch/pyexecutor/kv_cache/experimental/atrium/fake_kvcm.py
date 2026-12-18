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
"""A fake KV cache manager and data plane for atrium's rank logic: no GPU, every byte checkable.

What it models of KVCM v2 (only what ``AtriumRank`` and the engine hooks rely on):
- per layer group a slot space handed out in descending order; a reuse tree from block key (token prefix, group) to
  page; pages with holders (caches) are held, committed pages without holders are droppable (LRU-evicted when the
  free list runs dry);
- a request cache: FA pages for every block, window pages only for the live window at its history; a commit inserts
  full blocks into the tree and unlocks window pages that went stale (they stay in the tree, droppable);
- receive caches (local match, fresh slots, publish rebasing onto pages the tree already has), lent external pages,
  holds of a finished cache.
Memory: every pool slot of every store is a small uint64 vector; the "model" writes a pattern that is a function of
the token prefix, the layer group and the pool, so any misplaced, stale or shifted page is caught.
"""

import collections
import hashlib
import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

TPB = 4
WINDOW = 8  # tokens
FA, WIN = 1, 0
WORDS = 2
POOLS = {WIN: 2, FA: 1}
PAGE_BYTES = {WIN: 3 * 16, FA: 16}


def pattern(tokens: np.ndarray, block: int, lg: int, pool: int, words: int = WORDS) -> np.ndarray:
    h = hashlib.blake2b(np.asarray(tokens[: (block + 1) * TPB], np.int64).tobytes() + bytes([lg, pool]),
                        digest_size=8 * words).digest()
    return np.frombuffer(h, np.uint64).copy()


class World:
    """All memory of a deployment: GPU pools per rank, host arenas per rank."""

    def __init__(self):
        self.mem: Dict[tuple, Dict[int, List[np.ndarray]]] = {}
        self.copies = 0
        self.bytes = 0
        self.nic_bytes = collections.Counter()  # "read" / "write" bytes over the (fake) NIC
        self.fabric_gen_host = 0  # copy-engine copies touching another node's generation host
        self.gathers = 0  # gathers of head slices into whole pages (gather.py)
        self.nic_self = 0  # NIC transfers a process posted to its own agent (refused, as NIXL refuses them)
        #: export epoch words by their process's name (FakeWordIO), and in order: the word reads posted ("word",
        #: reader, owner, path) and the NIC data reads seen ended ("nic_done", reader)
        self.words: Dict[str, np.ndarray] = {}
        self.word_log: List[tuple] = []

    def add(self, key, num_slots: Dict[int, int], words: int = WORDS):
        self.mem[key] = {lg: [np.zeros((n, words), np.uint64) for _ in range(POOLS[lg])] for lg, n in num_slots.items()}

    def page(self, key, lg, slot) -> list:
        return [p[slot].copy() for p in self.mem[key][lg]]


@dataclass
class Page:
    lg: int
    slot: int
    holders: int = 0
    key: Optional[bytes] = None  # in the tree when set
    tick: int = 0


@dataclass
class Cache:
    cid: int
    tokens: np.ndarray
    fa: List[int]  # slot per block (-1: none)
    win: List[int]
    history: int = 0
    committed: int = 0  # blocks
    closed: bool = False
    # TensorRT-LLM detached it from its index slot right after take_over returned (KVCacheManagerV2._detach_index_slot
    # swaps its page-index buffer, unlocked against readers): a read of its page indices from now on raced that swap
    detached: bool = False


class FakeKvcm:
    def __init__(self, world: World, name: str, num_slots: Dict[int, int], words: int = WORDS):
        self.world = world
        self.name = name
        self.words = int(words)  # uint64 words per pool slot (a page's bytes in this fake)
        self.num_slots = dict(num_slots)
        world.add(("gpu", name), num_slots, self.words)
        self.free = {lg: list(range(n)) for lg, n in num_slots.items()}  # pop() -> descending order
        self.pages: Dict[tuple, Page] = {}
        self.tree: Dict[tuple, int] = {}  # (lg, key) -> slot
        self.clock = itertools.count(1)
        self.cids = itertools.count(1)
        self.external: Dict[int, tuple] = {}
        self.tags = itertools.count(1 << 40)

    # -------------------------------------------------------------------- pages
    def _alloc(self, lg) -> int:
        if not self.free[lg]:
            victims = [p for (g, s), p in self.pages.items() if g == lg and p.holders == 0 and p.key is not None]
            if not victims:
                raise MemoryError(f"{self.name}: no page in group {lg}")
            v = min(victims, key=lambda p: p.tick)
            del self.tree[(lg, v.key)]
            del self.pages[(lg, v.slot)]
            self.free[lg].append(v.slot)
        s = self.free[lg].pop()
        self.pages[(lg, s)] = Page(lg, s, holders=1, tick=next(self.clock))
        return s

    def _hold(self, lg, s):
        p = self.pages[(lg, s)]
        p.holders += 1
        p.tick = next(self.clock)

    def _unhold(self, lg, s):
        p = self.pages[(lg, s)]
        p.holders -= 1
        assert p.holders >= 0
        if p.holders == 0 and p.key is None:
            del self.pages[(lg, s)]
            self.free[lg].append(s)

    @staticmethod
    def bkey(tokens, block) -> bytes:
        return hashlib.blake2b(np.asarray(tokens[: (block + 1) * TPB], np.int64).tobytes(), digest_size=16).digest()

    def live_first(self, history: int) -> int:
        return max(0, (history + 1 - WINDOW) // TPB)

    # -------------------------------------------------------------------- matching
    def match(self, tokens, n_tokens: int) -> int:
        """Deepest block m with FA [0, m) and the window at m in the tree."""
        nb = n_tokens // TPB
        m = 0
        while m < nb and (FA, self.bkey(tokens, m)) in self.tree:
            m += 1
        while m > 0:
            lo = max(0, m - -(-(WINDOW - 1) // TPB))
            if all((WIN, self.bkey(tokens, j)) in self.tree for j in range(lo, m)):
                break
            m -= 1
        return m

    def new_cache(self, tokens, match_tokens: Optional[int]) -> Cache:
        c = Cache(next(self.cids), np.asarray(tokens), [], [])
        m = self.match(tokens, match_tokens) if match_tokens else 0
        for j in range(m):
            s = self.tree[(FA, self.bkey(tokens, j))]
            self._hold(FA, s)
            c.fa.append(s)
        c.history = m * TPB
        lo = self.live_first(c.history)
        for j in range(m):
            if j >= lo:
                s = self.tree[(WIN, self.bkey(tokens, j))]
                self._hold(WIN, s)
                c.win.append(s)
            else:
                c.win.append(-1)
        c.committed = m
        return c

    def grow(self, c: Cache, n_blocks: int, history: Optional[int] = None):
        if history is not None:
            c.history = max(c.history, history)
        lo = self.live_first(c.history)
        while len(c.fa) < n_blocks:
            j = len(c.fa)
            c.fa.append(self._alloc(FA))
            c.win.append(self._alloc(WIN) if j >= lo else -1)

    def commit(self, c: Cache, upto_tokens: int, history_to: Optional[int] = None):
        """Commit full blocks up to `upto_tokens`; history advances; stale window pages are unlocked."""
        nb = upto_tokens // TPB
        for j in range(c.committed, nb):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                k = self.bkey(c.tokens, j)
                if (lg, k) in self.tree and self.tree[(lg, k)] != s:
                    # rebase onto the tree's page
                    t = self.tree[(lg, k)]
                    self._hold(lg, t)
                    self._unhold(lg, s)
                    lst[j] = t
                else:
                    self.tree[(lg, k)] = s
                    self.pages[(lg, s)].key = k
        c.committed = max(c.committed, nb)
        c.history = max(c.history, upto_tokens if history_to is None else history_to)
        self._unlock_stale(c)

    def _unlock_stale(self, c: Cache):
        lo = self.live_first(c.history)
        for j in range(min(lo, len(c.win))):
            if c.win[j] >= 0 and j < c.committed:
                self._unhold(WIN, c.win[j])
                c.win[j] = -1

    def close(self, c: Cache):
        if c.closed:
            return
        for lg, lst in ((FA, c.fa), (WIN, c.win)):
            for s in lst:
                if s >= 0:
                    self._unhold(lg, s)
        c.closed = True

    def free_bytes(self) -> Dict[int, int]:
        out = {}
        for lg, n in self.num_slots.items():
            evictable = sum(1 for (g, _), p in self.pages.items() if g == lg and p.holders == 0)
            out[lg] = (len(self.free[lg]) + evictable) * getattr(self, "page_bytes", PAGE_BYTES)[lg]
        return out

    def write_pattern(self, c: Cache, b0: int, b1: int):
        mem = self.world.mem[("gpu", self.name)]
        for j in range(b0, b1):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                for p in range(POOLS[lg]):
                    mem[lg][p][s] = pattern(c.tokens, j, lg, p, self.words)


class _Rs:
    def __init__(self):
        self.cache = None
        self.local = 0
        self.slots = {}
        self.first_block = {}


class _HoldH:
    def __init__(self, cache, fa_slots):
        self.cache = cache
        self.fa_slots = fa_slots


class FakeHostdArena:
    """A host daemon's arena (``tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd``) in the fake world: ``nbytes`` of whole pages, in memory once the service
    carved it (its READY), under its daemon's name (as a rank's arena: ``("host", name)``). No blob: like the real one
    it has no fabric export (the fake NIC finds it by its owner)."""

    def __init__(self, world: World, name: str, nbytes: int, words: int = WORDS):
        self.world, self.name, self.words = world, name, int(words)
        self.base, self.size, self.blob = 0, int(nbytes), None
        self.carves = 0

    def carved(self, ready: dict) -> None:
        """Every READY (the service sends it again to everyone when any process said hello again); the memory is made
        once, as the real arena's is."""
        self.carves += 1
        if ("host", self.name) not in self.world.mem:
            self.world.add(("host", self.name), {int(lg): int(n) for lg, n in ready["carve"]["num_slots"].items()},
                           self.words)


class FakeHostdAgent:
    """A host daemon's NIC agent on one rail: metadata, registration pieces, progress calls counted."""

    def __init__(self, name: str, rail: int):
        self.name, self.rail = name, int(rail)
        self.env = {"UCX_NET_DEVICES": f"fake_rail{rail}"}
        self.progressed = 0

    def metadata(self) -> bytes:
        return f"{self.name}@rail{self.rail}".encode()

    def dram_bounds(self) -> list:
        return []

    def progress(self) -> None:
        self.progressed += 1


class FakeJob:
    """A copy pacer job (``KvcmBackend.copy_out``): done when polled ``left`` more times; ``error`` when it failed."""

    def __init__(self, left: int, error=None):
        self.left = int(left)
        self.error = error

    def poll(self) -> bool:
        if self.left <= 0:
            return True
        self.left -= 1
        return False


class FakeWordIO:
    """A fake process's export epoch word (``World.words``, under its name; the native increment runs on it) and its
    reads of others' words: a read takes the word's value when it is posted (as the fake copies bytes at issue: after
    the data copies queued before it) and ends like the fake's events. Its identity and the address it advertises are
    fixed by its name (a message replay compares runs byte for byte)."""

    def __init__(self, be):
        self.be, self.world, self.name = be, be.world, be.k.name
        self.vals: Dict[int, int] = {}
        self.ids = itertools.count(1)

    def identity(self):
        from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.epoch import ExportIdentity

        h = hashlib.blake2b(self.name.encode(), digest_size=24).digest()
        return ExportIdentity(h[:16], int.from_bytes(h[16:], "little") >> 1)

    def open_word(self):
        mem = self.world.words[self.name] = np.zeros(1, np.uint64)
        reg = {"nic": [{"agent": self.name, "meta": self.name.encode()}] if self.be.nic else [],
               "fabric": {"blob": self.name.encode(), "size": 8, "offset": 0}}
        return mem.ctypes.data, 4096, reg

    def _read(self, owner, meta, path):
        reg = meta["epoch_registration"]
        blob = reg["fabric"]["blob"] if path == "ce" else (reg["nic"] or [{}])[0].get("meta")
        word = self.world.words.get(blob.decode() if blob else None)
        if word is None:
            raise RuntimeError(f"no {path} path to the export epoch of {owner}")
        self.world.word_log.append(("word", self.name, owner, path))
        slot = next(self.ids)
        self.vals[slot] = int(word[0])
        return slot

    def read_fabric(self, owner, meta, stream):
        self.be.stream_log.append(("word", stream))
        return self._read(owner, meta, "ce")

    def read_nic(self, owner, meta):
        slot = self._read(owner, meta, "nic")
        e = next(self.be.evid)  # (completes like a NIC transfer of the fake: polled ``delay`` times)
        self.be.events[e] = self.be.delay
        return slot, e

    def value(self, slot):
        return self.vals[slot]

    def release(self, slot):
        del self.vals[slot]


class FakeBackend:
    """``AtriumRank``'s backend over ``FakeKvcm`` (events complete when polled ``delay`` times)."""

    tokens_per_block = TPB
    fa_lg = FA
    win_lg = WIN
    window = WINDOW

    def __init__(self, kvcm: FakeKvcm, rewind: int, arena_slots: Dict[int, int], delay: int = 1, nic: bool = True,
                 unified: bool = False, arena_words: Optional[int] = None):
        self.k = kvcm
        self.world = kvcm.world
        #: page bytes per layer group (a TP member's: its head slice of PAGE_BYTES)
        self.pb = dict(getattr(kvcm, "page_bytes", PAGE_BYTES))
        self.nic = "fake-nic" if nic else None
        #: its NIC description lists its KV pools as registered (the real backend: VRAM registered with its NIC agent),
        #: what makes an attention-TP instance's GPU readable; off by default
        self.vram_nic = False
        self.node = kvcm.name.split("-")[1]
        self.window_blocks = -(-(WINDOW - 1 + rewind) // TPB)
        #: None: no host arena of its own (its hello declares none, as a rank on a host daemon's node)
        self.has_arena = arena_slots is not None
        self.arena_slots = dict(arena_slots or {})
        self.imports, self.closed_imports = set(), []  # (forget_import: what a peer's store mapped, what was closed)
        # unified: the same bytes as one pool of lcm(page bytes) chunks; both groups' slot ids over all of it (the
        # world keeps each group's bytes apart: the service's allocator must keep live blocks from sharing a chunk)
        self.arena_chunk = 0
        if unified:
            self.arena_chunk = self.pb[FA] * self.pb[WIN] // math.gcd(self.pb[FA], self.pb[WIN])
            n = sum(n * self.pb[lg] for lg, n in arena_slots.items()) // self.arena_chunk
            self.arena_slots = {lg: n * self.arena_chunk // self.pb[lg] for lg in (FA, WIN)}
        arena_slots = self.arena_slots
        # (arena_words: an attention-TP member's arena that whole-head ranks write: whole pages, not its slices)
        if self.has_arena:
            self.world.add(("host", kvcm.name), arena_slots, arena_words or kvcm.words)
        self.delay = delay
        self.events = {}
        self.evid = itertools.count(1)
        self.stream_log = []  # (op, stream) of every copy and event record (None: the backend's own stream)
        self.paced = True  # moves to host arenas go through copy_out (the copy pacer's path)
        self.fail_paced = None  # an error the next paced jobs report (the bytes are not copied then)
        self.paced_jobs = []
        self.own_streams = False
        self._n_streams = 0
        self.stage_sizes = []  # slots of every staging store handed out (one per gathered chunk)
        #: a process whose incoming transfers never end (a node seen on hardware): its NIC reads stay in flight, their
        #: bytes not copied, until ``end_hung`` (then they end as if they had been slow)
        self.hang_reads = False
        self.hung = {}  # event -> the copy its read makes when it ends
        self.nic_data = set()  # NIC data transfers not seen ended yet (World.word_log)
        self._epoch_io = None

    # layout / registration
    def bind_thread(self):
        pass

    def fingerprint(self):
        return "fake-v1" if self.pb == PAGE_BYTES else f"fake-v1-{self.pb[FA]}-{self.pb[WIN]}"

    def groups_desc(self):
        return [{"lg": WIN, "window": WINDOW, "page_bytes": self.pb[WIN], "num_slots": self.k.num_slots[WIN],
                 "tpb": TPB},
                {"lg": FA, "window": None, "page_bytes": self.pb[FA], "num_slots": self.k.num_slots[FA],
                 "tpb": TPB}]

    def kv_logical(self):
        """The whole block's page bytes (a TP member's pages hold a head slice of them)."""
        return dict(PAGE_BYTES)

    def capacity_bytes(self):
        return {lg: n * self.pb[lg] for lg, n in self.k.num_slots.items()}

    def kv_buffers(self):
        """The pools' buffers (gather.py): pool p of a layer group is one buffer of this rank's words."""
        return {lg: [[((lg, p), 8 * self.k.words)] for p in range(POOLS[lg])] for lg in (FA, WIN)}

    def stage_store(self, pools, n):
        """A staging store of n[lg] slots of `pools[lg]` bytes per pool (made once, grown when too small)."""
        key = ("stage", self.k.name)
        words = {lg: int(p[0]) // 8 for lg, p in pools.items()}
        have = self.world.mem.get(key)
        if (have is None or any(lg not in have or have[lg][0].shape[0] < int(n[lg])
                                or have[lg][0].shape[1] != words[lg] for lg in n)):
            w = set(words.values())
            assert len(w) == 1, words
            self.world.add(key, {lg: max(int(c), 1) for lg, c in n.items()}, w.pop())
        self.stage_sizes.append(sum(int(c) for c in n.values()))
        return key

    def gather(self, dst_store, dst, stage, src, templates, stream=None):
        """The conversion plan of every layer group: staging slots (per member) -> whole pages."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.blocks import apply

        self.stream_log.append(("gather", stream))
        for lg, t in templates.items():
            smem = self.world.mem[stage][lg]
            dmem = self.world.mem[dst_store][lg]
            src_mem = {(m, p): smem[p].view(np.uint8) for m in src[lg] for p in range(POOLS[lg])}
            dst_mem = {(0, p): dmem[p].view(np.uint8) for p in range(POOLS[lg])}
            apply(t, src_mem, {m: np.asarray(v, np.int64) for m, v in src[lg].items()}, dst_mem,
                  np.asarray(dst[lg], np.int64))
            self.world.gathers += 1

    def export_pools(self):
        return {"gpu": self.k.name}

    def arena_desc(self):
        if not self.has_arena:
            return None
        desc = {"size": 1, "blob": self.k.name.encode(), "base": 0,
                "num_slots": {str(k): v for k, v in self.arena_slots.items()}}
        if self.arena_chunk:
            desc["unified"] = {"chunk": self.arena_chunk}
        return desc

    # NIC: one-sided transfers between this rank's memory and a peer's arena, complete after `delay` polls
    def nic_desc(self):
        return ({"meta": self.k.name.encode(), "devices": "fake", "pools": {"gpu": self.k.name},
                 **({"vram": True} if self.vram_nic else {})}
                if self.nic else None)

    def nic_transfer(self, op, local_store, local_slots, arena, remote_slots, stripe=None):
        assert self.nic, "NIC transfer without a NIC agent"
        assert arena.get("nic"), "NIC transfer to an arena without a NIC registration"
        if bytes(arena["nic"]) == self.k.name.encode():  # (NIXL loadRemoteMD: remote agent name same as local agent)
            self.world.nic_self += 1
            raise RuntimeError("NIXL_ERR_INVALID_PARAM: a NIC transfer to this process's own agent")
        if stripe:  # (only the rank's NIC warm-up forces a stripe: its reads are counted apart)
            self.world.nic_bytes["warm_" + op] += sum(int(np.asarray(v).size) * self.pb[lg]
                                                      for lg, v in local_slots.items())
            return self.record()
        if arena.get("vram"):
            remote = ("gpu", arena["vram"]["gpu"])
            self.world.nic_bytes["gpu_" + op] += sum(int(np.asarray(v).size) * self.pb[lg]
                                                     for lg, v in local_slots.items())
        elif arena.get("blob") is None:  # (a host daemon's arena: by its owner)
            remote = ("host", arena["owner"])
        else:
            remote = ("host", arena["blob"].decode() if isinstance(arena["blob"], bytes) else arena["blob"])
        def run():
            for lg, ls in local_slots.items():
                ls, rs = np.asarray(ls), np.asarray(remote_slots[lg])
                assert ls.size == rs.size
                for p in range(POOLS[lg]):
                    if op == "read":
                        self.world.mem[local_store][lg][p][ls] = self.world.mem[remote][lg][p][rs]
                    else:
                        self.world.mem[remote][lg][p][rs] = self.world.mem[local_store][lg][p][ls]
                self.world.nic_bytes[op] += int(ls.size) * self.pb[lg]

        e = self.record()
        if self.hang_reads and op == "read":
            self.hung[e] = run
        else:
            run()
        self.nic_data.add(e)
        return e

    def end_hung(self):
        """The hung reads end (their bytes arrive now)."""
        for run in self.hung.values():
            run()
        self.hung.clear()

    def scratch_store(self, n_fa):
        key = ("scratch", self.k.name)
        if key not in self.world.mem or len(self.world.mem[key][FA][0]) < int(n_fa):
            self.world.add(key, {FA: max(1, int(n_fa)), WIN: 1}, self.k.words)
        return key

    def nic_state(self, h):
        if not self.done(h):
            return "PROC"
        if h in self.nic_data:
            self.nic_data.discard(h)
            self.world.word_log.append(("nic_done", self.k.name))
        return "DONE"

    def epoch_io(self):
        """The export epoch's word and word reads of this fake process (exportepoch.py)."""
        if self._epoch_io is None:
            self._epoch_io = FakeWordIO(self)
        return self._epoch_io

    def forget_import(self, key):
        """(nothing is mapped here: the closer records the key in ``closed_imports``)"""
        if key not in self.imports:
            return None
        self.imports.discard(key)
        return lambda: self.closed_imports.append(key)

    def page_bytes(self, lg):
        return self.pb[lg]

    # stores
    def gpu_store(self):
        return ("gpu", self.k.name)

    def peer_store(self, export, name):
        self.imports.add(("gpu", name))
        return ("gpu", export["gpu"])

    def arena_store(self, arena, own):
        if arena.get("blob") is None:
            raise RuntimeError(f"arena {arena.get('idx')} has no fabric export (a host daemon's: NIC only)")
        if not own:
            self.imports.add(("arena", int(arena["idx"])))
        return ("host", arena["blob"].decode() if isinstance(arena["blob"], bytes) else arena["blob"])

    def free_bytes(self):
        return self.k.free_bytes()

    def room_bytes(self):
        """(no resume floor here: the free bytes)"""
        return self.k.free_bytes()

    # copies and events
    def copy(self, dst_store, dst, src_store, src, stream=None):
        self.stream_log.append(("copy", stream))
        for store in (dst_store, src_store):
            # copy engines touching another node's host of a generation node (fabric through its GPUs)
            if store[0] == "host" and store[1].startswith("gen-") and store[1].split("-")[1] != self.node:
                self.world.fabric_gen_host += 1
        for lg in dst:
            d, s = np.asarray(dst[lg]), np.asarray(src[lg])
            assert d.size == s.size
            for p in range(POOLS[lg]):
                self.world.mem[dst_store][lg][p][d] = self.world.mem[src_store][lg][p][s]
            self.world.copies += 1

    def copy_out(self, parts):
        """The copy pacer's path: the moves' copies as one job that completes like an event."""
        if not self.paced:
            for p in parts:
                self.copy(*p)
            return self.record()
        if self.fail_paced is None:
            for p in parts:
                self.copy(*p)
        self.stream_log.append(("paced", None))
        job = FakeJob(self.delay, self.fail_paced)
        self.paced_jobs.append(job)
        return job

    def exec_copy(self, dst_store, dst, src_store, src):
        self.copy(dst_store, dst, src_store, src)

    def record(self, stream=None):
        self.stream_log.append(("record", stream))
        e = next(self.evid)
        self.events[e] = self.delay
        return e

    def exec_event(self):
        return self.record()

    def peek(self, e):
        """Whether ``e`` is done, without the poll ``done`` counts (a report's read; on hardware a query)."""
        if e is None:
            return True
        if e in self.hung:
            return False
        if isinstance(e, FakeJob):
            return e.left <= 0
        return self.events.get(e, 0) <= 0

    def done(self, e):
        if e is None:
            return True
        if not isinstance(e, FakeJob) and e in self.hung:
            return False
        if isinstance(e, FakeJob):
            return e.poll()
        left = self.events.get(e, 0)
        if left <= 0:
            return True
        self.events[e] = left - 1
        return False

    def sync(self, e):
        if isinstance(e, FakeJob):
            e.left = 0
            return
        self.events[e] = 0

    def wait_event(self, e):
        pass

    def wait_on(self, stream, e):
        self.stream_log.append(("wait", stream))

    def exec_stream(self):
        return "exec"

    def destroy(self, e):
        if isinstance(e, FakeJob):
            return
        self.events.pop(e, None)

    # caches
    def cache_slots(self, cache, lg, n):
        if cache.detached:
            # (a read that raced the index-slot swap)
            raise RuntimeError("nanobind::detail::ndarray_export(): could not import ndarray: ValueError: negative "
                               "dimensions are not allowed")
        lst = cache.fa if lg == FA else cache.win
        out = np.full(n, -1, np.int64)
        m = min(n, len(lst))
        out[:m] = lst[:m]
        return out

    def receive_alloc(self, scope, tokens, end, rewind, match_end=None):
        k = self.k
        rs = _Rs()
        if self.own_streams:  # (as KvcmBackend with TRTLLM_ATRIUM_LAND_STREAMS: a stream per landing)
            self._n_streams += 1
            rs.stream = f"land{self._n_streams}"
        c = k.new_cache(tokens, end if match_end is None else match_end)
        rs.cache = c
        rs.local = len(c.fa) * TPB
        q = end // TPB
        hist = max(rs.local, end - rewind)
        c.history = hist
        first_w = max(len(c.fa), k.live_first(hist))
        lb = len(c.fa)
        while len(c.fa) < q:
            j = len(c.fa)
            c.fa.append(k._alloc(FA))
            c.win.append(k._alloc(WIN) if j >= first_w else -1)
        rs.slots = {FA: np.asarray(c.fa[lb:q], np.int64), WIN: np.asarray(c.win[first_w:q], np.int64)}
        rs.first_block = {FA: lb, WIN: first_w}
        return rs

    def receive_publish(self, rs, ev, slice_blocks):
        c = rs.cache
        q = len(c.fa)
        # stale window pages stay held by the receive cache (committed before history passes them)
        for j in range(c.committed, q):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                key = self.k.bkey(c.tokens, j)
                if (lg, key) in self.k.tree and self.k.tree[(lg, key)] != s:
                    t = self.k.tree[(lg, key)]
                    self.k._hold(lg, t)
                    self.k._unhold(lg, s)
                    lst[j] = t
                else:
                    self.k.tree[(lg, key)] = s
                    self.k.pages[(lg, s)].key = key
        c.committed = q
        # worst case of KVCM v2: the commit advances the history and unlocks the window pages before the live window
        # (they stay in the tree, droppable): the receive cache no longer holds the rewind tail
        c.history = max(c.history, q * TPB)
        self.k._unlock_stale(c)

    def receive_slots(self, rs, lg, n):
        return self.cache_slots(rs.cache, lg, n)

    def receive_close(self, rs):
        self.k.close(rs.cache)

    def borrow_window(self, n, stream=None):
        return self.borrow_pages(WIN, n, stream)  # (None when the pool has no n pages, as the backend's)

    def release_window(self, tags):
        for t in tags:
            lg, s = self.k.external.pop(t)
            self.k._unhold(lg, s)

    def borrow_pages(self, lg, n, stream=None):
        slots = []
        try:
            for _ in range(n):
                slots.append(self.k._alloc(lg))
        except MemoryError:
            for s in slots:
                self.k._unhold(lg, s)
            return None
        tags = [next(self.k.tags) for _ in slots]
        for t, s in zip(tags, slots):
            self.k.external[t] = (lg, s)
        return tags, np.asarray(slots, np.int64)

    def release_pages(self, tags):
        self.release_window(tags)

    def hold(self, cache, k, fa=None):
        kv = self.k
        if fa is None:
            fa = self.cache_slots(cache, FA, k)
        # (the slots read before take_over returned are the cache's; -1 in the cache: a page its engine released
        # already, prefix streaming, whose ordinal the caller passes with the slot its report named)
        assert all(int(a) == int(b) for a, b in zip(fa, cache.fa[:k]) if b >= 0) and len(fa) == len(cache.fa[:k]), \
            "the slots read before take_over returned are the cache's"
        for j, s in enumerate(cache.win):
            if s >= 0:
                kv._unhold(WIN, s)
                cache.win[j] = -1
        for j in range(k, len(cache.fa)):
            if cache.fa[j] >= 0:
                kv._unhold(FA, cache.fa[j])
                cache.fa[j] = -1
        return _HoldH(cache, np.asarray(fa, np.int64))

    def last_use(self, cache):
        self.stream_log.append(("last_use", "hold"))
        return True

    def hold_release(self, h, a, b):
        for j in range(a, b):
            s = h.cache.fa[j]
            assert s >= 0, f"double release of ordinal {j}"
            self.k._unhold(FA, s)
            h.cache.fa[j] = -1

    def hold_close(self, h):
        self.k.close(h.cache)

    def close_cache(self, cache):
        self.k.close(cache)

    # checksums
    def checksum(self, store, lg, slots):
        mem = self.world.mem[store][lg]
        out = []
        for s in np.asarray(slots).tolist():
            h = hashlib.blake2b(b"".join(p[s].tobytes() for p in mem), digest_size=8).digest()
            out.append(int.from_bytes(h, "little"))
        return np.asarray(out, np.uint64)
