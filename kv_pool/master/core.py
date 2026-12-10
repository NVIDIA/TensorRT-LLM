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
"""The master: where every block is, and every decision to move, copy, push out or drop one.

The master never touches block bytes. Its calls return transfer tasks; a mover carries them out and reports
`done`. One thread owns a Master.

Copies of a block:
- The primary copy is the block's home. A block nobody pins has only this copy.
- A rank that pins a block whose primary is on another GPU, or is still on its way, holds an extra copy on its own
  GPU. Extra copies end when their last lease is released.
- While a transfer is in flight its source slot and its destination slot are protected: a slot is handed out again
  only after every transfer that touches it has finished.
"""

import heapq
from dataclasses import dataclass, field

import numpy as np

GPU, HOST = 0, 1
MOVE, COPY, PUSH = "move", "copy", "push"

# slot states (non-negative values are block ids)
FREE, RESERVED, DETACHED = -1, -2, -3
# block flags
ARRIVING, HAS_EXTRA = 1, 2


@dataclass
class Task:
    """Move the bytes of some blocks from slots of one arena to slots of another."""

    tid: int
    kind: str
    executor: (
        int  # rank that carries it out: the destination for move and copy, the source for push
    )
    src_arena: int
    dst_arena: int
    ids: np.ndarray
    src_slots: np.ndarray
    dst_slots: np.ndarray


@dataclass
class Grant:
    """The answer to acquire."""

    lease: int
    n: int  # leading blocks granted
    slots: np.ndarray  # GPU slot per granted block
    wait: (
        np.ndarray
    )  # per granted block: 0 if its bytes are in place, else the task that brings them
    tasks: list = field(default_factory=list)  # new tasks for the calling rank
    short: int = 0  # blocks that exist but were not granted because the GPU had no free slot


class Arena:
    def __init__(self, aid, kind, node, rank, nslots, low, high):
        self.aid, self.kind, self.node, self.rank, self.nslots = aid, kind, node, rank, nslots
        self.block = np.full(nslots, FREE, np.int64)  # what each slot holds
        self.inflight = np.zeros(nslots, np.int32)  # transfers reading or writing each slot
        self.stack = np.arange(nslots - 1, -1, -1, dtype=np.int64)  # free slots, top at `top - 1`
        self.top = nslots
        self.low = int(low * nslots)
        self.high = int(high * nslots)
        self.heap = []  # (last use, seq, ids): blocks that became unpinned here, oldest first
        self.pushing = 0  # slots that in-flight pushes will free

    @property
    def free(self):
        return self.top

    def take(self, n):
        n = min(n, self.top)
        out = self.stack[self.top - n : self.top][::-1].copy()
        self.top -= n
        return out

    def give(self, slots):
        """Free slots. A slot that a transfer still touches is detached and freed when that transfer ends."""
        slots = np.asarray(slots, np.int64)
        if not slots.size:
            return
        busy = self.inflight[slots] > 0
        self.block[slots[busy]] = DETACHED
        idle = slots[~busy]
        self.block[idle] = FREE
        self.stack[self.top : self.top + idle.size] = idle
        self.top += idle.size

    def settle(self, slots):
        """A transfer that touched these slots has ended."""
        self.inflight[slots] -= 1
        done = slots[(self.inflight[slots] == 0) & (self.block[slots] == DETACHED)]
        if done.size:
            self.block[done] = FREE
            self.stack[self.top : self.top + done.size] = done
            self.top += done.size


class Lease:
    def __init__(self, lid, rank, arena):
        self.lid, self.rank, self.arena = lid, rank, arena
        self.ids = []  # arrays of block ids pinned through this lease
        self.private = []  # arrays of slots reserved by this lease and not (or no longer) published


class Master:
    def __init__(self, cap_blocks=1 << 16):
        self.key2id = {}
        self.keys = []
        self.n = 0
        self._alloc(cap_blocks)
        self.extra = {}  # block id -> {arena id: [slot, leases, task or 0]}
        self.arenas = []
        self.rank_arena = {}
        self.leases = {}
        self.tasks = {}
        self.next_lid = 1
        self.next_tid = 1
        self.seq = 0
        self.host_heap = []  # (last use, seq, arena, ids)
        self.stats = dict(
            moved=0,
            copied=0,
            pushed=0,
            evicted=0,
            dropped_from_gpu=0,
            short=0,
            reserve_short=0,
            revived=0,
        )

    # ------------------------------------------------------------------ tables
    def _alloc(self, cap):
        old = getattr(self, "p_arena", None)

        def grow(name, dtype, fill):
            new = np.full(cap, fill, dtype)
            if old is not None:
                prev = getattr(self, name)
                new[: prev.size] = prev
            setattr(self, name, new)

        grow("p_slot", np.int64, -1)
        grow("refs", np.int32, 0)  # leases that pin the primary copy
        grow("flags", np.int8, 0)
        grow("last", np.float64, 0.0)
        grow("depth", np.int32, 0)
        # while the primary is on its way (flag ARRIVING): the task that brings it and the slot that still holds the
        # bytes
        grow("a_tid", np.int64, 0)
        grow("a_arena", np.int32, -1)
        grow("a_slot", np.int64, -1)
        grow("p_arena", np.int32, -1)  # -1: the block does not exist

    def _new_ids(self, k):
        if self.n + k > self.p_arena.size:
            self._alloc(max(2 * self.p_arena.size, self.n + k))
        out = np.arange(self.n, self.n + k, dtype=np.int64)
        self.n += k
        return out

    def add_arena(self, kind, node, rank=None, nslots=0, low=0.0, high=0.0):
        """Register memory: the GPU KV memory a rank lends, or the host memory of a node. Returns the arena id."""
        a = Arena(len(self.arenas), kind, node, rank, nslots, low, high)
        self.arenas.append(a)
        if kind == GPU:
            self.rank_arena[rank] = a.aid
        return a.aid

    def _ids(self, keys):
        """Block ids of the leading keys that exist."""
        out = []
        get = self.key2id.get
        for k in keys:
            i = get(k)
            if i is None:
                break
            out.append(i)
        return np.asarray(out, np.int64)

    def _task(self, kind, executor, src, dst, ids, s_slots, d_slots):
        t = Task(self.next_tid, kind, executor, src, dst, ids, s_slots, d_slots)
        self.next_tid += 1
        self.tasks[t.tid] = t
        self.arenas[src].inflight[s_slots] += 1
        self.arenas[dst].inflight[d_slots] += 1
        return t

    def _readable(self, i):
        """A slot that holds the bytes of block i right now."""
        if self.flags[i] & ARRIVING:
            return int(self.a_arena[i]), int(self.a_slot[i])
        return int(self.p_arena[i]), int(self.p_slot[i])

    # ------------------------------------------------------------------- calls
    def lookup(self, keys):
        return int(self._ids(keys).size)

    def acquire(self, rank, keys, now):
        """Pin the leading blocks that exist on the GPU of `rank`. Blocks that are elsewhere get a task."""
        aid = self.rank_arena[rank]
        arena = self.arenas[aid]
        ids = self._ids(keys)
        lease = Lease(self.next_lid, rank, aid)
        self.next_lid += 1
        self.leases[lease.lid] = lease
        n = ids.size
        slots = np.empty(n, np.int64)
        wait = np.zeros(n, np.int64)
        tasks = []
        if not n:
            return Grant(lease.lid, 0, slots, wait)
        fl = self.flags[ids]
        pa = self.p_arena[ids]
        simple = fl == 0
        here = simple & (pa == aid)
        away = simple & (pa != aid) & (self.refs[ids] == 0)
        slow = ~(here | away)
        granted = np.ones(n, bool)
        # 1. the primary is on this GPU and at rest: pin it in place
        self.refs[ids[here]] += 1
        slots[here] = self.p_slot[ids[here]]
        # 2. unpinned somewhere else: move the primary here
        idx = np.flatnonzero(away)
        if idx.size:
            dst = arena.take(idx.size)
            if dst.size < idx.size:
                granted[idx[dst.size :]] = False
                idx = idx[: dst.size]
            mids = ids[idx]
            src_a = self.p_arena[mids].copy()
            src_s = self.p_slot[mids].copy()
            for a in np.unique(src_a):
                m = src_a == a
                t = self._task(MOVE, rank, int(a), aid, mids[m], src_s[m], dst[m])
                self.arenas[a].block[src_s[m]] = DETACHED
                self.a_tid[mids[m]] = t.tid
                self.a_arena[mids[m]] = a
                self.a_slot[mids[m]] = src_s[m]
                wait[idx[m]] = t.tid
                tasks.append(t)
            arena.block[dst] = mids
            self.p_arena[mids] = aid
            self.p_slot[mids] = dst
            self.refs[mids] = 1
            self.flags[mids] |= ARRIVING
            slots[idx] = dst
            self.stats["moved"] += int(idx.size)
        # 3. everything else, one block at a time: pinned elsewhere, on its way, or with extra copies
        copies = {}
        for j in np.flatnonzero(slow).tolist():
            i = int(ids[j])
            ex = self.extra.get(i)
            if self.p_arena[i] == aid:
                self.refs[i] += 1
                slots[j] = self.p_slot[i]
                wait[j] = self.a_tid[i] if self.flags[i] & ARRIVING else 0
                continue
            if ex is not None and aid in ex:
                ex[aid][1] += 1
                slots[j] = ex[aid][0]
                wait[j] = ex[aid][2]
                continue
            sa, ss = self._readable(i)
            if sa == aid:
                # the bytes are still in a slot of this GPU that a push or move is leaving: keep using it
                arena.block[ss] = i
                self.extra.setdefault(i, {})[aid] = [ss, 1, 0]
                self.flags[i] |= HAS_EXTRA
                slots[j] = ss
                self.stats["revived"] += 1
                continue
            d = arena.take(1)
            if not d.size:
                granted[j] = False
                continue
            d = int(d[0])
            arena.block[d] = i
            self.extra.setdefault(i, {})[aid] = [d, 1, -1]
            self.flags[i] |= HAS_EXTRA
            slots[j] = d
            copies.setdefault(sa, []).append((j, i, ss, d))
        for sa, lst in copies.items():
            js, cids, ss, ds = (np.asarray(x, np.int64) for x in zip(*lst))
            t = self._task(COPY, rank, sa, aid, cids, ss, ds)
            for i in cids.tolist():
                self.extra[i][aid][2] = t.tid
            wait[js] = t.tid
            tasks.append(t)
            self.stats["copied"] += int(cids.size)
        # A chain is usable only up to its first missing block. Blocks behind the cut that were already taken are
        # unpinned again; a move that was started for them still completes and leaves them at rest on this GPU.
        short = 0
        if not granted.all():
            cut = int(np.flatnonzero(~granted)[0])
            short = n - cut
            self._unpin(lease, ids[cut:][granted[cut:]], now)
            ids, slots, wait, n = ids[:cut], slots[:cut], wait[:cut], cut
            self.stats["short"] += short
        lease.ids.append(ids)
        return Grant(lease.lid, n, slots, wait, tasks, short)

    def reserve(self, lid, count):
        """Free slots on the lease's GPU, private to the lease until published."""
        lease = self.leases[lid]
        arena = self.arenas[lease.arena]
        s = arena.take(count)
        arena.block[s] = RESERVED
        lease.private.append(s)
        if s.size < count:
            self.stats["reserve_short"] += 1
        return s

    def publish(self, lid, keys, slots, depths, now):
        """The bytes of these blocks are in `slots`, which the lease reserved. They become pool blocks.

        `depths` is the position of each block in its chain: one number for the first block, or one per block.
        """
        lease = self.leases[lid]
        if np.isscalar(depths):
            depths = int(depths) + np.arange(len(keys), dtype=np.int64)
        aid = lease.arena
        arena = self.arenas[aid]
        slots = np.asarray(slots, np.int64)
        new_j, pinned = [], []
        for j, k in enumerate(keys):
            i = self.key2id.get(k)
            if i is None:
                new_j.append(j)
                continue
            # the block already exists: this slot becomes one more copy, unless this GPU already has one
            ex = self.extra.get(i)
            if self.p_arena[i] == aid or (ex is not None and aid in ex):
                continue  # stays a private slot of the lease
            arena.block[slots[j]] = i
            self.extra.setdefault(i, {})[aid] = [int(slots[j]), 1, 0]
            self.flags[i] |= HAS_EXTRA
            pinned.append((j, i))
        if new_j:
            nj = np.asarray(new_j, np.int64)
            ids = self._new_ids(nj.size)
            for j, i in zip(new_j, ids.tolist()):
                self.key2id[keys[j]] = i
                self.keys.append(keys[j])
            self.p_arena[ids] = aid
            self.p_slot[ids] = slots[nj]
            self.refs[ids] = 1
            self.flags[ids] = 0
            self.last[ids] = now
            self.depth[ids] = depths[nj]
            arena.block[slots[nj]] = ids
            lease.ids.append(ids)
            pinned_slots = set(slots[nj].tolist())
        else:
            pinned_slots = set()
        if pinned:
            lease.ids.append(np.asarray([i for _, i in pinned], np.int64))
            pinned_slots.update(int(slots[j]) for j, _ in pinned)
        if pinned_slots:
            lease.private = [p[~np.isin(p, list(pinned_slots))] for p in lease.private]

    def adopt(self, dst_lid, src_lid, keys, slots, now):
        """Hand-over.

        The bytes of these blocks were copied from the GPU of lease `src_lid` into `slots`, which lease `dst_lid`
        reserved. A block that only the source lease pins changes its home to the new slot. Its old slot stays with the
        source lease as a private slot until that lease is released.
        """
        dst, src = self.leases[dst_lid], self.leases.get(src_lid)
        slots = np.asarray(slots, np.int64)
        if src is None:
            # the source was released first: its blocks are at rest on its GPU, and these slots are extra copies
            self.publish(dst_lid, keys, slots, 0, now)
            return
        get = self.key2id.get
        ids = np.fromiter((get(k, -1) for k in keys), np.int64, len(keys))
        fast = ids >= 0
        kid = ids[fast]
        fast[fast] = (
            (self.flags[kid] == 0) & (self.p_arena[kid] == src.arena) & (self.refs[kid] == 1)
        )
        f = ids[fast]
        if f.size:
            held = np.concatenate(src.ids) if src.ids else np.empty(0, np.int64)
            mine = np.isin(f, held)
            if not mine.all():
                fast[np.flatnonzero(fast)[~mine]] = False
                f = ids[fast]
        if f.size:
            old = self.p_slot[f].copy()
            self.arenas[src.arena].block[old] = RESERVED
            src.private.append(old)
            src.ids = [a[~np.isin(a, f)] for a in src.ids]
            new = slots[fast]
            self.arenas[dst.arena].block[new] = f
            self.p_arena[f] = dst.arena
            self.p_slot[f] = new
            dst.ids.append(f)
            dst.private = [p[~np.isin(p, new)] for p in dst.private]
        rest = np.flatnonzero(~fast)
        if rest.size:
            self.publish(dst_lid, [keys[j] for j in rest.tolist()], slots[rest], rest, now)

    def release(self, lid, now):
        """The request is done on this rank. Its blocks stay where they are if this is their only copy."""
        lease = self.leases.pop(lid)
        arena = self.arenas[lease.arena]
        for ids in lease.ids:
            self._unpin(lease, ids, now)
        for p in lease.private:
            arena.give(p)

    def _unpin(self, lease, ids, now):
        if not ids.size:
            return
        aid = lease.arena
        arena = self.arenas[aid]
        fast = (self.flags[ids] == 0) & (self.p_arena[ids] == aid)
        f = ids[fast]
        self.refs[f] -= 1
        rest = f[self.refs[f] == 0]
        if rest.size:
            self.last[rest] = now
            self._resident(arena, rest, now)
        for i in ids[~fast].tolist():
            ex = self.extra.get(i)
            if self.p_arena[i] == aid:
                self.refs[i] -= 1
                if self.refs[i] > 0:
                    continue
                if ex:
                    # others hold copies: this one goes, and one of theirs becomes the primary
                    old = int(self.p_slot[i])
                    self.flags[i] &= ~ARRIVING
                    na, (ns, nrefs, ntid) = next(iter(ex.items()))
                    del ex[na]
                    self.p_arena[i], self.p_slot[i], self.refs[i] = na, ns, nrefs
                    if ntid:
                        t = self.tasks[ntid]
                        k = int(np.flatnonzero(t.ids == i)[0])
                        self.flags[i] |= ARRIVING
                        self.a_tid[i], self.a_arena[i], self.a_slot[i] = (
                            ntid,
                            t.src_arena,
                            int(t.src_slots[k]),
                        )
                    if not ex:
                        del self.extra[i]
                        self.flags[i] &= ~HAS_EXTRA
                    arena.give([old])
                else:
                    self.last[i] = now
                    if not (self.flags[i] & ARRIVING):
                        self._resident(arena, np.asarray([i], np.int64), now)
                continue
            rec = ex[aid]
            rec[1] -= 1
            if rec[1] > 0:
                continue
            del ex[aid]
            if not ex:
                del self.extra[i]
                self.flags[i] &= ~HAS_EXTRA
            arena.give([rec[0]])
            if self.refs[i] == 0 and i not in self.extra:
                # nobody pins the block any more: it was just used, so it is young again where it lives
                self.last[i] = now
                if not (self.flags[i] & ARRIVING):
                    self._resident(
                        self.arenas[int(self.p_arena[i])], np.asarray([i], np.int64), now
                    )

    def _resident(self, arena, ids, last):
        """These blocks are now at rest in `arena`, unpinned: candidates for pushing out or dropping."""
        self.seq += 1
        order = ids[np.argsort(-self.depth[ids], kind="stable")]  # the end of a chain goes first
        if arena.kind == GPU:
            heapq.heappush(arena.heap, (last, self.seq, order))
        else:
            heapq.heappush(self.host_heap, (last, self.seq, arena.aid, order))

    def done(self, tid, now):
        """A mover finished a task."""
        t = self.tasks.pop(tid)
        src, dst = self.arenas[t.src_arena], self.arenas[t.dst_arena]
        src.settle(t.src_slots)
        dst.settle(t.dst_slots)
        ids = t.ids
        if t.kind == PUSH:
            src.pushing -= int(ids.size)
        # primaries that this task brought are now in their slot
        prim = ((self.flags[ids] & ARRIVING) != 0) & (self.a_tid[ids] == tid)
        landed = ids[prim]
        self.flags[landed] &= ~ARRIVING
        for i in ids[~prim].tolist():
            ex = self.extra.get(i)
            if ex is not None and t.dst_arena in ex and ex[t.dst_arena][2] == tid:
                ex[t.dst_arena][2] = 0
        if t.kind == PUSH:
            self.stats["pushed"] += int(ids.size)
        # the ones nobody pins are now at rest there
        if landed.size:
            landed = landed[(self.refs[landed] == 0) & (self.flags[landed] == 0)]
            for v in np.unique(self.last[landed]):
                self._resident(dst, landed[self.last[landed] == v], float(v))

    # ------------------------------------------------------------- making room
    def _pop_valid(self, heap, aid_of):
        """Next batch of blocks that are still at rest where the heap entry says. Returns (last, arena, ids)."""
        while heap:
            entry = heapq.heappop(heap)
            last, ids = entry[0], entry[-1]
            aid = aid_of(entry)
            ok = (
                (self.p_arena[ids] == aid)
                & (self.refs[ids] == 0)
                & (self.flags[ids] == 0)
                & (self.last[ids] == last)
            )
            ids = ids[ok]
            if ids.size:
                return last, aid, ids
        return None

    def _drop(self, ids):
        """Forget blocks that are at rest: free their slots and their keys."""
        for a in np.unique(self.p_arena[ids]):
            m = self.p_arena[ids] == a
            self.arenas[a].give(self.p_slot[ids[m]])
        for i in ids.tolist():
            del self.key2id[self.keys[i]]
            self.keys[i] = None
        self.p_arena[ids] = -1
        self.p_slot[ids] = -1

    def _host_slots(self, n, node, older_than):
        """Up to n free host slots, on `node` first. Drops host blocks last used before `older_than` if needed."""
        hosts = [a for a in self.arenas if a.kind == HOST]
        hosts.sort(key=lambda a: (a.node != node, -a.free))
        out = []
        need = n
        while need > 0:
            for a in hosts:
                if need <= 0:
                    break
                s = a.take(need)
                if s.size:
                    out.append((a.aid, s))
                    need -= s.size
            if need <= 0:
                break
            if not self.host_heap or self.host_heap[0][0] >= older_than:
                break
            got = self._pop_valid(self.host_heap, lambda e: e[2])
            if got is None:
                break
            last, aid, ids = got
            if ids.size > need:
                self.seq += 1
                heapq.heappush(self.host_heap, (last, self.seq, aid, ids[need:]))
                ids = ids[:need]
            self._drop(ids)
            self.stats["evicted"] += int(ids.size)
            hosts.sort(key=lambda a: (a.node != node, -a.free))
        return out

    def plan(self, now):
        """Push tasks for every GPU that is below its low mark of free slots."""
        tasks = []
        for arena in self.arenas:
            if arena.kind != GPU or arena.free + arena.pushing >= arena.low:
                continue
            want = arena.high - arena.free - arena.pushing
            while want > 0:
                got = self._pop_valid(arena.heap, lambda e: arena.aid)
                if got is None:
                    break
                last, _, ids = got
                if ids.size > want:
                    self.seq += 1
                    heapq.heappush(arena.heap, (last, self.seq, ids[want:]))
                    ids = ids[:want]
                room = self._host_slots(ids.size, arena.node, last)
                off = 0
                for haid, hs in room:
                    part = ids[off : off + hs.size]
                    off += hs.size
                    gs = self.p_slot[part].copy()
                    t = self._task(PUSH, arena.rank, arena.aid, haid, part, gs, hs)
                    arena.block[gs] = DETACHED
                    self.a_tid[part] = t.tid
                    self.a_arena[part] = arena.aid
                    self.a_slot[part] = gs
                    self.arenas[haid].block[hs] = part
                    self.p_arena[part] = haid
                    self.p_slot[part] = hs
                    self.flags[part] |= ARRIVING
                    arena.pushing += int(part.size)
                    tasks.append(t)
                if off < ids.size:
                    # host memory is full of younger blocks: these are the oldest in the pool, drop them
                    rest = ids[off:]
                    self._drop(rest)
                    self.stats["dropped_from_gpu"] += int(rest.size)
                want -= ids.size
        return tasks
