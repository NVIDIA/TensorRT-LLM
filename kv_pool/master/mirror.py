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
"""The master for ranks whose page manager picks the GPU slots: where the home of every block is.

A block's **home** is the one place the pool reads it from: a GPU slot of a rank, or a slot in the host memory of a
rank. GPU slots are chosen by the rank and reported; host slots are handed out here.

What ranks tell the master:

- `have`: the rank holds these blocks in these GPU slots, pinned by a request, and their bytes are complete. That
  GPU becomes the home of each block. A host copy is freed. A rank that was the home before and keeps a chain that
  ends among these blocks gets a hint that the chain now lives elsewhere.
- `kept`: a request ended on the rank and its blocks stay there under a keeper. If the whole chain has its home
  elsewhere, the rank gets the same hint.
- `leaving`: the rank asks to close a keeper (it is short of free GPU slots, or it got a hint) and names the blocks
  that closing would free. Named blocks whose home is this GPU get a host slot and a push order; when host memory
  is full of younger blocks they are forgotten instead. When the pushes have ended (`pushed`), every named block
  that still has its home on this GPU is forgotten, and the rank gets the let-go for that ask.
- `gone`: the rank no longer holds these blocks on its GPU.
- `room`: how many slots the rank's GPU has, how many are free, and how many of them it lends ("spare": free for a
  whole window, above the rank's own marks). The rank is the authority on its slots; the master only books what it
  was told.
- `parked`: the rank filled a keeper of its own with the blocks of a park order (or failed to).

What a rank asks for:

- `acquire`: for the leading blocks of a chain that have a home outside the asking rank's GPU, where each one is.
  The answer is a read lease. Until `read_done`, nothing the lease points at is given to anybody else: a let-go
  that would free a block a lease is reading waits for that lease, and a host slot under a lease is not handed
  out again.

A rank that moves blocks closes a keeper only on a let-go, and only if that frees no block outside the ones it
named. At the moment a let-go is sent, no lease reads a named block, and every named block has its home elsewhere
or is forgotten. So a reader never copies a slot that is being reused. Orders reach a rank in the order they were
sent.

**One pool.** Host memory as a whole keeps a margin of free slots (`balance`), so that a block leaving a GPU finds a
slot at once:

- Below the low mark the oldest blocks at rest in host memory are **parked**: a rank with spare GPU room gets a park
  order, allocates a keeper with fresh slots, copies the blocks from their host slots into it and reports. The host
  slots are marked in flight until that report. A block that is still where it was when the order was made then
  has its home in the keeper's slot and its host slot is free; a block that a request took meanwhile keeps its new
  home.
- A parked block is only ever read, taken by a request (`have`, from any rank, also the parking rank itself: it
  reads the block from the keeper's slot like from any other GPU), or dropped. It is never moved back to host
  memory: a rank that needs the room asks to let the keeper go and gets the let-go without a push. `gone` does not
  touch it: the rank's tree is not what holds it.
- When no rank has spare room, the oldest block at rest in the whole pool is dropped: the oldest parked keeper if it
  is older than every host block (its rank is told to drop it, asks, and the blocks are forgotten at the let-go),
  else the oldest host blocks.
- A keeper none of whose blocks is still parked is of no use, and its rank is told to drop it.
- A rank that did not carry out a park order (it refused, or the copy failed) gets the next order only after its
  next room report, and after a failed copy, an order it never answered or a second refusal in a row only after a
  pause that doubles each time (`PARK_RETRY_S`, at most `PARK_RETRY_MAX_S`). Such a rank is only paused: the
  master goes on counting its room, and `balance` drops nothing for a short while (U3: nothing is dropped
  while a slot is free somewhere).
- A rank that does not poll reports no room. Its report is stale after `ROOM_FRESH_S`: it gets no more orders,
  and an order it has not taken by then is given up.
- A block that leaves a GPU while host memory has no free slot for it waits for the slots that parks are about to
  free, at most `LEAVE_WAIT_S`: the ask stays open, and the rank keeps the block meanwhile. Only then, or when no
  park is on its way and no rank has spare room, it takes the slot of an older host block or is forgotten.
- The margin of host memory is kept only while a rank that lends room is attached. Without one, `balance` does
  nothing and host memory fills up as it did before the pool was one.

The master never touches bytes and one thread owns a Mirror.
"""

import heapq
from collections import OrderedDict

import numpy as np

from kv_pool.master.core import Arena

ON_GPU, ON_HOST = 0, 1
# orders to a rank: (HINT, end key, keeper id), (PUSH, push id, end key, keeper id, ask number, [(rank, positions,
# host slots)]), (LET_GO, end key, keeper id, ask number), (PARK, park id, keys, [(rank, host slots)]): the keys in
# the order of the host slots of all parts, (DROP, keeper id)
HINT, LET_GO, PUSH, CHAIN, PARK, DROP = "hint", "let_go", "push", "chain", "park", "drop"
# A park order moves at least and at most this many blocks: one keeper on the rank, one burst of copies.
PARK_MIN, PARK_MAX = 64, 4096
# A park order that was not reported after this long is given up: its blocks stay in host memory.
PARK_WAIT_S = 120.0
# A rank's room report counts for this long (a rank that polls reports at least once a second). A rank that stopped
# reporting gets no park orders, and an order it has not taken by then is given up.
ROOM_FRESH_S = 3.0
# A rank that did not carry out a park order gets the next one only after it has reported its room again. After a
# copy that failed, an order it never answered, or a second refusal in a row it also waits this long, and twice as
# long after each further failure in a row, up to PARK_RETRY_MAX_S: an order that cannot work is not repeated at
# the pace of the balance.
PARK_RETRY_S = 5.0
PARK_RETRY_MAX_S = 60.0
# For how long an ask to let blocks go waits for host slots that parks are about to free, before it takes the slots
# of older host blocks.
LEAVE_WAIT_S = 1.0
# How many requests the master remembers the chain of, for the generation rank that receives their blocks.
MAX_REFS = 2048
# For how long a generation rank's question for a chain waits for the context rank's report of it.
CHAIN_WAIT_S = 2.0


class _Rank:
    __slots__ = (
        "rank",
        "node",
        "ends",
        "orders",
        "held",
        "readers",
        "arena",
        "info",
        "total",
        "free",
        "cap",
        "lent",
        "parking",
        "room_at",
        "park_after",
        "pause_until",
        "fails",
        "lends",
        "pieces",
        "early",
    )

    def __init__(self, rank, node, host_slots, info, lends=True):
        self.rank, self.node, self.info = rank, node, info
        self.lends = bool(lends)  # the rank's role lends spare room (as far as the master was told)
        self.ends = {}  # last key of a chain this rank keeps -> keeper id
        self.orders = []  # orders ready to be sent to the rank
        # let-go answers (end key, keeper, ask, named blocks) that wait for a lease reading a named block
        self.held = []
        self.readers = 0  # leases that read from this rank's GPU (for the statistics)
        self.arena = (
            Arena(rank, ON_HOST, node, rank, int(host_slots), 0.0, 0.0) if host_slots else None
        )
        self.total = self.free = (
            0  # slots of the rank's GPU and how many are free, as last reported
        )
        self.cap = (
            0  # slots the rank lends in all: what it reported as spare plus what it had lent then
        )
        self.lent = 0  # how many of them the master has used: parked keepers it knows and park orders in flight
        self.parking = 0  # blocks of park orders in flight to this rank
        self.room_at = float("-inf")  # when the rank last reported its room
        self.park_after = float("-inf")  # no park order goes to the rank before this time
        # Until this time the rank is only paused after an order it did not carry out: its room still counts.
        self.pause_until = float("-inf")
        self.fails = 0  # rounds of orders in a row that the rank did not carry out
        self.pieces = {}  # keeper id -> _Piece: the parked keepers of this rank
        # Keepers the rank asked to let go while a park order to it was in flight -> the number of the next park
        # order at that moment (the ask can only concern an order made before it). In the order of the asks.
        self.early = {}


class _Piece:
    """What one park order put on a rank: a keeper of the rank and the blocks that landed in its slots."""

    __slots__ = ("rank", "kid", "ids", "slots", "n", "left", "leaving")

    def __init__(self, rank, kid, ids, slots, n):
        self.rank, self.kid, self.ids, self.slots = rank, kid, ids, slots
        self.n = n  # slots the keeper holds
        self.left = int(ids.size)  # blocks that are still parked in it
        self.leaving = False  # the rank was told to drop it, or asked to: it is not picked again


class Mirror:
    def __init__(
        self,
        cap_blocks=1 << 16,
        lease_s=60.0,
        gpu_room=True,
        host_free=(0.01, 0.02),
        park_min=PARK_MIN,
        park_max=PARK_MAX,
        park_s=PARK_WAIT_S,
        leave_wait_s=LEAVE_WAIT_S,
    ):
        """`gpu_room` false: nothing is parked and host memory keeps no margin (`balance` does nothing).

        `host_free`: the low and the high mark of free host slots, as shares of all host slots. `leave_wait_s`: for how
        long a block that leaves a GPU waits for a host slot that a park is about to free; 0: it never waits.
        """
        self.key2id = {}
        self.keys = []
        self.n = 0
        self.home = np.full(
            cap_blocks, -1, np.int32
        )  # rank whose GPU or host memory is the home; -1: forgotten
        self.kind = np.zeros(cap_blocks, np.int8)  # ON_GPU or ON_HOST
        self.slot = np.full(cap_blocks, -1, np.int64)
        self.last = np.zeros(cap_blocks, np.float64)
        self.depth = np.zeros(cap_blocks, np.int32)  # position in its chain
        self.ver = np.zeros(cap_blocks, np.int32)  # counts changes of the home
        self.reading = np.zeros(
            cap_blocks, np.int32
        )  # leases that read the block from a GPU slot right now
        self.sum = np.zeros(
            cap_blocks, np.uint64
        )  # check mode: checksum of the block's bytes, from its writer
        self.summed = np.zeros(cap_blocks, np.bool_)
        self.is_parked = np.zeros(cap_blocks, np.bool_)  # the home is a slot of a parked keeper
        self.ranks = {}
        self.leases = {}  # lease id -> (deadline, GPU ranks read from, [(rank, host slots)])
        self.pushes = {}  # push id -> dict
        self.parks = {}  # park id -> dict, oldest first
        self.next_lid = 1
        self.next_tid = 1
        self.next_pid = 1
        self.gpu_room = bool(gpu_room)
        self.host_low, self.host_high = float(host_free[0]), float(host_free[1])
        self.park_min, self.park_max, self.park_s = (
            max(1, int(park_min)),
            int(park_max),
            float(park_s),
        )
        self.filling = (
            False  # host memory was below its low mark and is not back at the high mark yet
        )
        self.parking = (
            0  # blocks of park orders in flight: their host slots become free when they land
        )
        self.leave_wait_s = float(leave_wait_s)
        # Asks to let blocks go that wait for free host slots: (rank, keeper id) -> (deadline, blocks that need a
        # host slot, (end key, ask number, keys, slots)), oldest first.
        self.waiting = OrderedDict()
        self.waiting_blocks = 0
        self._waiting_free = -1  # free host slots when the waiting asks were last looked at
        self._waiting_due = float("inf")  # the earliest deadline among them
        self.lenders = 0  # attached ranks whose role lends spare room
        # Parked keepers the master told their ranks to drop -> when (None until the next `balance`). Their slots
        # are spare room again soon, so nothing more is dropped for them; a rank that does not follow within
        # `park_s`, or does not poll, no longer counts.
        self.dropping = {}
        self.parked_now = 0  # blocks that are parked
        self.piece_of = {}  # parked block id -> its _Piece
        self.piece_heap = []  # (last use, seq, _Piece): parked keepers, oldest first
        self._arenas = []  # ranks with host memory
        self.seq = 0
        self.lease_s = float(lease_s)
        self.host_heap = []  # (last use, seq, ids deepest first): blocks at rest in host memory, oldest first
        self.refs = (
            OrderedDict()
        )  # request reference -> block id per position of its chain, as reported so far
        self.chain_waiters = {}  # request reference -> (rank that asked, blocks wanted, deadline)
        self.taken = {}  # request reference -> generation rank that reported the request's blocks as its own
        self.stats = dict(
            new=0,
            moved=0,
            let_go_orders=0,
            let_go_held=0,
            hints=0,
            forgotten=0,
            forgotten_at_let_go=0,
            no_slot=0,
            leases=0,
            leased_blocks=0,
            from_gpu=0,
            from_host=0,
            lease_expired=0,
            push_orders=0,
            pushed=0,
            push_failed=0,
            push_stale=0,
            push_void=0,
            dropped_no_room=0,
            host_evicted=0,
            host_freed_by_have=0,
            sum_same=0,
            sum_changed=0,
            checked=0,
            mismatch=0,
            checksum_omitted_blocks=0,
            chains=0,
            chains_unknown=0,
            late_reports=0,
            park_orders=0,
            parked=0,
            park_failed=0,
            park_stale=0,
            park_void=0,
            parked_taken=0,
            parked_dropped=0,
            drop_orders=0,
            leave_waits=0,
            leave_wait_late=0,
            evicted_with_room=0,
        )

    # ------------------------------------------------------------------ tables
    def _grow(self, k):
        if self.n + k > self.home.size:
            size = max(2 * self.home.size, self.n + k)
            for name, fill in (
                ("home", -1),
                ("kind", 0),
                ("slot", -1),
                ("last", 0),
                ("depth", 0),
                ("ver", 0),
                ("reading", 0),
                ("sum", 0),
                ("summed", False),
                ("is_parked", False),
            ):
                old = getattr(self, name)
                new = np.full(size, fill, old.dtype)
                new[: old.size] = old
                setattr(self, name, new)

    def add_rank(self, rank, node="", host_slots=0, info=None, lends=True):
        """`lends` false: the rank's role lends no spare room, whatever it reports."""
        r = self.ranks[rank] = _Rank(rank, node, host_slots, info, lends)
        self.lenders += int(r.lends)
        if r.arena is not None:
            self._arenas.append(r)

    def _ids(self, keys):
        get = self.key2id.get
        return np.fromiter((get(k, -1) for k in keys), np.int64, len(keys))

    def _forget(self, ids):
        for i in ids.tolist():
            k = self.keys[i]
            if k is not None:
                self.key2id.pop(k, None)
                self.keys[i] = None
        if self.parked_now and self.is_parked[ids].any():
            self._unpark(ids[self.is_parked[ids]])
        self.home[ids] = -1
        self.ver[ids] += 1
        self.stats["forgotten"] += int(ids.size)

    def _order(self, rank, order):
        self.ranks[rank].orders.append(order)

    def _hint(self, rank, end_key):
        """Tell `rank` that the chain it keeps up to `end_key` now lives elsewhere."""
        r = self.ranks[rank]
        kid = r.ends.pop(end_key, None)
        self.stats["hints"] += 1
        r.orders.append((HINT, end_key, kid))

    def _free_host(self, ids):
        """Give back the host slots of blocks that are in host memory."""
        for r in np.unique(self.home[ids]).tolist():
            m = self.home[ids] == r
            if self.ranks[r].arena is not None:
                self.ranks[r].arena.give(self.slot[ids[m]])

    # ---------------------------------------------------------------- reports
    def have(self, rank, keys, slots, now, depth=0, sums=None, ref=None):
        """`rank` holds these blocks in these GPU slots, pinned. Its GPU becomes their home.

        `depth` is the position of the first block in its chain, or one position per block. `sums`, in check mode,
        is the checksum of each block's bytes as that rank has them. `ref` names the request whose chain these
        blocks are part of: the master remembers the chain, for the generation rank that receives it.
        """
        if not len(keys):
            return
        slots = np.asarray(slots, np.int64)
        sums = None if sums is None else np.asarray(sums, np.uint64)
        if ref is not None and np.ndim(depth) == 0:
            self._remember(ref, int(depth), keys)
            taker = self.taken.get(ref)
            if taker is not None and taker != rank:
                # The generation rank that received this request's blocks has reported them already. This report
                # of the context rank is the older fact: it does not take their home back.
                ids = self._ids(keys)
                safe = np.maximum(ids, 0)
                stay = (ids >= 0) & (self.home[safe] == taker) & (self.kind[safe] == ON_GPU)
                if stay.any():
                    self.stats["late_reports"] += int(stay.sum())
                    idx = np.flatnonzero(~stay)
                    if not idx.size:
                        return
                    keys = [keys[j] for j in idx.tolist()]
                    slots = slots[idx]
                    sums = None if sums is None else sums[idx]
                    depth = int(depth) + idx
        depths = np.asarray(depth, np.int64) + (np.arange(len(keys)) if np.ndim(depth) == 0 else 0)
        ok = slots >= 0
        if not ok.all():
            # a block without a slot cannot be read by anybody: it is not a pool block
            self.stats["no_slot"] += int((~ok).sum())
            idx = np.flatnonzero(ok)
            keys, slots, depths = [keys[j] for j in idx.tolist()], slots[idx], depths[idx]
            sums = None if sums is None else sums[idx]
            if not len(keys):
                return
        ids = self._ids(keys)
        new = np.flatnonzero(ids < 0)
        if new.size:
            self._grow(new.size)
            fresh = np.arange(self.n, self.n + new.size, dtype=np.int64)
            self.n += new.size
            for j, i in zip(new.tolist(), fresh.tolist()):
                self.key2id[keys[j]] = i
                self.keys.append(keys[j])
            ids[new] = fresh
            self.depth[fresh] = depths[new]
            self.stats["new"] += int(new.size)
        old, okind = self.home[ids], self.kind[ids]
        if self.parked_now:
            pk = self.is_parked[ids]
            if pk.any():
                # a request has these blocks now: the copies in parked keepers hold nothing any more
                self.stats["parked_taken"] += int(pk.sum())
                self._unpark(ids[pk])
        in_host = (old >= 0) & (okind == ON_HOST)
        if in_host.any():
            self._free_host(ids[in_host])
            self.stats["host_freed_by_have"] += int(in_host.sum())
        moved = np.flatnonzero((old >= 0) & (okind == ON_GPU) & (old != rank))
        if moved.size:
            self.stats["moved"] += int(moved.size)
            for r in np.unique(old[moved]).tolist():
                ends = self.ranks[r].ends
                if not ends:
                    continue
                for j in moved[old[moved] == r].tolist():
                    if keys[j] in ends:
                        self._hint(r, keys[j])
        if sums is not None:
            # the same block written twice: a copy has the same bytes, a second computation need not
            known = np.flatnonzero((old >= 0) & self.summed[ids])
            if known.size:
                same = int((self.sum[ids[known]] == sums[known]).sum())
                self.stats["sum_same"] += same
                self.stats["sum_changed"] += int(known.size) - same
            self.sum[ids] = sums
            self.summed[ids] = True
        else:
            # no checksum came with this report: a block that stays in its slot keeps the one it has
            stays = (old == rank) & (okind == ON_GPU) & (self.slot[ids] == slots)
            self.summed[ids[~stays]] = False
        self.home[ids] = rank
        self.kind[ids] = ON_GPU
        self.slot[ids] = slots
        self.last[ids] = now
        self.ver[ids] += 1

    # ------------------------------------------------------- chains by request
    def _remember(self, ref, first, keys):
        """Keys of the blocks [first, first + len(keys)) of the chain of request `ref`."""
        chain = self.refs.get(ref)
        if chain is None:
            chain = self.refs[ref] = []
            while len(self.refs) > MAX_REFS:
                old, _ = self.refs.popitem(last=False)
                self.taken.pop(old, None)
        if first > len(chain):
            return  # a gap: an earlier report is missing, the chain stays as long as it is
        chain[first : first + len(keys)] = keys
        waiter = self.chain_waiters.get(ref)
        if waiter is not None and len(chain) >= waiter[1]:
            del self.chain_waiters[ref]
            self._answer_chain(waiter[0], ref, waiter[1])

    def _answer_chain(self, rank, ref, n):
        chain = self.refs.get(ref)
        ks = list(chain[:n]) if chain is not None and len(chain) >= n else None
        self.stats["chains" if ks is not None else "chains_unknown"] += 1
        if rank in self.ranks:
            self._order(rank, (CHAIN, ref, ks))

    def chain_put(self, ref, keys):
        """A context rank names the whole chain of request `ref` as soon as it knows the prompt.

        Before any block of it exists: the generation rank's question is then answered at once.
        """
        if len(keys) > len(self.refs.get(ref, ())):
            self._remember(ref, 0, keys)

    def took(self, rank, ref):
        """Generation rank `rank` reports the blocks of request `ref` as its own (with the `have` that follows)."""
        if ref in self.refs:
            self.taken[ref] = rank

    def chain(self, rank, ref, n, now):
        """`rank` received the first `n` blocks of the chain of request `ref` and asks for their keys.

        The answer is an order (CHAIN, ref, keys); it waits a moment for the context rank's report, and is (CHAIN, ref,
        None) if the master does not learn the chain.
        """
        chain = self.refs.get(ref)
        if chain is not None and len(chain) >= n:
            self._answer_chain(rank, ref, n)
        else:
            self.chain_waiters[ref] = (rank, int(n), now + CHAIN_WAIT_S)

    def checked(self, ok, bad):
        """Check mode: a rank compared blocks it loaded with their checksums."""
        self.stats["checked"] += int(ok) + int(bad)
        self.stats["mismatch"] += int(bad)

    def kept(self, rank, keys, slots, now, kid=None):
        """A request ended on `rank`.

        These blocks, a whole chain from its first block, stay there under keeper `kid`.
        """
        if not len(keys):
            return
        slots = np.asarray(slots, np.int64)
        ids = self._ids(keys)
        known = ids >= 0
        hm = np.where(known, self.home[np.maximum(ids, 0)], -1)
        mine = (hm < 0) | (hm == rank)
        r = self.ranks[rank]
        r.ends[keys[-1]] = kid
        if not mine.any():
            # every block has its home elsewhere, so the whole chain does
            self._hint(rank, keys[-1])
            return
        idx = np.flatnonzero(mine)
        self.have(rank, [keys[j] for j in idx.tolist()], slots[idx], now, depth=idx)
        ids = self._ids(keys)
        self.last[ids[ids >= 0]] = now

    def gone(self, rank, keys):
        """`rank` no longer holds these blocks on its GPU: its tree and its requests' keepers do not.

        A block that is parked on that GPU is in another slot, which a parked keeper holds, and stays.
        """
        r = self.ranks[rank]
        out = []
        for k in keys:
            r.ends.pop(k, None)
            i = self.key2id.get(k)
            if (
                i is not None
                and self.home[i] == rank
                and self.kind[i] == ON_GPU
                and not self.is_parked[i]
            ):
                out.append(i)
        if out:
            self._forget(np.asarray(out, np.int64))

    # ------------------------------------------------------------------ reads
    def acquire(self, rank, keys, now, sums=False, require_sums=False):
        """Where the leading blocks of `keys` are, for a rank that wants to copy them into its own GPU slots.

        Returns (lease, n, rank per block, ON_GPU or ON_HOST per block, slot per block). The run ends at the first
        block that is unknown, forgotten, or on the asking rank's own GPU in a slot of its tree or of a request. A
        block that is parked on the asking rank's own GPU is granted like any other: the rank copies it inside
        its GPU. With `sums` a sixth value follows: the checksum per block, or None if not every block has one.
        Requests with `require_sums` stop before the first block without a writer checksum.
        """
        self._expire(now)
        ids = []
        get = self.key2id.get
        for k in keys:
            i = get(k)
            if (
                i is None
                or self.home[i] < 0
                or (self.home[i] == rank and self.kind[i] == ON_GPU and not self.is_parked[i])
            ):
                break
            ids.append(i)
        ids = np.asarray(ids, np.int64)
        if require_sums:
            missing = np.flatnonzero(~self.summed[ids])
            if missing.size:
                stop = int(missing[0])
                self.stats["checksum_omitted_blocks"] += int(ids.size) - stop
                ids = ids[:stop]
        n = int(ids.size)
        if not n:
            return (0, 0, None, None, None, None) if sums else (0, 0, None, None, None)
        src, kind, slot = self.home[ids].copy(), self.kind[ids].copy(), self.slot[ids].copy()
        on_gpu = ids[kind == ON_GPU]
        self.reading[on_gpu] += 1
        gpus = np.unique(src[kind == ON_GPU]).tolist()
        for r in gpus:
            self.ranks[r].readers += 1
        hosts = []
        for r in np.unique(src[kind == ON_HOST]).tolist():
            s = slot[(kind == ON_HOST) & (src == r)]
            self.ranks[r].arena.inflight[s] += 1
            hosts.append((r, s))
        lid = self.next_lid
        self.next_lid += 1
        self.leases[lid] = (now + self.lease_s, gpus, hosts, on_gpu)
        self.last[ids] = now
        self.stats["leases"] += 1
        self.stats["leased_blocks"] += n
        self.stats["from_gpu"] += int((kind == ON_GPU).sum())
        self.stats["from_host"] += n - int((kind == ON_GPU).sum())
        if sums:
            return (
                lid,
                n,
                src,
                kind,
                slot,
                (self.sum[ids].copy() if self.summed[ids].all() else None),
            )
        return lid, n, src, kind, slot

    def read_done(self, lid):
        lease = self.leases.pop(lid, None)
        if lease is None:
            return
        _, gpus, hosts, on_gpu = lease
        self.reading[on_gpu] -= 1
        for r in gpus:
            self.ranks[r].readers -= 1
        # A let-go waits for the leases that read one of its blocks. Such a lease may have taken the block from
        # another GPU, before the waiting rank became its home, so every rank that waits is looked at again, not
        # only the ranks this lease read from.
        for rk in self.ranks.values():
            if rk.held:
                waiting, rk.held = rk.held, []
                for end_key, kid, ask, named, nslots in waiting:
                    self._let_go(rk.rank, end_key, kid, ask, named, count=False, slots=nslots)
        for r, s in hosts:
            if self.ranks[r].arena is not None:
                self.ranks[r].arena.settle(s)

    def _expire(self, now):
        """A lease that was never closed stops protecting anything after its deadline.

        The reader knows the deadline and starts no transfer near it.
        """
        if self.chain_waiters:
            for ref in [r for r, w in self.chain_waiters.items() if w[2] < now]:
                rank, n, _ = self.chain_waiters.pop(ref)
                self._answer_chain(rank, ref, n)
        if not self.leases:
            return
        late = [lid for lid, lease in self.leases.items() if lease[0] < now]
        for lid in late:
            self.stats["lease_expired"] += 1
            self.read_done(lid)

    # -------------------------------------------------------- GPU to host memory
    def _host_room(self, n, rank, older_than):
        """Up to n free host slots for blocks that `rank` pushes out: host memory of other nodes first, never its own.

        Forgets host blocks last used before `older_than` if that is what it takes. Returns [(rank, slots)].
        """
        node = self.ranks[rank].node
        arenas = [r for r in self.ranks.values() if r.arena is not None and r.rank != rank]
        out, need = [], n
        while need > 0 and arenas:
            arenas.sort(key=lambda r: (r.node == node, -r.arena.free))
            for r in arenas:
                if need <= 0:
                    break
                s = r.arena.take(need)
                if s.size:
                    out.append((r.rank, s))
                    need -= s.size
            if need <= 0:
                break
            # make room: the oldest blocks at rest in host memory, the end of a chain first
            freed = False
            while self.host_heap and self.host_heap[0][0] < older_than:
                last, _, ids = heapq.heappop(self.host_heap)
                ids = ids[(self.home[ids] >= 0) & (self.kind[ids] == ON_HOST)]
                if not ids.size:
                    continue
                young = self.last[ids] > last
                if young.any():
                    # used since: they go back with their new age
                    y = ids[young]
                    self.seq += 1
                    heapq.heappush(self.host_heap, (float(self.last[y].max()), self.seq, y))
                    ids = ids[~young]
                    if not ids.size:
                        continue
                if ids.size > need:
                    self.seq += 1
                    heapq.heappush(self.host_heap, (last, self.seq, ids[need:]))
                    ids = ids[:need]
                self._free_host(ids)
                self._forget(ids)
                self.stats["host_evicted"] += int(ids.size)
                freed = True
                break
            if not freed:
                break
        return out

    def leaving(self, rank, end_key, kid, ask, keys, slots, now, wait=True):
        """`rank` asks to close keeper `kid` of the chain that ends at `end_key` (its ask number `ask`).

        `keys` are the blocks that closing would free, in chain order, with their GPU slots.

        A parked keeper gets no host slots and no push: its blocks are the oldest of the pool, and the ones that
        still have their home in it are forgotten at the let-go.

        When host memory has no free slot for the blocks and parks are about to free some, the ask waits for them
        (`wait`; `balance` takes it up again). Otherwise the blocks take the slots of older host blocks.
        """
        r = self.ranks[rank]
        piece = r.pieces.get(kid)
        if piece is not None:
            if not piece.leaving:
                # The rank asks by itself: it needs this room, so the room is not spare once the keeper is closed.
                # The rank's next report says how much it lends then. (Room of a keeper the master told the rank
                # to drop stays spare.)
                piece.leaving = True
                r.cap -= piece.n
            self._let_go(rank, end_key, kid, ask, piece.ids, slots=piece.slots)
            return
        if r.parking:
            r.early.pop(kid, None)
            r.early[kid] = self.next_pid
        slots = np.asarray(slots, np.int64)
        ids = self._ids(keys)
        named = ids[ids >= 0]
        nslots = slots[ids >= 0]
        safe = np.maximum(ids, 0)
        pos = np.flatnonzero(
            (ids >= 0)
            & (self.home[safe] == rank)
            & (self.kind[safe] == ON_GPU)
            & (slots >= 0)
            & (self.slot[safe] == slots)
        )
        room, got = [], 0
        if pos.size:
            if self.gpu_room and self._wait_for_room(
                rank, kid, int(pos.size), (end_key, ask, keys, slots), now, wait
            ):
                return
            cand = ids[pos]
            evicted = self.stats["host_evicted"]
            room = self._host_room(pos.size, rank, float(self.last[cand].max()))
            got = sum(int(s.size) for _, s in room)
            lost = self.stats["host_evicted"] - evicted + int(pos.size) - got
            if lost and self.gpu_room and (self.parking or self._room_ahead(now)):
                # blocks were forgotten although a slot is, or is about to be, free somewhere in the pool
                self.stats["evicted_with_room"] += lost
            if got < pos.size:
                # host memory is full of younger blocks: the deepest ones of this chain are the oldest in the pool
                self.stats["dropped_no_room"] += int(pos.size - got)
                pos, cand = pos[:got], cand[:got]
        if not got:
            self._let_go(rank, end_key, kid, ask, named, slots=nslots)
            return
        tid = self.next_tid
        self.next_tid += 1
        # Host slots are handed out in the order of the GPU slots, so blocks that are neighbours on the GPU are
        # neighbours in host memory and move as one range.
        order = np.argsort(slots[pos], kind="stable")
        pos, cand = pos[order], cand[order]
        parts, off = [], 0
        for r, s in room:
            s = np.sort(s)
            self.ranks[r].arena.inflight[s] += 1  # being written
            parts.append(
                (
                    r,
                    pos[off : off + s.size].copy(),
                    s,
                    cand[off : off + s.size].copy(),
                    self.ver[cand[off : off + s.size]].copy(),
                )
            )
            off += s.size
        self.pushes[tid] = dict(
            rank=rank, end=end_key, kid=kid, ask=ask, named=named, nslots=nslots, parts=parts
        )
        self.stats["push_orders"] += 1
        self._order(rank, (PUSH, tid, end_key, kid, ask, [(r, p, s) for r, p, s, _, _ in parts]))

    def _host_free_for(self, rank):
        """Free host slots that blocks of `rank` can be pushed into: the host memory of every other rank."""
        return sum(r.arena.top for r in self._arenas if r.rank != rank)

    def _wait_for_room(self, rank, kid, n, ask, now, wait):
        """Whether the ask for keeper `kid`, `n` of whose blocks need a host slot, waits for free host slots.

        It waits if there are fewer than `n` and parks are on their way or a rank has spare room for one: then free
        slots are about to appear, and nothing has to be forgotten for these blocks. An ask waits once, at most
        `leave_wait_s`; a new ask for the same keeper takes the place of the one that waits.
        """
        old = self.waiting.pop((rank, kid), None)
        if old is not None:
            self.waiting_blocks -= old[1]
        if not wait or self.leave_wait_s <= 0:
            return False
        deadline = now + self.leave_wait_s if old is None else old[0]
        if (
            now >= deadline
            or self._host_free_for(rank) >= n
            or not (self.parking or self._room_ahead(now))
        ):
            return False
        if old is None:
            self.stats["leave_waits"] += 1
        self.waiting[(rank, kid)] = (deadline, n, ask)
        self.waiting_blocks += n
        self._waiting_due = min(self._waiting_due, deadline)
        return True

    def _serve_waiting(self, now):
        """Take up the asks that waited for free host slots.

        The ones that have their slots now, the ones that waited long enough, and all of them when no park is on its way
        and no rank has spare room. Called after every message, so it looks at the asks only when free host slots
        changed or a deadline has passed.
        """
        free = sum(r.arena.top for r in self._arenas)
        hope = bool(self.parking) or self._room_ahead(now)
        if hope and free == self._waiting_free and now < self._waiting_due:
            return
        due = float("inf")
        for (rank, kid), (deadline, n, ask) in list(self.waiting.items()):
            late = now >= deadline
            own = self.ranks[rank].arena
            if hope and not late and free - (own.top if own is not None else 0) < n:
                due = min(due, deadline)
                continue
            del self.waiting[(rank, kid)]
            self.waiting_blocks -= n
            if late:
                self.stats["leave_wait_late"] += 1
            end_key, number, keys, slots = ask
            self.leaving(rank, end_key, kid, number, keys, slots, now, wait=False)
            free = sum(r.arena.top for r in self._arenas)
        self._waiting_free, self._waiting_due = free, due

    def _room_ahead(self, now):
        """Whether a rank has spare room for a whole park order that the master can still use.

        Now, or after a pause that follows an order the rank did not carry out.
        """
        for r in self.ranks.values():
            if r.cap - r.lent >= self.park_min and (
                now < r.pause_until or (now - r.room_at <= ROOM_FRESH_S and now >= r.park_after)
            ):
                return True
        return False

    def _let_go(self, rank, end_key, kid, ask, named, count=True, slots=None):
        """The answer to an ask.

        It waits while a lease reads a named block from this GPU. When it is sent, a named block that still has its home
        in the slot the rank named was not moved (no room, a failed or outdated push): it is forgotten, so that nothing
        the rank frees can be handed to a reader. A block that the rank holds a second time, in another slot, keeps that
        home: a generation rank can have two copies of a chain.
        """
        r = self.ranks[rank]
        if count:
            self.stats["let_go_orders"] += 1
        if named.size and getattr(self, "_gate", True) and (self.reading[named] > 0).any():
            r.held.append((end_key, kid, ask, named, slots))
            if count:
                self.stats["let_go_held"] += 1
            return
        piece = r.pieces.pop(kid, None)
        if piece is not None:
            # a parked keeper: the rank closes it now, so its slots are no longer lent
            piece.leaving = True
            r.lent -= piece.n
            self.dropping.pop(piece, None)
        if named.size and getattr(self, "_forget_named", True):
            at = (self.home[named] == rank) & (self.kind[named] == ON_GPU)
            if slots is not None:
                at &= self.slot[named] == slots
            here = named[at]
            if here.size:
                self._forget(here)
                self.stats["forgotten_at_let_go"] += int(here.size)
                if piece is not None:
                    self.stats["parked_dropped"] += int(here.size)
        if r.ends.get(end_key, kid) == kid:
            r.ends.pop(end_key, None)
        r.orders.append((LET_GO, end_key, kid, ask))

    def pushed(self, tid, ok, now, void=False):
        """The rank copied the blocks of a push order into their host slots (or failed to).

        `void`: the keeper of that ask is gone or was asked again, so nothing was copied and nothing will be freed by
        this ask.
        """
        p = self.pushes.pop(tid, None)
        if p is None:
            return
        rank = p["rank"]
        if void:
            for r, _, s, _, _ in p["parts"]:
                arena = self.ranks[r].arena
                if arena is not None:
                    arena.settle(s)
                    arena.give(s)
            self.stats["push_void"] += 1
            return
        landed = []
        for r, _, s, part, ver in p["parts"]:
            arena = self.ranks[r].arena
            if arena is None:
                continue
            arena.settle(s)
            still = (
                ok
                & (self.ver[part] == ver)
                & (self.home[part] == rank)
                & (self.kind[part] == ON_GPU)
            )
            if still.any():
                m = part[still]
                self.home[m] = r
                self.kind[m] = ON_HOST
                self.slot[m] = s[still]
                self.ver[m] += 1
                arena.block[s[still]] = m
                landed.append(m)
            if not still.all():
                arena.give(s[~still])
                self.stats["push_failed" if not ok else "push_stale"] += int((~still).sum())
        if landed:
            m = np.concatenate(landed)
            self.stats["pushed"] += int(m.size)
            m = m[np.argsort(-self.depth[m], kind="stable")]
            self.seq += 1
            heapq.heappush(self.host_heap, (float(self.last[m].max()), self.seq, m))
        self._let_go(rank, p["end"], p["kid"], p["ask"], p["named"], slots=p["nslots"])

    # ------------------------------------------------- host memory to spare GPU room
    def room(self, rank, total, free, spare, now, lent=None):
        """`rank` reports its GPU: `total` slots, `free` of them free now, `spare` of the free ones lent to the pool.

        `lent` is how many slots its parked keepers hold at that moment. Spare plus lent is what the rank lends in all;
        that sum does not change when the master parks or drops, so a report that crossed an order on its way cannot
        make the master use the same room twice.
        """
        r = self.ranks.get(rank)
        if r is None:
            return
        r.total, r.free = int(total), int(free)
        r.cap = max(0, int(spare)) + (r.lent if lent is None else max(0, int(lent)))
        r.room_at = now

    def balance(self, now):
        """Keep the margin of free host slots. Cheap when host memory is above its low mark.

        Once host memory is below its low mark, and until it is back at the high mark, as far as the orders that
        are out do not reach the high mark yet: park the oldest blocks at rest in host memory on the rank with the
        most spare room; when no rank has spare room, drop the oldest block at rest in the pool, which is a parked
        keeper or blocks in host memory. Blocks of asks that wait for a host slot count on top of the high mark.

        Nothing is dropped while a rank has room for a whole order that the master can still use (it is paused, or
        too few blocks are at rest to fill an order). One call drops at most `park_max` blocks, so that the
        master answers other ranks in between; the next call goes on. Returns how many orders and drops it made.
        """
        if self.waiting:
            self._serve_waiting(now)
        if not self.gpu_room or not self._arenas or not self.lenders:
            return 0
        if self.parks:
            self._give_up_parks(now)
        free = total = 0
        for r in self._arenas:
            free += r.arena.top
            total += r.arena.nslots
        low = int(np.ceil(self.host_low * total))
        if free >= low and not self.filling and not self.waiting:
            return 0
        high = max(low, int(np.ceil(self.host_high * total)))
        if free >= high:
            self.filling = False
        elif free < low or self.waiting:
            self.filling = (
                True  # an ask that waits for a slot means host memory is full for its rank
            )
        # what has to be free once the orders that are out have landed: the mark, and a slot for each block that waits
        mark = high if self.filling else low
        goal = mark + self.waiting_blocks
        out = free + self.parking
        made = 0
        while out < goal:
            best, room = None, self.park_min - 1
            for r in self.ranks.values():
                if (
                    r.cap - r.lent > room
                    and now - r.room_at <= ROOM_FRESH_S
                    and now >= r.park_after
                ):
                    best, room = r, r.cap - r.lent
            if best is None:
                break
            got = self._park(best, min(room, self.park_max, max(goal - out, self.park_min)), now)
            if not got:
                break
            out += got
            made += 1
        for piece, since in list(self.dropping.items()):
            if since is None:
                self.dropping[piece] = now
            elif now - since > self.park_s or (
                now - since > ROOM_FRESH_S and self.ranks[piece.rank].room_at < since
            ):
                # the rank does not follow, or has not polled since: this room is not on its way
                del self.dropping[piece]
                continue
            out += piece.n
        if out >= mark or self._room_ahead(now):
            return made
        budget = self.park_max
        while out < mark and budget > 0:
            host_age, piece_age = self._host_top(), self._piece_top()
            if piece_age is not None and (host_age is None or piece_age < host_age):
                piece = heapq.heappop(self.piece_heap)[2]
                self._drop(piece)
                got = piece.n
            elif host_age is not None:
                got = self._evict_host(min(mark - out, budget))
            else:
                break
            out += got
            budget -= got
            made += 1
        return made

    def _host_top(self):
        """Make the first entry of the host age order a true one.

        Only blocks that are in host memory and were not used since they were queued. Returns its age, or None if no
        block is at rest in host memory.
        """
        heap = self.host_heap
        while heap:
            last, seq, ids = heap[0]
            live = (self.home[ids] >= 0) & (self.kind[ids] == ON_HOST)
            young = live & (self.last[ids] > last)
            if live.all() and not young.any():
                return last
            heapq.heappop(heap)
            if young.any():
                # used since: they go back with their new age
                y = ids[young]
                self.seq += 1
                heapq.heappush(heap, (float(self.last[y].max()), self.seq, y))
            rest = ids[live & ~young]
            if rest.size:
                heapq.heappush(heap, (last, seq, rest))
        return None

    def _evict_host(self, need):
        """Forget up to `need` of the oldest blocks at rest in host memory, the end of a chain first."""
        if self._host_top() is None:
            return 0
        last, _, ids = heapq.heappop(self.host_heap)
        if ids.size > need:
            self.seq += 1
            heapq.heappush(self.host_heap, (last, self.seq, ids[need:]))
            ids = ids[:need]
        self._free_host(ids)
        self._forget(ids)
        self.stats["host_evicted"] += int(ids.size)
        return int(ids.size)

    def _piece_top(self):
        """Age of the oldest parked keeper that can be dropped, or None. It is then the first entry of the heap."""
        heap = self.piece_heap
        while heap:
            age, _, p = heap[0]
            if p.leaving or not p.left:
                heapq.heappop(heap)
                continue
            here = (
                self.is_parked[p.ids] & (self.home[p.ids] == p.rank) & (self.slot[p.ids] == p.slots)
            )
            cur = float(self.last[p.ids[here]].max()) if here.any() else age
            if cur > age:
                # a block of it was read since and is still parked: the keeper is as young as that block
                self.seq += 1
                heapq.heapreplace(heap, (cur, self.seq, p))
                continue
            return age
        return None

    def _drop(self, piece):
        """Tell the rank to drop a parked keeper. The rank asks to let it go, and the let-go waits for readers."""
        piece.leaving = True
        self.dropping[piece] = None
        self.stats["drop_orders"] += 1
        self._order(piece.rank, (DROP, piece.kid))

    def _unpark(self, ids):
        """These blocks stop being parked: a request has them now, or they are forgotten.

        A keeper none of whose blocks is still parked is of no use, and its rank is told to drop it.
        """
        self.is_parked[ids] = False
        self.parked_now -= int(ids.size)
        for i in ids.tolist():
            piece = self.piece_of.pop(i, None)
            if piece is None:
                continue
            piece.left -= 1
            if not piece.left and not piece.leaving:
                self._drop(piece)

    def _park(self, r, n, now):
        """Order rank `r` to take up to `n` of the oldest blocks at rest in host memory into a keeper of its own.

        Returns how many blocks the order names; 0 if fewer than a whole order are at rest.
        """
        take, later, need = [], [], n
        heap = self.host_heap
        while need > 0 and heap:
            last, seq, ids = heapq.heappop(heap)
            ids = ids[(self.home[ids] >= 0) & (self.kind[ids] == ON_HOST)]
            if not ids.size:
                continue
            young = self.last[ids] > last
            if young.any():
                # used since: they go back with their new age
                y = ids[young]
                self.seq += 1
                heapq.heappush(heap, (float(self.last[y].max()), self.seq, y))
                ids = ids[~young]
                if not ids.size:
                    continue
            # A slot that a lease reads or a park copies is not at rest. A block can be queued twice (it left host
            # memory and came back), so the slots this order takes are marked as they are taken.
            busy = np.zeros(ids.size, np.bool_)
            for src in np.unique(self.home[ids]).tolist():
                m = self.home[ids] == src
                busy[m] = self.ranks[src].arena.inflight[self.slot[ids[m]]] > 0
            if busy.any():
                later.append((last, seq, ids[busy]))
                ids = ids[~busy]
                if not ids.size:
                    continue
            if ids.size > need:
                self.seq += 1
                heapq.heappush(heap, (last, self.seq, ids[need:]))
                ids = ids[:need]
            take.append((last, seq, ids))
            need -= ids.size
            self._mark_host(ids, 1)  # being read by the park, until its report
        for entry in later:
            heapq.heappush(heap, entry)
        if n - need < min(self.park_min, n):
            for last, _, ids in take:
                self._mark_host(ids, -1)
                self.seq += 1
                heapq.heappush(heap, (last, self.seq, ids))
            return 0
        ids = np.concatenate([t[2] for t in take])
        pid = self.next_pid
        self.next_pid += 1
        parts, keys = [], []
        home = self.home[ids]
        for src in np.unique(home).tolist():
            part = ids[home == src]
            # in the order of the host slots, so that neighbours in host memory move as one range
            part = part[np.argsort(self.slot[part], kind="stable")]
            hs = self.slot[part].copy()
            parts.append((src, hs, part, self.ver[part].copy()))
            keys.extend(self.keys[i] for i in part.tolist())
        got = int(ids.size)
        self.parks[pid] = dict(rank=r.rank, n=got, at=now, parts=parts)
        r.parking += got
        r.lent += got
        self.parking += got
        self.stats["park_orders"] += 1
        self._order(r.rank, (PARK, pid, keys, [(src, hs) for src, hs, _, _ in parts]))
        return got

    def _mark_host(self, ids, d):
        """Count a transfer more (or less) on the host slots of these blocks."""
        home = self.home[ids]
        for src in np.unique(home).tolist():
            self.ranks[src].arena.inflight[self.slot[ids[home == src]]] += d

    def parked(self, rank, pid, ok, slots, kid, now):
        """`rank` reports park order `pid`.

        With `ok`, keeper `kid` holds the order's blocks in these GPU slots, one per key of the order. Without `ok`
        nothing was copied; `kid` is None if no keeper was made.

        A block that is still exactly where it was when the order was made has its home in the keeper's slot from
        now on, and its host slot is free. A block that changed meanwhile keeps its new home: the slot the rank
        filled for it holds nothing. If nothing landed, the rank is told to drop the keeper.
        """
        if pid not in self.parks:
            # an order the master gave up, or never made: whatever the rank filled holds nothing
            self.stats["park_void"] += 1
            if kid is not None and rank in self.ranks:
                self._order(rank, (DROP, kid))
            return
        self._end_park(pid, ok, slots, kid, now, "refused" if kid is None else "failed")

    def _end_park(self, pid, ok, slots, kid, now, why):
        """Park order `pid` has ended: with the rank's report (see `parked`), or without one.

        `why` says what an order that was not carried out means for the next orders to that rank: "refused" (the rank
        made no keeper), "failed" (the copy failed, or the rank never answered), or None (the rank does not poll or is
        gone, which its room report says by itself).
        """
        p = self.parks.pop(pid)
        rank, n = p["rank"], p["n"]
        r = self.ranks[rank]
        r.parking -= n
        self.parking -= n
        slots = None if slots is None else np.asarray(slots, np.int64)
        if ok:
            r.fails = 0
        elif why is not None:
            # The rank's room is not what the last report said, or the copy does not work: no order to it before
            # its next report. A failed copy, and every further round of orders in a row that the rank does not
            # carry out, adds a pause that doubles. The rank is only paused: its room is still counted, and
            # `balance` drops nothing for it for a moment.
            if r.room_at != float("-inf"):
                r.fails += 1  # the orders between two room reports are one round
            r.room_at = float("-inf")
            pauses = r.fails - 2 if why == "refused" else max(r.fails, 1) - 1
            if pauses >= 0:
                r.park_after = now + min(PARK_RETRY_S * 2.0**pauses, PARK_RETRY_MAX_S)
            r.pause_until = now + (PARK_RETRY_S if pauses >= 0 else ROOM_FRESH_S)
        # A keeper the rank asked to let go before this report may be closed already.
        early = kid in r.early
        holds = (
            bool(ok) and kid is not None and not early
        )  # the rank holds that keeper until its let-go
        ok = holds and slots is not None and slots.size == n
        if not r.parking:
            r.early.clear()
        elif r.early:
            # an ask that came before the oldest order still out to this rank cannot concern a later report
            first = next(q for q, x in self.parks.items() if x["rank"] == rank)
            for k in [k for k, v in r.early.items() if v <= first]:
                del r.early[k]
        landed, where, off = [], [], 0
        for src, hs, part, ver in p["parts"]:
            arena = self.ranks[src].arena
            same = (
                (self.ver[part] == ver)
                & (self.home[part] == src)
                & (self.kind[part] == ON_HOST)
                & (self.slot[part] == hs)
            )
            if ok:
                if same.any():
                    m = part[same]
                    if arena is not None:
                        arena.give(hs[same])  # in flight until the settle below
                    self.home[m] = rank
                    self.kind[m] = ON_GPU
                    self.slot[m] = slots[off : off + part.size][same]
                    self.ver[m] += 1
                    self.is_parked[m] = True
                    landed.append(m)
                    where.append(slots[off : off + part.size][same])
                self.stats["park_stale"] += int((~same).sum())
            else:
                self.stats["park_failed"] += int(part.size)
                back = part[same]
                if back.size:
                    # still at rest in host memory: back into the age order
                    back = back[np.argsort(-self.depth[back], kind="stable")]
                    self.seq += 1
                    heapq.heappush(self.host_heap, (float(self.last[back].max()), self.seq, back))
            if arena is not None:
                arena.settle(hs)
            off += part.size
        if not landed:
            if holds:
                # The keeper is there and holds nothing: the rank is told to drop it, and its slots stay lent
                # until the let-go, because the rank has them until then.
                none = np.zeros(0, np.int64)
                self._drop(r.pieces.setdefault(kid, _Piece(rank, kid, none, none, n)))
                return
            r.lent -= n
            if kid is not None:
                self.stats["drop_orders"] += 1
                self._order(rank, (DROP, kid))
            return
        ids = np.concatenate(landed)
        piece = r.pieces[kid] = _Piece(rank, kid, ids, np.concatenate(where), n)
        for i in ids.tolist():
            self.piece_of[i] = piece
        self.parked_now += int(ids.size)
        self.stats["parked"] += int(ids.size)
        self.seq += 1
        heap = self.piece_heap
        heapq.heappush(heap, (float(self.last[ids].max()), self.seq, piece))
        if len(heap) > 64 and len(heap) > 2 * sum(len(x.pieces) for x in self.ranks.values()):
            # Keepers that are gone leave the heap only at its top, and the top is looked at only when no rank has
            # spare room. So the heap is rebuilt from the keepers that can still be dropped.
            heap[:] = [e for e in heap if e[2].left and not e[2].leaving]
            heapq.heapify(heap)

    def _give_up_parks(self, now):
        """A park order whose rank never reported.

        Or has not polled since the order was made (no room report for `ROOM_FRESH_S`; a rank that polls reports every
        second): its blocks stay in host memory and count as at rest again. If the report comes after all, the rank is
        told to drop that keeper.
        """
        for pid, p in list(self.parks.items()):
            age = now - p["at"]
            if age > self.park_s:
                self._end_park(pid, False, None, None, now, "failed")
            elif age > ROOM_FRESH_S and self.ranks[p["rank"]].room_at < p["at"]:
                self._end_park(pid, False, None, None, now, None)

    def drop_rank(self, rank):
        """The rank is gone (its process ended): nothing it held can be read any more."""
        r = self.ranks.get(rank)
        if r is None:
            return
        for piece in r.pieces.values():
            piece.leaving = True
            self.dropping.pop(piece, None)
        r.pieces.clear()
        for pid in [pid for pid, p in self.parks.items() if p["rank"] == rank]:
            self._end_park(pid, False, None, None, 0.0, None)
        for key in [key for key in self.waiting if key[0] == rank]:
            self.waiting_blocks -= self.waiting.pop(key)[1]
        ids = np.flatnonzero(self.home[: self.n] == rank)
        if ids.size:
            self._forget(ids)
        r.ends.clear()
        r.orders, r.held, r.arena = [], [], None
        r.cap = r.lent = r.parking = r.fails = 0
        r.room_at = r.park_after = r.pause_until = float("-inf")
        self.lenders -= int(r.lends)
        r.lends = False
        r.early.clear()
        self._arenas = [x for x in self._arenas if x is not r]
        for ref in [ref for ref, w in self.chain_waiters.items() if w[0] == rank]:
            del self.chain_waiters[ref]

    # ------------------------------------------------------------------ misc
    def where(self, keys):
        """Leading blocks that have a home: how many, and the rank and slot of each."""
        ids = []
        get = self.key2id.get
        for k in keys:
            i = get(k)
            if i is None or self.home[i] < 0:
                break
            ids.append(i)
        ids = np.asarray(ids, np.int64)
        return int(ids.size), self.home[ids].copy(), self.slot[ids].copy()

    def take_orders(self, rank):
        r = self.ranks[rank]
        out, r.orders = r.orders, []
        return out

    def summary(self):
        host = {
            r.rank: (r.arena.nslots - r.arena.free, r.arena.nslots)
            for r in self.ranks.values()
            if r.arena is not None
        }
        return dict(
            self.stats,
            blocks=len(self.key2id),
            open_leases=len(self.leases),
            open_pushes=len(self.pushes),
            host_used=sum(u for u, _ in host.values()),
            host_slots=sum(t for _, t in host.values()),
            host_free=sum(r.arena.free for r in self._arenas),
            readers={r.rank: r.readers for r in self.ranks.values() if r.readers},
            held={r.rank: len(r.held) for r in self.ranks.values() if r.held},
            parked_now=self.parked_now,
            open_parks=len(self.parks),
            waiting=len(self.waiting),
            parked_keepers=sum(len(r.pieces) for r in self.ranks.values()),
            spare={r.rank: max(0, r.cap - r.lent) for r in self.ranks.values() if r.cap or r.lent},
            lent={r.rank: r.lent for r in self.ranks.values() if r.lent},
        )
